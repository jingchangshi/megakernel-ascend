# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# dep_prune effect test on real Qwen3-30B-A3B MoE topology.
#
# Loads the real model config via transformers.AutoConfig, then uses the
# real Graph class (mega_triton_kernel.core.graph) to register ops matching
# the C++ Qwen3Model::buildDecoderLayer topology.
#
# No NPU execution needed — builds the graph on CPU tensors and runs
# dep_prune to measure edge reduction. Requires torch (CPU is enough).
#
# Usage:
#   export MODEL_PATH=/path/to/Qwen3-30B-A3B
#   python -m triton_dist.mega_triton_kernel.test.ops.test_dep_prune_qwen3_moe
#
# Or with explicit model path:
#   python -m triton_dist.mega_triton_kernel.test.ops.test_dep_prune_qwen3_moe \
#       --model /path/to/Qwen3-30B-A3B
import argparse
import itertools
import os
import sys

import torch
from transformers import AutoConfig

from triton_dist.mega_triton_kernel.core.graph import Graph


# ---- Qwen3-30B-A3B expected config values (for sanity check) ----
EXPECTED = {
    "num_hidden_layers": 48,
    "hidden_size": 2048,
    "num_attention_heads": 32,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 768,
    "vocab_size": 151936,
}

# Op types per transformer layer (matching Qwen3Model C++ build order)
_LAYER_OPS = [
    "input_layernorm",        # +0   rms_norm(hidden) -> norm_out
    "qkv_proj",               # +1   linear(norm_out) -> qkv_out
    "q_norm",                 # +2   rms_norm(q_split) -> q_norm_out
    "k_norm",                 # +3   rms_norm(k_split) -> k_norm_out
    "q_rope",                 # +4   rope(q_norm_out) -> q_rope_out
    "k_rope",                 # +5   rope(k_norm_out) -> k_rope_out
    "reshape_and_cache",      # +6   kv cache update
    "flash_attn",             # +7   attn(q_rope, k_cache, v_cache) -> attn_out
    "o_proj",                 # +8   linear(attn_out) -> o_proj_out
    "add_rms_norm",           # +9   add(hidden, o_proj) -> attn_residual + norm_out
    "gate",                   # +10  linear(norm_out) -> gate_out
    "topk",                   # +11  topk(gate_out) -> topk_out
    "init_routing",           # +12  routing(gate, topk) -> routing_out
    "compute_expert_tokens",  # +13  expert tokens
    "gmm_up_gate",            # +14  group_gemm(norm_out, w13) -> gmm_out
    "swiglu",                 # +15  silu(gmm_out) * up -> swiglu_out
    "gmm_down",               # +16  group_gemm(swiglu_out, w2) -> gmm_down_out
    "finalize_routing",       # +17  moe_sum(gmm_down, routing) + residual -> moe_out
]
_OPS_PER_LAYER = len(_LAYER_OPS)  # 18

_PRE_LAYER_OPS = ["embed"]
_POST_LAYER_OPS = ["final_norm", "lm_head", "all_gather"]

_task_counter = itertools.count()


class _StubTask:
    """Minimal stand-in for a real Task object.

    ``Graph.new_node`` logs ``f"... producer = {producer}"`` at debug level.
    The f-string is built eagerly regardless of log level, and
    ``Node.__repr__`` dereferences ``tasks[0].layer_id`` / ``.task_id`` -- so
    a node built with ``tasks=[]`` raises IndexError as soon as any *later*
    node consumes one of its outputs. dep_prune never inspects tasks itself,
    so carrying a single id pair is enough to keep the repr well-formed.
    """

    __slots__ = ("layer_id", "task_id")

    def __init__(self, layer_id=0):
        self.layer_id = layer_id
        self.task_id = next(_task_counter)

    def __repr__(self):
        return f"_StubTask(layer_id={self.layer_id}, task_id={self.task_id})"


def _mk_tasks(layer_id=0):
    return [_StubTask(layer_id)]


def new_tensor(shape, dtype=torch.bfloat16):
    """Create a CPU tensor with unique data_ptr for Graph.find_producer."""
    return torch.empty(shape, dtype=dtype)


def build_qwen3_moe_graph(config, num_layers=None):
    """Build a Graph matching Qwen3-30B-A3B MoE topology.

    Op sequence per layer (matching C++ Qwen3Model::buildDecoderLayer):
      attn: input_layernorm -> qkv_proj -> q_norm -> k_norm -> q_rope -> k_rope
            -> reshape_and_cache -> flash_attn -> o_proj -> add_rms_norm
      moe:  gate -> topk -> init_routing -> compute_expert_tokens
            -> gmm_up_gate -> swiglu -> gmm_down -> finalize_routing

    Residual connections (source of redundant edges):
      - add_rms_norm: takes hidden (layer input) + o_proj_out
      - finalize_routing: takes attn_residual (from add_rms_norm) + moe_out
    """
    hidden_size = config.hidden_size
    num_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads
    head_dim = config.head_dim
    num_experts = config.num_experts
    top_k = config.num_experts_per_tok
    moe_intermediate = config.moe_intermediate_size
    vocab_size = config.vocab_size
    if num_layers is None:
        num_layers = config.num_hidden_layers

    num_tokens = 1
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    qkv_size = q_size + 2 * kv_size
    moe_expanded = num_tokens * top_k

    graph = Graph()

    # ---- Model-level: embedding ----
    embed_out = new_tensor([num_tokens, hidden_size])
    graph.new_node(tasks=_mk_tasks(0), op_type="embed",
                   io_tensors=[[], [embed_out]], extra_params={})

    hidden_states = embed_out  # layer 0: hidden = embedding output

    for layer in range(num_layers):
        # ---- Attention block ----
        norm_out = new_tensor([num_tokens, hidden_size])
        graph.new_node(tasks=_mk_tasks(layer), op_type="input_layernorm",
                       io_tensors=[[hidden_states], [norm_out]], extra_params={})

        qkv_out = new_tensor([num_tokens, qkv_size])
        graph.new_node(tasks=_mk_tasks(layer), op_type="qkv_proj",
                       io_tensors=[[norm_out], [qkv_out]], extra_params={})

        q_norm_out = new_tensor([num_tokens, q_size])
        graph.new_node(tasks=_mk_tasks(layer), op_type="q_norm",
                       io_tensors=[[qkv_out], [q_norm_out]], extra_params={})

        k_norm_out = new_tensor([num_tokens, kv_size])
        graph.new_node(tasks=_mk_tasks(layer), op_type="k_norm",
                       io_tensors=[[qkv_out], [k_norm_out]], extra_params={})

        q_rope_out = new_tensor([num_tokens, q_size])
        graph.new_node(tasks=_mk_tasks(layer), op_type="q_rope",
                       io_tensors=[[q_norm_out], [q_rope_out]], extra_params={})

        k_rope_out = new_tensor([num_tokens, kv_size])
        graph.new_node(tasks=_mk_tasks(layer), op_type="k_rope",
                       io_tensors=[[k_norm_out], [k_rope_out]], extra_params={})

        k_cache_out = new_tensor([num_tokens, kv_size])
        v_cache_out = new_tensor([num_tokens, kv_size])
        graph.new_node(tasks=_mk_tasks(layer), op_type="reshape_and_cache",
                       io_tensors=[[qkv_out], [k_cache_out, v_cache_out]],
                       extra_params={})

        attn_out = new_tensor([num_tokens, q_size])
        graph.new_node(tasks=_mk_tasks(layer), op_type="flash_attn",
                       io_tensors=[[q_rope_out, k_cache_out, v_cache_out],
                                   [attn_out]], extra_params={})

        o_proj_out = new_tensor([num_tokens, hidden_size])
        graph.new_node(tasks=_mk_tasks(layer), op_type="o_proj",
                       io_tensors=[[attn_out], [o_proj_out]], extra_params={})

        # add_rms_norm: hidden_states + o_proj_out -> attn_residual + post_norm_out
        # RESIDUAL: hidden_states is the same tensor as layer input
        attn_residual = new_tensor([num_tokens, hidden_size])
        post_norm_out = new_tensor([num_tokens, hidden_size])
        graph.new_node(tasks=_mk_tasks(layer), op_type="add_rms_norm",
                       io_tensors=[[hidden_states, o_proj_out],
                                   [attn_residual, post_norm_out]], extra_params={})

        # ---- MoE block ----
        gate_out = new_tensor([num_tokens, num_experts])
        graph.new_node(tasks=_mk_tasks(layer), op_type="gate",
                       io_tensors=[[post_norm_out], [gate_out]], extra_params={})

        topk_out = new_tensor([num_tokens, top_k])
        graph.new_node(tasks=_mk_tasks(layer), op_type="topk",
                       io_tensors=[[gate_out], [topk_out]], extra_params={})

        routing_out = new_tensor([moe_expanded])
        graph.new_node(tasks=_mk_tasks(layer), op_type="init_routing",
                       io_tensors=[[gate_out, topk_out], [routing_out]],
                       extra_params={})

        expert_tokens_out = new_tensor([num_experts])
        graph.new_node(tasks=_mk_tasks(layer), op_type="compute_expert_tokens",
                       io_tensors=[[routing_out], [expert_tokens_out]],
                       extra_params={})

        gmm_up_gate_out = new_tensor([moe_expanded, moe_intermediate])
        graph.new_node(tasks=_mk_tasks(layer), op_type="gmm_up_gate",
                       io_tensors=[[post_norm_out], [gmm_up_gate_out]],
                       extra_params={})

        swiglu_out = new_tensor([moe_expanded, moe_intermediate])
        graph.new_node(tasks=_mk_tasks(layer), op_type="swiglu",
                       io_tensors=[[gmm_up_gate_out], [swiglu_out]],
                       extra_params={})

        gmm_down_out = new_tensor([moe_expanded, hidden_size])
        graph.new_node(tasks=_mk_tasks(layer), op_type="gmm_down",
                       io_tensors=[[swiglu_out], [gmm_down_out]], extra_params={})

        # finalize_routing: gmm_down + routing + attn_residual -> moe_out
        # RESIDUAL: attn_residual from add_rms_norm
        moe_out = new_tensor([num_tokens, hidden_size])
        graph.new_node(tasks=_mk_tasks(layer), op_type="finalize_routing",
                       io_tensors=[[gmm_down_out, routing_out, attn_residual],
                                   [moe_out]], extra_params={})

        hidden_states = moe_out  # next layer's input

    # ---- Model-level: final norm + lm_head + all_gather ----
    final_norm_out = new_tensor([num_tokens, hidden_size])
    graph.new_node(tasks=_mk_tasks(num_layers), op_type="final_norm",
                   io_tensors=[[hidden_states], [final_norm_out]], extra_params={})

    lm_head_out = new_tensor([num_tokens, vocab_size])
    graph.new_node(tasks=_mk_tasks(num_layers), op_type="lm_head",
                   io_tensors=[[final_norm_out], [lm_head_out]], extra_params={})

    all_gather_out = new_tensor([num_tokens, vocab_size])
    graph.new_node(tasks=_mk_tasks(num_layers), op_type="all_gather",
                   io_tensors=[[lm_head_out], [all_gather_out]], extra_params={})

    return graph


def count_edges(graph):
    nodes = graph._nodes
    idx = {id(n): i for i, n in enumerate(nodes)}
    return {(idx[id(src)], b) for b, node in enumerate(nodes)
            for _port, (src, _) in node.input_producers.items()
            if id(src) in idx and idx[id(src)] != b}


def count_reachability(graph):
    nodes = graph._nodes
    idx = {id(n): i for i, n in enumerate(nodes)}
    successors = {i: [] for i in range(len(nodes))}
    for b_i, node in enumerate(nodes):
        for _port, (src, _) in node.input_producers.items():
            a_i = idx.get(id(src))
            if a_i is not None and a_i != b_i:
                successors[a_i].append(b_i)
    reachable = set()
    for start in range(len(nodes)):
        visited = set()
        stack = list(successors[start])
        while stack:
            c = stack.pop()
            if c in visited:
                continue
            visited.add(c)
            reachable.add((start, c))
            stack.extend(successors[c])
    return reachable


def expected_redundant_edges(num_layers):
    """Return set of (producer_idx, consumer_idx) edges that should be pruned.

    Per layer (0-indexed), the three transitively redundant edges are:
      - hidden_source -> op+9 (add_rms_norm): the residual short-cut, also
        reachable through the attention chain op+0..op+8.
      - op+9 -> op+17 (finalize_routing): the residual short-cut, also
        reachable through the MoE chain op+10..op+16.
      - op+10 -> op+12 (gate -> init_routing): init_routing consumes both
        gate_out and topk_out, so gate is also reached via op+11 (topk).

    Note the cross-layer edge ``prev op+17 -> op+0`` is NOT redundant: it is
    the only path into the next layer (the producer's output is consumed
    solely by op+0 and op+9), so it must survive.
    """
    pre_count = len(_PRE_LAYER_OPS)
    redundant = set()
    for layer in range(num_layers):
        base = pre_count + layer * _OPS_PER_LAYER
        hidden_source = 0 if layer == 0 else (pre_count + (layer - 1) * _OPS_PER_LAYER + 17)
        redundant.add((hidden_source, base + 9))
        redundant.add((base + 9, base + 17))
        redundant.add((base + 10, base + 12))
    return redundant


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None,
                        help="Path to Qwen3-30B-A3B (default: $MODEL_PATH)")
    parser.add_argument("--num-layers", type=int, default=None,
                        help="Override number of layers (default: from config)")
    args = parser.parse_args()

    model_path = args.model or os.environ.get("MODEL_PATH", "")
    if not model_path:
        print("ERROR: set --model or MODEL_PATH env var", file=sys.stderr)
        sys.exit(1)

    print(f"{'='*70}")
    print(f"Qwen3-30B-A3B dep_prune effect test (real model config)")
    print(f"  model: {model_path}")
    print(f"{'='*70}", flush=True)

    # 1. Load real config
    print("\n[1] Loading model config...", flush=True)
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    print(f"    layers={config.num_hidden_layers}, hidden={config.hidden_size}, "
          f"heads={config.num_attention_heads}, kv_heads={config.num_key_value_heads}, "
          f"head_dim={config.head_dim}", flush=True)
    print(f"    experts={config.num_experts}, topK={config.num_experts_per_tok}, "
          f"moe_inter={config.moe_intermediate_size}, vocab={config.vocab_size}",
          flush=True)

    # Sanity check config matches expectations
    for key, expected in EXPECTED.items():
        actual = getattr(config, key, None)
        if actual is not None and actual != expected:
            print(f"    [warn] config.{key}={actual} != expected {expected}", flush=True)

    # 2. Build Graph (no passes = baseline)
    print(f"\n[2] Building Graph (no passes)...", flush=True)
    graph_baseline = build_qwen3_moe_graph(config, num_layers=args.num_layers)
    edges_before = count_edges(graph_baseline)
    reach_before = count_reachability(graph_baseline)
    total_ops = len(graph_baseline._nodes)
    num_layers = args.num_layers or config.num_hidden_layers
    print(f"    ops: {total_ops}", flush=True)
    print(f"    edges: {len(edges_before)}", flush=True)
    print(f"    reachable pairs: {len(reach_before)}", flush=True)

    # Print first layer op types
    pre_count = len(_PRE_LAYER_OPS)
    print(f"\n    First layer ops:", flush=True)
    for j, op_type in enumerate(_LAYER_OPS):
        print(f"      op[{pre_count + j}] = {op_type}", flush=True)

    # 3. Build Graph (with dep_prune)
    print(f"\n[3] Building Graph (with dep_prune)...", flush=True)
    graph_pruned = build_qwen3_moe_graph(config, num_layers=args.num_layers)
    changed = graph_pruned.run_passes()
    assert changed is True, "run_passes() must report the graph was modified"
    edges_after = count_edges(graph_pruned)
    reach_after = count_reachability(graph_pruned)
    print(f"    ops: {len(graph_pruned._nodes)}", flush=True)
    print(f"    edges: {len(edges_after)}", flush=True)
    print(f"    reachable pairs: {len(reach_after)}", flush=True)

    # 4. Compare
    pruned_edges = edges_before - edges_after
    pruned_count = len(pruned_edges)
    reduction_pct = 100.0 * pruned_count / len(edges_before) if edges_before else 0

    print(f"\n[4] Results:")
    print(f"    edges before:  {len(edges_before)}")
    print(f"    edges after:   {len(edges_after)}")
    print(f"    edges pruned:  {pruned_count}")
    print(f"    reduction:     {reduction_pct:.1f}%")

    if pruned_edges:
        print(f"\n    Pruned edges (first 10):", flush=True)
        for (src, dst) in sorted(pruned_edges)[:10]:
            src_type = graph_baseline._nodes[src].op_type
            dst_type = graph_baseline._nodes[dst].op_type
            print(f"      op[{src}]({src_type}) -> op[{dst}]({dst_type})", flush=True)
        if pruned_count > 10:
            print(f"      ... and {pruned_count - 10} more", flush=True)

    # 5. Verify against expected redundant edges
    expected = expected_redundant_edges(num_layers)
    not_pruned = expected & edges_after
    unexpected = pruned_edges - expected
    print(f"\n[5] Expected redundant edges: {len(expected)}")
    assert not not_pruned, (
        f"{len(not_pruned)} expected edges NOT pruned: {sorted(not_pruned)[:5]}")
    print(f"    [OK] all expected redundant edges pruned")
    assert not unexpected, (
        f"{len(unexpected)} unexpected edges pruned: {sorted(unexpected)[:5]}")
    print(f"    [OK] no over-pruning")

    # 6. Safety checks
    print(f"\n[6] Safety checks:")
    assert reach_before == reach_after, \
        f"REACHABILITY BROKEN: lost {len(reach_before - reach_after)} pairs"
    print(f"    [OK] reachability preserved ({len(reach_after)} pairs)")

    changed2 = graph_pruned.run_passes()
    edges_after2 = count_edges(graph_pruned)
    assert edges_after2 == edges_after, "second run must be no-op"
    assert changed2 is False, "second run must report no change"
    print(f"    [OK] idempotent")

    # Summary
    print(f"\n{'='*70}")
    print(f"SUMMARY: Qwen3-30B-A3B MoE ({num_layers} layers, {total_ops} ops)")
    print(f"  edges: {len(edges_before)} -> {len(edges_after)} "
          f"({pruned_count} pruned, {reduction_pct:.1f}%)")
    print(f"  reachability: preserved")
    print(f"  idempotent:   yes")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
