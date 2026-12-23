# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""HuggingFace GlmMoeDsa architecture adapter and StageGraphIR runtime entrypoints."""
from __future__ import annotations

import copy
import operator
import os
from pathlib import Path
from typing import Any, Mapping, Optional

import torch
import torch.fx as fx
import torch.nn as nn

from ...backend.emitter import BladeIREmitter
from ...backend.runner import GraphIRRuntime
from ...engine.session import RuntimePlan
from ...frontend.fx_tracer import export_hf_stage_graph
from ...frontend.manifest import CheckpointManifest
from ...frontend.registry import HFArchitectureAdapter, register_hf_architecture
from ...ir.graph import StageGraphIR
from ...ir.ops import (
    BLADE_ABS,
    BLADE_ADD_RMS_NORM,
    BLADE_ALLREDUCE,
    BLADE_ALL_GATHER,
    BLADE_DYNAMIC_MX_QUANT,
    BLADE_DYNAMIC_QUANT_V2,
    BLADE_GATHER_V2,
    BLADE_GROUPED_MATMUL_FINALIZE_UB,
    BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_QUANT,
    BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_UB,
    BLADE_GROUPED_MATMUL_W4A8,
    BLADE_INDEXER_ROPE,
    BLADE_KV_QUANT_SPARSE_FLASH_ATTENTION,
    BLADE_LAYER_NORM_V4,
    BLADE_MATMUL_COLMAJOR,
    BLADE_MATMUL_LMHEAD,
    BLADE_MATMUL_MXFP8,
    BLADE_MATMUL_MXFP8_COLMAJOR,
    BLADE_MATMUL_ROPE,
    BLADE_MATMUL_TRANSPOSE,
    BLADE_MATMUL_W4A8,
    BLADE_MOE_COMBINE,
    BLADE_MOE_DISPATCH,
    BLADE_MOE_FINALIZE_ROUTING_V2,
    BLADE_MOE_GATING_TOPK,
    BLADE_MOE_INIT_ROUTING_V3,
    BLADE_MOE_METADATA_EXCHANGE,
    BLADE_MOE_SORT_EXPERTIDX_AND_TOKEN_COUNT,
    BLADE_QUANT_LIGHTNING_INDEXER,
    BLADE_RMS_NORM,
    BLADE_RMS_NORM_DYNAMIC_MXFP8,
    BLADE_RMS_NORM_ROPE_SCATTER,
    BLADE_ROUTER_PROJECTION,
    BLADE_SCATTER_UPDATE,
    BLADE_SWIGLU,
    BLADE_SWIGLU_GROUP_QUANT,
    IR_COLLECTIVE,
    IR_EMBEDDING,
    IR_LINEAR,
    IR_PAGED_SPARSE_LATENT_ATTN,
    IR_RESHAPE,
    IR_RMS_NORM,
    IR_ROUTED_MOE,
    IR_SWIGLU_MLP,
    IR_VIEW,
)
from ...ir.types import ExecutionSpec, StageKind
from ...memory import ALIGNMENT, SHMEM_PREFIX_BYTES
from ...passes.pipeline import run_pass_pipeline
from ...passes.provider_selection import normalize_op_backends, use_moe_ub_for_policy
from ...providers.builder import BladeGraphBuilder
from ...tensor_meta import ParameterSpec
from ...tiling import HardwareProfile, TilingOptions
from ...weights.binding_context import ShapeOnlyContext
from .model_args import ForwardBatchInfo, ModelArgsGLM5
from .runtime import DEFAULT_MODEL_PATH, PagedKVState, load_model_args
from .weight_loader import infer_mlp_quantization, load_glm5_2_weights, shard_weights
from . import weight_layout as _glm5_2_weight_layout  # noqa: F401  (registers mla_kc/mla_vc derivers)

_LEAF_CLASS_NAMES = frozenset({
    "GlmMoeDsaRMSNorm",
    "GlmMoeDsaAttention",
    "GlmMoeDsaMLP",
    "GlmMoeDsaMoE",
    "GlmMoeDsaRotaryEmbedding",
})


def _layer_id_from_qualname(qualname: str) -> int:
    parts = qualname.split(".")
    for idx, part in enumerate(parts):
        if part == "layers" and idx + 1 < len(parts) and parts[idx + 1].isdigit():
            return int(parts[idx + 1])
    raise ValueError(f"cannot extract layer index from module qualname: {qualname!r}")


def _skip_indexer(layer_id: int, num_hidden_layers: int, offset: int, freq: int) -> bool:
    if layer_id >= num_hidden_layers:
        return (layer_id - num_hidden_layers) != 0
    return max(layer_id - offset + 1, 0) % freq != 0


def _hf_config_from_model_args(args: ModelArgsGLM5):
    """Construct a HuggingFace GlmMoeDsaConfig mirroring ``ModelArgsGLM5``."""
    from transformers import GlmMoeDsaConfig

    n_layers = int(args.num_hidden_layers)
    n_dense = min(int(args.first_k_dense_replace), n_layers)
    indexer_types = [
        "shared"
        if _skip_indexer(i, n_layers, int(args.index_skip_topk_offset), int(args.index_topk_freq))
        else "full"
        for i in range(n_layers)
    ]
    cfg = GlmMoeDsaConfig(
        vocab_size=int(args.vocab_size),
        hidden_size=int(args.hidden_size),
        intermediate_size=int(args.intermediate_size),
        moe_intermediate_size=int(args.moe_intermediate_size),
        num_hidden_layers=n_layers,
        num_attention_heads=int(args.num_attention_heads),
        num_key_value_heads=int(args.num_key_value_heads),
        n_shared_experts=int(args.n_shared_experts),
        n_routed_experts=int(args.n_routed_experts),
        routed_scaling_factor=float(args.routed_scaling_factor),
        kv_lora_rank=int(args.kv_lora_rank),
        q_lora_rank=int(args.q_lora_rank),
        qk_rope_head_dim=int(args.qk_rope_head_dim),
        v_head_dim=int(args.v_head_dim),
        qk_nope_head_dim=int(args.qk_nope_head_dim),
        n_group=int(args.n_group),
        topk_group=int(args.topk_group),
        num_experts_per_tok=int(args.num_experts_per_tok),
        norm_topk_prob=bool(args.norm_topk_prob),
        hidden_act=str(args.hidden_act),
        max_position_embeddings=int(args.max_position_embeddings),
        rms_norm_eps=float(args.rms_norm_eps),
        use_cache=False,
        tie_word_embeddings=bool(args.tie_word_embeddings),
        rope_parameters=dict(args.rope_parameters or {"rope_theta": 1000000, "rope_type": "default"}),
        attention_bias=bool(args.attention_bias),
        attention_dropout=float(args.attention_dropout),
        index_topk=int(args.index_topk),
        index_head_dim=int(args.index_head_dim),
        index_n_heads=int(args.index_n_heads),
        first_k_dense_replace=n_dense,
        mlp_layer_types=["dense"] * n_dense + ["sparse"] * (n_layers - n_dense),
        layer_types=["deepseek_sparse_attention"] * n_layers,
        indexer_types=indexer_types,
    )
    cfg.index_topk_freq = int(args.index_topk_freq)
    cfg.index_skip_topk_offset = int(args.index_skip_topk_offset)
    cfg.num_nextn_predict_layers = int(args.num_nextn_predict_layers)
    cfg.scoring_func = str(args.scoring_func)
    cfg.quantized = bool(args.quantized)
    cfg.mlp_quantization_plan = dict(args.mlp_quantization_plan) if args.mlp_quantization_plan else None
    return cfg


class GlmMoeDsaHFAdapter(HFArchitectureAdapter):
    """HuggingFace FX + StageGraphIR adapter for GLM-5.2 (``glm_moe_dsa``)."""

    model_type = "glm_moe_dsa"
    architectures = ("GlmMoeDsaForCausalLM",)

    def prepare_config(
        self,
        config: Any,
        *,
        layers_override: Optional[int] = None,
    ) -> Any:
        cfg = copy.deepcopy(config)
        # Align GLM-5.2 defaults when absent from a raw HF config.
        freq = int(getattr(cfg, "index_topk_freq", None) or 4)
        offset = int(getattr(cfg, "index_skip_topk_offset", None) or 3)
        if layers_override is not None:
            layers = int(layers_override)
            if layers <= 0:
                raise ValueError(f"layers_override must be positive, got {layers}")
            cfg.num_hidden_layers = layers
            cfg.first_k_dense_replace = min(int(getattr(cfg, "first_k_dense_replace", 3)), layers)
        layers = int(cfg.num_hidden_layers)
        n_dense = min(int(getattr(cfg, "first_k_dense_replace", 3)), layers)
        cfg.first_k_dense_replace = n_dense
        cfg.layer_types = ["deepseek_sparse_attention"] * layers
        cfg.mlp_layer_types = ["dense"] * n_dense + ["sparse"] * (layers - n_dense)
        cfg.index_topk_freq = freq
        cfg.index_skip_topk_offset = offset
        cfg.indexer_types = [
            "shared" if _skip_indexer(i, layers, offset, freq) else "full"
            for i in range(layers)
        ]
        cfg.qk_head_dim = int(cfg.qk_nope_head_dim) + int(cfg.qk_rope_head_dim)
        cfg.use_cache = False
        return cfg

    def is_leaf_module(self, module: nn.Module, qualname: str) -> bool:
        if not qualname or qualname in ("model", "model.layers"):
            return False
        cls_name = type(module).__name__
        if cls_name in _LEAF_CLASS_NAMES:
            return True
        if isinstance(module, (nn.Embedding, nn.Linear)):
            return True
        return False

    def leaf_return_arity(self, module: nn.Module, qualname: str) -> Optional[int]:
        del qualname
        if type(module).__name__ == "GlmMoeDsaAttention":
            return 3
        return None

    def trace_concrete_args(self, meta_model: nn.Module) -> dict[str, Any]:
        del meta_model
        return {
            "attention_mask": {"deepseek_sparse_attention": None},
            "past_key_values": None,
            "inputs_embeds": None,
            "labels": None,
            "use_cache": False,
            "logits_to_keep": 0,
        }

    def lower_fx_to_stage_ir(
        self,
        gm: fx.GraphModule,
        meta_model: nn.Module,
        *,
        stage: StageKind,
        num_tokens: int,
        num_blocks: Optional[int],
        execution_spec: ExecutionSpec,
        manifest: Optional[CheckpointManifest],
    ) -> StageGraphIR:
        cfg = meta_model.config
        tokens = int(num_tokens)
        hidden_size = int(cfg.hidden_size)
        vocab_size = int(cfg.vocab_size)
        intermediate_size = int(cfg.intermediate_size)
        moe_intermediate_size = int(cfg.moe_intermediate_size)
        num_hidden_layers = int(cfg.num_hidden_layers)
        num_attention_heads = int(cfg.num_attention_heads)
        q_lora_rank = int(cfg.q_lora_rank)
        kv_lora_rank = int(cfg.kv_lora_rank)
        qk_nope_head_dim = int(cfg.qk_nope_head_dim)
        qk_rope_head_dim = int(cfg.qk_rope_head_dim)
        qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        v_head_dim = int(cfg.v_head_dim)
        index_n_heads = int(cfg.index_n_heads)
        index_head_dim = int(cfg.index_head_dim)
        index_topk = int(cfg.index_topk)
        index_topk_freq = int(getattr(cfg, "index_topk_freq", 4))
        index_skip_topk_offset = int(getattr(cfg, "index_skip_topk_offset", 3))
        n_routed_experts = int(cfg.n_routed_experts)
        n_shared_experts = int(cfg.n_shared_experts)
        num_experts_per_tok = int(cfg.num_experts_per_tok)
        routed_scaling_factor = float(cfg.routed_scaling_factor)
        rms_norm_eps = float(cfg.rms_norm_eps)
        first_k_dense_replace = min(int(getattr(cfg, "first_k_dense_replace", 3)), num_hidden_layers)
        num_nextn_predict_layers = int(getattr(cfg, "num_nextn_predict_layers", 1))
        scoring_func = str(getattr(cfg, "scoring_func", "sigmoid"))
        norm_topk_prob = bool(getattr(cfg, "norm_topk_prob", True))
        if manifest is not None and manifest.tensors:
            quantized = manifest.has_any_quantized_weights()
        else:
            quantized = bool(getattr(cfg, "quantized", True))

        if kv_lora_rank % 128:
            raise ValueError("packed MLA KV quantization requires 128-wide scale groups")

        block_size = 128
        if num_blocks is None or int(num_blocks) <= 0:
            blocks = (max(tokens, index_topk) + block_size - 1) // block_size
        else:
            blocks = int(num_blocks)
        cache_layers = num_hidden_layers + num_nextn_predict_layers
        record_bytes = kv_lora_rank + 2 * qk_rope_head_dim + 4 * (kv_lora_rank // 128)

        graph = StageGraphIR(
            stage=stage,
            model_type=self.model_type,
            sharding_state="unsharded",
            quant_state="logical_fp",
            execution_spec=execution_spec,
        )
        graph.metadata["model_config"] = {
            "num_tokens": tokens,
            "num_blocks": blocks,
            "cache_layers": cache_layers,
            "hidden_size": hidden_size,
            "vocab_size": vocab_size,
            "intermediate_size": intermediate_size,
            "moe_intermediate_size": moe_intermediate_size,
            "num_hidden_layers": num_hidden_layers,
            "num_attention_heads": num_attention_heads,
            "q_lora_rank": q_lora_rank,
            "kv_lora_rank": kv_lora_rank,
            "qk_nope_head_dim": qk_nope_head_dim,
            "qk_rope_head_dim": qk_rope_head_dim,
            "qk_head_dim": qk_head_dim,
            "v_head_dim": v_head_dim,
            "index_n_heads": index_n_heads,
            "index_head_dim": index_head_dim,
            "index_topk": index_topk,
            "index_topk_freq": index_topk_freq,
            "index_skip_topk_offset": index_skip_topk_offset,
            "n_routed_experts": n_routed_experts,
            "n_shared_experts": n_shared_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "routed_scaling_factor": routed_scaling_factor,
            "rms_norm_eps": rms_norm_eps,
            "first_k_dense_replace": first_k_dense_replace,
            "num_nextn_predict_layers": num_nextn_predict_layers,
            "scoring_func": scoring_func,
            "norm_topk_prob": norm_topk_prob,
            "quantized": quantized,
        }
        explicit_plan = getattr(cfg, "mlp_quantization_plan", None)
        if explicit_plan:
            graph.metadata["mlp_quantization_plan"] = dict(explicit_plan)

        # Register external input ports in exact _make_batch order.
        graph.add_input("input_ids", (tokens,), torch.int32)
        for layer in range(cache_layers):
            graph.add_input(
                f"k_cache.{layer}",
                (blocks, block_size, 1, record_bytes),
                torch.float8_e4m3fn,
                tensor_name=f"layer.{layer}.kv_cache",
            )
        graph.add_input("q_seq_len", (1,), torch.int32, init_value=tokens)
        graph.add_input("kv_seq_len", (1,), torch.int32, init_value=tokens)
        graph.add_input("block_tables", (1, blocks), torch.int32)
        graph.add_input("slot_mapping", (tokens, 1), torch.int64)
        graph.add_input("mla_sin_cache", (tokens, qk_rope_head_dim), torch.bfloat16)
        graph.add_input("mla_cos_cache", (tokens, qk_rope_head_dim), torch.bfloat16)
        for layer in range(cache_layers):
            graph.add_input(
                f"index_k_buffer.{layer}",
                (blocks * block_size, index_head_dim),
                torch.float8_e4m3fn,
            )
        for layer in range(cache_layers):
            graph.add_input(
                f"index_k_scale_buffer.{layer}",
                (blocks * block_size, 1),
                torch.float32,
            )
        graph.add_input("index_rope_positions", (tokens,), torch.int64)
        graph.add_input("index_cos_sin_cache", (tokens, 64), torch.bfloat16)

        # Lower the real traced FX graph node-by-node into Tier-H SSA ops.
        fx_env: dict[fx.Node, Any] = {}
        post_attn_residual: dict[int, str] = {}

        def _eval_arg(arg: Any) -> Any:
            return fx_env.get(arg) if isinstance(arg, fx.Node) else arg

        for node in gm.graph.nodes:
            if node.op == "placeholder":
                if node.name == "input_ids":
                    fx_env[node] = "input_ids"
                elif node.name == "position_ids":
                    fx_env[node] = "index_rope_positions"
                else:
                    fx_env[node] = None
                continue

            if node.op == "call_function":
                if node.target is operator.add:
                    lhs = _eval_arg(node.args[0])
                    rhs = _eval_arg(node.args[1])
                    fx_env[node] = ("_RESIDUAL_ADD", lhs, rhs)
                elif node.target is operator.getitem:
                    base = _eval_arg(node.args[0])
                    idx = node.args[1]
                    if isinstance(base, tuple) and isinstance(idx, int):
                        fx_env[node] = base[idx]
                    elif isinstance(base, str):
                        # Slice on hidden_states before lm_head (e.g. [:, 0:, :])
                        fx_env[node] = base
                    else:
                        fx_env[node] = base
                elif node.target is getattr:
                    base = _eval_arg(node.args[0])
                    attr_name = node.args[1]
                    if isinstance(base, dict) and attr_name in base:
                        fx_env[node] = base[attr_name]
                    else:
                        fx_env[node] = base
                else:
                    # Pass through lightweight container constructors if any.
                    fx_env[node] = _eval_arg(node.args[0]) if node.args else None
                continue

            if node.op == "call_method":
                fx_env[node] = _eval_arg(node.args[0]) if node.args else None
                continue

            if node.op == "get_attr":
                fx_env[node] = None
                continue

            if node.op == "output":
                continue

            if node.op != "call_module":
                continue

            qualname = str(node.target)
            submod = meta_model.get_submodule(qualname)
            cls_name = type(submod).__name__

            if isinstance(submod, nn.Embedding):
                inp_t = _eval_arg(node.args[0])
                out_t = graph.fresh_name("embed")
                graph.add_tensor(out_t, (tokens, hidden_size), torch.bfloat16, role="activation")
                graph.add_node(
                    IR_EMBEDDING,
                    (inp_t,),
                    (out_t,),
                    attrs={
                        "prefix": qualname,
                        "vocab_size": vocab_size,
                        "hidden_size": hidden_size,
                    },
                    name=qualname,
                )
                graph.record("embedding", out_t)
                fx_env[node] = out_t

            elif cls_name == "GlmMoeDsaRotaryEmbedding":
                fx_env[node] = ("mla_cos_cache", "mla_sin_cache")

            elif cls_name == "GlmMoeDsaRMSNorm":
                src_node = node.args[0]
                src_val = _eval_arg(src_node)
                normed_t = graph.fresh_name("rms_out")
                graph.add_tensor(normed_t, (tokens, hidden_size), torch.bfloat16, role="activation")

                if isinstance(src_val, tuple) and len(src_val) == 3 and src_val[0] == "_RESIDUAL_ADD":
                    _, res_t, delta_t = src_val
                    sum_t = graph.fresh_name("rms_res")
                    graph.add_tensor(sum_t, (tokens, hidden_size), torch.bfloat16, role="activation")
                    graph.add_node(
                        IR_RMS_NORM,
                        (delta_t, res_t),
                        (normed_t, sum_t),
                        attrs={
                            "prefix": qualname,
                            "hidden_size": hidden_size,
                            "eps": rms_norm_eps,
                            "fused_residual": True,
                        },
                        name=qualname,
                    )
                    # Rebind the FX residual-add node to the fused sum output so
                    # subsequent decoder residual additions consume `sum_t`.
                    fx_env[src_node] = sum_t
                    if qualname.endswith(".post_attention_layernorm"):
                        lid = _layer_id_from_qualname(qualname)
                        post_attn_residual[lid] = sum_t
                        graph.record(f"model.layers.{lid}.post_attention_norm", normed_t)
                    elif qualname.endswith(".input_layernorm"):
                        lid = _layer_id_from_qualname(qualname)
                        graph.record(f"model.layers.{lid}.input_norm", normed_t)
                    elif qualname == "model.norm":
                        graph.record("final_hidden", normed_t)
                        graph.mark_output("final_hidden", normed_t)
                else:
                    graph.add_node(
                        IR_RMS_NORM,
                        (src_val,),
                        (normed_t,),
                        attrs={
                            "prefix": qualname,
                            "hidden_size": hidden_size,
                            "eps": rms_norm_eps,
                            "fused_residual": False,
                        },
                        name=qualname,
                    )
                    if qualname.endswith(".input_layernorm"):
                        lid = _layer_id_from_qualname(qualname)
                        graph.record(f"model.layers.{lid}.input_norm", normed_t)
                    elif qualname.endswith(".post_attention_layernorm"):
                        lid = _layer_id_from_qualname(qualname)
                        post_attn_residual[lid] = src_val
                        graph.record(f"model.layers.{lid}.post_attention_norm", normed_t)
                    elif qualname == "model.norm":
                        graph.record("final_hidden", normed_t)
                        graph.mark_output("final_hidden", normed_t)
                fx_env[node] = normed_t

            elif cls_name == "GlmMoeDsaAttention":
                lid = int(submod.layer_idx)
                x_arg = node.kwargs.get("hidden_states", node.args[0] if node.args else None)
                x_t = _eval_arg(x_arg)
                prev_topk_t = _eval_arg(node.kwargs.get("prev_topk_indices"))
                skip_topk = _skip_indexer(lid, num_hidden_layers, index_skip_topk_offset, index_topk_freq)

                attn_out = graph.fresh_name(f"l{lid}_attn_out")
                graph.add_tensor(attn_out, (tokens, hidden_size), torch.bfloat16, role="activation")
                inps = [
                    x_t,
                    f"layer.{lid}.kv_cache",
                    "mla_sin_cache",
                    "mla_cos_cache",
                    "slot_mapping",
                    "block_tables",
                    "q_seq_len",
                    "kv_seq_len",
                    f"index_k_buffer.{lid}",
                    f"index_k_scale_buffer.{lid}",
                    "index_rope_positions",
                    "index_cos_sin_cache",
                ]
                if skip_topk:
                    if prev_topk_t is None:
                        raise ValueError(
                            f"layer {lid} skips DSA indexer but received no prev_topk_indices"
                        )
                    inps.append(prev_topk_t)
                    outs = (attn_out,)
                    topk_out = prev_topk_t
                else:
                    topk_out = graph.fresh_name(f"l{lid}_topk")
                    graph.add_tensor(topk_out, (tokens, 1, index_topk), torch.int32, role="activation")
                    outs = (attn_out, topk_out)

                graph.add_node(
                    IR_PAGED_SPARSE_LATENT_ATTN,
                    inps,
                    outs,
                    attrs={
                        "prefix": qualname,
                        "layer_id": lid,
                        "hidden_size": hidden_size,
                        "num_attention_heads": num_attention_heads,
                        "q_lora_rank": q_lora_rank,
                        "kv_lora_rank": kv_lora_rank,
                        "qk_nope_head_dim": qk_nope_head_dim,
                        "qk_rope_head_dim": qk_rope_head_dim,
                        "qk_head_dim": qk_head_dim,
                        "v_head_dim": v_head_dim,
                        "index_n_heads": index_n_heads,
                        "index_head_dim": index_head_dim,
                        "index_topk": index_topk,
                        "rms_norm_eps": rms_norm_eps,
                        "skip_topk": skip_topk,
                    },
                    name=qualname,
                )
                graph.record(f"model.layers.{lid}.attention", attn_out)
                fx_env[node] = (attn_out, None, topk_out)

            elif cls_name == "GlmMoeDsaMLP":
                lid = _layer_id_from_qualname(qualname)
                x_t = _eval_arg(node.args[0])
                mlp_out = graph.fresh_name(f"l{lid}_mlp_out")
                graph.add_tensor(mlp_out, (tokens, hidden_size), torch.bfloat16, role="activation")
                graph.add_node(
                    IR_SWIGLU_MLP,
                    (x_t,),
                    (mlp_out,),
                    attrs={
                        "prefix": qualname,
                        "layer_id": lid,
                        "hidden_size": hidden_size,
                        "intermediate_size": intermediate_size,
                    },
                    name=qualname,
                )
                graph.record(f"{qualname}.output", mlp_out)
                graph.record(f"model.layers.{lid}.hidden", mlp_out)
                if lid in post_attn_residual:
                    graph.record(f"model.layers.{lid}.residual", post_attn_residual[lid])
                fx_env[node] = mlp_out

            elif cls_name == "GlmMoeDsaMoE":
                lid = _layer_id_from_qualname(qualname)
                x_t = _eval_arg(node.args[0])
                moe_out = graph.fresh_name(f"l{lid}_moe_out")
                graph.add_tensor(moe_out, (tokens, hidden_size), torch.bfloat16, role="activation")
                graph.add_node(
                    IR_ROUTED_MOE,
                    (x_t,),
                    (moe_out,),
                    attrs={
                        "prefix": qualname,
                        "layer_id": lid,
                        "hidden_size": hidden_size,
                        "moe_intermediate_size": moe_intermediate_size,
                        "n_routed_experts": n_routed_experts,
                        "n_shared_experts": n_shared_experts,
                        "num_experts_per_tok": num_experts_per_tok,
                        "routed_scaling_factor": routed_scaling_factor,
                        "scoring_func": scoring_func,
                        "norm_topk_prob": norm_topk_prob,
                    },
                    name=qualname,
                )
                graph.record(f"{qualname}.output", moe_out)
                graph.record(f"model.layers.{lid}.hidden", moe_out)
                if lid in post_attn_residual:
                    graph.record(f"model.layers.{lid}.residual", post_attn_residual[lid])
                fx_env[node] = moe_out

            elif isinstance(submod, nn.Linear) and qualname == "lm_head":
                x_t = _eval_arg(node.args[0])
                logits_out = graph.fresh_name("logits")
                graph.add_tensor(logits_out, (tokens, vocab_size), torch.bfloat16, role="activation")
                graph.add_node(
                    IR_LINEAR,
                    (x_t,),
                    (logits_out,),
                    attrs={
                        "prefix": qualname,
                        "in_features": hidden_size,
                        "out_features": vocab_size,
                        "parallel": "colwise_gather",
                        "kind": "lm_head",
                    },
                    name=qualname,
                )
                graph.record("logits", logits_out)
                graph.mark_output("logits", logits_out)
                fx_env[node] = logits_out
            else:
                raise NotImplementedError(
                    f"GlmMoeDsaHFAdapter encountered unsupported FX leaf module "
                    f"{qualname!r} ({cls_name})"
                )

        return graph

    def expand_quantized_tier_h(
        self,
        graph: StageGraphIR,
        *,
        manifest: Optional[CheckpointManifest] = None,
    ) -> StageGraphIR:
        cfg = graph.metadata["model_config"]
        spec = graph.execution_spec
        tp_size = int(spec.tp_size)
        ep_size = int(spec.ep_size)
        ep_rank = int(spec.ep_rank)

        tokens = int(cfg["num_tokens"])
        blocks = int(cfg["num_blocks"])
        hidden_size = int(cfg["hidden_size"])
        vocab_size = int(cfg["vocab_size"])
        intermediate_size = int(cfg["intermediate_size"])
        moe_intermediate_size = int(cfg["moe_intermediate_size"])
        num_hidden_layers = int(cfg["num_hidden_layers"])
        num_attention_heads = int(cfg["num_attention_heads"])
        q_lora_rank = int(cfg["q_lora_rank"])
        kv_lora_rank = int(cfg["kv_lora_rank"])
        qk_nope_head_dim = int(cfg["qk_nope_head_dim"])
        qk_rope_head_dim = int(cfg["qk_rope_head_dim"])
        qk_head_dim = int(cfg["qk_head_dim"])
        v_head_dim = int(cfg["v_head_dim"])
        index_n_heads = int(cfg["index_n_heads"])
        index_head_dim = int(cfg["index_head_dim"])
        index_topk = int(cfg["index_topk"])
        index_topk_freq = int(cfg["index_topk_freq"])
        index_skip_topk_offset = int(cfg["index_skip_topk_offset"])
        n_routed_experts = int(cfg["n_routed_experts"])
        n_shared_experts = int(cfg["n_shared_experts"])
        num_experts_per_tok = int(cfg["num_experts_per_tok"])
        routed_scaling_factor = float(cfg["routed_scaling_factor"])
        rms_norm_eps = float(cfg["rms_norm_eps"])
        first_k_dense_replace = int(cfg["first_k_dense_replace"])
        quantized = bool(cfg["quantized"])

        local_heads = num_attention_heads // tp_size
        local_inter = intermediate_size // tp_size
        local_moe_inter = moe_intermediate_size // tp_size
        local_vocab = vocab_size // tp_size
        local_experts = n_routed_experts // ep_size
        shared_width = n_shared_experts * moe_intermediate_size // tp_size

        # Resolve per-module MLP quantization scheme.
        mlp_plan: dict[str, str] = dict(graph.metadata.get("mlp_quantization_plan") or {})
        if manifest is not None and manifest.tensors:
            for lid in range(num_hidden_layers):
                is_moe = lid >= first_k_dense_replace
                mod = f"model.layers.{lid}.mlp" + (".shared_experts" if is_moe else "")
                if mod not in mlp_plan:
                    try:
                        mlp_plan[mod] = manifest.infer_module_quant(mod)
                    except KeyError:
                        pass

        def _mlp_scheme(module_prefix: str) -> str:
            return mlp_plan.get(module_prefix, "w8a8_mxfp8" if quantized else "bf16")

        # Determine MoE fusion flags identically to Glm52MoEExpert.
        fuse_gateup_swiglu = (
            ep_size == 1
            and os.environ.get("MK_GLM52_FUSED_GATEUP_SWIGLU", "1").strip().lower()
            not in {"0", "false", "off"}
        )
        fuse_gateup_ub = (
            fuse_gateup_swiglu
            and use_moe_ub_for_policy(spec.op_backends, "grouped_matmul_gateup_swiglu_ub")
            and os.getenv("MK_GLM52_FUSED_GATEUP_UB", "1") == "1"
        )
        fuse_down_finalize = (
            ep_size == 1
            and use_moe_ub_for_policy(spec.op_backends, "grouped_matmul_finalize_ub")
            and os.getenv("MK_GLM52_FUSED_DOWN_FINALIZE", "1") == "1"
        )

        out = graph.clone_empty(quant_state="quantized_abi")
        out.metadata["mlp_quantization_plan"] = dict(mlp_plan)
        out.metadata["fuse_gateup_swiglu"] = fuse_gateup_swiglu
        out.metadata["fuse_gateup_ub"] = fuse_gateup_ub
        out.metadata["fuse_down_finalize"] = fuse_down_finalize

        # Preserve external inputs in original order.
        for port, tname in graph.inputs.items():
            ir_t = graph.tensors[tname]
            out.add_input(
                port,
                ir_t.shape,
                ir_t.dtype,
                tensor_name=ir_t.name,
                init_value=ir_t.init_value,
                no_reuse=ir_t.no_reuse,
            )

        # Declare all parameters and init-phase constants in exact Glm52MegaModel order.
        params: dict[str, str] = {}

        def _decl_param(
            key: str,
            shape: tuple[int, ...],
            dtype: torch.dtype = torch.bfloat16,
            layout: str = "plain",
        ) -> str:
            t = out.add_parameter(ParameterSpec(key, shape, dtype, layout))
            params[key] = t.name
            return t.name

        def _decl_mxfp8(prefix: str, in_dim: int, out_dim: int, *, trans_b: bool) -> None:
            if trans_b:
                w_shape, w_layout = (out_dim, in_dim), "plain"
            else:
                w_shape, w_layout = (out_dim // 32, in_dim // 16, 16, 32), "mxfp8"
            _decl_param(f"{prefix}.weight", w_shape, torch.float8_e4m3fn, layout=w_layout)
            _decl_param(
                f"{prefix}.weight_scale",
                (out_dim, (in_dim + 63) // 64, 2),
                torch.uint8,
                layout="mxscale",
            )

        def _decl_w4a8(prefix: str, in_dim: int, out_dim: int) -> None:
            if in_dim % 64 or out_dim % 16:
                raise ValueError("native W4A8 requires K aligned to 64 and N to 16")
            _decl_param(
                f"{prefix}.weight",
                (1, in_dim // 64, out_dim // 16, 16, 32),
                torch.uint8,
                layout="reference_w4",
            )
            _decl_param(
                f"{prefix}.weight_scale",
                (1, out_dim, (in_dim + 63) // 64, 2),
                torch.uint8,
                layout="mxscale",
            )

        def _decl_mlp_proj(prefix: str, in_dim: int, out_dim: int, scheme: str) -> None:
            if scheme == "w8a8_mxfp8":
                _decl_mxfp8(prefix, in_dim, out_dim, trans_b=True)
            elif scheme == "w4a8_mxfp":
                _decl_w4a8(prefix, in_dim, out_dim)
            elif scheme == "bf16":
                _decl_param(f"{prefix}.weight", (out_dim, in_dim), torch.bfloat16, layout="plain")
            else:
                raise ValueError(f"unsupported MLP quantization for {prefix}: {scheme!r}")

        _decl_param("model.embed_tokens.weight", (vocab_size, hidden_size))
        _decl_param("model.norm.weight", (hidden_size,))
        for lid in range(num_hidden_layers):
            lp = f"model.layers.{lid}"
            _decl_param(f"{lp}.input_layernorm.weight", (hidden_size,))
            _decl_param(f"{lp}.post_attention_layernorm.weight", (hidden_size,))
            ap = f"{lp}.self_attn"
            _decl_mxfp8(f"{ap}.q_a_proj", hidden_size, q_lora_rank, trans_b=False)
            _decl_param(f"{ap}.q_a_layernorm.weight", (q_lora_rank,))
            _decl_mxfp8(f"{ap}.q_b_proj", q_lora_rank, local_heads * qk_head_dim, trans_b=False)
            _decl_mxfp8(
                f"{ap}.kv_a_proj_with_mqa",
                hidden_size,
                kv_lora_rank + qk_rope_head_dim,
                trans_b=False,
            )
            _decl_param(f"{ap}.kv_a_layernorm.weight", (kv_lora_rank,))
            _decl_mxfp8(f"{ap}.o_proj", local_heads * v_head_dim, hidden_size, trans_b=True)
            if not _skip_indexer(lid, num_hidden_layers, index_skip_topk_offset, index_topk_freq):
                ip = f"{ap}.indexer"
                _decl_mxfp8(
                    f"{ip}.wq_b", q_lora_rank, index_n_heads * index_head_dim, trans_b=True,
                )
                _decl_param(f"{ip}.wk.weight", (index_head_dim, hidden_size))
                _decl_param(f"{ip}.weights_proj.weight", (index_n_heads, hidden_size))
                norm_shape_t = out.add_tensor(
                    f"const:{ip}.k_norm.normalized_shape",
                    (1,),
                    torch.int64,
                    role="constant",
                    init_value=index_head_dim,
                    init_phase=True,
                )
                params[f"{ip}.k_norm.normalized_shape"] = norm_shape_t.name
                _decl_param(f"{ip}.k_norm.weight", (index_head_dim,), torch.float32)
                _decl_param(f"{ip}.k_norm.bias", (index_head_dim,), torch.float32)
            _decl_param(
                f"{ap}.w_kc",
                (local_heads, qk_nope_head_dim, kv_lora_rank),
                torch.bfloat16,
                layout="mla_kc",
            )
            _decl_param(
                f"{ap}.w_vc",
                (local_heads, kv_lora_rank, v_head_dim),
                torch.bfloat16,
                layout="mla_vc",
            )

            mp = f"{lp}.mlp"
            if lid < first_k_dense_replace:
                scheme = _mlp_scheme(mp)
                _decl_mlp_proj(f"{mp}.gate_up_proj", hidden_size, 2 * local_inter, scheme)
                _decl_mlp_proj(f"{mp}.down_proj", local_inter, hidden_size, scheme)
            else:
                if hidden_size % 64 or local_moe_inter % 64:
                    raise ValueError(
                        "GLM5.2 grouped W4A8 metadata requires hidden and expert "
                        "dimensions aligned to the native 64-element layout"
                    )
                ep = f"{mp}.experts"
                _decl_param(
                    f"{ep}.up_proj.weight",
                    (local_experts, hidden_size // 64, (2 * local_moe_inter) // 16, 16, 32),
                    torch.uint8,
                    layout="reference_w4",
                )
                _decl_param(
                    f"{ep}.up_proj.weight_scale",
                    (local_experts, 2 * local_moe_inter, (hidden_size + 63) // 64, 2),
                    torch.uint8,
                    layout="mxscale",
                )
                _decl_param(
                    f"{ep}.down_proj.weight",
                    (local_experts, local_moe_inter // 64, hidden_size // 16, 16, 32),
                    torch.uint8,
                    layout="reference_w4",
                )
                _decl_param(
                    f"{ep}.down_proj.weight_scale",
                    (local_experts, hidden_size, (local_moe_inter + 63) // 64, 2),
                    torch.uint8,
                    layout="mxscale",
                )
                sp = f"{mp}.shared_experts"
                s_scheme = _mlp_scheme(sp)
                _decl_mlp_proj(f"{sp}.gate_up_proj", hidden_size, 2 * shared_width, s_scheme)
                _decl_mlp_proj(f"{sp}.down_proj", shared_width, hidden_size, s_scheme)
                gp = f"{mp}.gate"
                _decl_param(f"{gp}.weight", (n_routed_experts, hidden_size), torch.bfloat16)
                _decl_param(
                    f"{gp}.e_score_correction_bias", (n_routed_experts,), torch.float32,
                )

        _decl_param("lm_head.weight", (local_vocab, hidden_size))

        # Helpers to create SSA tensors and expand common quantized projections.
        tmap: dict[str, str] = {tname: tname for tname in graph.inputs.values()}

        def _t(name_hint: str, shape: tuple[int, ...], dtype: torch.dtype, **kw) -> str:
            tname = out.fresh_name(name_hint)
            out.add_tensor(tname, shape, dtype, **kw)
            return tname

        def _emit_view(src: str, dtype: torch.dtype, hint: str = "view") -> str:
            src_t = out.tensors[src]
            dst = _t(hint, src_t.shape, dtype, role="view", view_source=src, view_kind="dtype_view")
            out.add_node(IR_VIEW, (src,), (dst,), name=dst)
            return dst

        def _emit_reshape(
            src: str,
            shape: tuple[int, ...],
            hint: str = "reshape",
            *,
            runtime_shape: Optional[tuple[int, ...]] = None,
        ) -> str:
            src_t = out.tensors[src]
            dst = _t(hint, shape, src_t.dtype, role="view", view_source=src, view_kind="reshape")
            attrs = {"runtime_shape": tuple(runtime_shape)} if runtime_shape is not None else {}
            out.add_node(IR_RESHAPE, (src,), (dst,), attrs=attrs, name=dst)
            return dst

        def _emit_dyn_mx_quant(
            x: str,
            rows_n: int,
            cols_n: int,
            *,
            flatten_2d: bool = False,
            hint: str = "mxq",
        ) -> tuple[str, str]:
            y = _t(f"{hint}_y", (rows_n, cols_n), torch.float8_e4m3fn)
            s = _t(f"{hint}_s", (rows_n, (cols_n + 63) // 64, 2), torch.uint8)
            attrs: dict[str, Any] = {}
            if flatten_2d:
                attrs["flatten_2d"] = True
                attrs["in_dim"] = cols_n
            out.add_node(BLADE_DYNAMIC_MX_QUANT, (x,), (y, s), attrs=attrs, name=f"{hint}.dyn_mx_quant")
            return y, s

        def _emit_mxfp8_proj(
            x: str,
            x_scale: str,
            prefix: str,
            rows_n: int,
            in_dim: int,
            out_dim: int,
            *,
            trans_b: bool,
            tile_count: Optional[int] = None,
            pre_flatten_x: bool = True,
        ) -> str:
            out_dtype = torch.bfloat16 if trans_b else torch.float32
            y = _t("mxfp8_out", (rows_n, out_dim), out_dtype)
            op = BLADE_MATMUL_MXFP8_COLMAJOR if trans_b else BLADE_MATMUL_MXFP8
            attrs: dict[str, Any] = {
                "in_dim": in_dim,
                "out_dim": out_dim,
                "out_name": f"{prefix}.out",
                "pre_flatten_x": pre_flatten_x,
            }
            if tile_count is not None:
                attrs["tile_count"] = tile_count
            out.add_node(
                op,
                (x, params[f"{prefix}.weight"], x_scale, params[f"{prefix}.weight_scale"]),
                (y,),
                attrs=attrs,
                name=prefix,
            )
            return y

        def _emit_w4a8_proj(
            x: str,
            x_scale: str,
            prefix: str,
            rows_n: int,
            in_dim: int,
            out_dim: int,
            *,
            pre_flatten_x: bool = True,
        ) -> str:
            y = _t("w4a8_out", (rows_n, out_dim), torch.bfloat16)
            out.add_node(
                BLADE_MATMUL_W4A8,
                (x, params[f"{prefix}.weight"], x_scale, params[f"{prefix}.weight_scale"]),
                (y,),
                attrs={
                    "in_dim": in_dim,
                    "out_dim": out_dim,
                    "pre_flatten_x": pre_flatten_x,
                },
                name=prefix,
            )
            return y

        def _emit_bf16_linear(
            x: str,
            prefix: str,
            rows_n: int,
            in_dim: int,
            out_dim: int,
            *,
            tile_count: Optional[int] = None,
        ) -> str:
            y = _t("lin_out", (rows_n, out_dim), torch.bfloat16)
            attrs: dict[str, Any] = {
                "in_dim": in_dim,
                "out_dim": out_dim,
                "out_name": f"{prefix}.out",
            }
            if tile_count is not None:
                attrs["tile_count"] = tile_count
            out.add_node(
                BLADE_MATMUL_COLMAJOR,
                (x, params[f"{prefix}.weight"]),
                (y,),
                attrs=attrs,
                name=prefix,
            )
            return y

        # Expand every Tier-H node in exact execution order.
        for node in graph.nodes:
            inps = [tmap[i] for i in node.inputs]
            attrs = node.attrs

            if node.op == IR_EMBEDDING:
                emb_out = _t("embed_out", (tokens, hidden_size), torch.bfloat16)
                out.add_node(
                    BLADE_GATHER_V2,
                    (params[f"{attrs['prefix']}.weight"], inps[0]),
                    (emb_out,),
                    attrs={"out_name": f"{attrs['prefix']}.out"},
                    name=node.name,
                )
                tmap[node.outputs[0]] = emb_out

            elif node.op == IR_RMS_NORM:
                w_name = params[f"{attrs['prefix']}.weight"]
                if attrs.get("fused_residual", False):
                    y = _t("add_rms_y", (tokens, hidden_size), torch.bfloat16)
                    r = _t("add_rms_r", (tokens, hidden_size), torch.bfloat16)
                    rstd = _t("add_rms_rstd", (tokens, 1), torch.float32)
                    out.add_node(
                        BLADE_ADD_RMS_NORM,
                        (inps[0], inps[1], w_name),
                        (y, r, rstd),
                        attrs={"eps": float(attrs["eps"])},
                        name=node.name,
                    )
                    tmap[node.outputs[0]] = y
                    tmap[node.outputs[1]] = r
                else:
                    y = _t("rms_y", (tokens, hidden_size), torch.bfloat16)
                    out.add_node(
                        BLADE_RMS_NORM,
                        (inps[0], w_name),
                        (y,),
                        attrs={"eps": float(attrs["eps"])},
                        name=node.name,
                    )
                    tmap[node.outputs[0]] = y

            elif node.op == IR_PAGED_SPARSE_LATENT_ATTN:
                lid = int(attrs["layer_id"])
                ap = str(attrs["prefix"])
                skip_topk = bool(attrs["skip_topk"])
                (
                    hidden_t,
                    k_cache_t,
                    sin_t,
                    cos_t,
                    slot_t,
                    block_t,
                    q_seq_t,
                    kv_seq_t,
                    idx_k_buf_t,
                    idx_ks_buf_t,
                    idx_pos_t,
                    idx_cos_sin_t,
                ) = inps[:12]
                prev_topk_t = inps[12] if skip_topk else None

                x_fp8, x_scale = _emit_dyn_mx_quant(hidden_t, tokens, hidden_size, hint=f"l{lid}_attnx")
                q_a = _emit_mxfp8_proj(
                    x_fp8, x_scale, f"{ap}.q_a_proj", tokens, hidden_size, q_lora_rank, trans_b=False,
                )
                out.record(f"{ap}.q_a", q_a)

                q_a_q = _t(f"l{lid}_q_a_q", (tokens, q_lora_rank), torch.float8_e4m3fn)
                q_scale = _t(f"l{lid}_q_scale", (tokens, (q_lora_rank + 31) // 32), torch.uint8)
                out.add_node(
                    BLADE_RMS_NORM_DYNAMIC_MXFP8,
                    (q_a, params[f"{ap}.q_a_layernorm.weight"]),
                    (q_a_q, q_scale),
                    attrs={"eps": rms_norm_eps},
                    name=f"{ap}.q_a_layernorm",
                )
                out.record(f"{ap}.q_a_quantized", q_a_q)
                q_scale_sem = _emit_view(q_scale, torch.float8_e8m0fnu, hint=f"l{lid}_q_scale_sem")
                out.record(f"{ap}.q_a_scale", q_scale_sem)

                q_b = _emit_mxfp8_proj(
                    q_a_q, q_scale, f"{ap}.q_b_proj", tokens, q_lora_rank,
                    local_heads * qk_head_dim, trans_b=False,
                )
                q_rope = _t(
                    f"l{lid}_q_rope",
                    (tokens, local_heads, kv_lora_rank + qk_rope_head_dim),
                    torch.bfloat16,
                )
                out.add_node(
                    BLADE_MATMUL_ROPE,
                    (q_b, params[f"{ap}.w_kc"], sin_t, cos_t),
                    (q_rope,),
                    name=f"{ap}.matmul_rope",
                )

                kv_a = _emit_mxfp8_proj(
                    x_fp8, x_scale, f"{ap}.kv_a_proj_with_mqa", tokens, hidden_size,
                    kv_lora_rank + qk_rope_head_dim, trans_b=False,
                )
                out.record(f"{ap}.kv_a", kv_a)

                k_cache_shape = out.tensors[k_cache_t].shape
                kv_upd = _t(f"l{lid}_kv_upd", k_cache_shape, torch.float8_e4m3fn)
                out.add_node(
                    BLADE_RMS_NORM_ROPE_SCATTER,
                    (kv_a, params[f"{ap}.kv_a_layernorm.weight"], sin_t, cos_t, k_cache_t, slot_t),
                    (kv_upd,),
                    attrs={"eps": rms_norm_eps},
                    name=f"{ap}.kv_a_layernorm",
                )

                if skip_topk:
                    topk_t = prev_topk_t
                else:
                    ip = f"{ap}.indexer"
                    idx_q = _emit_mxfp8_proj(
                        q_a_q, q_scale, f"{ip}.wq_b", tokens, q_lora_rank,
                        index_n_heads * index_head_dim, trans_b=True,
                    )
                    idx_k = _emit_bf16_linear(
                        hidden_t, f"{ip}.wk", tokens, hidden_size, index_head_dim, tile_count=8,
                    )
                    idx_k_ln = _t(f"l{lid}_idx_k_ln", (tokens, index_head_dim), torch.bfloat16)
                    idx_mean = _t(f"l{lid}_idx_mean", (tokens, 1), torch.float32)
                    idx_rstd = _t(f"l{lid}_idx_rstd", (tokens, 1), torch.float32)
                    out.add_node(
                        BLADE_LAYER_NORM_V4,
                        (
                            idx_k,
                            params[f"{ip}.k_norm.normalized_shape"],
                            params[f"{ip}.k_norm.weight"],
                            params[f"{ip}.k_norm.bias"],
                        ),
                        (idx_k_ln, idx_mean, idx_rstd),
                        attrs={"eps": rms_norm_eps},
                        name=f"{ip}.k_norm",
                    )
                    idx_q_3d = _emit_reshape(
                        idx_q, (tokens, index_n_heads, index_head_dim), hint=f"l{lid}_idx_q_3d",
                    )
                    idx_k_3d = _emit_reshape(
                        idx_k_ln, (tokens, 1, index_head_dim), hint=f"l{lid}_idx_k_3d",
                    )
                    rope_q = _t(f"l{lid}_rope_q", (tokens, index_n_heads, index_head_dim), torch.bfloat16)
                    rope_k = _t(f"l{lid}_rope_k", (tokens, 1, index_head_dim), torch.bfloat16)
                    out.add_node(
                        BLADE_INDEXER_ROPE,
                        (idx_pos_t, idx_q_3d, idx_k_3d, idx_cos_sin_t),
                        (rope_q, rope_k),
                        name=f"{ip}.rope",
                    )
                    out.record(f"{ip}.rope_q", rope_q)
                    out.record(f"{ip}.rope_k", rope_k)

                    idx_q_i8 = _t(
                        f"l{lid}_idx_q_i8", (tokens, index_n_heads, index_head_dim), torch.float8_e4m3fn,
                    )
                    idx_q_s = _t(f"l{lid}_idx_q_s", (tokens, index_n_heads), torch.float32)
                    out.add_node(
                        BLADE_DYNAMIC_QUANT_V2,
                        (rope_q,),
                        (idx_q_i8, idx_q_s),
                        name=f"{ip}.dyn_quant_q",
                    )
                    rope_k_2d = _emit_reshape(rope_k, (tokens, index_head_dim), hint=f"l{lid}_rope_k_2d")
                    idx_k_i8 = _t(f"l{lid}_idx_k_i8", (tokens, index_head_dim), torch.float8_e4m3fn)
                    idx_k_s = _t(f"l{lid}_idx_k_s", (tokens,), torch.float32)
                    out.add_node(
                        BLADE_DYNAMIC_QUANT_V2,
                        (rope_k_2d,),
                        (idx_k_i8, idx_k_s),
                        name=f"{ip}.dyn_quant_k",
                    )

                    idx_k_buf_shape = out.tensors[idx_k_buf_t].shape
                    idx_ks_buf_shape = out.tensors[idx_ks_buf_t].shape
                    idx_k_upd = _t(f"l{lid}_idx_k_upd", idx_k_buf_shape, torch.float8_e4m3fn)
                    out.add_node(
                        BLADE_SCATTER_UPDATE,
                        (idx_k_buf_t, slot_t, idx_k_i8),
                        (idx_k_upd,),
                        name=f"{ip}.scatter_k",
                    )
                    idx_ks_upd = _t(f"l{lid}_idx_ks_upd", idx_ks_buf_shape, torch.float32)
                    out.add_node(
                        BLADE_SCATTER_UPDATE,
                        (idx_ks_buf_t, slot_t, idx_k_s),
                        (idx_ks_upd,),
                        name=f"{ip}.scatter_ks",
                    )
                    idx_weights = _emit_bf16_linear(
                        hidden_t, f"{ip}.weights_proj", tokens, hidden_size, index_n_heads, tile_count=4,
                    )
                    idx_k_4d = _emit_reshape(
                        idx_k_upd,
                        (idx_k_buf_shape[0] // 128, 128, 1, index_head_dim),
                        hint=f"l{lid}_idx_k_4d",
                        runtime_shape=(-1, 128, 1, index_head_dim),
                    )
                    idx_ks_3d = _emit_reshape(
                        idx_ks_upd,
                        (idx_ks_buf_shape[0] // 128, 128, 1),
                        hint=f"l{lid}_idx_ks_3d",
                        runtime_shape=(-1, 128, 1),
                    )
                    topk_t = _t(f"l{lid}_topk", (tokens, 1, index_topk), torch.int32)
                    out.add_node(
                        BLADE_QUANT_LIGHTNING_INDEXER,
                        (idx_q_i8, idx_k_4d, idx_weights, idx_q_s, idx_ks_3d, q_seq_t, kv_seq_t, block_t),
                        (topk_t,),
                        attrs={"topk": index_topk, "mode": 3},
                        name=f"{ip}.lightning_indexer",
                    )
                    tmap[node.outputs[1]] = topk_t

                topk_2d = _emit_reshape(topk_t, (tokens, index_topk), hint=f"l{lid}_topk_2d")
                out.record(f"{ap}.topk", topk_2d)
                out.record(f"{ap}.q", q_rope)

                attn_latent = _t(f"l{lid}_attn_latent", (tokens, local_heads, kv_lora_rank), torch.bfloat16)
                out.add_node(
                    BLADE_KV_QUANT_SPARSE_FLASH_ATTENTION,
                    (q_rope, kv_upd, kv_upd, topk_t, block_t, q_seq_t, kv_seq_t),
                    (attn_latent,),
                    attrs={"scale": qk_head_dim ** -0.5, "mode": 3, "rope_dim": qk_rope_head_dim},
                    name=f"{ap}.sparse_flash_attn",
                )
                out.record(f"{ap}.latent", attn_latent)

                attn_val = _t(f"l{lid}_attn_val", (tokens, local_heads * v_head_dim), torch.bfloat16)
                out.add_node(
                    BLADE_MATMUL_TRANSPOSE,
                    (attn_latent, params[f"{ap}.w_vc"]),
                    (attn_val,),
                    name=f"{ap}.matmul_transpose",
                )
                out.record(f"{ap}.value_projection", attn_val)

                attn_fp8, attn_scale = _emit_dyn_mx_quant(
                    attn_val, tokens, local_heads * v_head_dim, hint=f"l{lid}_oproj_in",
                )
                attn_out = _emit_mxfp8_proj(
                    attn_fp8, attn_scale, f"{ap}.o_proj", tokens,
                    local_heads * v_head_dim, hidden_size, trans_b=True, tile_count=24,
                )
                tmap[node.outputs[0]] = attn_out

            elif node.op == IR_SWIGLU_MLP:
                mp = str(attrs["prefix"])
                lid = int(attrs["layer_id"])
                scheme = _mlp_scheme(mp)
                x_t = inps[0]
                if scheme == "bf16":
                    fused = _emit_bf16_linear(x_t, f"{mp}.gate_up_proj", tokens, hidden_size, 2 * local_inter)
                elif scheme == "w8a8_mxfp8":
                    xq, xs = _emit_dyn_mx_quant(x_t, tokens, hidden_size, hint=f"l{lid}_mlp_in")
                    fused = _emit_mxfp8_proj(
                        xq, xs, f"{mp}.gate_up_proj", tokens, hidden_size, 2 * local_inter,
                        trans_b=True, tile_count=24,
                    )
                else:  # w4a8_mxfp
                    xq, xs = _emit_dyn_mx_quant(x_t, tokens, hidden_size, hint=f"l{lid}_mlp_in")
                    fused = _emit_w4a8_proj(
                        xq, xs, f"{mp}.gate_up_proj", tokens, hidden_size, 2 * local_inter,
                    )
                out.record(f"{mp}.gate_up", fused)
                act = _t(f"l{lid}_swiglu", (tokens, local_inter), torch.bfloat16)
                out.add_node(BLADE_SWIGLU, (fused,), (act,), name=f"{mp}.swiglu")
                out.record(f"{mp}.swiglu", act)
                if scheme == "bf16":
                    mlp_out = _emit_bf16_linear(act, f"{mp}.down_proj", tokens, local_inter, hidden_size)
                elif scheme == "w8a8_mxfp8":
                    aq, as_ = _emit_dyn_mx_quant(act, tokens, local_inter, hint=f"l{lid}_mlp_act")
                    mlp_out = _emit_mxfp8_proj(
                        aq, as_, f"{mp}.down_proj", tokens, local_inter, hidden_size,
                        trans_b=True, tile_count=32,
                    )
                else:  # w4a8_mxfp
                    aq, as_ = _emit_dyn_mx_quant(act, tokens, local_inter, hint=f"l{lid}_mlp_act")
                    mlp_out = _emit_w4a8_proj(
                        aq, as_, f"{mp}.down_proj", tokens, local_inter, hidden_size,
                    )
                tmap[node.outputs[0]] = mlp_out

            elif node.op == IR_ROUTED_MOE:
                mp = str(attrs["prefix"])
                lid = int(attrs["layer_id"])
                ep = f"{mp}.experts"
                sp = f"{mp}.shared_experts"
                gp = f"{mp}.gate"
                x_t = inps[0]

                # 1. Router projection + top-k gating
                r_logits = _t(f"l{lid}_router_logits", (tokens, n_routed_experts), torch.float32)
                out.add_node(
                    BLADE_ROUTER_PROJECTION,
                    (x_t, params[f"{gp}.weight"]),
                    (r_logits,),
                    name=f"{gp}.proj",
                )
                out.record(f"{gp}.logits", r_logits)

                topk_w = _t(f"l{lid}_topk_w", (tokens, num_experts_per_tok), torch.float32)
                expert_ids = _t(f"l{lid}_expert_ids", (tokens, num_experts_per_tok), torch.int32)
                out_scores = _t(f"l{lid}_router_scores", (tokens, n_routed_experts), torch.float32)
                out.add_node(
                    BLADE_MOE_GATING_TOPK,
                    (r_logits, params[f"{gp}.e_score_correction_bias"]),
                    (topk_w, expert_ids, out_scores),
                    attrs={
                        "k": num_experts_per_tok,
                        "norm_type": 1,
                        "renorm": 0,
                        "routed_scaling_factor": 1.0,
                    },
                    name=f"{gp}.topk",
                )
                out.record(f"{gp}.topk_weights", topk_w)
                out.record(f"{gp}.expert_ids", expert_ids)

                # 2. Shared expert branch
                s_scheme = _mlp_scheme(sp)
                if s_scheme == "bf16":
                    s_fused = _emit_bf16_linear(
                        x_t, f"{sp}.gate_up_proj", tokens, hidden_size, 2 * shared_width,
                    )
                elif s_scheme == "w8a8_mxfp8":
                    sxq, sxs = _emit_dyn_mx_quant(
                        x_t, tokens, hidden_size, flatten_2d=True, hint=f"l{lid}_sh_in",
                    )
                    s_fused = _emit_mxfp8_proj(
                        sxq, sxs, f"{sp}.gate_up_proj", tokens, hidden_size, 2 * shared_width,
                        trans_b=True, tile_count=4, pre_flatten_x=False,
                    )
                else:  # w4a8_mxfp
                    sxq, sxs = _emit_dyn_mx_quant(
                        x_t, tokens, hidden_size, flatten_2d=True, hint=f"l{lid}_sh_in",
                    )
                    s_fused = _emit_w4a8_proj(
                        sxq, sxs, f"{sp}.gate_up_proj", tokens, hidden_size, 2 * shared_width,
                        pre_flatten_x=False,
                    )
                out.record(f"{sp}.gate_up", s_fused)

                if s_scheme == "bf16":
                    s_act = _t(f"l{lid}_sh_swiglu", (tokens, shared_width), torch.bfloat16)
                    out.add_node(BLADE_SWIGLU, (s_fused,), (s_act,), name=f"{sp}.swiglu")
                    out.record(f"{sp}.swiglu", s_act)
                    shared_out = _emit_bf16_linear(
                        s_act, f"{sp}.down_proj", tokens, shared_width, hidden_size,
                    )
                else:
                    sq_y = _t(f"l{lid}_sh_q_y", (tokens, shared_width), torch.float8_e4m3fn)
                    sq_s = _t(f"l{lid}_sh_q_s", (tokens, shared_width // 64, 2), torch.uint8)
                    sq_o = _t(f"l{lid}_sh_q_o", (tokens, shared_width), torch.bfloat16)
                    sq_r = _t(f"l{lid}_sh_q_r", (1,), torch.int64)
                    out.add_node(
                        BLADE_SWIGLU_GROUP_QUANT,
                        (s_fused,),
                        (sq_y, sq_s, sq_o, sq_r),
                        name=f"{sp}.swiglu_group_quant",
                    )
                    out.record(f"{sp}.swiglu", sq_o)
                    if s_scheme == "w8a8_mxfp8":
                        shared_out = _emit_mxfp8_proj(
                            sq_y, sq_s, f"{sp}.down_proj", tokens, shared_width, hidden_size,
                            trans_b=True, tile_count=32,
                        )
                    else:
                        shared_out = _emit_w4a8_proj(
                            sq_y, sq_s, f"{sp}.down_proj", tokens, shared_width, hidden_size,
                        )
                out.record(f"{sp}.output", shared_out)

                # 3. Routed experts branch
                total_routed = tokens * num_experts_per_tok
                aligned = (total_routed + 7) // 8 * 8
                order_t = _t(f"l{lid}_order", (2 * aligned + 512,), torch.int32)
                inv_t = _t(f"l{lid}_inv", (total_routed,), torch.int32)
                cum_t = _t(f"l{lid}_cum", (n_routed_experts,), torch.int64)
                act_t = _t(f"l{lid}_act", (n_routed_experts + 1,), torch.int32)
                exp_buf = _t(f"l{lid}_exp_buf", (total_routed, hidden_size), torch.float8_e4m3fn)
                scl_buf = _t(f"l{lid}_scl_buf", (total_routed, hidden_size // 64, 2), torch.uint8)
                out.add_node(
                    BLADE_MOE_SORT_EXPERTIDX_AND_TOKEN_COUNT,
                    (x_t, expert_ids),
                    (order_t, inv_t, cum_t, act_t, exp_buf, scl_buf),
                    attrs={"num_experts": n_routed_experts},
                    name=f"{ep}.sort_count",
                )
                exp_x = _t(f"l{lid}_exp_x", (total_routed, hidden_size), torch.float8_e4m3fn)
                exp_s = _t(f"l{lid}_exp_s", (total_routed, hidden_size // 64, 2), torch.uint8)
                routing_node = out.add_node(
                    BLADE_MOE_INIT_ROUTING_V3,
                    (x_t, expert_ids, inv_t, order_t, exp_buf, scl_buf),
                    (exp_x, exp_s),
                    attrs={"num_experts": n_routed_experts},
                    name=f"{ep}.init_routing",
                )
                routing_op_id = routing_node.op_id

                row_idx = _t(f"l{lid}_row_idx", (total_routed,), torch.int32)
                out.add_node(BLADE_ABS, (inv_t,), (row_idx,), name=f"{ep}.abs_row_idx")
                out.record(f"{ep}.counts", cum_t)
                out.record(f"{ep}.row_indices", row_idx)

                group_list_t = cum_t
                active_t = act_t
                depend_t = act_t
                cur_x = exp_x
                cur_s = exp_s
                cur_rows = total_routed
                ep_matrix = None
                ep_comm = None

                if ep_size > 1:
                    ep_rows = total_routed * ep_size
                    aligned_x = (total_routed * hidden_size + 63) // 64 * 64
                    scale_bytes = total_routed * (hidden_size // 64) * 2
                    combine_bytes = total_routed * hidden_size * 2
                    comm_bytes = 2048 + aligned_x + max(scale_bytes, combine_bytes)

                    ep_matrix = _t(f"l{lid}_ep_mat", (n_routed_experts, ep_size), torch.int64)
                    ep_comm = _t(
                        f"l{lid}_ep_comm",
                        (comm_bytes,),
                        torch.uint8,
                        role="comm",
                        no_reuse=True,
                        comm_pool="shmem_recyclable",
                    )
                    recv_x_buf = _t(f"l{lid}_rx_buf", (ep_rows, hidden_size), torch.float8_e4m3fn)
                    recv_s_buf = _t(
                        f"l{lid}_rs_buf", (ep_rows, hidden_size // 64, 2), torch.float8_e8m0fnu,
                    )
                    lcs_buf = _t(f"l{lid}_lcs_buf", (local_experts,), torch.int64)
                    lact_buf = _t(f"l{lid}_lact_buf", (local_experts + 1,), torch.int32)
                    out.add_node(
                        BLADE_MOE_METADATA_EXCHANGE,
                        (cum_t,),
                        (ep_matrix, ep_comm, recv_x_buf, recv_s_buf, lcs_buf, lact_buf),
                        attrs={
                            "rank": ep_rank,
                            "rank_size": ep_size,
                            "global_expert_num": n_routed_experts,
                            "total_routed_rows": total_routed,
                            "hidden_size": hidden_size,
                            "comm_name": f"{ep}.ep_comm",
                        },
                        name=f"{ep}.metadata_exchange",
                    )
                    recv_x = _t(f"l{lid}_recv_x", (ep_rows, hidden_size), torch.float8_e4m3fn)
                    recv_s = _t(
                        f"l{lid}_recv_s", (ep_rows, hidden_size // 64, 2), torch.float8_e8m0fnu,
                    )
                    local_cs = _t(f"l{lid}_local_cs", (local_experts,), torch.int64)
                    local_act = _t(f"l{lid}_local_act", (local_experts + 1,), torch.int32)
                    out.add_node(
                        BLADE_MOE_DISPATCH,
                        (exp_x, exp_s, ep_matrix, ep_comm, recv_x_buf, recv_s_buf, lcs_buf, lact_buf),
                        (recv_x, recv_s, local_cs, local_act),
                        attrs={
                            "rank": ep_rank,
                            "rank_size": ep_size,
                            "global_expert_num": n_routed_experts,
                        },
                        name=f"{ep}.dispatch",
                    )
                    cur_x, cur_s = recv_x, recv_s
                    group_list_t, active_t, depend_t = local_cs, local_act, local_cs
                    cur_rows = ep_rows
                    out.record(f"{ep}.global_cumsum", cum_t)
                    out.record(f"{ep}.ep_cumsum_matrix", ep_matrix)

                if fuse_gateup_ub:
                    gu = _t(f"l{lid}_gu", (cur_rows, 2 * local_moe_inter), torch.bfloat16)
                    gq_y = _t(f"l{lid}_gq_y", (cur_rows, local_moe_inter), torch.float8_e4m3fn)
                    gq_s = _t(f"l{lid}_gq_s", (cur_rows, local_moe_inter // 64, 2), torch.uint8)
                    gq_o = _t(f"l{lid}_gq_o", (cur_rows, local_moe_inter), torch.bfloat16)
                    gq_r = _t(f"l{lid}_gq_r", (local_experts,), torch.int64)
                    up_node = out.add_node(
                        BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_UB,
                        (
                            cur_x,
                            params[f"{ep}.up_proj.weight"],
                            group_list_t,
                            cur_s,
                            params[f"{ep}.up_proj.weight_scale"],
                            active_t,
                            depend_t,
                        ),
                        (gu, gq_y, gq_s, gq_o, gq_r),
                        name=f"{ep}.gateup_swiglu_ub",
                    )
                    up_op_id = up_node.op_id
                elif fuse_gateup_swiglu:
                    gu = _t(f"l{lid}_gu", (cur_rows, 2 * local_moe_inter), torch.bfloat16)
                    gq_y = _t(f"l{lid}_gq_y", (cur_rows, local_moe_inter), torch.float8_e4m3fn)
                    gq_s = _t(
                        f"l{lid}_gq_s", (cur_rows, (local_moe_inter + 63) // 64, 2), torch.uint8,
                    )
                    gq_o = _t(f"l{lid}_gq_o", (cur_rows, local_moe_inter), torch.bfloat16)
                    gq_r = _t(f"l{lid}_gq_r", (local_experts,), torch.int64)
                    up_node = out.add_node(
                        BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_QUANT,
                        (
                            cur_x,
                            params[f"{ep}.up_proj.weight"],
                            group_list_t,
                            cur_s,
                            params[f"{ep}.up_proj.weight_scale"],
                            active_t,
                            depend_t,
                        ),
                        (gu, gq_y, gq_s, gq_o, gq_r),
                        name=f"{ep}.gateup_swiglu_quant",
                    )
                    up_op_id = up_node.op_id
                else:
                    gu = _t(f"l{lid}_gu", (cur_rows, 2 * local_moe_inter), torch.bfloat16)
                    up_r = _t(f"l{lid}_up_r", (local_experts,), torch.int64)
                    up_node = out.add_node(
                        BLADE_GROUPED_MATMUL_W4A8,
                        (
                            cur_x,
                            params[f"{ep}.up_proj.weight"],
                            group_list_t,
                            cur_s,
                            params[f"{ep}.up_proj.weight_scale"],
                            active_t,
                            depend_t,
                        ),
                        (gu, up_r),
                        name=f"{ep}.up_proj",
                    )
                    up_op_id = up_node.op_id
                    gq_y = _t(f"l{lid}_gq_y", (cur_rows, local_moe_inter), torch.float8_e4m3fn)
                    gq_s = _t(f"l{lid}_gq_s", (cur_rows, local_moe_inter // 64, 2), torch.uint8)
                    gq_o = _t(f"l{lid}_gq_o", (cur_rows, local_moe_inter), torch.bfloat16)
                    gq_r = _t(f"l{lid}_gq_r", (local_experts,), torch.int64)
                    out.add_node(
                        BLADE_SWIGLU_GROUP_QUANT,
                        (gu, group_list_t, up_r),
                        (gq_y, gq_s, gq_o, gq_r),
                        name=f"{ep}.swiglu_group_quant",
                    )

                out.record(f"{ep}.gate_up", gu)
                out.record(f"{ep}.swiglu", gq_o)

                if fuse_down_finalize:
                    down_t = _t(f"l{lid}_down", (cur_rows, hidden_size), torch.bfloat16)
                    moe_out = _t(f"l{lid}_moe_out", (tokens, hidden_size), torch.bfloat16)
                    out.add_node(
                        BLADE_GROUPED_MATMUL_FINALIZE_UB,
                        (
                            gq_y,
                            params[f"{ep}.down_proj.weight"],
                            group_list_t,
                            gq_s,
                            params[f"{ep}.down_proj.weight_scale"],
                            active_t,
                            gq_r,
                            row_idx,
                            expert_ids,
                            topk_w,
                            shared_out,
                        ),
                        (down_t, moe_out),
                        attrs={"routed_scale": routed_scaling_factor},
                        name=f"{ep}.down_finalize_ub",
                    )
                    out.record(f"{ep}.down", down_t)
                    out.record(f"{ep}.output", moe_out)
                else:
                    down_t = _t(f"l{lid}_down", (cur_rows, hidden_size), torch.bfloat16)
                    down_r = _t(f"l{lid}_down_r", (local_experts,), torch.int64)
                    down_node = out.add_node(
                        BLADE_GROUPED_MATMUL_W4A8,
                        (
                            gq_y,
                            params[f"{ep}.down_proj.weight"],
                            group_list_t,
                            gq_s,
                            params[f"{ep}.down_proj.weight_scale"],
                            active_t,
                            gq_r,
                        ),
                        (down_t, down_r),
                        name=f"{ep}.down_proj",
                    )
                    if ep_size > 1:
                        comb_t = _t(f"l{lid}_comb", (total_routed, hidden_size), torch.bfloat16)
                        out.add_node(
                            BLADE_MOE_COMBINE,
                            (down_t, ep_matrix, ep_comm),
                            (comb_t,),
                            attrs={
                                "rank": ep_rank,
                                "rank_size": ep_size,
                                "global_expert_num": n_routed_experts,
                            },
                            name=f"{ep}.combine",
                        )
                        out.record(f"{ep}.combine", comb_t)
                        down_t = comb_t
                    elif not fuse_gateup_ub:
                        out.inactive_expert_groups.append((routing_op_id, up_op_id, down_node.op_id))
                    out.record(f"{ep}.down", down_t)
                    moe_out = _t(f"l{lid}_moe_out", (tokens, hidden_size), torch.bfloat16)
                    out.add_node(
                        BLADE_MOE_FINALIZE_ROUTING_V2,
                        (down_t, row_idx, expert_ids, topk_w, shared_out),
                        (moe_out,),
                        attrs={"moe_scale": routed_scaling_factor},
                        name=f"{ep}.finalize_routing",
                    )
                    out.record(f"{ep}.output", moe_out)

                tmap[node.outputs[0]] = moe_out

            elif node.op == IR_LINEAR and attrs.get("kind") == "lm_head":
                logits_t = _t("lm_head_out", (tokens, local_vocab), torch.bfloat16)
                out.add_node(
                    BLADE_MATMUL_LMHEAD,
                    (inps[0], params["lm_head.weight"]),
                    (logits_t,),
                    attrs={
                        "in_dim": hidden_size,
                        "out_dim": local_vocab,
                        "out_name": "lm_head.out",
                    },
                    name=node.name,
                )
                tmap[node.outputs[0]] = logits_t

            elif node.op == IR_COLLECTIVE:
                kind = attrs["kind"]
                orig_out = graph.tensors[node.outputs[0]]
                if kind == "all_reduce":
                    dst = _t("ar_out", orig_out.shape, orig_out.dtype)
                    out.add_node(BLADE_ALLREDUCE, (inps[0],), (dst,), attrs=dict(attrs), name=node.name)
                elif kind == "all_gather":
                    dst = _t("ag_out", orig_out.shape, orig_out.dtype)
                    out.add_node(BLADE_ALL_GATHER, (inps[0],), (dst,), attrs=dict(attrs), name=node.name)
                else:
                    raise NotImplementedError(f"unsupported Tier-H collective kind: {kind!r}")
                tmap[node.outputs[0]] = dst

            else:
                raise NotImplementedError(f"GlmMoeDsaHFAdapter cannot expand IR op: {node.op!r}")

        # Propagate Tier-H records and Live-Out outputs onto lowered SSA tensors.
        for rec_name, old_t in graph.records.items():
            if old_t in tmap:
                out.record(rec_name, tmap[old_t])
        for out_name, old_t in graph.outputs.items():
            out.mark_output(out_name, tmap[old_t])

        return out


register_hf_architecture("glm_moe_dsa", GlmMoeDsaHFAdapter)


def bind_glm5_2_batch_inputs(
    input_ids: torch.Tensor,
    info: ForwardBatchInfo,
    ir_graph: StageGraphIR,
) -> dict[str, Any]:
    """Bind a GLM-5.2 ``ForwardBatchInfo`` to ``StageGraphIR`` input ports."""
    bound: dict[str, Any] = {"input_ids": input_ids}
    cache_layers = int(ir_graph.metadata["model_config"]["cache_layers"])
    for layer in range(cache_layers):
        if isinstance(info.k_cache, (list, tuple)):
            k_val = info.k_cache[layer] if layer < len(info.k_cache) else None
        else:
            k_val = info.k_cache
        if k_val is not None:
            bound[f"k_cache.{layer}"] = k_val
        if isinstance(info.index_k_buffer, (list, tuple)):
            ik_val = info.index_k_buffer[layer] if layer < len(info.index_k_buffer) else None
        else:
            ik_val = info.index_k_buffer
        if ik_val is not None:
            bound[f"index_k_buffer.{layer}"] = ik_val
        if isinstance(info.index_k_scale_buffer, (list, tuple)):
            iks_val = (
                info.index_k_scale_buffer[layer]
                if layer < len(info.index_k_scale_buffer)
                else None
            )
        else:
            iks_val = info.index_k_scale_buffer
        if iks_val is not None:
            bound[f"index_k_scale_buffer.{layer}"] = iks_val
    bound["q_seq_len"] = info.q_seq_len
    bound["kv_seq_len"] = info.kv_seq_len
    bound["block_tables"] = info.block_tables
    bound["slot_mapping"] = info.slot_mapping
    bound["mla_sin_cache"] = info.mla_sin_cache
    bound["mla_cos_cache"] = info.mla_cos_cache
    bound["index_rope_positions"] = info.index_rope_positions
    bound["index_cos_sin_cache"] = info.index_cos_sin_cache
    return bound


def build_glm5_2_hf_ir_graph(
    args_or_path: ModelArgsGLM5 | str | Path | None = None,
    *,
    stage: StageKind = "prefill",
    tokens: int = 1,
    num_blocks: Optional[int] = None,
    layers_override: Optional[int] = None,
    hardware: str | HardwareProfile = "950",
    prune: bool = True,
    op_backends: Optional[Mapping[str, str]] = None,
    tp_size: Optional[int] = None,
    tp_rank: Optional[int] = None,
    ep_size: Optional[int] = None,
    ep_rank: Optional[int] = None,
    disable_communication: bool = False,
    manifest: Optional[CheckpointManifest] = None,
    tiling_options: Optional[TilingOptions] = None,
) -> tuple[StageGraphIR, BladeGraphBuilder, dict[str, Any]]:
    """Build a verified Tier-L StageGraphIR and emit it onto BladeGraphBuilder."""
    hw_name = hardware.name if isinstance(hardware, HardwareProfile) else str(hardware)
    hw_profile = HardwareProfile.pinned(hardware) if isinstance(hardware, str) else hardware
    if tiling_options is None:
        tiling_options = TilingOptions(prune=prune) if prune else None

    if isinstance(args_or_path, (str, Path)):
        source: Any = Path(args_or_path)
        resolved_manifest = manifest or CheckpointManifest.from_dir(
            source, layers_override=layers_override,
        )
        eff_tp = int(tp_size or 1)
        eff_tp_rank = int(tp_rank or 0)
        eff_ep = int(ep_size or 1)
        eff_ep_rank = int(ep_rank or 0)
    else:
        args = args_or_path or ModelArgsGLM5()
        source = _hf_config_from_model_args(args)
        resolved_manifest = manifest
        eff_tp = int(tp_size if tp_size is not None else args.tp_size)
        eff_tp_rank = int(tp_rank if tp_rank is not None else args.tp_rank)
        eff_ep = int(ep_size if ep_size is not None else args.ep_size)
        eff_ep_rank = int(ep_rank if ep_rank is not None else args.ep_rank)

    spec = ExecutionSpec(
        tp_size=eff_tp,
        tp_rank=eff_tp_rank,
        ep_size=eff_ep,
        ep_rank=eff_ep_rank,
        hardware=hw_name,
        prune=prune,
        op_backends=normalize_op_backends(op_backends) or None,
        disable_communication=disable_communication,
    )
    tier_h = export_hf_stage_graph(
        source,
        stage=stage,
        num_tokens=tokens,
        num_blocks=num_blocks,
        layers_override=layers_override,
        execution_spec=spec,
        manifest=resolved_manifest,
    )
    tier_l = run_pass_pipeline(tier_h, manifest=resolved_manifest)

    ctx = ShapeOnlyContext()
    builder = BladeGraphBuilder(
        auto_declare=False,
        hardware=hw_profile,
        tiling_options=tiling_options,
        context=ctx,
    )
    outputs = BladeIREmitter().emit(tier_l, builder, ctx)
    builder.model_context = ctx
    return tier_l, builder, outputs


class Glm52HFGraphRuntime:
    """End-to-end GLM-5.2 runtime executing HF FX -> StageGraphIR via GraphIRRuntime."""

    def __init__(
        self,
        args: ModelArgsGLM5,
        weights: Mapping[str, torch.Tensor],
        *,
        checkpoint_dir: Optional[str | Path] = None,
        manifest: Optional[CheckpointManifest] = None,
        device: str | torch.device = "npu:0",
        hardware: str = "950",
        prune: bool = True,
        capacity: int = 4096,
        cache_entries: int = 16,
        workspace_bytes: Optional[Mapping[str, int]] = None,
        tp_group: Any = None,
        rope_tables: Optional[Mapping[str, torch.Tensor]] = None,
        op_backends: Optional[Mapping[str, str]] = None,
        weights_rank_local: bool = False,
        runtime_plan: Optional[RuntimePlan] = None,
        export_root: Optional[str | Path] = None,
        export_options: Optional[Mapping[str, Any]] = None,
        shmem_bytes: Optional[int] = None,
        disable_communication: bool = False,
    ) -> None:
        self.args = args
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self.weights_rank_local = bool(weights_rank_local)
        self._disable_communication = bool(disable_communication)
        self.ep_size = int(getattr(args, "ep_size", 1))
        self.ep_rank = int(getattr(args, "ep_rank", 0))

        if self.ep_size > 1 and args.tp_size > 1:
            raise NotImplementedError("EP expert parallelism currently requires TP1")
        if self.ep_size > 1 and self._disable_communication:
            raise ValueError("disable_communication is only supported for TP simulation")

        infer_mlp_quantization(weights, args, rank_local=self.weights_rank_local)
        local_weights = dict(weights) if self.weights_rank_local else shard_weights(weights, args)
        self.manifest = manifest or CheckpointManifest.from_weights(local_weights)
        self.op_backends = normalize_op_backends(op_backends)
        self.runtime_plan = runtime_plan or RuntimePlan()

        comm_world = (
            1
            if self._disable_communication
            else (self.ep_size if self.ep_size > 1 else args.tp_size)
        )
        comm_rank = (
            0
            if self._disable_communication
            else (self.ep_rank if self.ep_size > 1 else args.tp_rank)
        )
        token_stage_bytes = int(capacity) * max(args.hidden_size, args.vocab_size // args.tp_size) * 2
        if comm_world > 1:
            ar_layers = max(1, int(args.num_hidden_layers) + int(args.num_nextn_predict_layers))
            min_comm_stage = (
                100 * 1024 * 1024
                + 2 * ar_layers * min(int(capacity), 256) * args.hidden_size * 2
            )
            stage_bytes = max(token_stage_bytes, min_comm_stage)
        else:
            stage_bytes = token_stage_bytes
        computed_shmem = ((SHMEM_PREFIX_BYTES + stage_bytes + ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT

        hf_config = _hf_config_from_model_args(args)
        exec_spec = ExecutionSpec(
            tp_size=args.tp_size,
            tp_rank=args.tp_rank,
            ep_size=self.ep_size,
            ep_rank=self.ep_rank,
            hardware=hardware,
            prune=prune,
            op_backends=self.op_backends or None,
            runtime_plan=self.runtime_plan,
            disable_communication=self._disable_communication,
        )

        def _build_ir(*, stage: StageKind, num_tokens: int, num_blocks: int) -> StageGraphIR:
            tier_h = export_hf_stage_graph(
                hf_config,
                stage=stage,
                num_tokens=num_tokens,
                num_blocks=num_blocks,
                execution_spec=exec_spec,
                manifest=self.manifest,
            )
            return run_pass_pipeline(tier_h, manifest=self.manifest)

        self._runner = GraphIRRuntime(
            graph_factory=_build_ir,
            input_binder=bind_glm5_2_batch_inputs,
            weights=local_weights,
            device=device,
            hardware=hardware,
            prune=prune,
            cache_entries=cache_entries,
            workspace_bytes=workspace_bytes,
            tp_group=tp_group,
            op_backends=self.op_backends,
            runtime_plan=self.runtime_plan,
            export_root=export_root,
            export_options=export_options,
            shmem_bytes=computed_shmem if shmem_bytes is None else shmem_bytes,
            world_size=comm_world,
            rank=comm_rank,
            ep_size=self.ep_size,
            disable_communication=self._disable_communication,
        )
        self.state = PagedKVState(
            args, self._runner.context, capacity=capacity, rope_tables=rope_tables,
        )
        self._runner.state = self.state

    @classmethod
    def from_checkpoint(
        cls,
        path: Optional[str | Path] = None,
        *,
        layers: Optional[int] = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        ep_size: int = 1,
        ep_rank: int = 0,
        **kwargs: Any,
    ) -> "Glm52HFGraphRuntime":
        if path is None:
            path = DEFAULT_MODEL_PATH
        if not path:
            raise ValueError("provide checkpoint path or set GLM52_MODEL_PATH")
        model_dir = Path(path)
        manifest = CheckpointManifest.from_dir(model_dir, layers_override=layers)
        args = load_model_args(
            model_dir,
            layers=layers,
            tp_size=tp_size,
            tp_rank=tp_rank,
            ep_size=ep_size,
            ep_rank=ep_rank,
        )
        weights = load_glm5_2_weights(
            model_dir,
            args,
            tp_size=tp_size,
            tp_rank=tp_rank,
            ep_size=ep_size,
            ep_rank=ep_rank,
        )
        kwargs["weights_rank_local"] = True
        return cls(args, weights, checkpoint_dir=model_dir, manifest=manifest, **kwargs)

    @property
    def context(self):
        return self._runner.context

    @property
    def last_outputs(self) -> dict[str, Any]:
        return self._runner.last_outputs

    @property
    def last_builder(self):
        return self._runner.last_builder

    @property
    def last_ir(self) -> Optional[StageGraphIR]:
        return self._runner.last_ir

    def prepare_forward(self, input_ids: torch.Tensor, positions: torch.Tensor, *, info: Any):
        return self._runner.prepare_forward(input_ids, positions, info=info)

    def prepare_forward_graph(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        info: Any,
        dump_dir: Optional[str | Path] = None,
    ):
        return self._runner.prepare_forward_graph(
            input_ids, positions, info=info, dump_dir=dump_dir,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        info: Any = None,
        dump_dir: Optional[str | Path] = None,
        callback_path: Optional[str] = None,
    ):
        return self._runner.forward(
            input_ids,
            positions,
            info=info,
            dump_dir=dump_dir,
            callback_path=callback_path,
        )

    def freeze_dispatch(self) -> None:
        self._runner.freeze_dispatch()

    def clear_graph_cache(self) -> None:
        self._runner.clear_graph_cache()

    def close(self) -> None:
        self._runner.close()


__all__ = [
    "GlmMoeDsaHFAdapter",
    "bind_glm5_2_batch_inputs",
    "build_glm5_2_hf_ir_graph",
    "Glm52HFGraphRuntime",
]
