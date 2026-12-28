# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""HuggingFace GlmMoeDsa architecture adapter and symbolic StageGraphIR runtime."""
from __future__ import annotations

import copy
import operator
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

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
    BLADE_DYNAMIC_QUANT_V2,
    BLADE_INDEXER_ROPE,
    BLADE_KV_QUANT_SPARSE_FLASH_ATTENTION,
    BLADE_LAYER_NORM_V4,
    BLADE_MATMUL_ROPE,
    BLADE_MATMUL_TRANSPOSE,
    BLADE_QUANT_LIGHTNING_INDEXER,
    BLADE_RMS_NORM_DYNAMIC_MXFP8,
    BLADE_RMS_NORM_ROPE_SCATTER,
    BLADE_SCATTER_UPDATE,
    IR_EMBEDDING,
    IR_LINEAR,
    IR_PAGED_SPARSE_LATENT_ATTN,
    IR_RMS_NORM,
    IR_ROUTED_MOE,
    IR_SWIGLU_MLP,
)
from ...ir.symbolic import (
    SYM_ACTIVE_BLOCKS,
    SYM_CAPACITY_BLOCKS,
    SYM_TOKENS,
    DimLike,
)
from ...ir.types import ExecutionSpec, IROpNode, StageKind
from ...memory import ALIGNMENT, SHMEM_PREFIX_BYTES
from ...passes.pipeline import run_pass_pipeline
from ...passes.provider_selection import normalize_op_backends
from ...passes.quant_builders import QuantLoweringContext
from ...providers.builder import BladeGraphBuilder
from ...tiling import HardwareProfile, TilingOptions
from ...weights.binding_context import ShapeOnlyContext
from . import weight_layout as _glm5_2_weight_layout  # noqa: F401
from .model_args import ForwardBatchInfo, ModelArgsGLM5
from .runtime import DEFAULT_MODEL_PATH, PagedKVState, load_model_args
from .weight_loader import infer_mlp_quantization, load_glm5_2_weights, shard_weights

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


def _legacy_moe_env_overrides() -> dict[str, bool]:
    """Read GLM-5.2 legacy MoE fusion env overrides into generic Tier-H node attrs."""
    overrides: dict[str, bool] = {}
    for env_key, attr_key in (
        ("MK_GLM52_FUSED_GATEUP_SWIGLU", "fuse_gateup_swiglu"),
        ("MK_GLM52_FUSED_GATEUP_UB", "fuse_gateup_ub"),
        ("MK_GLM52_FUSED_DOWN_FINALIZE", "fuse_down_finalize"),
    ):
        raw = os.environ.get(env_key)
        if raw is not None:
            overrides[attr_key] = raw.strip().lower() not in {"0", "false", "off"}
    return overrides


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
    """HuggingFace FX + custom MLA/DSA hook adapter for GLM-5.2 (``glm_moe_dsa``).

    All standard layers (Embedding, RMSNorm, Dense SwiGLU MLP, Routed MoE,
    LMHead, Collectives) are declared and lowered generically by
    ``models_blade.passes.QuantSpecializationPass``.
    """

    model_type = "glm_moe_dsa"
    architectures = ("GlmMoeDsaForCausalLM",)

    def prepare_config(
        self,
        config: Any,
        *,
        layers_override: Optional[int] = None,
    ) -> Any:
        cfg = copy.deepcopy(config)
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
        if type(module).__name__ in _LEAF_CLASS_NAMES:
            return True
        return isinstance(module, (nn.Embedding, nn.Linear))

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
        symbolic: bool = False,
    ) -> StageGraphIR:
        cfg = meta_model.config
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
        tokens_dim: DimLike
        active_blocks_dim: DimLike
        cap_blocks_dim: DimLike
        if symbolic:
            tokens_dim = SYM_TOKENS
            active_blocks_dim = SYM_ACTIVE_BLOCKS
            cap_blocks_dim = SYM_CAPACITY_BLOCKS
        else:
            tokens_dim = int(num_tokens)
            if num_blocks is None or int(num_blocks) <= 0:
                concrete_blocks = (max(int(num_tokens), index_topk) + block_size - 1) // block_size
            else:
                concrete_blocks = int(num_blocks)
            active_blocks_dim = concrete_blocks
            cap_blocks_dim = concrete_blocks

        cache_layers = num_hidden_layers + num_nextn_predict_layers
        record_bytes = kv_lora_rank + 2 * qk_rope_head_dim + 4 * (kv_lora_rank // 128)
        moe_env_overrides = _legacy_moe_env_overrides()

        graph = StageGraphIR(
            stage=stage,
            model_type=self.model_type,
            sharding_state="unsharded",
            quant_state="logical_fp",
            execution_spec=execution_spec,
        )
        graph.metadata["model_config"] = {
            "num_tokens": tokens_dim,
            "num_blocks": active_blocks_dim,
            "capacity_blocks": cap_blocks_dim,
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
        graph.add_input("input_ids", (tokens_dim,), torch.int32)
        for layer in range(cache_layers):
            graph.add_input(
                f"k_cache.{layer}",
                (cap_blocks_dim, block_size, 1, record_bytes),
                torch.float8_e4m3fn,
                tensor_name=f"layer.{layer}.kv_cache",
            )
        graph.add_input("q_seq_len", (1,), torch.int32, init_value=tokens_dim)
        graph.add_input("kv_seq_len", (1,), torch.int32, init_value=tokens_dim)
        graph.add_input("block_tables", (1, active_blocks_dim), torch.int32)
        graph.add_input("slot_mapping", (tokens_dim, 1), torch.int64)
        graph.add_input("mla_sin_cache", (tokens_dim, qk_rope_head_dim), torch.bfloat16)
        graph.add_input("mla_cos_cache", (tokens_dim, qk_rope_head_dim), torch.bfloat16)
        for layer in range(cache_layers):
            graph.add_input(
                f"index_k_buffer.{layer}",
                (cap_blocks_dim * block_size, index_head_dim),
                torch.float8_e4m3fn,
            )
        for layer in range(cache_layers):
            graph.add_input(
                f"index_k_scale_buffer.{layer}",
                (cap_blocks_dim * block_size, 1),
                torch.float32,
            )
        graph.add_input("index_rope_positions", (tokens_dim,), torch.int64)
        graph.add_input("index_cos_sin_cache", (tokens_dim, 64), torch.bfloat16)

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
                    fx_env[node] = ("_RESIDUAL_ADD", _eval_arg(node.args[0]), _eval_arg(node.args[1]))
                elif node.target is operator.getitem:
                    base = _eval_arg(node.args[0])
                    idx = node.args[1]
                    fx_env[node] = base[idx] if isinstance(base, tuple) and isinstance(idx, int) else base
                elif node.target is getattr:
                    base = _eval_arg(node.args[0])
                    attr_name = node.args[1]
                    fx_env[node] = base[attr_name] if isinstance(base, dict) and attr_name in base else base
                else:
                    fx_env[node] = _eval_arg(node.args[0]) if node.args else None
                continue

            if node.op in ("call_method", "get_attr", "output"):
                if node.op == "call_method":
                    fx_env[node] = _eval_arg(node.args[0]) if node.args else None
                elif node.op == "get_attr":
                    fx_env[node] = None
                continue

            if node.op != "call_module":
                continue

            qualname = str(node.target)
            submod = meta_model.get_submodule(qualname)
            cls_name = type(submod).__name__

            if isinstance(submod, nn.Embedding):
                inp_t = _eval_arg(node.args[0])
                out_t = graph.fresh_name("embed")
                graph.add_tensor(out_t, (tokens_dim, hidden_size), torch.bfloat16, role="activation")
                graph.add_node(
                    IR_EMBEDDING,
                    (inp_t,),
                    (out_t,),
                    attrs={
                        "prefix": qualname,
                        "vocab_size": vocab_size,
                        "hidden_size": hidden_size,
                        "ctor_order": 0,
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
                graph.add_tensor(normed_t, (tokens_dim, hidden_size), torch.bfloat16, role="activation")

                if qualname == "model.norm":
                    ctor_order = 1
                elif qualname.endswith(".input_layernorm"):
                    ctor_order = 10 + _layer_id_from_qualname(qualname) * 10 + 0
                else:
                    ctor_order = 10 + _layer_id_from_qualname(qualname) * 10 + 1

                if isinstance(src_val, tuple) and len(src_val) == 3 and src_val[0] == "_RESIDUAL_ADD":
                    _, res_t, delta_t = src_val
                    sum_t = graph.fresh_name("rms_res")
                    graph.add_tensor(sum_t, (tokens_dim, hidden_size), torch.bfloat16, role="activation")
                    graph.add_node(
                        IR_RMS_NORM,
                        (delta_t, res_t),
                        (normed_t, sum_t),
                        attrs={
                            "prefix": qualname,
                            "hidden_size": hidden_size,
                            "eps": rms_norm_eps,
                            "fused_residual": True,
                            "ctor_order": ctor_order,
                        },
                        name=qualname,
                    )
                    fx_env[src_node] = sum_t
                    res_record_target = sum_t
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
                            "ctor_order": ctor_order,
                        },
                        name=qualname,
                    )
                    res_record_target = src_val

                if qualname.endswith(".post_attention_layernorm"):
                    lid = _layer_id_from_qualname(qualname)
                    post_attn_residual[lid] = res_record_target
                    graph.record(f"model.layers.{lid}.post_attention_norm", normed_t)
                elif qualname.endswith(".input_layernorm"):
                    lid = _layer_id_from_qualname(qualname)
                    graph.record(f"model.layers.{lid}.input_norm", normed_t)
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
                graph.add_tensor(attn_out, (tokens_dim, hidden_size), torch.bfloat16, role="activation")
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
                    graph.add_tensor(topk_out, (tokens_dim, 1, index_topk), torch.int32, role="activation")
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
                        "ctor_order": 10 + lid * 10 + 2,
                    },
                    name=qualname,
                )
                graph.record(f"model.layers.{lid}.attention", attn_out)
                fx_env[node] = (attn_out, None, topk_out)

            elif cls_name == "GlmMoeDsaMLP":
                lid = _layer_id_from_qualname(qualname)
                x_t = _eval_arg(node.args[0])
                mlp_out = graph.fresh_name(f"l{lid}_mlp_out")
                graph.add_tensor(mlp_out, (tokens_dim, hidden_size), torch.bfloat16, role="activation")
                graph.add_node(
                    IR_SWIGLU_MLP,
                    (x_t,),
                    (mlp_out,),
                    attrs={
                        "prefix": qualname,
                        "layer_id": lid,
                        "hidden_size": hidden_size,
                        "intermediate_size": intermediate_size,
                        "ctor_order": 10 + lid * 10 + 3,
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
                graph.add_tensor(moe_out, (tokens_dim, hidden_size), torch.bfloat16, role="activation")
                moe_attrs: dict[str, Any] = {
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
                    "ctor_order": 10 + lid * 10 + 3,
                    "sub_ctor_order": ("experts", "shared_experts", "gate"),
                }
                moe_attrs.update(moe_env_overrides)
                graph.add_node(IR_ROUTED_MOE, (x_t,), (moe_out,), attrs=moe_attrs, name=qualname)
                graph.record(f"{qualname}.output", moe_out)
                graph.record(f"model.layers.{lid}.hidden", moe_out)
                if lid in post_attn_residual:
                    graph.record(f"model.layers.{lid}.residual", post_attn_residual[lid])
                fx_env[node] = moe_out

            elif isinstance(submod, nn.Linear) and qualname == "lm_head":
                x_t = _eval_arg(node.args[0])
                logits_out = graph.fresh_name("logits")
                graph.add_tensor(logits_out, (tokens_dim, vocab_size), torch.bfloat16, role="activation")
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
                        "ctor_order": 10 + num_hidden_layers * 10 + 10,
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

    # ------------------------------------------------------------------
    # Architecture-private Tier-H hooks (MLA + DSA Indexer only)
    # ------------------------------------------------------------------
    def supports_custom_tier_h_op(self, node: IROpNode) -> bool:
        return node.op == IR_PAGED_SPARSE_LATENT_ATTN

    def declare_custom_tier_h_params(self, qctx: QuantLoweringContext, node: IROpNode) -> None:
        attrs = node.attrs
        ap = str(attrs["prefix"])
        hidden_size = int(attrs["hidden_size"])
        local_heads = int(attrs["local_num_heads"])
        q_lora_rank = int(attrs["q_lora_rank"])
        kv_lora_rank = int(attrs["kv_lora_rank"])
        qk_nope_head_dim = int(attrs["qk_nope_head_dim"])
        qk_rope_head_dim = int(attrs["qk_rope_head_dim"])
        qk_head_dim = int(attrs["qk_head_dim"])
        v_head_dim = int(attrs["v_head_dim"])
        index_n_heads = int(attrs["index_n_heads"])
        index_head_dim = int(attrs["index_head_dim"])

        qctx.decl_mxfp8(f"{ap}.q_a_proj", hidden_size, q_lora_rank, trans_b=False)
        qctx.decl_param(f"{ap}.q_a_layernorm.weight", (q_lora_rank,))
        qctx.decl_mxfp8(f"{ap}.q_b_proj", q_lora_rank, local_heads * qk_head_dim, trans_b=False)
        qctx.decl_mxfp8(
            f"{ap}.kv_a_proj_with_mqa",
            hidden_size,
            kv_lora_rank + qk_rope_head_dim,
            trans_b=False,
        )
        qctx.decl_param(f"{ap}.kv_a_layernorm.weight", (kv_lora_rank,))
        qctx.decl_mxfp8(f"{ap}.o_proj", local_heads * v_head_dim, hidden_size, trans_b=True)
        if not bool(attrs["skip_topk"]):
            ip = f"{ap}.indexer"
            qctx.decl_mxfp8(f"{ip}.wq_b", q_lora_rank, index_n_heads * index_head_dim, trans_b=True)
            qctx.decl_param(f"{ip}.wk.weight", (index_head_dim, hidden_size))
            qctx.decl_param(f"{ip}.weights_proj.weight", (index_n_heads, hidden_size))
            qctx.decl_const(f"{ip}.k_norm.normalized_shape", (1,), torch.int64, index_head_dim)
            qctx.decl_param(f"{ip}.k_norm.weight", (index_head_dim,), torch.float32)
            qctx.decl_param(f"{ip}.k_norm.bias", (index_head_dim,), torch.float32)
        qctx.decl_param(
            f"{ap}.w_kc",
            (local_heads, qk_nope_head_dim, kv_lora_rank),
            torch.bfloat16,
            layout="mla_kc",
        )
        qctx.decl_param(
            f"{ap}.w_vc",
            (local_heads, kv_lora_rank, v_head_dim),
            torch.bfloat16,
            layout="mla_vc",
        )

    def lower_custom_tier_h_node(
        self,
        qctx: QuantLoweringContext,
        node: IROpNode,
        inputs: Sequence[str],
    ) -> Sequence[str]:
        attrs = node.attrs
        out = qctx.out
        lid = int(attrs["layer_id"])
        ap = str(attrs["prefix"])
        skip_topk = bool(attrs["skip_topk"])
        hidden_size = int(attrs["hidden_size"])
        local_heads = int(attrs["local_num_heads"])
        q_lora_rank = int(attrs["q_lora_rank"])
        kv_lora_rank = int(attrs["kv_lora_rank"])
        qk_rope_head_dim = int(attrs["qk_rope_head_dim"])
        qk_head_dim = int(attrs["qk_head_dim"])
        v_head_dim = int(attrs["v_head_dim"])
        index_n_heads = int(attrs["index_n_heads"])
        index_head_dim = int(attrs["index_head_dim"])
        index_topk = int(attrs["index_topk"])
        rms_norm_eps = float(attrs["rms_norm_eps"])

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
        ) = inputs[:12]
        prev_topk_t = inputs[12] if skip_topk else None
        rows_n = out.tensors[hidden_t].shape[0]

        x_fp8, x_scale = qctx.emit_dyn_mx_quant(hidden_t, rows_n, hidden_size, hint=f"l{lid}_attnx")
        q_a = qctx.emit_mxfp8_proj(
            x_fp8, x_scale, f"{ap}.q_a_proj", rows_n, hidden_size, q_lora_rank, trans_b=False,
        )
        out.record(f"{ap}.q_a", q_a)

        q_a_q = qctx.add_tensor(f"l{lid}_q_a_q", (rows_n, q_lora_rank), torch.float8_e4m3fn)
        q_scale = qctx.add_tensor(f"l{lid}_q_scale", (rows_n, (q_lora_rank + 31) // 32), torch.uint8)
        out.add_node(
            BLADE_RMS_NORM_DYNAMIC_MXFP8,
            (q_a, qctx.params[f"{ap}.q_a_layernorm.weight"]),
            (q_a_q, q_scale),
            attrs={"eps": rms_norm_eps},
            name=f"{ap}.q_a_layernorm",
        )
        out.record(f"{ap}.q_a_quantized", q_a_q)
        q_scale_sem = qctx.emit_view(q_scale, torch.float8_e8m0fnu, hint=f"l{lid}_q_scale_sem")
        out.record(f"{ap}.q_a_scale", q_scale_sem)

        q_b = qctx.emit_mxfp8_proj(
            q_a_q, q_scale, f"{ap}.q_b_proj", rows_n, q_lora_rank,
            local_heads * qk_head_dim, trans_b=False,
        )
        q_rope = qctx.add_tensor(
            f"l{lid}_q_rope",
            (rows_n, local_heads, kv_lora_rank + qk_rope_head_dim),
            torch.bfloat16,
        )
        out.add_node(
            BLADE_MATMUL_ROPE,
            (q_b, qctx.params[f"{ap}.w_kc"], sin_t, cos_t),
            (q_rope,),
            name=f"{ap}.matmul_rope",
        )

        kv_a = qctx.emit_mxfp8_proj(
            x_fp8, x_scale, f"{ap}.kv_a_proj_with_mqa", rows_n, hidden_size,
            kv_lora_rank + qk_rope_head_dim, trans_b=False,
        )
        out.record(f"{ap}.kv_a", kv_a)

        k_cache_shape = out.tensors[k_cache_t].shape
        kv_upd = qctx.add_tensor(f"l{lid}_kv_upd", k_cache_shape, torch.float8_e4m3fn)
        out.add_node(
            BLADE_RMS_NORM_ROPE_SCATTER,
            (kv_a, qctx.params[f"{ap}.kv_a_layernorm.weight"], sin_t, cos_t, k_cache_t, slot_t),
            (kv_upd,),
            attrs={"eps": rms_norm_eps},
            name=f"{ap}.kv_a_layernorm",
        )

        if skip_topk:
            assert prev_topk_t is not None
            topk_t = prev_topk_t
        else:
            ip = f"{ap}.indexer"
            idx_q = qctx.emit_mxfp8_proj(
                q_a_q, q_scale, f"{ip}.wq_b", rows_n, q_lora_rank,
                index_n_heads * index_head_dim, trans_b=True,
            )
            idx_k = qctx.emit_bf16_linear(
                hidden_t, f"{ip}.wk", rows_n, hidden_size, index_head_dim, tile_count=8,
            )
            idx_k_ln = qctx.add_tensor(f"l{lid}_idx_k_ln", (rows_n, index_head_dim), torch.bfloat16)
            idx_mean = qctx.add_tensor(f"l{lid}_idx_mean", (rows_n, 1), torch.float32)
            idx_rstd = qctx.add_tensor(f"l{lid}_idx_rstd", (rows_n, 1), torch.float32)
            out.add_node(
                BLADE_LAYER_NORM_V4,
                (
                    idx_k,
                    qctx.params[f"{ip}.k_norm.normalized_shape"],
                    qctx.params[f"{ip}.k_norm.weight"],
                    qctx.params[f"{ip}.k_norm.bias"],
                ),
                (idx_k_ln, idx_mean, idx_rstd),
                attrs={"eps": rms_norm_eps},
                name=f"{ip}.k_norm",
            )
            idx_q_3d = qctx.emit_reshape(
                idx_q, (rows_n, index_n_heads, index_head_dim), hint=f"l{lid}_idx_q_3d",
            )
            idx_k_3d = qctx.emit_reshape(
                idx_k_ln, (rows_n, 1, index_head_dim), hint=f"l{lid}_idx_k_3d",
            )
            rope_q = qctx.add_tensor(
                f"l{lid}_rope_q", (rows_n, index_n_heads, index_head_dim), torch.bfloat16,
            )
            rope_k = qctx.add_tensor(f"l{lid}_rope_k", (rows_n, 1, index_head_dim), torch.bfloat16)
            out.add_node(
                BLADE_INDEXER_ROPE,
                (idx_pos_t, idx_q_3d, idx_k_3d, idx_cos_sin_t),
                (rope_q, rope_k),
                name=f"{ip}.rope",
            )
            out.record(f"{ip}.rope_q", rope_q)
            out.record(f"{ip}.rope_k", rope_k)

            idx_q_i8 = qctx.add_tensor(
                f"l{lid}_idx_q_i8", (rows_n, index_n_heads, index_head_dim), torch.float8_e4m3fn,
            )
            idx_q_s = qctx.add_tensor(f"l{lid}_idx_q_s", (rows_n, index_n_heads), torch.float32)
            out.add_node(BLADE_DYNAMIC_QUANT_V2, (rope_q,), (idx_q_i8, idx_q_s), name=f"{ip}.dyn_quant_q")

            rope_k_2d = qctx.emit_reshape(rope_k, (rows_n, index_head_dim), hint=f"l{lid}_rope_k_2d")
            idx_k_i8 = qctx.add_tensor(f"l{lid}_idx_k_i8", (rows_n, index_head_dim), torch.float8_e4m3fn)
            idx_k_s = qctx.add_tensor(f"l{lid}_idx_k_s", (rows_n,), torch.float32)
            out.add_node(
                BLADE_DYNAMIC_QUANT_V2, (rope_k_2d,), (idx_k_i8, idx_k_s), name=f"{ip}.dyn_quant_k",
            )

            idx_k_buf_shape = out.tensors[idx_k_buf_t].shape
            idx_ks_buf_shape = out.tensors[idx_ks_buf_t].shape
            idx_k_upd = qctx.add_tensor(f"l{lid}_idx_k_upd", idx_k_buf_shape, torch.float8_e4m3fn)
            out.add_node(
                BLADE_SCATTER_UPDATE, (idx_k_buf_t, slot_t, idx_k_i8), (idx_k_upd,),
                name=f"{ip}.scatter_k",
            )
            idx_ks_upd = qctx.add_tensor(f"l{lid}_idx_ks_upd", idx_ks_buf_shape, torch.float32)
            out.add_node(
                BLADE_SCATTER_UPDATE, (idx_ks_buf_t, slot_t, idx_k_s), (idx_ks_upd,),
                name=f"{ip}.scatter_ks",
            )
            idx_weights = qctx.emit_bf16_linear(
                hidden_t, f"{ip}.weights_proj", rows_n, hidden_size, index_n_heads, tile_count=4,
            )
            # Symbolic or concrete physical capacity block count: (cap_blocks * 128) // 128 == cap_blocks.
            cap_blocks_k = idx_k_buf_shape[0] // 128
            cap_blocks_ks = idx_ks_buf_shape[0] // 128
            idx_k_4d = qctx.emit_reshape(
                idx_k_upd, (cap_blocks_k, 128, 1, index_head_dim), hint=f"l{lid}_idx_k_4d",
            )
            idx_ks_3d = qctx.emit_reshape(
                idx_ks_upd, (cap_blocks_ks, 128, 1), hint=f"l{lid}_idx_ks_3d",
            )
            topk_t = qctx.add_tensor(f"l{lid}_topk", (rows_n, 1, index_topk), torch.int32)
            out.add_node(
                BLADE_QUANT_LIGHTNING_INDEXER,
                (idx_q_i8, idx_k_4d, idx_weights, idx_q_s, idx_ks_3d, q_seq_t, kv_seq_t, block_t),
                (topk_t,),
                attrs={"topk": index_topk, "mode": 3},
                name=f"{ip}.lightning_indexer",
            )

        topk_2d = qctx.emit_reshape(topk_t, (rows_n, index_topk), hint=f"l{lid}_topk_2d")
        out.record(f"{ap}.topk", topk_2d)
        out.record(f"{ap}.q", q_rope)

        attn_latent = qctx.add_tensor(
            f"l{lid}_attn_latent", (rows_n, local_heads, kv_lora_rank), torch.bfloat16,
        )
        out.add_node(
            BLADE_KV_QUANT_SPARSE_FLASH_ATTENTION,
            (q_rope, kv_upd, kv_upd, topk_t, block_t, q_seq_t, kv_seq_t),
            (attn_latent,),
            attrs={"scale": qk_head_dim ** -0.5, "mode": 3, "rope_dim": qk_rope_head_dim},
            name=f"{ap}.sparse_flash_attn",
        )
        out.record(f"{ap}.latent", attn_latent)

        attn_val = qctx.add_tensor(
            f"l{lid}_attn_val", (rows_n, local_heads * v_head_dim), torch.bfloat16,
        )
        out.add_node(
            BLADE_MATMUL_TRANSPOSE, (attn_latent, qctx.params[f"{ap}.w_vc"]), (attn_val,),
            name=f"{ap}.matmul_transpose",
        )
        out.record(f"{ap}.value_projection", attn_val)

        attn_fp8, attn_scale = qctx.emit_dyn_mx_quant(
            attn_val, rows_n, local_heads * v_head_dim, hint=f"l{lid}_oproj_in",
        )
        attn_out = qctx.emit_mxfp8_proj(
            attn_fp8, attn_scale, f"{ap}.o_proj", rows_n,
            local_heads * v_head_dim, hidden_size, trans_b=True, tile_count=24,
        )
        return (attn_out,) if skip_topk else (attn_out, topk_t)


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
    capacity_blocks: Optional[int] = None,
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
    symbolic: bool = False,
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
        index_topk = int(resolved_manifest.config.get("index_topk", 2048))
    else:
        args = args_or_path or ModelArgsGLM5()
        source = _hf_config_from_model_args(args)
        resolved_manifest = manifest
        eff_tp = int(tp_size if tp_size is not None else args.tp_size)
        eff_tp_rank = int(tp_rank if tp_rank is not None else args.tp_rank)
        eff_ep = int(ep_size if ep_size is not None else args.ep_size)
        eff_ep_rank = int(ep_rank if ep_rank is not None else args.ep_rank)
        index_topk = int(args.index_topk)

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
        symbolic=symbolic,
    )
    tier_l = run_pass_pipeline(tier_h, manifest=resolved_manifest)
    if tier_l.is_symbolic:
        active_b = (
            int(num_blocks)
            if num_blocks is not None and int(num_blocks) > 0
            else (max(int(tokens), index_topk) + 127) // 128
        )
        cap_b = int(capacity_blocks) if capacity_blocks is not None else active_b
        tier_l = tier_l.specialize_shapes(
            {
                "num_tokens": int(tokens),
                "active_blocks": active_b,
                "capacity_blocks": cap_b,
            },
            stage=stage,
            prune_unused_inputs=False,
        )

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
    """End-to-end GLM-5.2 runtime executing single-trace symbolic StageGraphIR."""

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

        def _build_symbolic_ir() -> StageGraphIR:
            tier_h = export_hf_stage_graph(
                hf_config,
                stage="prefill",
                execution_spec=exec_spec,
                manifest=self.manifest,
                symbolic=True,
            )
            return run_pass_pipeline(tier_h, manifest=self.manifest)

        self._runner = GraphIRRuntime(
            symbolic_graph_factory=_build_symbolic_ir,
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
    def fx_trace_count(self) -> int:
        return self._runner.fx_trace_count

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
