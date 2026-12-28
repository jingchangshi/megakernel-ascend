# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Generic quantization specialization pass (Tier-H -> quantized Tier-L ABI)."""
from __future__ import annotations

import os
from typing import Any, Optional, Sequence

import torch

from ..frontend.manifest import CheckpointManifest
from ..frontend.registry import HFArchitectureAdapter, get_hf_architecture
from ..ir.graph import StageGraphIR
from ..ir.ops import (
    BLADE_ABS,
    BLADE_ADD,
    BLADE_ADD_RMS_NORM,
    BLADE_ALLREDUCE,
    BLADE_ALL_GATHER,
    BLADE_GATHER_V2,
    BLADE_GROUPED_MATMUL_FINALIZE_UB,
    BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_QUANT,
    BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_UB,
    BLADE_GROUPED_MATMUL_W4A8,
    BLADE_MATMUL_LMHEAD,
    BLADE_MOE_COMBINE,
    BLADE_MOE_DISPATCH,
    BLADE_MOE_FINALIZE_ROUTING_V2,
    BLADE_MOE_GATING_TOPK,
    BLADE_MOE_INIT_ROUTING_V3,
    BLADE_MOE_METADATA_EXCHANGE,
    BLADE_MOE_SORT_EXPERTIDX_AND_TOKEN_COUNT,
    BLADE_RMS_NORM,
    BLADE_ROUTER_PROJECTION,
    BLADE_SWIGLU,
    BLADE_SWIGLU_GROUP_QUANT,
    IR_ADD,
    IR_COLLECTIVE,
    IR_EMBEDDING,
    IR_LINEAR,
    IR_RESHAPE,
    IR_RMS_NORM,
    IR_ROUTED_MOE,
    IR_SWIGLU_MLP,
    IR_VIEW,
)
from ..ir.symbolic import align_up, sym_max, sym_min
from ..ir.types import IROpNode
from ..ir.verifier import IRVerifier
from .provider_selection import use_moe_ub_for_policy
from .quant_builders import QuantLoweringContext


def _resolve_optional_adapter(model_type: str) -> Optional[HFArchitectureAdapter]:
    try:
        adapter_cls = get_hf_architecture(model_type)
    except KeyError:
        return None
    return adapter_cls()


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "off"}


def _resolve_moe_fusion_flags(
    node: IROpNode,
    *,
    ep_size: int,
    op_backends: Optional[dict[str, str]],
) -> tuple[bool, bool, bool]:
    attrs = node.attrs
    env_gateup_swiglu = attrs.get("fuse_gateup_swiglu")
    if env_gateup_swiglu is None:
        env_gateup_swiglu = _env_flag("MK_MOE_FUSED_GATEUP_SWIGLU", True)
    fuse_gateup_swiglu = (ep_size == 1) and bool(env_gateup_swiglu)

    env_gateup_ub = attrs.get("fuse_gateup_ub")
    if env_gateup_ub is None:
        env_gateup_ub = _env_flag("MK_MOE_FUSED_GATEUP_UB", True)
    fuse_gateup_ub = (
        fuse_gateup_swiglu
        and use_moe_ub_for_policy(op_backends, "grouped_matmul_gateup_swiglu_ub")
        and bool(env_gateup_ub)
    )

    env_down_finalize = attrs.get("fuse_down_finalize")
    if env_down_finalize is None:
        env_down_finalize = _env_flag("MK_MOE_FUSED_DOWN_FINALIZE", True)
    fuse_down_finalize = (
        (ep_size == 1)
        and use_moe_ub_for_policy(op_backends, "grouped_matmul_finalize_ub")
        and bool(env_down_finalize)
    )
    return fuse_gateup_swiglu, fuse_gateup_ub, fuse_down_finalize


class QuantSpecializationPass:
    """Two-phase (ctor-order params -> exec-order ops) Tier-H to Tier-L pass."""

    name = "quant_specialization"

    def __init__(self, manifest: Optional[CheckpointManifest] = None) -> None:
        self.manifest = manifest

    def run(self, graph: StageGraphIR) -> StageGraphIR:
        IRVerifier.verify(graph)
        if graph.quant_state == "quantized_abi":
            return graph
        if graph.sharding_state != "rank_local":
            raise ValueError(
                "QuantSpecializationPass requires sharding_state == 'rank_local'; "
                "run ParallelPartitionPass first"
            )

        adapter = _resolve_optional_adapter(graph.model_type)
        # Honor an explicit legacy full-graph override if a custom adapter defines one.
        if adapter is not None:
            legacy = adapter.expand_quantized_tier_h(graph, manifest=self.manifest)
            if legacy is not None:
                if legacy.quant_state != "quantized_abi":
                    raise ValueError(
                        f"adapter {type(adapter).__name__}.expand_quantized_tier_h must set "
                        f"quant_state='quantized_abi', got {legacy.quant_state!r}"
                    )
                IRVerifier.verify(legacy)
                return legacy

        out = graph.clone_empty(quant_state="quantized_abi")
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

        model_cfg = graph.metadata.get("model_config") or {}
        if self.manifest is not None and self.manifest.tensors:
            quantized_default = self.manifest.has_any_quantized_weights()
        else:
            quantized_default = bool(model_cfg.get("quantized", True))

        qctx = QuantLoweringContext(
            graph,
            out,
            manifest=self.manifest,
            mlp_plan=graph.metadata.get("mlp_quantization_plan") or {},
            quantized_default=quantized_default,
        )

        # Phase A: Parameter declaration in module constructor order so
        # param_init_order and shape-only synthetic addresses are deterministic.
        ctor_ordered_nodes = sorted(
            graph.nodes,
            key=lambda n: (int(n.attrs.get("ctor_order", n.op_id)), n.op_id),
        )
        for node in ctor_ordered_nodes:
            if adapter is not None and adapter.supports_custom_tier_h_op(node):
                adapter.declare_custom_tier_h_params(qctx, node)
            else:
                self._declare_generic_params(qctx, node)

        # Phase B: Lower Tier-H operations in topological execution order.
        for node in graph.nodes:
            inps = [qctx.tmap[i] for i in node.inputs]
            if adapter is not None and adapter.supports_custom_tier_h_op(node):
                lowered = tuple(adapter.lower_custom_tier_h_node(qctx, node, inps))
            else:
                lowered = self._lower_generic_node(qctx, node, inps)
            if len(lowered) != len(node.outputs):
                raise ValueError(
                    f"Tier-H lowering output arity mismatch on {node.name!r} ({node.op}): "
                    f"expected {len(node.outputs)}, got {len(lowered)}"
                )
            for orig_out, new_out in zip(node.outputs, lowered, strict=True):
                qctx.tmap[orig_out] = new_out

        # Propagate Tier-H records and Live-Out outputs onto lowered SSA tensors.
        for rec_name, old_t in graph.records.items():
            if old_t in qctx.tmap:
                out.record(rec_name, qctx.tmap[old_t])
        for out_name, old_t in graph.outputs.items():
            out.mark_output(out_name, qctx.tmap[old_t])
        out.metadata["mlp_quantization_plan"] = dict(qctx.mlp_plan)

        IRVerifier.verify(out)
        return out

    # ------------------------------------------------------------------
    # Phase A: Built-in generic Tier-H parameter declarations
    # ------------------------------------------------------------------
    @staticmethod
    def _declare_generic_params(qctx: QuantLoweringContext, node: IROpNode) -> None:
        op = node.op
        attrs = node.attrs
        spec = qctx.source.execution_spec

        if op == IR_EMBEDDING:
            prefix = str(attrs["prefix"])
            qctx.decl_param(
                f"{prefix}.weight",
                (int(attrs["vocab_size"]), int(attrs["hidden_size"])),
            )
            return

        if op == IR_RMS_NORM:
            prefix = str(attrs["prefix"])
            qctx.decl_param(f"{prefix}.weight", (int(attrs["hidden_size"]),))
            return

        if op == IR_LINEAR:
            prefix = str(attrs["prefix"])
            in_features = int(attrs["in_features"])
            local_out = int(attrs.get("local_out_features", attrs["out_features"]))
            if attrs.get("kind") == "lm_head":
                qctx.validate_weight_manifest(
                    f"{prefix}.weight", allowed_schemes=frozenset({"bf16"}),
                )
                qctx.decl_param(f"{prefix}.weight", (local_out, in_features))
            else:
                scheme = qctx.resolve_module_scheme(
                    prefix, default_scheme=attrs.get("quant_scheme", "bf16"),
                )
                qctx.decl_mlp_proj(prefix, in_features, local_out, scheme)
            return

        if op == IR_SWIGLU_MLP:
            prefix = str(attrs["prefix"])
            hidden = int(attrs["hidden_size"])
            local_inter = int(
                attrs.get("local_intermediate_size", int(attrs["intermediate_size"]) // spec.tp_size)
            )
            scheme = qctx.resolve_module_scheme(prefix)
            qctx.decl_mlp_proj(f"{prefix}.gate_up_proj", hidden, 2 * local_inter, scheme)
            qctx.decl_mlp_proj(f"{prefix}.down_proj", local_inter, hidden, scheme)
            return

        if op == IR_ROUTED_MOE:
            prefix = str(attrs["prefix"])
            hidden = int(attrs["hidden_size"])
            n_routed = int(attrs["n_routed_experts"])
            n_shared = int(attrs.get("n_shared_experts", 0))
            local_experts = int(attrs.get("local_experts", n_routed // spec.ep_size))
            local_moe_inter = int(
                attrs.get(
                    "local_moe_intermediate_size",
                    int(attrs["moe_intermediate_size"]) // spec.tp_size,
                )
            )
            shared_width = n_shared * int(attrs["moe_intermediate_size"]) // spec.tp_size

            sub_order = attrs.get("sub_ctor_order", ("experts", "shared_experts", "gate"))
            for part in sub_order:
                if part == "experts":
                    if hidden % 64 or local_moe_inter % 64:
                        raise ValueError(
                            "grouped W4A8 metadata requires hidden and expert "
                            "dimensions aligned to the native 64-element layout"
                        )
                    ep = f"{prefix}.experts"
                    for probe_key in (
                        f"{ep}.up_proj.weight",
                        f"{ep}.down_proj.weight",
                        f"{ep}.0.gate_proj.weight",
                        f"{ep}.0.down_proj.weight",
                    ):
                        qctx.validate_weight_manifest(
                            probe_key, allowed_schemes=frozenset({"w4a8_mxfp"}),
                        )
                    qctx.decl_param(
                        f"{ep}.up_proj.weight",
                        (local_experts, hidden // 64, (2 * local_moe_inter) // 16, 16, 32),
                        torch.uint8,
                        layout="reference_w4",
                    )
                    qctx.decl_param(
                        f"{ep}.up_proj.weight_scale",
                        (local_experts, 2 * local_moe_inter, (hidden + 63) // 64, 2),
                        torch.uint8,
                        layout="mxscale",
                    )
                    qctx.decl_param(
                        f"{ep}.down_proj.weight",
                        (local_experts, local_moe_inter // 64, hidden // 16, 16, 32),
                        torch.uint8,
                        layout="reference_w4",
                    )
                    qctx.decl_param(
                        f"{ep}.down_proj.weight_scale",
                        (local_experts, hidden, (local_moe_inter + 63) // 64, 2),
                        torch.uint8,
                        layout="mxscale",
                    )
                elif part == "shared_experts" and n_shared > 0:
                    sp = f"{prefix}.shared_experts"
                    s_scheme = qctx.resolve_module_scheme(sp)
                    qctx.decl_mlp_proj(f"{sp}.gate_up_proj", hidden, 2 * shared_width, s_scheme)
                    qctx.decl_mlp_proj(f"{sp}.down_proj", shared_width, hidden, s_scheme)
                elif part == "gate":
                    gp = f"{prefix}.gate"
                    qctx.validate_weight_manifest(
                        f"{gp}.weight", allowed_schemes=frozenset({"bf16"}),
                    )
                    qctx.decl_param(f"{gp}.weight", (n_routed, hidden), torch.bfloat16)
                    qctx.decl_param(
                        f"{gp}.e_score_correction_bias", (n_routed,), torch.float32,
                    )
            return

        if op in (IR_COLLECTIVE, IR_ADD, IR_VIEW, IR_RESHAPE):
            return

        raise NotImplementedError(
            f"QuantSpecializationPass has no built-in parameter declarer for op {op!r} "
            f"(register a custom HFArchitectureAdapter hook)"
        )

    # ------------------------------------------------------------------
    # Phase B: Built-in generic Tier-H -> Tier-L operation lowering
    # ------------------------------------------------------------------
    @staticmethod
    def _lower_generic_node(
        qctx: QuantLoweringContext,
        node: IROpNode,
        inps: Sequence[str],
    ) -> tuple[str, ...]:
        op = node.op
        attrs = node.attrs
        out = qctx.out
        spec = qctx.source.execution_spec

        if op == IR_EMBEDDING:
            prefix = str(attrs["prefix"])
            rows_n = out.tensors[inps[0]].shape[0]
            hidden = int(attrs["hidden_size"])
            emb_out = qctx.add_tensor("embed_out", (rows_n, hidden), torch.bfloat16)
            out.add_node(
                BLADE_GATHER_V2,
                (qctx.params[f"{prefix}.weight"], inps[0]),
                (emb_out,),
                attrs={"out_name": f"{prefix}.out"},
                name=node.name,
            )
            return (emb_out,)

        if op == IR_RMS_NORM:
            prefix = str(attrs["prefix"])
            w_name = qctx.params[f"{prefix}.weight"]
            x_shape = out.tensors[inps[0]].shape
            rows_n = x_shape[0]
            hidden = int(attrs["hidden_size"])
            if attrs.get("fused_residual", False):
                y = qctx.add_tensor("add_rms_y", (rows_n, hidden), torch.bfloat16)
                r = qctx.add_tensor("add_rms_r", (rows_n, hidden), torch.bfloat16)
                rstd = qctx.add_tensor("add_rms_rstd", (rows_n, 1), torch.float32)
                out.add_node(
                    BLADE_ADD_RMS_NORM,
                    (inps[0], inps[1], w_name),
                    (y, r, rstd),
                    attrs={"eps": float(attrs["eps"])},
                    name=node.name,
                )
                return (y, r)
            y = qctx.add_tensor("rms_y", (rows_n, hidden), torch.bfloat16)
            out.add_node(
                BLADE_RMS_NORM,
                (inps[0], w_name),
                (y,),
                attrs={"eps": float(attrs["eps"])},
                name=node.name,
            )
            return (y,)

        if op == IR_LINEAR:
            prefix = str(attrs["prefix"])
            rows_n = out.tensors[inps[0]].shape[0]
            in_features = int(attrs["in_features"])
            local_out = int(attrs.get("local_out_features", attrs["out_features"]))
            if attrs.get("kind") == "lm_head":
                logits_t = qctx.add_tensor("lm_head_out", (rows_n, local_out), torch.bfloat16)
                out.add_node(
                    BLADE_MATMUL_LMHEAD,
                    (inps[0], qctx.params[f"{prefix}.weight"]),
                    (logits_t,),
                    attrs={
                        "in_dim": in_features,
                        "out_dim": local_out,
                        "out_name": f"{prefix}.out",
                    },
                    name=node.name,
                )
                return (logits_t,)
            scheme = qctx.resolve_module_scheme(
                prefix, default_scheme=attrs.get("quant_scheme", "bf16"),
            )
            if scheme == "bf16":
                y = qctx.emit_bf16_linear(
                    inps[0], prefix, rows_n, in_features, local_out,
                    tile_count=attrs.get("tile_count"),
                )
            elif scheme == "w8a8_mxfp8":
                xq, xs = qctx.emit_dyn_mx_quant(inps[0], rows_n, in_features, hint="lin_in")
                y = qctx.emit_mxfp8_proj(
                    xq, xs, prefix, rows_n, in_features, local_out,
                    trans_b=True, tile_count=attrs.get("tile_count"),
                )
            else:
                xq, xs = qctx.emit_dyn_mx_quant(inps[0], rows_n, in_features, hint="lin_in")
                y = qctx.emit_w4a8_proj(xq, xs, prefix, rows_n, in_features, local_out)
            return (y,)

        if op == IR_SWIGLU_MLP:
            mp = str(attrs["prefix"])
            lid = int(attrs.get("layer_id", node.op_id))
            x_t = inps[0]
            rows_n = out.tensors[x_t].shape[0]
            hidden = int(attrs["hidden_size"])
            local_inter = int(
                attrs.get("local_intermediate_size", int(attrs["intermediate_size"]) // spec.tp_size)
            )
            scheme = qctx.resolve_module_scheme(mp)
            if scheme == "bf16":
                fused = qctx.emit_bf16_linear(
                    x_t, f"{mp}.gate_up_proj", rows_n, hidden, 2 * local_inter,
                )
            elif scheme == "w8a8_mxfp8":
                xq, xs = qctx.emit_dyn_mx_quant(x_t, rows_n, hidden, hint=f"l{lid}_mlp_in")
                fused = qctx.emit_mxfp8_proj(
                    xq, xs, f"{mp}.gate_up_proj", rows_n, hidden, 2 * local_inter,
                    trans_b=True, tile_count=24,
                )
            else:
                xq, xs = qctx.emit_dyn_mx_quant(x_t, rows_n, hidden, hint=f"l{lid}_mlp_in")
                fused = qctx.emit_w4a8_proj(
                    xq, xs, f"{mp}.gate_up_proj", rows_n, hidden, 2 * local_inter,
                )
            out.record(f"{mp}.gate_up", fused)
            act = qctx.add_tensor(f"l{lid}_swiglu", (rows_n, local_inter), torch.bfloat16)
            out.add_node(BLADE_SWIGLU, (fused,), (act,), name=f"{mp}.swiglu")
            out.record(f"{mp}.swiglu", act)
            if scheme == "bf16":
                mlp_out = qctx.emit_bf16_linear(
                    act, f"{mp}.down_proj", rows_n, local_inter, hidden,
                )
            elif scheme == "w8a8_mxfp8":
                aq, as_ = qctx.emit_dyn_mx_quant(act, rows_n, local_inter, hint=f"l{lid}_mlp_act")
                mlp_out = qctx.emit_mxfp8_proj(
                    aq, as_, f"{mp}.down_proj", rows_n, local_inter, hidden,
                    trans_b=True, tile_count=32,
                )
            else:
                aq, as_ = qctx.emit_dyn_mx_quant(act, rows_n, local_inter, hint=f"l{lid}_mlp_act")
                mlp_out = qctx.emit_w4a8_proj(
                    aq, as_, f"{mp}.down_proj", rows_n, local_inter, hidden,
                )
            return (mlp_out,)

        if op == IR_ROUTED_MOE:
            return (QuantSpecializationPass._lower_routed_moe(qctx, node, inps[0]),)

        if op == IR_COLLECTIVE:
            kind = attrs["kind"]
            orig_out = qctx.source.tensors[node.outputs[0]]
            if kind == "all_reduce":
                dst = qctx.add_tensor("ar_out", orig_out.shape, orig_out.dtype)
                out.add_node(
                    BLADE_ALLREDUCE, (inps[0],), (dst,), attrs=dict(attrs), name=node.name,
                )
            elif kind == "all_gather":
                dst = qctx.add_tensor("ag_out", orig_out.shape, orig_out.dtype)
                out.add_node(
                    BLADE_ALL_GATHER, (inps[0],), (dst,), attrs=dict(attrs), name=node.name,
                )
            else:
                raise NotImplementedError(f"unsupported Tier-H collective kind: {kind!r}")
            return (dst,)

        if op == IR_ADD:
            src_t = out.tensors[inps[0]]
            dst = qctx.add_tensor("add_out", src_t.shape, src_t.dtype)
            out.add_node(BLADE_ADD, (inps[0], inps[1]), (dst,), name=node.name)
            return (dst,)

        if op == IR_VIEW:
            orig_out = qctx.source.tensors[node.outputs[0]]
            return (qctx.emit_view(inps[0], orig_out.dtype, hint="view"),)

        if op == IR_RESHAPE:
            orig_out = qctx.source.tensors[node.outputs[0]]
            return (qctx.emit_reshape(inps[0], orig_out.shape, hint="reshape"),)

        raise NotImplementedError(
            f"QuantSpecializationPass has no built-in lowerer for op {op!r} "
            f"(register a custom HFArchitectureAdapter hook)"
        )

    @staticmethod
    def _lower_routed_moe(
        qctx: QuantLoweringContext,
        node: IROpNode,
        x_t: str,
    ) -> str:
        attrs = node.attrs
        out = qctx.out
        spec = qctx.source.execution_spec
        tp_size = int(spec.tp_size)
        ep_size = int(attrs.get("ep_size", spec.ep_size))
        ep_rank = int(attrs.get("ep_rank", spec.ep_rank))

        mp = str(attrs["prefix"])
        lid = int(attrs.get("layer_id", node.op_id))
        ep = f"{mp}.experts"
        sp = f"{mp}.shared_experts"
        gp = f"{mp}.gate"

        rows_n = out.tensors[x_t].shape[0]
        hidden = int(attrs["hidden_size"])
        n_routed = int(attrs["n_routed_experts"])
        n_shared = int(attrs.get("n_shared_experts", 0))
        num_experts_per_tok = int(attrs["num_experts_per_tok"])
        routed_scaling_factor = float(attrs.get("routed_scaling_factor", 1.0))
        local_experts = int(attrs.get("local_experts", n_routed // ep_size))
        local_moe_inter = int(
            attrs.get(
                "local_moe_intermediate_size",
                int(attrs["moe_intermediate_size"]) // tp_size,
            )
        )
        shared_width = n_shared * int(attrs["moe_intermediate_size"]) // tp_size

        fuse_gateup_swiglu, fuse_gateup_ub, fuse_down_finalize = _resolve_moe_fusion_flags(
            node, ep_size=ep_size, op_backends=spec.op_backends,
        )
        out.metadata["fuse_gateup_swiglu"] = fuse_gateup_swiglu
        out.metadata["fuse_gateup_ub"] = fuse_gateup_ub
        out.metadata["fuse_down_finalize"] = fuse_down_finalize

        # 1. Router projection + top-k gating
        r_logits = qctx.add_tensor(f"l{lid}_router_logits", (rows_n, n_routed), torch.float32)
        out.add_node(
            BLADE_ROUTER_PROJECTION,
            (x_t, qctx.params[f"{gp}.weight"]),
            (r_logits,),
            name=f"{gp}.proj",
        )
        out.record(f"{gp}.logits", r_logits)

        topk_w = qctx.add_tensor(f"l{lid}_topk_w", (rows_n, num_experts_per_tok), torch.float32)
        expert_ids = qctx.add_tensor(f"l{lid}_expert_ids", (rows_n, num_experts_per_tok), torch.int32)
        out_scores = qctx.add_tensor(f"l{lid}_router_scores", (rows_n, n_routed), torch.float32)
        out.add_node(
            BLADE_MOE_GATING_TOPK,
            (r_logits, qctx.params[f"{gp}.e_score_correction_bias"]),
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

        # 2. Optional shared expert branch
        shared_out: Optional[str] = None
        if n_shared > 0:
            s_scheme = qctx.resolve_module_scheme(sp)
            if s_scheme == "bf16":
                s_fused = qctx.emit_bf16_linear(
                    x_t, f"{sp}.gate_up_proj", rows_n, hidden, 2 * shared_width,
                )
            elif s_scheme == "w8a8_mxfp8":
                sxq, sxs = qctx.emit_dyn_mx_quant(
                    x_t, rows_n, hidden, flatten_2d=True, hint=f"l{lid}_sh_in",
                )
                s_fused = qctx.emit_mxfp8_proj(
                    sxq, sxs, f"{sp}.gate_up_proj", rows_n, hidden, 2 * shared_width,
                    trans_b=True, tile_count=4, pre_flatten_x=False,
                )
            else:
                sxq, sxs = qctx.emit_dyn_mx_quant(
                    x_t, rows_n, hidden, flatten_2d=True, hint=f"l{lid}_sh_in",
                )
                s_fused = qctx.emit_w4a8_proj(
                    sxq, sxs, f"{sp}.gate_up_proj", rows_n, hidden, 2 * shared_width,
                    pre_flatten_x=False,
                )
            out.record(f"{sp}.gate_up", s_fused)

            if s_scheme == "bf16":
                s_act = qctx.add_tensor(f"l{lid}_sh_swiglu", (rows_n, shared_width), torch.bfloat16)
                out.add_node(BLADE_SWIGLU, (s_fused,), (s_act,), name=f"{sp}.swiglu")
                out.record(f"{sp}.swiglu", s_act)
                shared_out = qctx.emit_bf16_linear(
                    s_act, f"{sp}.down_proj", rows_n, shared_width, hidden,
                )
            else:
                sq_y = qctx.add_tensor(
                    f"l{lid}_sh_q_y", (rows_n, shared_width), torch.float8_e4m3fn,
                )
                sq_s = qctx.add_tensor(
                    f"l{lid}_sh_q_s", (rows_n, shared_width // 64, 2), torch.uint8,
                )
                sq_o = qctx.add_tensor(
                    f"l{lid}_sh_q_o", (rows_n, shared_width), torch.bfloat16,
                )
                sq_r = qctx.add_tensor(f"l{lid}_sh_q_r", (1,), torch.int64)
                out.add_node(
                    BLADE_SWIGLU_GROUP_QUANT,
                    (s_fused,),
                    (sq_y, sq_s, sq_o, sq_r),
                    name=f"{sp}.swiglu_group_quant",
                )
                out.record(f"{sp}.swiglu", sq_o)
                if s_scheme == "w8a8_mxfp8":
                    shared_out = qctx.emit_mxfp8_proj(
                        sq_y, sq_s, f"{sp}.down_proj", rows_n, shared_width, hidden,
                        trans_b=True, tile_count=32,
                    )
                else:
                    shared_out = qctx.emit_w4a8_proj(
                        sq_y, sq_s, f"{sp}.down_proj", rows_n, shared_width, hidden,
                    )
            out.record(f"{sp}.output", shared_out)

        # 3. Routed experts branch (supports concrete and symbolic token dimensions)
        total_routed = rows_n * num_experts_per_tok
        aligned = align_up(total_routed, 8)
        order_t = qctx.add_tensor(f"l{lid}_order", (2 * aligned + 512,), torch.int32)
        inv_t = qctx.add_tensor(f"l{lid}_inv", (total_routed,), torch.int32)
        cum_t = qctx.add_tensor(f"l{lid}_cum", (n_routed,), torch.int64)
        act_t = qctx.add_tensor(f"l{lid}_act", (n_routed + 1,), torch.int32)
        exp_buf = qctx.add_tensor(f"l{lid}_exp_buf", (total_routed, hidden), torch.float8_e4m3fn)
        scl_buf = qctx.add_tensor(
            f"l{lid}_scl_buf", (total_routed, hidden // 64, 2), torch.uint8,
        )
        out.add_node(
            BLADE_MOE_SORT_EXPERTIDX_AND_TOKEN_COUNT,
            (x_t, expert_ids),
            (order_t, inv_t, cum_t, act_t, exp_buf, scl_buf),
            attrs={"num_experts": n_routed},
            name=f"{ep}.sort_count",
        )
        exp_x = qctx.add_tensor(f"l{lid}_exp_x", (total_routed, hidden), torch.float8_e4m3fn)
        exp_s = qctx.add_tensor(f"l{lid}_exp_s", (total_routed, hidden // 64, 2), torch.uint8)
        routing_node = out.add_node(
            BLADE_MOE_INIT_ROUTING_V3,
            (x_t, expert_ids, inv_t, order_t, exp_buf, scl_buf),
            (exp_x, exp_s),
            attrs={"num_experts": n_routed},
            name=f"{ep}.init_routing",
        )
        routing_op_id = routing_node.op_id

        row_idx = qctx.add_tensor(f"l{lid}_row_idx", (total_routed,), torch.int32)
        out.add_node(BLADE_ABS, (inv_t,), (row_idx,), name=f"{ep}.abs_row_idx")
        out.record(f"{ep}.counts", cum_t)
        out.record(f"{ep}.row_indices", row_idx)

        group_list_t = cum_t
        active_t = act_t
        depend_t = act_t
        cur_x = exp_x
        cur_s = exp_s
        cur_rows = total_routed
        ep_matrix: Optional[str] = None
        ep_comm: Optional[str] = None

        if ep_size > 1:
            ep_rows = total_routed * ep_size
            aligned_x = align_up(total_routed * hidden, 64)
            scale_bytes = total_routed * (hidden // 64) * 2
            combine_bytes = total_routed * hidden * 2
            comm_bytes = 2048 + aligned_x + sym_max(scale_bytes, combine_bytes)

            ep_matrix = qctx.add_tensor(f"l{lid}_ep_mat", (n_routed, ep_size), torch.int64)
            ep_comm = qctx.add_tensor(
                f"l{lid}_ep_comm",
                (comm_bytes,),
                torch.uint8,
                role="comm",
                no_reuse=True,
                comm_pool="shmem_recyclable",
            )
            recv_x_buf = qctx.add_tensor(f"l{lid}_rx_buf", (ep_rows, hidden), torch.float8_e4m3fn)
            recv_s_buf = qctx.add_tensor(
                f"l{lid}_rs_buf", (ep_rows, hidden // 64, 2), torch.float8_e8m0fnu,
            )
            lcs_buf = qctx.add_tensor(f"l{lid}_lcs_buf", (local_experts,), torch.int64)
            lact_buf = qctx.add_tensor(f"l{lid}_lact_buf", (local_experts + 1,), torch.int32)
            out.add_node(
                BLADE_MOE_METADATA_EXCHANGE,
                (cum_t,),
                (ep_matrix, ep_comm, recv_x_buf, recv_s_buf, lcs_buf, lact_buf),
                attrs={
                    "rank": ep_rank,
                    "rank_size": ep_size,
                    "global_expert_num": n_routed,
                    "total_routed_rows": total_routed,
                    "hidden_size": hidden,
                    "comm_name": f"{ep}.ep_comm",
                },
                name=f"{ep}.metadata_exchange",
            )
            recv_x = qctx.add_tensor(f"l{lid}_recv_x", (ep_rows, hidden), torch.float8_e4m3fn)
            recv_s = qctx.add_tensor(
                f"l{lid}_recv_s", (ep_rows, hidden // 64, 2), torch.float8_e8m0fnu,
            )
            local_cs = qctx.add_tensor(f"l{lid}_local_cs", (local_experts,), torch.int64)
            local_act = qctx.add_tensor(f"l{lid}_local_act", (local_experts + 1,), torch.int32)
            out.add_node(
                BLADE_MOE_DISPATCH,
                (exp_x, exp_s, ep_matrix, ep_comm, recv_x_buf, recv_s_buf, lcs_buf, lact_buf),
                (recv_x, recv_s, local_cs, local_act),
                attrs={
                    "rank": ep_rank,
                    "rank_size": ep_size,
                    "global_expert_num": n_routed,
                },
                name=f"{ep}.dispatch",
            )
            cur_x, cur_s = recv_x, recv_s
            group_list_t, active_t, depend_t = local_cs, local_act, local_cs
            cur_rows = ep_rows
            out.record(f"{ep}.global_cumsum", cum_t)
            out.record(f"{ep}.ep_cumsum_matrix", ep_matrix)

        if fuse_gateup_ub:
            gu = qctx.add_tensor(f"l{lid}_gu", (cur_rows, 2 * local_moe_inter), torch.bfloat16)
            gq_y = qctx.add_tensor(f"l{lid}_gq_y", (cur_rows, local_moe_inter), torch.float8_e4m3fn)
            gq_s = qctx.add_tensor(
                f"l{lid}_gq_s", (cur_rows, local_moe_inter // 64, 2), torch.uint8,
            )
            gq_o = qctx.add_tensor(f"l{lid}_gq_o", (cur_rows, local_moe_inter), torch.bfloat16)
            gq_r = qctx.add_tensor(f"l{lid}_gq_r", (local_experts,), torch.int64)
            up_node = out.add_node(
                BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_UB,
                (
                    cur_x,
                    qctx.params[f"{ep}.up_proj.weight"],
                    group_list_t,
                    cur_s,
                    qctx.params[f"{ep}.up_proj.weight_scale"],
                    active_t,
                    depend_t,
                ),
                (gu, gq_y, gq_s, gq_o, gq_r),
                name=f"{ep}.gateup_swiglu_ub",
            )
            up_op_id = up_node.op_id
        elif fuse_gateup_swiglu:
            gu = qctx.add_tensor(f"l{lid}_gu", (cur_rows, 2 * local_moe_inter), torch.bfloat16)
            gq_y = qctx.add_tensor(f"l{lid}_gq_y", (cur_rows, local_moe_inter), torch.float8_e4m3fn)
            gq_s = qctx.add_tensor(
                f"l{lid}_gq_s", (cur_rows, (local_moe_inter + 63) // 64, 2), torch.uint8,
            )
            gq_o = qctx.add_tensor(f"l{lid}_gq_o", (cur_rows, local_moe_inter), torch.bfloat16)
            gq_r = qctx.add_tensor(f"l{lid}_gq_r", (local_experts,), torch.int64)
            up_node = out.add_node(
                BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_QUANT,
                (
                    cur_x,
                    qctx.params[f"{ep}.up_proj.weight"],
                    group_list_t,
                    cur_s,
                    qctx.params[f"{ep}.up_proj.weight_scale"],
                    active_t,
                    depend_t,
                ),
                (gu, gq_y, gq_s, gq_o, gq_r),
                name=f"{ep}.gateup_swiglu_quant",
            )
            up_op_id = up_node.op_id
        else:
            gu = qctx.add_tensor(f"l{lid}_gu", (cur_rows, 2 * local_moe_inter), torch.bfloat16)
            up_r = qctx.add_tensor(f"l{lid}_up_r", (local_experts,), torch.int64)
            up_node = out.add_node(
                BLADE_GROUPED_MATMUL_W4A8,
                (
                    cur_x,
                    qctx.params[f"{ep}.up_proj.weight"],
                    group_list_t,
                    cur_s,
                    qctx.params[f"{ep}.up_proj.weight_scale"],
                    active_t,
                    depend_t,
                ),
                (gu, up_r),
                name=f"{ep}.up_proj",
            )
            up_op_id = up_node.op_id
            gq_y = qctx.add_tensor(f"l{lid}_gq_y", (cur_rows, local_moe_inter), torch.float8_e4m3fn)
            gq_s = qctx.add_tensor(
                f"l{lid}_gq_s", (cur_rows, local_moe_inter // 64, 2), torch.uint8,
            )
            gq_o = qctx.add_tensor(f"l{lid}_gq_o", (cur_rows, local_moe_inter), torch.bfloat16)
            gq_r = qctx.add_tensor(f"l{lid}_gq_r", (local_experts,), torch.int64)
            out.add_node(
                BLADE_SWIGLU_GROUP_QUANT,
                (gu, group_list_t, up_r),
                (gq_y, gq_s, gq_o, gq_r),
                attrs={"lanes": sym_min(cur_rows, local_experts, 32)},
                name=f"{ep}.swiglu_group_quant",
            )

        out.record(f"{ep}.gate_up", gu)
        out.record(f"{ep}.swiglu", gq_o)

        if fuse_down_finalize:
            down_t = qctx.add_tensor(f"l{lid}_down", (cur_rows, hidden), torch.bfloat16)
            moe_out = qctx.add_tensor(f"l{lid}_moe_out", (rows_n, hidden), torch.bfloat16)
            fin_inputs: list[str] = [
                gq_y,
                qctx.params[f"{ep}.down_proj.weight"],
                group_list_t,
                gq_s,
                qctx.params[f"{ep}.down_proj.weight_scale"],
                active_t,
                gq_r,
                row_idx,
                expert_ids,
                topk_w,
            ]
            if shared_out is not None:
                fin_inputs.append(shared_out)
            out.add_node(
                BLADE_GROUPED_MATMUL_FINALIZE_UB,
                fin_inputs,
                (down_t, moe_out),
                attrs={"routed_scale": routed_scaling_factor},
                name=f"{ep}.down_finalize_ub",
            )
            out.record(f"{ep}.down", down_t)
            out.record(f"{ep}.output", moe_out)
            return moe_out

        down_t = qctx.add_tensor(f"l{lid}_down", (cur_rows, hidden), torch.bfloat16)
        down_r = qctx.add_tensor(f"l{lid}_down_r", (local_experts,), torch.int64)
        down_node = out.add_node(
            BLADE_GROUPED_MATMUL_W4A8,
            (
                gq_y,
                qctx.params[f"{ep}.down_proj.weight"],
                group_list_t,
                gq_s,
                qctx.params[f"{ep}.down_proj.weight_scale"],
                active_t,
                gq_r,
            ),
            (down_t, down_r),
            name=f"{ep}.down_proj",
        )
        if ep_size > 1:
            assert ep_matrix is not None and ep_comm is not None
            comb_t = qctx.add_tensor(f"l{lid}_comb", (total_routed, hidden), torch.bfloat16)
            out.add_node(
                BLADE_MOE_COMBINE,
                (down_t, ep_matrix, ep_comm),
                (comb_t,),
                attrs={
                    "rank": ep_rank,
                    "rank_size": ep_size,
                    "global_expert_num": n_routed,
                },
                name=f"{ep}.combine",
            )
            out.record(f"{ep}.combine", comb_t)
            down_t = comb_t
        elif not fuse_gateup_ub:
            out.inactive_expert_groups.append((routing_op_id, up_op_id, down_node.op_id))
        out.record(f"{ep}.down", down_t)

        moe_out = qctx.add_tensor(f"l{lid}_moe_out", (rows_n, hidden), torch.bfloat16)
        fin_inputs = [down_t, row_idx, expert_ids, topk_w]
        if shared_out is not None:
            fin_inputs.append(shared_out)
        out.add_node(
            BLADE_MOE_FINALIZE_ROUTING_V2,
            fin_inputs,
            (moe_out,),
            attrs={"moe_scale": routed_scaling_factor},
            name=f"{ep}.finalize_routing",
        )
        out.record(f"{ep}.output", moe_out)
        return moe_out


__all__ = ["QuantSpecializationPass"]
