# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Static provider selection and MoE fusion-mode annotation pass."""
from __future__ import annotations

from dataclasses import replace

from ..ir.graph import StageGraphIR
from ..ir.ops import (
    BLADE_GROUPED_MATMUL_FINALIZE_UB,
    BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_QUANT,
    BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_UB,
    BLADE_GROUPED_MATMUL_W4A8,
    BLADE_MOE_INIT_ROUTING_V3,
    TIER_L_TO_PROVIDER_OP,
    VIEW_OPS,
)
from ..ir.verifier import IRVerifier
from ..providers.contracts import ASCENDC_DEBUG_BACKENDS, MOE_UB_COMPONENTS
from ..providers.routed_builder import ASCENDC_MOE_UB, RuntimeProviderBuilder


class ProviderSelectionPass:
    """Annotate every Tier-L node with its static provider and fusion mode."""

    name = "provider_selection"

    def run(self, graph: StageGraphIR) -> StageGraphIR:
        IRVerifier.verify(graph)
        if graph.quant_state != "quantized_abi":
            raise ValueError(
                "ProviderSelectionPass requires quant_state == 'quantized_abi'; "
                "run QuantSpecializationPass first"
            )

        policy = dict(ASCENDC_DEBUG_BACKENDS)
        requested_backends = graph.execution_spec.op_backends
        if requested_backends:
            policy.update(requested_backends)
        unknown = set(policy) - set(ASCENDC_DEBUG_BACKENDS)
        if unknown:
            raise ValueError(f"unknown model operators in op_backends: {sorted(unknown)}")
        invalid = set(policy.values()) - {"ascendc", "td", "auto"}
        if invalid:
            raise ValueError(f"invalid provider names in op_backends: {sorted(invalid)}")

        def resolve_provider(op_key: str) -> str:
            val = policy.get(op_key, "ascendc")
            if op_key in ASCENDC_MOE_UB:
                return "ascendc"
            if val == "auto":
                return "td" if op_key in RuntimeProviderBuilder.TD_ADAPTERS else "ascendc"
            return val

        new_nodes = []
        has_ub_moe = False
        for node in graph.nodes:
            if node.op in VIEW_OPS:
                new_nodes.append(replace(node, provider="view", fusion_mode="zero_copy"))
                continue
            op_key = TIER_L_TO_PROVIDER_OP.get(node.op)
            provider = resolve_provider(op_key) if op_key is not None else "ascendc"
            fusion_mode = node.fusion_mode
            if node.op == BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_UB:
                fusion_mode = "moe_ub_gateup"
                has_ub_moe = True
            elif node.op == BLADE_GROUPED_MATMUL_FINALIZE_UB:
                fusion_mode = "moe_ub_finalize"
                has_ub_moe = True
            elif node.op == BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_QUANT:
                fusion_mode = "moe_fused_gateup_swiglu"
            elif node.op == BLADE_GROUPED_MATMUL_W4A8:
                fusion_mode = fusion_mode or "moe_grouped_w4a8"
            new_nodes.append(replace(node, provider=provider, fusion_mode=fusion_mode))

        # Validate inactive_expert_groups against the annotated nodes.
        validated_groups: list[tuple[int, int, int]] = []
        if not has_ub_moe:
            for producer, up, down in graph.inactive_expert_groups:
                if (new_nodes[producer].op == BLADE_MOE_INIT_ROUTING_V3
                        and new_nodes[down].op == BLADE_GROUPED_MATMUL_W4A8):
                    validated_groups.append((producer, up, down))

        out = graph.clone_empty()
        out.inputs = dict(graph.inputs)
        out.outputs = dict(graph.outputs)
        out.records = dict(graph.records)
        out.tensors = dict(graph.tensors)
        out.nodes = new_nodes
        out.param_init_order = list(graph.param_init_order)
        out.inactive_expert_groups = validated_groups
        out.metadata["provider_policy"] = policy
        out.metadata["moe_ub_active"] = has_ub_moe
        out.metadata["moe_ub_components"] = {
            k: all(resolve_provider(c) == "ascendc" for c in comps)
            for k, comps in MOE_UB_COMPONENTS.items()
        }
        IRVerifier.verify(out)
        return out


__all__ = ["ProviderSelectionPass"]
