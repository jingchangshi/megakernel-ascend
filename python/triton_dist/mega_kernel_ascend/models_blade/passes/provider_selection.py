# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Static provider selection and MoE fusion-mode annotation pass."""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping, Optional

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


def normalize_op_backends(
    op_backends: Optional[Mapping[str, str]],
) -> dict[str, str]:
    """Expand optional '*' wildcard and validate provider policy against contracts."""
    if not op_backends:
        return {}
    expanded: dict[str, str] = {}
    wildcard = op_backends.get("*")
    if wildcard is not None:
        if wildcard not in {"ascendc", "td", "auto"}:
            raise ValueError(f"invalid wildcard provider: {wildcard!r}")
        for op_name in ASCENDC_DEBUG_BACKENDS:
            expanded[op_name] = wildcard
    for op_name, val in op_backends.items():
        if op_name == "*":
            continue
        expanded[op_name] = val
    unknown = set(expanded) - set(ASCENDC_DEBUG_BACKENDS)
    if unknown:
        raise ValueError(f"unknown model operators in op_backends: {sorted(unknown)}")
    invalid = set(expanded.values()) - {"ascendc", "td", "auto"}
    if invalid:
        raise ValueError(f"invalid provider names in op_backends: {sorted(invalid)}")
    return expanded


def resolve_provider_policy(
    op_backends: Optional[Mapping[str, str]],
) -> tuple[dict[str, str], frozenset[str]]:
    """Return full op->provider map and explicitly selected UB op keys."""
    expanded = normalize_op_backends(op_backends)
    policy = dict(ASCENDC_DEBUG_BACKENDS)
    policy.update(expanded)
    explicit_ub = frozenset(MOE_UB_COMPONENTS.keys() & expanded.keys())
    return policy, explicit_ub


def resolve_op_provider(policy: Mapping[str, str], op_key: str) -> str:
    val = policy.get(op_key, "ascendc")
    if op_key in ASCENDC_MOE_UB:
        return "ascendc"
    if val == "auto":
        return "td" if op_key in RuntimeProviderBuilder.TD_ADAPTERS else "ascendc"
    return val


def use_moe_ub_for_policy(
    op_backends: Optional[Mapping[str, str]],
    ub_op: str,
) -> bool:
    """Mirror RuntimeProviderBuilder.use_moe_ub statically from ExecutionSpec."""
    policy, explicit_ub = resolve_provider_policy(op_backends)
    return ub_op in explicit_ub or all(
        resolve_op_provider(policy, name) == "ascendc"
        for name in MOE_UB_COMPONENTS[ub_op]
    )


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

        policy, _ = resolve_provider_policy(graph.execution_spec.op_backends)

        def resolve_provider(op_key: str) -> str:
            return resolve_op_provider(policy, op_key)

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


__all__ = [
    "ProviderSelectionPass",
    "normalize_op_backends",
    "resolve_provider_policy",
    "resolve_op_provider",
    "use_moe_ub_for_policy",
]
