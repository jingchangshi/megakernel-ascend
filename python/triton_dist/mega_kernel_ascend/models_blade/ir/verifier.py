# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Structural, SSA, shape/dtype, view, and state-level verifier for StageGraphIR."""
from __future__ import annotations

import torch

from .graph import StageGraphIR
from .ops import (
    ALL_IR_OPS,
    COLLECTIVE_KINDS,
    INPLACE_BUFFER_OPS,
    IR_COLLECTIVE,
    IR_RESHAPE,
    IR_VIEW,
    TIER_H_COMPUTE_OPS,
)
from .symbolic import SymExpr, sym_equal
from .types import (
    VALID_QUANT_STATES,
    VALID_SHARDING_STATES,
    VALID_STAGES,
    VALID_TENSOR_ROLES,
)


class IRVerificationError(ValueError):
    """Raised when a StageGraphIR violates structural or SSA invariants."""


class IRVerifier:
    """Stateless verifier run before and after every StageGraphIR pass."""

    @classmethod
    def verify(cls, graph: StageGraphIR) -> None:
        if not isinstance(graph, StageGraphIR):
            raise IRVerificationError(f"expected StageGraphIR, got {type(graph).__name__}")
        if graph.stage not in VALID_STAGES:
            raise IRVerificationError(f"invalid stage: {graph.stage!r}")
        if graph.sharding_state not in VALID_SHARDING_STATES:
            raise IRVerificationError(f"invalid sharding_state: {graph.sharding_state!r}")
        if graph.quant_state not in VALID_QUANT_STATES:
            raise IRVerificationError(f"invalid quant_state: {graph.quant_state!r}")
        if not isinstance(graph.model_type, str) or not graph.model_type:
            raise IRVerificationError("model_type must be a non-empty string")
        if graph.quant_state == "quantized_abi" and graph.sharding_state != "rank_local":
            raise IRVerificationError(
                "quantized_abi requires sharding_state == 'rank_local'"
            )

        cls._verify_tensors(graph)
        cls._verify_ports_and_records(graph)
        cls._verify_ssa_and_nodes(graph)
        cls._verify_inactive_expert_groups(graph)

    @staticmethod
    def _verify_tensors(graph: StageGraphIR) -> None:
        for key, tensor in graph.tensors.items():
            if tensor.name != key:
                raise IRVerificationError(
                    f"tensor map key {key!r} does not match tensor.name {tensor.name!r}"
                )
            if tensor.role not in VALID_TENSOR_ROLES:
                raise IRVerificationError(f"tensor {key!r} has invalid role {tensor.role!r}")
            if not isinstance(tensor.dtype, torch.dtype):
                raise IRVerificationError(f"tensor {key!r} has non-torch dtype {tensor.dtype!r}")
            if any(
                (not isinstance(d, (int, SymExpr)))
                or isinstance(d, bool)
                or (isinstance(d, int) and d < 0)
                for d in tensor.shape
            ):
                raise IRVerificationError(f"tensor {key!r} has invalid shape {tensor.shape!r}")
            if tensor.role == "parameter":
                if tensor.param_spec is None:
                    raise IRVerificationError(f"parameter tensor {key!r} lacks param_spec")
                spec = tensor.param_spec
                if (tuple(spec.shape) != tensor.shape
                        or spec.dtype != tensor.dtype
                        or spec.layout != tensor.layout):
                    raise IRVerificationError(
                        f"parameter tensor {key!r} disagrees with its ParameterSpec"
                    )
            if tensor.view_source is not None:
                if tensor.view_source not in graph.tensors:
                    raise IRVerificationError(
                        f"view tensor {key!r} references missing source {tensor.view_source!r}"
                    )
                src = graph.tensors[tensor.view_source]
                if not sym_equal(src.nbytes, tensor.nbytes):
                    raise IRVerificationError(
                        f"view tensor {key!r} breaks byte conservation: "
                        f"{tensor.nbytes} != {src.nbytes}"
                    )

    @staticmethod
    def _verify_ports_and_records(graph: StageGraphIR) -> None:
        for port, tname in graph.inputs.items():
            if tname not in graph.tensors:
                raise IRVerificationError(f"input port {port!r} references missing tensor {tname!r}")
            if graph.tensors[tname].role != "input":
                raise IRVerificationError(
                    f"input port {port!r} tensor {tname!r} must have role='input'"
                )
        for out_name, tname in graph.outputs.items():
            if tname not in graph.tensors:
                raise IRVerificationError(f"output {out_name!r} references missing tensor {tname!r}")
        if graph.nodes and not graph.outputs:
            raise IRVerificationError("non-empty StageGraphIR must declare at least one output")
        for rec_name, tname in graph.records.items():
            if tname not in graph.tensors:
                raise IRVerificationError(f"record {rec_name!r} references missing tensor {tname!r}")
        seen_init = set()
        for tname in graph.param_init_order:
            if tname not in graph.tensors:
                raise IRVerificationError(f"param_init_order references missing tensor {tname!r}")
            if tname in seen_init:
                raise IRVerificationError(f"duplicate tensor {tname!r} in param_init_order")
            seen_init.add(tname)

    @staticmethod
    def _verify_ssa_and_nodes(graph: StageGraphIR) -> None:
        predefined_roles = frozenset({"input", "parameter", "constant"})
        defined = {
            name for name, tensor in graph.tensors.items()
            if tensor.role in predefined_roles
        }

        for expected_id, node in enumerate(graph.nodes):
            if node.op_id != expected_id:
                raise IRVerificationError(
                    f"node {node.name!r} has op_id={node.op_id}, expected {expected_id}"
                )
            if node.op not in ALL_IR_OPS:
                raise IRVerificationError(f"unknown IR op: {node.op!r}")
            if graph.quant_state == "quantized_abi" and node.op in TIER_H_COMPUTE_OPS:
                raise IRVerificationError(
                    f"quantized_abi graph still contains unlowered Tier-H op {node.op!r} at op_id={node.op_id}"
                )
            if node.op == IR_COLLECTIVE:
                kind = node.attrs.get("kind")
                if kind not in COLLECTIVE_KINDS:
                    raise IRVerificationError(
                        f"ir.collective at op_id={node.op_id} has invalid kind {kind!r}"
                    )

            for inp in node.inputs:
                if inp not in graph.tensors:
                    raise IRVerificationError(
                        f"node {node.op_id} ({node.op}) reads undeclared tensor {inp!r}"
                    )
                if inp not in defined:
                    raise IRVerificationError(
                        f"SSA violation: node {node.op_id} ({node.op}) uses {inp!r} before definition"
                    )

            if node.op in (IR_VIEW, IR_RESHAPE):
                if len(node.inputs) != 1 or len(node.outputs) != 1:
                    raise IRVerificationError(f"{node.op} requires 1 input and 1 output")
                src = graph.tensors[node.inputs[0]]
                dst = graph.tensors[node.outputs[0]]
                if not sym_equal(src.nbytes, dst.nbytes):
                    raise IRVerificationError(
                        f"{node.op} at op_id={node.op_id} violates byte conservation: "
                        f"{src.nbytes} != {dst.nbytes}"
                    )
                if node.op == IR_RESHAPE and (
                    src.dtype != dst.dtype or not sym_equal(src.numel, dst.numel)
                ):
                    raise IRVerificationError(
                        f"ir.reshape at op_id={node.op_id} must preserve dtype and numel"
                    )

            for out in node.outputs:
                if out not in graph.tensors:
                    raise IRVerificationError(
                        f"node {node.op_id} ({node.op}) writes undeclared tensor {out!r}"
                    )
                if out in defined and node.op not in INPLACE_BUFFER_OPS:
                    raise IRVerificationError(
                        f"SSA violation: tensor {out!r} redefined by node {node.op_id} ({node.op})"
                    )
                defined.add(out)

        for out_name, tname in graph.outputs.items():
            if tname not in defined:
                raise IRVerificationError(
                    f"output {out_name!r} tensor {tname!r} is never defined"
                )
        for rec_name, tname in graph.records.items():
            if tname not in defined:
                raise IRVerificationError(
                    f"record {rec_name!r} tensor {tname!r} is never defined"
                )

    @staticmethod
    def _verify_inactive_expert_groups(graph: StageGraphIR) -> None:
        n = len(graph.nodes)
        for group in graph.inactive_expert_groups:
            if len(group) != 3:
                raise IRVerificationError(f"inactive_expert_group must be a 3-tuple: {group!r}")
            producer, up, down = group
            if not (0 <= producer < up < down < n):
                raise IRVerificationError(
                    f"invalid inactive_expert_group node bounds: {group!r} for {n} nodes"
                )


__all__ = ["IRVerificationError", "IRVerifier"]
