# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Core value types for two-tier SSA StageGraphIR."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Optional

import torch

from ..tensor_meta import ParameterSpec, _dtype_size
from .symbolic import DimLike, is_symbolic_dim, sym_product

StageKind = Literal["prefill", "decode"]
ShardingState = Literal["unsharded", "rank_local"]
QuantState = Literal["logical_fp", "quantized_abi"]
TensorRole = Literal[
    "input",
    "parameter",
    "constant",
    "activation",
    "view",
    "workspace",
    "comm",
]

VALID_STAGES = frozenset({"prefill", "decode"})
VALID_SHARDING_STATES = frozenset({"unsharded", "rank_local"})
VALID_QUANT_STATES = frozenset({"logical_fp", "quantized_abi"})
VALID_TENSOR_ROLES = frozenset({
    "input",
    "parameter",
    "constant",
    "activation",
    "view",
    "workspace",
    "comm",
})


@dataclass(frozen=True)
class ExecutionSpec:
    """Target execution topology, hardware profile, and runtime policy."""

    tp_size: int = 1
    tp_rank: int = 0
    ep_size: int = 1
    ep_rank: int = 0
    hardware: str = "950"
    prune: bool = True
    op_backends: Optional[Mapping[str, str]] = None
    runtime_plan: Any = None
    disable_communication: bool = False

    def __post_init__(self) -> None:
        if self.tp_size < 1 or not 0 <= self.tp_rank < self.tp_size:
            raise ValueError(
                f"invalid TP spec: tp_size={self.tp_size}, tp_rank={self.tp_rank}"
            )
        if self.ep_size < 1 or not 0 <= self.ep_rank < self.ep_size:
            raise ValueError(
                f"invalid EP spec: ep_size={self.ep_size}, ep_rank={self.ep_rank}"
            )
        if self.ep_size > 1 and self.tp_size > 1:
            raise NotImplementedError("EP expert parallelism currently requires TP1")
        if self.ep_size > 1 and self.disable_communication:
            raise ValueError("disable_communication is only supported for TP simulation")

    @property
    def effective_tp_size(self) -> int:
        return 1 if self.disable_communication else self.tp_size


@dataclass(frozen=True)
class IRTensor:
    """Immutable SSA tensor value descriptor in StageGraphIR."""

    name: str
    shape: tuple[DimLike, ...]
    dtype: torch.dtype
    role: TensorRole = "activation"
    layout: str = "plain"
    param_spec: Optional[ParameterSpec] = None
    view_source: Optional[str] = None
    view_kind: Optional[str] = None
    init_value: Any = None
    no_reuse: bool = False
    init_phase: bool = False
    comm_pool: Optional[str] = None

    @property
    def is_symbolic(self) -> bool:
        return any(is_symbolic_dim(d) for d in self.shape) or is_symbolic_dim(self.init_value)

    @property
    def numel(self) -> DimLike:
        return sym_product(self.shape)

    @property
    def nbytes(self) -> DimLike:
        return self.numel * _dtype_size(self.dtype)


@dataclass(frozen=True)
class IROpNode:
    """Single SSA operation node in topological execution order."""

    op_id: int
    op: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attrs: dict[str, Any] = field(default_factory=dict)
    name: str = ""
    provider: Optional[str] = None
    fusion_mode: Optional[str] = None


__all__ = [
    "StageKind",
    "ShardingState",
    "QuantState",
    "TensorRole",
    "VALID_STAGES",
    "VALID_SHARDING_STATES",
    "VALID_QUANT_STATES",
    "VALID_TENSOR_ROLES",
    "ExecutionSpec",
    "IRTensor",
    "IROpNode",
]
