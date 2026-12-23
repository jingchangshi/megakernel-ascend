# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Pure functional SSA graph container for staged model compilation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import torch

from ..tensor_meta import ParameterSpec
from .types import (
    ExecutionSpec,
    IROpNode,
    IRTensor,
    QuantState,
    ShardingState,
    StageKind,
    TensorRole,
)


@dataclass
class StageGraphIR:
    """Staged SSA graph carrying Tier-H or Tier-L operations and metadata."""

    stage: StageKind
    model_type: str
    sharding_state: ShardingState = "unsharded"
    quant_state: QuantState = "logical_fp"
    execution_spec: ExecutionSpec = field(default_factory=ExecutionSpec)
    inputs: dict[str, str] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    records: dict[str, str] = field(default_factory=dict)
    tensors: dict[str, IRTensor] = field(default_factory=dict)
    nodes: list[IROpNode] = field(default_factory=list)
    param_init_order: list[str] = field(default_factory=list)
    inactive_expert_groups: list[tuple[int, int, int]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    _name_counter: int = field(default=0, repr=False, compare=False)

    def fresh_name(self, prefix: str = "t") -> str:
        """Return a unique SSA tensor identifier within this graph."""
        while True:
            candidate = f"{prefix}_{self._name_counter}"
            self._name_counter += 1
            if candidate not in self.tensors:
                return candidate

    def add_tensor(
        self,
        name: str,
        shape: Sequence[int],
        dtype: torch.dtype,
        *,
        role: TensorRole = "activation",
        layout: str = "plain",
        param_spec: Optional[ParameterSpec] = None,
        view_source: Optional[str] = None,
        view_kind: Optional[str] = None,
        init_value: Any = None,
        no_reuse: bool = False,
        init_phase: bool = False,
        comm_pool: Optional[str] = None,
    ) -> IRTensor:
        if name in self.tensors:
            raise ValueError(f"duplicate IR tensor name: {name!r}")
        tensor = IRTensor(
            name=name,
            shape=tuple(int(d) for d in shape),
            dtype=dtype,
            role=role,
            layout=layout,
            param_spec=param_spec,
            view_source=view_source,
            view_kind=view_kind,
            init_value=init_value,
            no_reuse=bool(no_reuse),
            init_phase=bool(init_phase),
            comm_pool=comm_pool,
        )
        self.tensors[name] = tensor
        if init_phase and name not in self.param_init_order:
            self.param_init_order.append(name)
        return tensor

    def add_input(
        self,
        port_name: str,
        shape: Sequence[int],
        dtype: torch.dtype,
        *,
        tensor_name: Optional[str] = None,
        init_value: Any = None,
        no_reuse: bool = False,
    ) -> IRTensor:
        tname = tensor_name or port_name
        tensor = self.add_tensor(
            tname,
            shape,
            dtype,
            role="input",
            init_value=init_value,
            no_reuse=no_reuse,
        )
        self.inputs[port_name] = tname
        return tensor

    def add_parameter(
        self,
        spec: ParameterSpec,
        *,
        tensor_name: Optional[str] = None,
    ) -> IRTensor:
        tname = tensor_name or f"param:{spec.name}"
        if tname in self.tensors:
            existing = self.tensors[tname]
            if existing.param_spec != spec:
                raise ValueError(f"inconsistent parameter declaration: {spec.name}")
            return existing
        return self.add_tensor(
            tname,
            spec.shape,
            spec.dtype,
            role="parameter",
            layout=spec.layout,
            param_spec=spec,
            init_phase=True,
        )

    def add_node(
        self,
        op: str,
        inputs: Sequence[str],
        outputs: Sequence[str],
        *,
        attrs: Optional[dict[str, Any]] = None,
        name: str = "",
        provider: Optional[str] = None,
        fusion_mode: Optional[str] = None,
    ) -> IROpNode:
        op_id = len(self.nodes)
        node = IROpNode(
            op_id=op_id,
            op=op,
            inputs=tuple(inputs),
            outputs=tuple(outputs),
            attrs=dict(attrs or {}),
            name=name or f"{op}_{op_id}",
            provider=provider,
            fusion_mode=fusion_mode,
        )
        self.nodes.append(node)
        return node

    def record(self, boundary_name: str, tensor_name: str) -> str:
        """Attach a semantic diagnostic boundary name to an SSA tensor."""
        if tensor_name not in self.tensors:
            raise KeyError(f"cannot record unknown IR tensor: {tensor_name!r}")
        self.records[boundary_name] = tensor_name
        return tensor_name

    def mark_output(self, output_name: str, tensor_name: str) -> str:
        """Register an explicit Live-Out graph boundary."""
        if tensor_name not in self.tensors:
            raise KeyError(f"cannot mark unknown IR tensor as output: {tensor_name!r}")
        self.outputs[output_name] = tensor_name
        return tensor_name

    def clone_empty(
        self,
        *,
        sharding_state: Optional[ShardingState] = None,
        quant_state: Optional[QuantState] = None,
        execution_spec: Optional[ExecutionSpec] = None,
    ) -> "StageGraphIR":
        """Create a fresh graph shell preserving stage, model_type, and metadata."""
        return StageGraphIR(
            stage=self.stage,
            model_type=self.model_type,
            sharding_state=sharding_state or self.sharding_state,
            quant_state=quant_state or self.quant_state,
            execution_spec=execution_spec or self.execution_spec,
            metadata=dict(self.metadata),
        )


__all__ = ["StageGraphIR"]
