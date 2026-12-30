# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L2 planning contracts: CompileRequest, TaskNode, MemoryPlan, GraphCostReport, ExecutionPlan."""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Mapping, Optional

from ..ir.types import Program
from ..operators.contracts import DeviceArtifact, VariantSolution
from ..scheduling.contracts import LaunchSpec, ScheduleDraft
from ..target.spec import MemoryPool, TargetSpec

_SCALAR_TYPES = (bool, int, float, str, bytes)


def _freeze_scalar_mapping(raw: Mapping[str, Any], *, ctx: str) -> Mapping[str, Any]:
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if not isinstance(k, str):
            raise TypeError(f"{ctx} keys must be str, got {type(k).__name__}")
        if isinstance(v, _SCALAR_TYPES):
            out[k] = v
        elif isinstance(v, (tuple, list)) and all(isinstance(x, _SCALAR_TYPES) for x in v):
            out[k] = tuple(v)
        else:
            raise TypeError(
                f"{ctx}[{k!r}] must be a plain scalar/bytes/scalar-tuple value, got {type(v).__name__}"
            )
    return MappingProxyType(out)


@dataclass(frozen=True)
class CompileRequest:
    """Explicit, immutable compilation request (all policy switches enter plan_key)."""

    target: TargetSpec
    dim_bindings: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    execution_backend: Literal["aicpu", "decentralized"] = "decentralized"
    core_group_budget: Optional[int] = None
    moe_affinity: bool = True
    completion_mode: Literal["per_role", "mix_leader"] = "per_role"
    memory_reuse: bool = True
    prune_deps: bool = True
    op_constraints: Mapping[str, Mapping[str, Any]] = field(default_factory=lambda: MappingProxyType({}))
    op_providers: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    exported_libraries: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.target, TargetSpec):
            raise TypeError(f"CompileRequest.target must be TargetSpec, got {type(self.target).__name__}")
        if self.execution_backend not in ("aicpu", "decentralized"):
            raise ValueError(f"unsupported execution_backend: {self.execution_backend!r}")
        if self.completion_mode not in ("per_role", "mix_leader"):
            raise ValueError(f"unsupported completion_mode: {self.completion_mode!r}")
        if self.core_group_budget is not None:
            if type(self.core_group_budget) is not int or not 0 < self.core_group_budget <= self.target.aic_count:
                raise ValueError(
                    f"core_group_budget ({self.core_group_budget!r}) must be in 1..{self.target.aic_count}"
                )
        object.__setattr__(
            self,
            "dim_bindings",
            MappingProxyType({str(k): int(v) for k, v in self.dim_bindings.items()}),
        )
        frozen_ops = {
            str(op_key): _freeze_scalar_mapping(cfg, ctx=f"op_constraints[{op_key!r}]")
            for op_key, cfg in self.op_constraints.items()
        }
        object.__setattr__(self, "op_constraints", MappingProxyType(frozen_ops))
        frozen_provs: dict[str, str] = {}
        for k, v in self.op_providers.items():
            if not isinstance(k, str) or not isinstance(v, str) or v not in ("td", "ascendc", "auto"):
                raise ValueError(f"invalid op_providers entry {k!r}: {v!r} (expected 'td'|'ascendc'|'auto')")
            frozen_provs[k] = v
        object.__setattr__(self, "op_providers", MappingProxyType(frozen_provs))
        frozen_libs: dict[str, str] = {}
        for k, v in self.exported_libraries.items():
            if not isinstance(k, str) or not isinstance(v, str) or not v.strip():
                raise ValueError(f"invalid exported_libraries entry {k!r}: {v!r}")
            frozen_libs[k] = v
        object.__setattr__(self, "exported_libraries", MappingProxyType(frozen_libs))


@dataclass(frozen=True)
class TaskNode:
    """One concrete tile task produced by L2 dependency derivation."""

    task_id: int
    op_index: int
    op_id: str
    tile_id: int
    tile_count: int
    variant: VariantSolution
    input_value_ids: tuple[str, ...]
    output_value_ids: tuple[str, ...]
    predecessors: tuple[int, ...] = ()


@dataclass(frozen=True)
class MemoryPlan:
    """Five-pool storage layout and reuse ordering edges derived by L2 memory planner."""

    slot_offsets: Mapping[str, tuple[MemoryPool, int, int]]
    pool_bytes: Mapping[MemoryPool, int]
    required_order: tuple[tuple[int, int], ...]
    value_to_slot_id: Mapping[str, int]
    reused_values: tuple[str, ...] = ()
    op_workspace_slots: Mapping[str, tuple[tuple[str, int, Optional[int]], ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    slot_roots: Mapping[int, tuple[int, int]] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "slot_offsets", MappingProxyType(dict(self.slot_offsets)))
        object.__setattr__(self, "pool_bytes", MappingProxyType(dict(self.pool_bytes)))
        object.__setattr__(self, "required_order", tuple((int(a), int(b)) for a, b in self.required_order))
        object.__setattr__(self, "value_to_slot_id", MappingProxyType(dict(self.value_to_slot_id)))
        object.__setattr__(self, "reused_values", tuple(self.reused_values))
        object.__setattr__(
            self,
            "op_workspace_slots",
            MappingProxyType(
                {k: tuple((str(pos), int(sid), idx) for pos, sid, idx in v) for k, v in self.op_workspace_slots.items()}
            ),
        )
        object.__setattr__(
            self,
            "slot_roots",
            MappingProxyType({int(sid): (int(root_sid), int(off)) for sid, (root_sid, off) in self.slot_roots.items()}),
        )


@dataclass(frozen=True)
class GraphCostReport:
    """Whole-graph cost report (v1 explicitly NotEstimated with real observed snapshot facts)."""

    status: Literal["NotEstimated"] = "NotEstimated"
    op_count: int = 0
    task_count: int = 0
    raw_dependency_edges: int = 0
    max_task_predecessors: int = 0
    total_recyclable_gm_bytes: int = 0
    max_critical_path_height: int = 0


@dataclass(frozen=True)
class ExecutionPlan:
    """Frozen, immutable compiled plan handed from L2 to L3/offline execution (C01/C03)."""

    entry: str
    target: TargetSpec
    plan_key: str
    image_identity: str
    program: Program
    variants: Mapping[str, VariantSolution]
    tasks: tuple[TaskNode, ...]
    memory: MemoryPlan
    schedule: ScheduleDraft
    artifacts: Mapping[str, DeviceArtifact]
    launch_spec: LaunchSpec
    cost_report: GraphCostReport

    def __post_init__(self) -> None:
        object.__setattr__(self, "variants", MappingProxyType(dict(self.variants)))
        object.__setattr__(self, "tasks", tuple(self.tasks))
        object.__setattr__(self, "artifacts", MappingProxyType(dict(self.artifacts)))


class CompilationFailure(RuntimeError):
    """Structured failure raised when L2 cannot produce a valid ExecutionPlan."""

    def __init__(self, stage: str, reason: str, detail: Any = None) -> None:
        self.stage = stage
        self.reason = reason
        self.detail = detail
        super().__init__(f"[{stage}] {reason}")
