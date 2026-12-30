# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L1-B scheduling protocol contracts (C06): TaskView + Policy -> ScheduleDraft | ScheduleConflict.

Depends ONLY on L0 target types. Never imports operators, tiling, ir, planning, serving, or models.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Mapping, Optional

from ..target.spec import CoreMode, CoreRole, MemoryPool, TargetSpec


@dataclass(frozen=True)
class TaskView:
    """Per-tile task descriptor projected by L2 for L1-B scheduling."""

    task_id: int
    op_id: int
    tile_id: int
    tile_count: int
    variant_id: str
    core_mode: CoreMode
    path_weight: int
    worker_increment: int
    variant_idx: int = 0
    predecessors: tuple[int, ...] = ()
    memory_order_predecessors: tuple[int, ...] = ()
    co_resident_group: Optional[str] = None
    is_collective: bool = False
    io_slots: tuple[int, ...] = ()
    args_bytes: bytes = b""

    def __post_init__(self) -> None:
        if type(self.task_id) is not int or self.task_id < 0:
            raise ValueError(f"TaskView.task_id must be non-negative int, got {self.task_id!r}")
        if self.core_mode not in ("aic", "aiv", "mix"):
            raise ValueError(f"unsupported core_mode: {self.core_mode!r}")
        if type(self.tile_count) is not int or self.tile_count <= 0:
            raise ValueError(f"TaskView.tile_count must be positive int, got {self.tile_count!r}")
        object.__setattr__(self, "predecessors", tuple(int(p) for p in self.predecessors))
        object.__setattr__(
            self,
            "memory_order_predecessors",
            tuple(int(p) for p in self.memory_order_predecessors),
        )
        object.__setattr__(self, "io_slots", tuple(int(s) for s in self.io_slots))

    @property
    def all_predecessors(self) -> tuple[int, ...]:
        if not self.memory_order_predecessors:
            return self.predecessors
        seen: set[int] = set()
        merged: list[int] = []
        for p in (*self.predecessors, *self.memory_order_predecessors):
            if p not in seen:
                seen.add(p)
                merged.append(p)
        return tuple(merged)


@dataclass(frozen=True)
class SchedulePolicy:
    """Explicit scheduling configuration passed by L2 to L1-B (no env var reads)."""

    backend: Literal["aicpu", "decentralized"]
    target: TargetSpec
    core_group_budget: Optional[int] = None
    moe_affinity: bool = True
    completion_mode: Literal["per_role", "mix_leader"] = "per_role"
    prune_deps: bool = True

    def __post_init__(self) -> None:
        if self.backend not in ("aicpu", "decentralized"):
            raise ValueError(f"unsupported backend: {self.backend!r}")
        if not isinstance(self.target, TargetSpec):
            raise TypeError(f"SchedulePolicy.target must be TargetSpec, got {type(self.target).__name__}")
        if self.core_group_budget is not None:
            if type(self.core_group_budget) is not int or not 0 < self.core_group_budget <= self.target.aic_count:
                raise ValueError(
                    f"core_group_budget ({self.core_group_budget!r}) must be in 1..{self.target.aic_count}"
                )
        if self.completion_mode not in ("per_role", "mix_leader"):
            raise ValueError(f"unsupported completion_mode: {self.completion_mode!r}")

    @property
    def num_core_groups(self) -> int:
        return self.target.aic_count if self.core_group_budget is None else self.core_group_budget

    @property
    def aiv_per_group(self) -> int:
        return self.target.aiv_per_group


@dataclass(frozen=True)
class WorkerQueueEntry:
    """One executable scheduled task entry in a decentralized worker queue."""

    task_id: int
    op_id: int
    tile_id: int
    tile_count: int
    variant_id: str
    core_group: int
    role: CoreRole
    variant_idx: int = 0
    wait_tasks: tuple[int, ...] = ()
    publish_workers: tuple[int, ...] = ()
    io_slots: tuple[int, ...] = ()
    args_bytes: bytes = b""

    def __post_init__(self) -> None:
        object.__setattr__(self, "wait_tasks", tuple(int(w) for w in self.wait_tasks))
        object.__setattr__(self, "publish_workers", tuple(int(p) for p in self.publish_workers))
        object.__setattr__(self, "io_slots", tuple(int(s) for s in self.io_slots))


@dataclass(frozen=True)
class AicpuTaskEntry:
    """One executable task entry in the central AICPU control table."""

    task_id: int
    op_id: int
    tile_id: int
    tile_count: int
    variant_id: str
    core_mode: CoreMode
    variant_idx: int = 0
    wait_tasks: tuple[int, ...] = ()
    io_slots: tuple[int, ...] = ()
    args_bytes: bytes = b""

    def __post_init__(self) -> None:
        object.__setattr__(self, "wait_tasks", tuple(int(w) for w in self.wait_tasks))
        object.__setattr__(self, "io_slots", tuple(int(s) for s in self.io_slots))


@dataclass(frozen=True)
class ScheduleDraft:
    """Immutable backend-owned control description returned by L1-B to L2."""

    backend: Literal["aicpu", "decentralized"]
    ordered_task_ids: tuple[int, ...]
    worker_queues: Mapping[tuple[int, CoreRole], tuple[WorkerQueueEntry, ...]]
    worker_loads: Mapping[int, int]
    critical_path_heights: Mapping[int, int]
    aicpu_tasks: tuple[AicpuTaskEntry, ...] = ()
    collective_groups: Mapping[str, tuple[int, ...]] = field(default_factory=lambda: MappingProxyType({}))
    control_metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "ordered_task_ids", tuple(int(t) for t in self.ordered_task_ids))
        object.__setattr__(
            self,
            "worker_queues",
            MappingProxyType({k: tuple(v) for k, v in self.worker_queues.items()}),
        )
        object.__setattr__(self, "worker_loads", MappingProxyType(dict(self.worker_loads)))
        object.__setattr__(self, "critical_path_heights", MappingProxyType(dict(self.critical_path_heights)))
        object.__setattr__(self, "aicpu_tasks", tuple(self.aicpu_tasks))
        object.__setattr__(
            self,
            "collective_groups",
            MappingProxyType({k: tuple(v) for k, v in self.collective_groups.items()}),
        )
        object.__setattr__(self, "control_metadata", MappingProxyType(dict(self.control_metadata)))


@dataclass(frozen=True)
class ScheduleConflict:
    """Explicit scheduling refusal returned by value to L2 (L1-B never calls back L1-A or L2)."""

    code: Literal[
        "CO_RESIDENCY_EXCEEDED",
        "CYCLE_DETECTED",
        "CORE_MODE_UNSUPPORTED",
        "INVALID_POLICY",
    ]
    affected_tasks: tuple[int, ...]
    reason: str
    group: Optional[str] = None
    required_workers: Optional[int] = None
    available_workers: Optional[int] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "affected_tasks", tuple(int(t) for t in self.affected_tasks))


@dataclass(frozen=True)
class LinkedArtifactSpec:
    """Backend-owned link entry projected by L2 from L1-A DeviceArtifact (L1-B never imports L1-A)."""

    variant_id: str
    symbol: str
    core_mode: CoreMode
    source_kind: Literal["inline_triton", "ascendc_extern", "exported_symbol"]
    required_symbols: tuple[str, ...] = ()
    constexprs: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    compiler_options: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    library_path: Optional[str] = None
    dynamic_expert_skip: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "required_symbols", tuple(self.required_symbols))
        object.__setattr__(self, "constexprs", MappingProxyType(dict(self.constexprs)))
        object.__setattr__(self, "compiler_options", MappingProxyType(dict(self.compiler_options)))


@dataclass(frozen=True)
class LaunchSpec:
    """Frozen execution specification handed from L2/L3 to L1-B runtime binding (C04/C06)."""

    backend: Literal["aicpu", "decentralized"]
    image_identity: str
    schedule: ScheduleDraft
    slot_offsets: Mapping[int, tuple[MemoryPool, int, int]]
    pool_bytes: Mapping[MemoryPool, int] = field(default_factory=lambda: MappingProxyType({}))
    rebind_slots: tuple[int, ...] = ()
    weight_slots: tuple[int, ...] = ()
    slot_roots: Mapping[int, tuple[int, int]] = field(default_factory=lambda: MappingProxyType({}))
    alias_groups: tuple[tuple[int, ...], ...] = ()
    linked_artifacts: tuple[LinkedArtifactSpec, ...] = ()
    control_blob: bytes = b""
    expert_skip_groups: tuple[tuple[int, int, int], ...] = ()
    expert_skip_num_experts: int = 0
    expert_skip_steps: int = 0
    expert_skip_experts_per_tile: int = 1
    dynamic_expert_skip_ops: tuple[int, ...] = ()
    op_profile_labels: tuple[Mapping[str, Any], ...] = ()
    output_slots: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    # Logical OpGraph tensors: tuple of (slot_id, shape, opgraph_dtype_code) indexed by logical tensor id 0..T-1.
    logical_tensors: tuple[tuple[int, tuple[int, ...], int], ...] = ()
    # Per-op logical tensor id ports: (input_tids, output_tids, workspace_tids).
    op_io_roles: tuple[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "slot_offsets", MappingProxyType(dict(self.slot_offsets)))
        object.__setattr__(self, "pool_bytes", MappingProxyType(dict(self.pool_bytes)))
        object.__setattr__(self, "rebind_slots", tuple(int(s) for s in self.rebind_slots))
        object.__setattr__(self, "weight_slots", tuple(int(s) for s in self.weight_slots))
        object.__setattr__(
            self,
            "slot_roots",
            MappingProxyType({int(sid): (int(root_sid), int(off)) for sid, (root_sid, off) in self.slot_roots.items()}),
        )
        object.__setattr__(
            self,
            "alias_groups",
            tuple(tuple(int(s) for s in grp) for grp in self.alias_groups),
        )
        object.__setattr__(self, "linked_artifacts", tuple(self.linked_artifacts))
        object.__setattr__(
            self,
            "expert_skip_groups",
            tuple((int(g[0]), int(g[1]), int(g[2])) for g in self.expert_skip_groups),
        )
        object.__setattr__(
            self,
            "dynamic_expert_skip_ops",
            tuple(int(op_idx) for op_idx in self.dynamic_expert_skip_ops),
        )
        object.__setattr__(
            self,
            "op_profile_labels",
            tuple(MappingProxyType(dict(lbl)) for lbl in self.op_profile_labels),
        )
        object.__setattr__(
            self,
            "output_slots",
            MappingProxyType({str(k): int(v) for k, v in self.output_slots.items()}),
        )
        object.__setattr__(
            self,
            "logical_tensors",
            tuple(
                (int(sid), tuple(int(d) for d in shp), int(dt))
                for sid, shp, dt in self.logical_tensors
            ),
        )
        object.__setattr__(
            self,
            "op_io_roles",
            tuple(
                (tuple(int(x) for x in ins), tuple(int(x) for x in outs), tuple(int(x) for x in wss))
                for ins, outs, wss in self.op_io_roles
            ),
        )
