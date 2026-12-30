# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L1-A protocol contracts (C05): RegionProblem -> VariantSolution / TaskCost / DeviceArtifact.

Depends ONLY on L0 target types. Never imports ir, planning, scheduling, runtime, serving, or models.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from types import MappingProxyType
from typing import Any, Literal, Mapping, Optional

from ..target.spec import CoreMode, DType, Layout, MemoryPool, TargetSpec


@dataclass(frozen=True)
class TaskCost:
    """Relative static scheduling proxy produced by L1-A and passed by value through L2 to L1-B.

    Units are dimensionless scheduling weights, NOT nanoseconds or measured cycles:
    - AIV: path_weight=1, worker_increment=1
    - AIC: path_weight=2, worker_increment=2
    - MIX: path_weight=6 (affinity on) or 4 (affinity off), worker_increment=4 (per role)
    """

    path_weight: int
    worker_increment: int

    def __post_init__(self) -> None:
        if type(self.path_weight) is not int or self.path_weight < 0:
            raise ValueError(f"TaskCost.path_weight must be non-negative int, got {self.path_weight!r}")
        if type(self.worker_increment) is not int or self.worker_increment < 0:
            raise ValueError(f"TaskCost.worker_increment must be non-negative int, got {self.worker_increment!r}")


def task_cost_for_core_mode(core_mode: CoreMode, *, moe_affinity: bool = True) -> TaskCost:
    """Canonical L1-A TileTask cost rule preserving baseline relative weights."""
    if core_mode == "aiv":
        return TaskCost(path_weight=1, worker_increment=1)
    if core_mode == "aic":
        return TaskCost(path_weight=2, worker_increment=2)
    if core_mode == "mix":
        return TaskCost(path_weight=6 if moe_affinity else 4, worker_increment=4)
    raise ValueError(f"unsupported core_mode: {core_mode!r}")


@dataclass(frozen=True)
class RegionTensor:
    """L1-A concrete tensor descriptor projected by L2 from a GraphIR Value."""

    name: str
    shape: tuple[int, ...]
    dtype: DType
    layout: Layout = Layout.ROW_MAJOR
    strides: Optional[tuple[int, ...]] = None
    is_weight: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(int(d) for d in self.shape))
        object.__setattr__(self, "dtype", DType.from_any(self.dtype))


@dataclass(frozen=True)
class RegionProblem:
    """Self-contained operator resolution request sent from L2 to L1-A (C05)."""

    region_id: str
    op: str
    inputs: tuple[RegionTensor, ...]
    outputs: tuple[RegionTensor, ...]
    target: TargetSpec
    attrs: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    constraints: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not self.region_id or not self.op:
            raise ValueError("RegionProblem requires non-empty region_id and op")
        if not isinstance(self.target, TargetSpec):
            raise TypeError(f"RegionProblem.target must be TargetSpec, got {type(self.target).__name__}")
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "attrs", MappingProxyType(dict(self.attrs)))
        object.__setattr__(self, "constraints", MappingProxyType(dict(self.constraints)))


@dataclass(frozen=True)
class AccessWindow:
    """Per-tile GM access window on one input/output port.

    When exact N-D tile footprints are known, ``box_offsets`` and ``box_extents``
    carry the exact element-space bounding box alongside ``byte_start``/``byte_end``.
    When exact footprints are unknown, L1-A MUST emit a conservative full-tensor
    byte upper bound ``[0, nbytes)`` with ``exact=False``, never an empty window.
    """

    port_index: int
    role: Literal["read", "write", "read_write"]
    tile_id: int
    byte_start: int
    byte_end: int
    exact: bool = True
    box_offsets: tuple[int, ...] = ()
    box_extents: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.byte_start < 0 or self.byte_end < self.byte_start:
            raise ValueError(f"invalid byte range [{self.byte_start}, {self.byte_end})")
        if len(self.box_offsets) != len(self.box_extents):
            raise ValueError("box_offsets and box_extents must have the same rank")
        object.__setattr__(self, "box_offsets", tuple(int(v) for v in self.box_offsets))
        object.__setattr__(self, "box_extents", tuple(int(v) for v in self.box_extents))

    def intersects(self, other: "AccessWindow") -> bool:
        """Return True if two GM access windows on the same backing value may intersect."""
        if self.exact and other.exact and self.box_offsets and other.box_offsets:
            if len(self.box_offsets) == len(other.box_offsets):
                return all(
                    a0 < b0 + be and b0 < a0 + ae
                    for a0, ae, b0, be in zip(
                        self.box_offsets, self.box_extents, other.box_offsets, other.box_extents
                    )
                )
        return self.byte_start < other.byte_end and other.byte_start < self.byte_end


@dataclass(frozen=True)
class ResourceFootprint:
    """On-chip resource usage reported by L1-A for a resolved variant."""

    engine: CoreMode
    ub_bytes: Optional[int] = None
    l1_bytes: Optional[int] = None
    l0a_bytes: Optional[int] = None
    l0b_bytes: Optional[int] = None
    l0c_bytes: Optional[int] = None


@dataclass(frozen=True)
class VariantRef:
    """Stable identifier of one concrete operator implementation choice."""

    op: str
    provider: Literal["td", "ascendc"]
    variant_id: str
    core_mode: CoreMode
    inner_block: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if self.provider not in ("td", "ascendc"):
            raise ValueError(f"unsupported provider: {self.provider!r}")
        if self.core_mode not in ("aic", "aiv", "mix"):
            raise ValueError(f"unsupported core_mode: {self.core_mode!r}")
        frozen_inner = MappingProxyType(dict(self.inner_block))
        object.__setattr__(self, "inner_block", frozen_inner)
        if frozen_inner:
            digest = hashlib.sha256(repr(sorted(frozen_inner.items())).encode("utf-8")).hexdigest()[:8]
            suffix = f".ib_{digest}"
            if not self.variant_id.endswith(suffix):
                object.__setattr__(self, "variant_id", f"{self.variant_id}{suffix}")


@dataclass(frozen=True)
class WorkspaceSpec:
    """Explicit operator scratch or SHMEM workspace requirement returned by L1-A."""

    name: str
    pool: MemoryPool
    nbytes: int
    role: Literal["scratch", "comm_stage", "comm_sync"] = "scratch"
    io_position: Literal["after_inputs", "after_outputs", "none"] = "after_inputs"
    io_index: Optional[int] = None
    shared_group: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("WorkspaceSpec.name must be non-empty")
        if not isinstance(self.pool, MemoryPool) or self.pool is MemoryPool.EXTERNAL:
            raise ValueError(f"WorkspaceSpec.pool must be a managed GM/SHMEM pool, got {self.pool!r}")
        if type(self.nbytes) is not int or self.nbytes <= 0:
            raise ValueError(f"WorkspaceSpec.nbytes must be positive int, got {self.nbytes!r}")
        if self.io_position not in ("after_inputs", "after_outputs", "none"):
            raise ValueError(f"unsupported WorkspaceSpec.io_position: {self.io_position!r}")
        if self.io_index is not None and (type(self.io_index) is not int or self.io_index < 0):
            raise ValueError(f"WorkspaceSpec.io_index must be non-negative int, got {self.io_index!r}")


@dataclass(frozen=True)
class VariantSolution:
    """Resolved operator variant returned by value from L1-A to L2."""

    ref: VariantRef
    tile_count: int
    tile_geometry: Mapping[str, int]
    packed_args: bytes
    access_windows: tuple[AccessWindow, ...]
    resources: ResourceFootprint
    task_cost: TaskCost
    workspaces: tuple[WorkspaceSpec, ...] = ()
    alias_input_indices: frozenset[int] = frozenset()
    is_collective: bool = False
    co_resident_group: Optional[str] = None
    expert_lane_parallel: bool = False

    def __post_init__(self) -> None:
        if type(self.tile_count) is not int or self.tile_count <= 0:
            raise ValueError(f"VariantSolution.tile_count must be positive int, got {self.tile_count!r}")
        object.__setattr__(self, "tile_geometry", MappingProxyType(dict(self.tile_geometry)))
        object.__setattr__(self, "access_windows", tuple(self.access_windows))
        object.__setattr__(self, "workspaces", tuple(self.workspaces))
        object.__setattr__(self, "alias_input_indices", frozenset(self.alias_input_indices))


@dataclass(frozen=True)
class UnsupportedRegion:
    """Explainable capability rejection returned by L1-A (never masks internal bugs)."""

    region_id: str
    op: str
    reason: str
    failed_predicate: str = ""


@dataclass(frozen=True)
class DeviceArtifact:
    """Shareable device entry description emitted by L1-A for L1-B linking."""

    variant_ref: VariantRef
    symbol: str
    core_mode: CoreMode
    build_identity: str
    source_kind: Literal["inline_triton", "ascendc_extern", "exported_symbol"]
    required_symbols: tuple[str, ...] = ()
    constexprs: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    compiler_options: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    library_path: Optional[str] = None
    dynamic_expert_skip: bool = False

    def __post_init__(self) -> None:
        if not self.symbol or not self.build_identity:
            raise ValueError("DeviceArtifact requires non-empty symbol and build_identity")
        object.__setattr__(self, "required_symbols", tuple(self.required_symbols))
        object.__setattr__(self, "constexprs", MappingProxyType(dict(self.constexprs)))
        object.__setattr__(self, "compiler_options", MappingProxyType(dict(self.compiler_options)))
