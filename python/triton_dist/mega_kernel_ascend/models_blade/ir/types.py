# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Immutable GraphIR data structures (depends only on L0 target types)."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any, Literal, Mapping, Optional, Sequence, Union

from ..target.spec import DType, Layout, default_strides


@dataclass(frozen=True)
class SymDim:
    """Symbolic positive integer dimension resolved before planning."""

    name: str
    min_val: int = 1
    max_val: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ValueError(f"SymDim.name must be a valid identifier, got {self.name!r}")
        if type(self.min_val) is not int or self.min_val < 0:
            raise ValueError(f"SymDim.min_val must be a non-negative int, got {self.min_val!r}")
        if self.max_val is not None:
            if type(self.max_val) is not int or self.max_val < self.min_val:
                raise ValueError(
                    f"SymDim.max_val ({self.max_val!r}) must be >= min_val ({self.min_val})"
                )

    def resolve(self, bindings: Mapping[str, int]) -> int:
        if self.name not in bindings:
            raise KeyError(f"missing binding for symbolic dimension {self.name!r}")
        val = bindings[self.name]
        if type(val) is not int:
            raise TypeError(f"binding for {self.name!r} must be int, got {type(val).__name__}")
        if val < self.min_val or (self.max_val is not None and val > self.max_val):
            raise ValueError(
                f"binding {self.name}={val} outside valid range [{self.min_val}, {self.max_val}]"
            )
        return val


Dim = Union[int, SymDim]


def resolve_dim(dim: Dim, bindings: Mapping[str, int]) -> int:
    if isinstance(dim, SymDim):
        return dim.resolve(bindings)
    if type(dim) is not int or dim < 0:
        raise ValueError(f"concrete dimension must be non-negative int, got {dim!r}")
    return dim


def resolve_shape(shape: Sequence[Dim], bindings: Mapping[str, int]) -> tuple[int, ...]:
    return tuple(resolve_dim(d, bindings) for d in shape)


_SCALAR_TYPES = (bool, int, float, str, bytes)


def _validate_scalar_value(val: Any, *, ctx: str) -> Any:
    if val is None or isinstance(val, _SCALAR_TYPES):
        return val
    if isinstance(val, (tuple, list)) and all(isinstance(x, _SCALAR_TYPES) for x in val):
        return tuple(val)
    raise TypeError(f"{ctx} must be a plain scalar/bytes/scalar-tuple value, got {type(val).__name__}")


def _freeze_mapping(raw: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
    if not raw:
        return MappingProxyType({})
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if not isinstance(k, str):
            raise TypeError(f"attr key must be str, got {type(k).__name__}")
        out[k] = _validate_scalar_value(v, ctx=f"attrs[{k!r}]")
    return MappingProxyType(out)


@dataclass(frozen=True)
class TensorType:
    """Logical GM tensor descriptor (supports concrete and symbolic dimensions)."""

    shape: tuple[Dim, ...]
    dtype: DType
    layout: Layout = Layout.ROW_MAJOR
    strides: Optional[tuple[int, ...]] = None

    def __post_init__(self) -> None:
        dims: list[Dim] = []
        for d in self.shape:
            if isinstance(d, SymDim):
                dims.append(d)
            elif type(d) is int and d >= 0:
                dims.append(d)
            else:
                raise ValueError(f"invalid shape dimension: {d!r}")
        object.__setattr__(self, "shape", tuple(dims))
        dt = DType.from_any(self.dtype)
        object.__setattr__(self, "dtype", dt)
        if not isinstance(self.layout, Layout):
            raise TypeError(f"TensorType.layout must be Layout, got {self.layout!r}")
        if self.strides is not None:
            st = tuple(int(s) for s in self.strides)
            if len(st) != len(dims) or any(s < 0 for s in st):
                raise ValueError(f"invalid strides {st} for shape {dims}")
            object.__setattr__(self, "strides", st)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def is_concrete(self) -> bool:
        return all(type(d) is int for d in self.shape)

    def concrete_shape(self) -> tuple[int, ...]:
        if not self.is_concrete:
            raise ValueError(f"shape contains unresolved symbolic dimensions: {self.shape}")
        return tuple(int(d) for d in self.shape)

    def numel(self) -> int:
        return math.prod(self.concrete_shape())

    def nbytes(self) -> int:
        return self.numel() * self.dtype.element_size

    def effective_strides(self) -> tuple[int, ...]:
        if self.strides is not None:
            return self.strides
        return default_strides(self.concrete_shape(), self.layout)

    def is_contiguous(self) -> bool:
        if self.layout is not Layout.ROW_MAJOR:
            return False
        if not self.is_concrete:
            return self.strides is None
        return self.effective_strides() == default_strides(self.concrete_shape(), Layout.ROW_MAJOR)


@dataclass(frozen=True)
class ViewSpec:
    """Zero-copy same-storage GM mapping (physical reorder must be an OpNode)."""

    kind: Literal["reshape", "slice", "reinterpret_dtype", "swapaxes"]
    source_id: str
    byte_offset: int = 0
    axes: Optional[tuple[int, int]] = None

    def __post_init__(self) -> None:
        if self.kind not in ("reshape", "slice", "reinterpret_dtype", "swapaxes"):
            raise ValueError(f"unsupported ViewSpec.kind: {self.kind!r}")
        if not self.source_id:
            raise ValueError("ViewSpec.source_id must be non-empty")
        if type(self.byte_offset) is not int or self.byte_offset < 0:
            raise ValueError(f"ViewSpec.byte_offset must be non-negative int, got {self.byte_offset!r}")
        if self.kind == "swapaxes":
            if self.axes is None or len(self.axes) != 2 or self.axes[0] == self.axes[1]:
                raise ValueError(f"swapaxes ViewSpec requires two distinct axes, got {self.axes!r}")


@dataclass(frozen=True)
class Value:
    """Named GM-materialized SSA value."""

    id: str
    name: str
    type: TensorType
    kind: Literal["input", "weight", "state", "op_out", "view"]
    producer_op: Optional[str] = None
    state_port: Optional[str] = None
    state_version: Optional[int] = None
    view: Optional[ViewSpec] = None
    pin_no_reuse: bool = False
    source_origin: str = ""

    def __post_init__(self) -> None:
        if not self.id or not self.name:
            raise ValueError("Value.id and Value.name must be non-empty")
        if self.kind == "view" and self.view is None:
            raise ValueError(f"view value {self.id!r} requires a ViewSpec")
        if self.kind != "view" and self.view is not None:
            raise ValueError(f"non-view value {self.id!r} must not carry a ViewSpec")
        if self.kind == "state" and (not self.state_port or self.state_version is None):
            raise ValueError(f"state value {self.id!r} requires state_port and state_version")

    @property
    def shape(self) -> tuple[Dim, ...]:
        return self.type.shape

    @property
    def dtype(self) -> DType:
        return self.type.dtype

    @property
    def ndim(self) -> int:
        return self.type.ndim


@dataclass(frozen=True)
class WeightSpec:
    """Declared model weight / derived parameter manifest entry."""

    name: str
    value_id: str
    type: TensorType
    weight_layout: str = "plain"
    scale_for: Optional[str] = None
    source_consumers: tuple[str, ...] = ()


@dataclass(frozen=True)
class StatePort:
    """Explicit cross-step mutable GM state (e.g. KV cache, index cache, draft buffer)."""

    name: str
    type: TensorType
    versions: tuple[str, ...]

    @property
    def initial_value_id(self) -> str:
        return self.versions[0]

    @property
    def final_value_id(self) -> str:
        return self.versions[-1]


@dataclass(frozen=True)
class OpNode:
    """Semantic operator node in a GraphIR Program."""

    id: str
    op: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attrs: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    state_reads: tuple[tuple[str, int], ...] = ()
    state_writes: tuple[tuple[str, int], ...] = ()
    source_origin: str = ""

    def __post_init__(self) -> None:
        if not self.id or not self.op:
            raise ValueError("OpNode.id and OpNode.op must be non-empty")
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "attrs", _freeze_mapping(self.attrs))
        object.__setattr__(self, "state_reads", tuple((str(p), int(v)) for p, v in self.state_reads))
        object.__setattr__(self, "state_writes", tuple((str(p), int(v)) for p, v in self.state_writes))


@dataclass(frozen=True)
class SourceMap:
    """Provenance map across program rewrites and specializations."""

    derived_from: Optional[str] = None
    replaced_ops: tuple[tuple[str, tuple[str, ...]], ...] = ()
    value_remap: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "value_remap", _freeze_mapping(self.value_remap))


@dataclass(frozen=True)
class Program:
    """Frozen, verified semantic graph shared by hand-written models and future frontends.

    Every surviving inter-op tensor edge represents GM materialization.
    Program holds data only and never calls passes, planners, or device drivers.
    """

    entry: str
    values: Mapping[str, Value]
    inputs: tuple[str, ...]
    weights: Mapping[str, WeightSpec]
    states: Mapping[str, StatePort]
    ops: tuple[OpNode, ...]
    outputs: Mapping[str, str]
    diagnostics: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    symbols: tuple[SymDim, ...] = ()
    source_map: SourceMap = field(default_factory=SourceMap)

    def __post_init__(self) -> None:
        if not self.entry:
            raise ValueError("Program.entry must be non-empty")
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "weights", MappingProxyType(dict(self.weights)))
        object.__setattr__(self, "states", MappingProxyType(dict(self.states)))
        object.__setattr__(self, "ops", tuple(self.ops))
        object.__setattr__(self, "outputs", MappingProxyType(dict(self.outputs)))
        object.__setattr__(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))
        object.__setattr__(self, "symbols", tuple(self.symbols))

    def value(self, value_id: str) -> Value:
        return self.values[value_id]

    def root_value_id(self, value_id: str) -> str:
        """Follow zero-copy ViewSpec links to the backing GM Value ID."""
        cur = value_id
        seen: set[str] = set()
        while True:
            if cur in seen:
                raise ValueError(f"cyclic view chain at {cur!r}")
            seen.add(cur)
            val = self.values[cur]
            if val.view is None:
                return cur
            cur = val.view.source_id

    def root_byte_offset(self, value_id: str) -> int:
        """Accumulate byte offsets along a ViewSpec chain to the backing GM Value."""
        total = 0
        cur = value_id
        seen: set[str] = set()
        while True:
            if cur in seen:
                raise ValueError(f"cyclic view chain at {cur!r}")
            seen.add(cur)
            val = self.values[cur]
            if val.view is None:
                return total
            total += val.view.byte_offset
            cur = val.view.source_id
