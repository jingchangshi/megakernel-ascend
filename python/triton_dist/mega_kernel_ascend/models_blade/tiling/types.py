# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# User-facing tiling data model for Blade megakernel.
from __future__ import annotations

import struct
from dataclasses import dataclass, replace
from numbers import Integral
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, Iterable, Literal, Mapping, Optional, Protocol, Sequence, Tuple

import torch


def _readonly_mapping(values: Optional[Mapping]) -> Mapping:
    """Copy a mapping into a read-only view owned by the tiling object."""
    return MappingProxyType(dict(values or {}))


def cdiv(x: int, y: int) -> int:
    """Return the integer ceiling of x divided by y."""
    return (x + y - 1) // y


def require_pow2(name: str, value: int) -> int:
    """Validate and return a positive power-of-two parameter."""
    if value <= 0 or (value & (value - 1)) != 0:
        raise ValueError(f"{name} must be a positive power of 2, got {value}")
    return value


@dataclass(frozen=True)
class TilingRequest:
    """Partial user constraints for one tiling decision.

    ``inner_block`` is compile-time state and ``tile_geometry`` is runtime
    dispatch state. Every field must be placed in its declared role before
    candidate generation or resolution.
    """

    inner_block: Optional[Mapping[str, int]] = None
    tile_geometry: Optional[Mapping[str, int]] = None
    # Optional canonical catalog key overriding the OpSpec registration.
    tiling_spec_key: Optional[str] = None

    def __post_init__(self) -> None:
        """Own mutable inputs so request state cannot change after validation."""
        object.__setattr__(self, "inner_block", _readonly_mapping(self.inner_block))
        object.__setattr__(self, "tile_geometry", _readonly_mapping(self.tile_geometry))
        if self.tiling_spec_key is not None:
            if not isinstance(self.tiling_spec_key, str) or not self.tiling_spec_key:
                raise TypeError("tiling.tiling_spec_key must be a non-empty string")

    def get(self, name: str) -> Optional[int]:
        """Return a requested field independent of its role."""
        values = {}
        values.update(self.inner_block or {})
        values.update(self.tile_geometry or {})
        value = values.get(name)
        return None if value is None else int(value)

    def pinned_names(self) -> FrozenSet[str]:
        """Return every explicitly constrained InnerBlock or Geometry field."""
        return frozenset(self.all_fields())

    def all_fields(self) -> Dict[str, int]:
        """Merge role-specific fields into one validated diagnostic mapping."""
        out: Dict[str, int] = {}
        for values in (self.inner_block, self.tile_geometry):
            for name, value in (values or {}).items():
                if name in out and out[name] != int(value):
                    raise ValueError(f"tiling field {name!r} has conflicting values")
                out[str(name)] = int(value)
        return out

    def with_inner_block(self, **values: Optional[int]) -> "TilingRequest":
        """Return a request with additional non-null InnerBlock constraints."""
        merged = dict(self.inner_block or {})
        merged.update({k: int(v) for k, v in values.items() if v is not None})
        return replace(self, inner_block=merged or None)

    def with_tile_geometry(self, **values: Optional[int]) -> "TilingRequest":
        """Return a request with additional non-null TileGeometry constraints."""
        merged = dict(self.tile_geometry or {})
        merged.update({k: int(v) for k, v in values.items() if v is not None})
        return replace(self, tile_geometry=merged or None)

    @classmethod
    def from_triton_config(
        cls,
        config,
        contract: "TilingContract",
        *,
        ignore: Sequence[str] = (),
    ) -> "TilingRequest":
        """Map one ``triton.Config`` (or plain dict) onto this op's contract.

        Every key in the config falls into exactly one of three buckets:

        - **kept**: a name this contract declares, after alias resolution. It
          is placed in ``inner_block`` or ``tile_geometry`` according to the
          contract, never inferred from its spelling;
        - **rejected**: anything else. ``GROUP_SIZE_M`` and friends change the
          tile-id decode order, so they need a new compute, contract and tiling
          spec instead of a new field.
          Pass ``ignore=("GROUP_SIZE_M",)`` to drop a key knowingly.

        The alias table is the one translation that has to stay: it absorbs
        *other people's* spellings, which we do not get to choose.  Once a key
        is resolved it keeps the contract's name for the rest of the pipeline.

        ``num_warps`` / ``num_stages`` and the other launch attributes are not
        read here; see :func:`ignored_config_fields`.
        """
        if isinstance(config, TilingRequest):
            return normalize_request(config, contract)
        kwargs = _config_kwargs(config)
        ignored = set(ignore)
        inner_block: Dict[str, int] = {}
        tile_geometry: Dict[str, int] = {}
        claimed: Dict[str, str] = {}
        for key, value in kwargs.items():
            if key in ignored:
                continue
            # BLOCK_N and TILE_N mean BLOCK_SIZE_N for matmul contracts but
            # mean distinct fields for ELEMENTWISE_1D_V1. Resolve aliases in
            # the target contract instead of with one global spelling table.
            target = contract.canonical_config_name(key)
            if target not in contract.fields:
                known = sorted(contract.fields)
                if key == target:
                    raise ValueError(
                        f"config key {key!r} has no place in the contract: "
                        "it is not one of its tiling fields "
                        f"{known}, and keys that change the algorithm or the tile "
                        "traversal order need their own compute + TilingContract "
                        f"+ OpTilingSpec. Pass ignore_config_keys=({key!r},) to drop "
                        f"it knowingly. config: {describe_config(config)}"
                    )
                raise ValueError(
                    f"config key {key!r} means tiling field {target!r}, which "
                    "the contract does not use; it declares "
                    f"{known}. This config belongs to a different op. "
                    f"config: {describe_config(config)}"
                )
            if target in claimed:
                raise ValueError(
                    f"config sets both {claimed[target]!r} and {key!r}, which both "
                    f"mean {target!r}; drop one so the intended value is "
                    f"unambiguous. config: {describe_config(config)}"
                )
            claimed[target] = key
            target_map = (inner_block if target in contract.inner_block_fields
                          else tile_geometry)
            target_map[target] = int(value)
        return cls(inner_block=inner_block, tile_geometry=tile_geometry)
# Config attributes that describe a CUDA/ROCm launch or a host-side hook.  The
# megakernel launches once with intended_block_dim and Ascend has no warps, so
# these carry no meaning here; they are reported, never silently dropped.
_IGNORED_CONFIG_ATTRS = (
    "num_warps", "num_stages", "num_ctas", "maxnreg", "pre_hook",
)


def _config_kwargs(config) -> Mapping[str, int]:
    """Extract the tiling keyword mapping from a config-like object."""
    kwargs = getattr(config, "kwargs", None)
    if kwargs is None:
        try:
            kwargs = dict(config)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "tiling configs must be triton.Config, TilingRequest or a mapping of "
                f"tiling field name -> int, got {type(config).__name__}"
            ) from exc
    return kwargs


def describe_config(config) -> str:
    """Original config text, for diagnostics that must map back to what was written."""
    if isinstance(config, TilingRequest):
        return repr(config)
    body = ", ".join(f"{k}={v}" for k, v in _config_kwargs(config).items())
    extras = ", ".join(f"{name}={getattr(config, name)}"
                       for name in _IGNORED_CONFIG_ATTRS
                       if getattr(config, name, None) is not None)
    return f"{body} ({extras})" if extras else body


def ignored_config_fields(config) -> Tuple[str, ...]:
    """Launch-shaped attributes present on ``config`` that Blade cannot honour."""
    if isinstance(config, TilingRequest):
        return ()
    return tuple(name for name in _IGNORED_CONFIG_ATTRS
                 if getattr(config, name, None) is not None)


@dataclass(frozen=True)
class TileFootprint:
    """Slice of a tensor touched by one tile.

    Bounds may exceed the tensor for a padded tail; intersection clamps them.
    """

    start_indices: Tuple[int, ...]
    sizes: Tuple[int, ...]
    partition_tag: Tuple[str, int, int] | None = None

    def __post_init__(self) -> None:
        """Normalize slice coordinates and optional domain partition tag."""
        object.__setattr__(self, "start_indices", tuple(self.start_indices))
        object.__setattr__(self, "sizes", tuple(self.sizes))
        if self.partition_tag is not None:
            dom, parts, pid = self.partition_tag
            object.__setattr__(self, "partition_tag", (str(dom), int(parts), int(pid)))

    @classmethod
    def whole(cls, tensor) -> "TileFootprint":
        """Return a footprint covering the complete tensor."""
        shape = tuple(int(s) for s in tensor.shape)
        return cls(start_indices=(0, ) * len(shape), sizes=shape)

    @classmethod
    def partition(cls, tensor, domain: str, num_partitions: int, partition_id: int) -> "TileFootprint":
        """Return a whole-extent footprint scoped to a logical execution partition."""
        shape = tuple(int(s) for s in tensor.shape)
        n_parts = int(num_partitions)
        part_id = int(partition_id)
        if n_parts <= 0 or not (0 <= part_id < n_parts):
            raise ValueError(f"invalid partition ({domain}, {part_id}/{n_parts})")
        return cls(start_indices=(0,) * len(shape), sizes=shape, partition_tag=(str(domain), n_parts, part_id))

    @classmethod
    def from_flat_interval(cls, shape, start, stop) -> "TileFootprint":
        """Bound a flat element interval in contiguous row-major coordinates."""
        from math import prod

        shape = tuple(int(v) for v in shape)
        start, stop = max(0, int(start)), min(prod(shape), int(stop))
        if stop <= start:
            return cls((0,) * len(shape), (0,) * len(shape))
        lo, hi = [], []
        for axis, extent in enumerate(shape):
            stride = prod(shape[axis + 1:])
            lo.append(start // stride % extent)
            hi.append((stop - 1) // stride % extent)
        for axis in range(len(shape)):
            if lo[axis] != hi[axis]:
                lo[axis + 1:] = [0] * (len(shape) - axis - 1)
                hi[axis + 1:] = [v - 1 for v in shape[axis + 1:]]
                break
        return cls(tuple(lo), tuple(b - a + 1 for a, b in zip(lo, hi)))

    def contiguous_byte_interval(self, tensor):
        """Return an exact byte interval, or None for unknown/strided accesses."""
        from math import prod

        if not tensor.is_contiguous() or len(self.sizes) != tensor.ndim:
            return None
        shape = tuple(int(v) for v in tensor.shape)
        lo = tuple(max(0, int(v)) for v in self.start_indices)
        hi = tuple(min(n, int(s) + max(0, int(size)))
                   for n, s, size in zip(shape, self.start_indices, self.sizes))
        if any(b <= a for a, b in zip(lo, hi)):
            return (0, 0)
        strides = tuple(int(v) for v in tensor.stride())
        start = sum(a * stride for a, stride in zip(lo, strides))
        stop = 1 + sum((b - 1) * stride for b, stride in zip(hi, strides))
        if stop - start != prod(b - a for a, b in zip(lo, hi)):
            return None
        width = tensor.element_size()
        return start * width, stop * width

    def overlaps(self, other: "TileFootprint", shape) -> bool:
        """Return whether two footprints intersect within a tensor shape."""
        from triton_dist.mega_triton_kernel.core.utils import has_slice_intersection

        shape = [int(s) for s in shape]
        return has_slice_intersection(
            start_indices1=list(self.start_indices), data_sizes1=list(self.sizes),
            shape1=shape,
            start_indices2=list(other.start_indices), data_sizes2=list(other.sizes),
            shape2=shape)


@dataclass(frozen=True)
class TilingSelection:
    """Complete compile-time inner block plus runtime tile geometry."""

    inner_block: Mapping[str, int]
    tile_geometry: Mapping[str, int]

    def __post_init__(self) -> None:
        """Own and freeze both parameter-role mappings."""
        object.__setattr__(self, "inner_block", _readonly_mapping(self.inner_block))
        object.__setattr__(self, "tile_geometry", _readonly_mapping(self.tile_geometry))


@dataclass(frozen=True)
class RuntimeTiling:
    """Shape-specific runtime values derived from a selection."""

    args: Mapping[str, int]
    tilecnt: int

    def __post_init__(self) -> None:
        """Own and freeze runtime arguments."""
        object.__setattr__(self, "args", _readonly_mapping(self.args))


@dataclass(frozen=True)
class PackedLayout:
    """Little-endian runtime ABI owned by a contract.

    ``fields`` is the ABI: its order defines which value the device reads at
    each byte offset.  Plans persist this tuple instead of a parallel name.

    Entry syntax: ``"name"`` (int32, the default), ``"name:i64"`` (int64,
    for vendor structs with 64-bit members), ``"name:u16"`` (uint16),
    ``"name:u8"`` (uint8, e.g. bool members) and ``":padN"`` (N bytes of
    zero padding, not an argument).  Float struct members stay int32
    entries whose value is the IEEE-754 bit pattern.
    """

    # kind name -> (struct code, byte size)
    _KINDS = {"i32": ("i", 4), "i64": ("q", 8), "u16": ("H", 2),
              "u8": ("B", 1)}

    fields: Tuple[str, ...]

    def __post_init__(self) -> None:
        """Parse, validate, and cache the ordered ABI entries."""
        fields = tuple(self.fields)
        if not fields or any(not isinstance(name, str) or not name for name in fields):
            raise ValueError("packed ABI fields must be non-empty strings")
        entries = tuple(self._parse(name) for name in fields)
        names = [name for name, _code, _size in entries if name is not None]
        if len(set(names)) != len(names):
            raise ValueError("packed ABI fields must be unique")
        object.__setattr__(self, "fields", fields)
        object.__setattr__(self, "_entries", entries)

    @classmethod
    def _parse(cls, spec: str) -> Tuple[Optional[str], str, int]:
        """Split one field entry into (name, struct code, byte size)."""
        if spec.startswith(":"):
            if not spec[1:].startswith("pad") or not spec[4:].isdigit() or int(spec[4:]) <= 0:
                raise ValueError(f"invalid padding entry {spec!r} (expected ':padN')")
            return None, "x", int(spec[4:])
        name, sep, kind = spec.partition(":")
        if not name:
            raise ValueError(f"invalid packed ABI entry {spec!r}")
        if not sep:
            kind = "i32"
        if kind not in cls._KINDS:
            raise ValueError(
                f"packed ABI entry {spec!r} has unknown kind {kind!r}; "
                f"known kinds: {sorted(cls._KINDS)}")
        return name, *cls._KINDS[kind]

    @property
    def names(self) -> Tuple[str, ...]:
        """Return the argument-carrying field names, padding excluded."""
        return tuple(name for name, _code, _size in self._entries
                     if name is not None)

    @property
    def size(self) -> int:
        """Return the packed ABI size in bytes."""
        return sum(size for _name, _code, size in self._entries)

    def pack(self, args: Mapping[str, int]) -> bytes:
        """Validate and encode runtime arguments in declared field order."""
        wanted = set(self.names)
        missing = [name for name in self.names if name not in args]
        unexpected = sorted(set(args) - wanted)
        if missing or unexpected:
            raise ValueError(
                "runtime args do not match the packed ABI "
                f"(missing={missing}, unexpected={unexpected})")
        chunks = []
        for name, code, size in self._entries:
            if name is None:
                chunks.append(b"\x00" * size)
            else:
                chunks.append(struct.pack("<" + code, int(args[name])))
        return b"".join(chunks)


@dataclass(frozen=True)
class TilingContract:
    """Parameter roles and runtime ABI required by one compute implementation.

    ``inner_block_fields`` names values embedded in generated source, while
    ``tile_geometry_fields`` names runtime dispatch choices. The contract does
    not decide either set: fixed-InnerBlock plugins validate their compiled
    values and select or accept TileGeometry before constructing runtime args
    through ``packed_layout``.
    """

    packed_layout: PackedLayout
    # Compile-time values injected by codegen as tl.constexpr arguments.
    inner_block_fields: FrozenSet[str] = frozenset()
    # Runtime outer-tile choices selected by callers, plans or pruning.
    tile_geometry_fields: FrozenSet[str] = frozenset()
    # External config spelling -> canonical field name; not a global alias map.
    config_aliases: Optional[Mapping[str, str]] = None

    def __post_init__(self) -> None:
        """Freeze parameter roles and external spelling aliases."""
        object.__setattr__(self, "inner_block_fields", frozenset(self.inner_block_fields))
        object.__setattr__(self, "tile_geometry_fields", frozenset(self.tile_geometry_fields))
        object.__setattr__(self, "config_aliases",
                           _readonly_mapping(self.config_aliases))

    @property
    def packed_size(self) -> int:
        """Return the runtime ABI payload size in bytes."""
        return self.packed_layout.size

    @property
    def fields(self) -> FrozenSet[str]:
        """Return every structured tiling field declared by the contract."""
        return self.inner_block_fields | self.tile_geometry_fields

    def canonical_config_name(self, name: str) -> str:
        """Translate an external config spelling to a canonical field name."""
        return self.config_aliases.get(name, name)

    def pack(self, runtime: RuntimeTiling) -> bytes:
        """Encode shape-specific runtime args in this contract's ABI order."""
        return self.packed_layout.pack(runtime.args)


@dataclass(frozen=True)
class ResolvedTiling:
    """One selection resolved against concrete tensor shapes."""

    contract: TilingContract
    selection: TilingSelection
    runtime: RuntimeTiling

    @property
    def tilecnt(self) -> int:
        """Return the number of runtime tiles."""
        return self.runtime.tilecnt

    @property
    def packed_args(self) -> bytes:
        """Encode the structured runtime arguments through the contract ABI."""
        return self.contract.pack(self.runtime)

    @property
    def inner_block(self) -> Mapping[str, int]:
        """Return the selected compile-time InnerBlock."""
        return self.selection.inner_block

    @property
    def tile_geometry(self) -> Mapping[str, int]:
        """Return the selected runtime TileGeometry."""
        return self.selection.tile_geometry


@dataclass(frozen=True)
class TilingProblem:
    """Read-only build context interpreted by one op tiling plugin.

    The generic selector deliberately carries tensors and semantic attributes
    without deriving op-specific dimensions. Each plugin is the sole owner of
    its shape interpretation.
    """

    op_type: str
    inputs: Sequence[torch.Tensor]
    outputs: Sequence[torch.Tensor]
    hardware: Optional[Any]
    intended_block_dim: int
    semantic_attrs: Optional[Mapping[str, Any]] = None

    def __post_init__(self) -> None:
        """Freeze tensor lists and semantic attributes and validate launch width."""
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(
            self, "semantic_attrs", _readonly_mapping(self.semantic_attrs))
        if int(self.intended_block_dim) <= 0:
            raise ValueError("intended_block_dim must be positive")


@dataclass(frozen=True)
class ResourceEstimate:
    """Resident on-chip resources required by one InnerBlock."""

    ub_bytes: Optional[int] = None
    l1_bytes: Optional[int] = None
    l0a_bytes: Optional[int] = None
    l0b_bytes: Optional[int] = None
    l0c_bytes: Optional[int] = None
    aic_parallelism_limit: Optional[int] = None
    aiv_parallelism_limit: Optional[int] = None
    engine: Optional[Literal["aic", "aiv"]] = None


@dataclass(frozen=True)
class WorkEstimate:
    """Raw dispatch facts used by the current analytical scorer.

    Keeping work facts separate from ordering lets the selector change its
    scoring policy without moving shape logic back out of the plugins.
    """

    logical_work: int
    executed_work: int
    tile_volume: int
    padding: int


class OpTilingSpec(Protocol):
    """Complete tiling behavior supplied by one scheduling plugin."""

    key: str
    policy_version: str
    contract: TilingContract
    engine: Literal["aic", "aiv"]
    buffer_depths: Mapping[str, int]
    default_configs: Sequence[Mapping[str, int]]

    def baseline(
        self, problem: TilingProblem, request: TilingRequest
    ) -> TilingSelection:
        """Return the default selection after applying caller constraints."""
        ...

    def generate_inner_blocks(
        self, problem: TilingProblem, request: TilingRequest
    ) -> Iterable[Mapping[str, int]]:
        """Return ordered InnerBlock candidates accepted by the plugin."""
        ...

    def generate_tile_geometries(
        self,
        problem: TilingProblem,
        inner_block: Mapping[str, int],
        request: TilingRequest,
    ) -> Iterable[Mapping[str, int]]:
        """Return ordered geometries compatible with one InnerBlock."""
        ...

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Derive shape-specific runtime arguments and tile count."""
        ...

    def estimate_resources(
        self, problem: TilingProblem, inner_block: Mapping[str, int]
    ) -> ResourceEstimate:
        """Estimate resident hardware resources for one InnerBlock."""
        ...

    def estimate_work(
        self,
        problem: TilingProblem,
        selection: TilingSelection,
        runtime: RuntimeTiling,
    ) -> WorkEstimate:
        """Return analytical work facts for one complete selection."""
        ...

    def tile_footprint(
        self,
        resolved: ResolvedTiling,
        tile_id: int,
        tensor,
        *,
        role: str,
        index: int,
    ) -> Optional[TileFootprint]:
        """Describe one tile's access; None requires conservative dependencies.

        Return None when the range cannot be determined from static tiling and
        the supplied tensor view. The graph treats this as whole-tensor access,
        never as an absent dependency.
        """
        ...


def resolve_tiling(
    spec: OpTilingSpec,
    problem: TilingProblem,
    request: TilingRequest,
) -> ResolvedTiling:
    """Resolve one request through the plugin's canonical selection path."""
    selection = spec.baseline(problem, request)
    return resolve_selection(spec, problem, selection)


def resolve_selection(
    spec: OpTilingSpec,
    problem: TilingProblem,
    selection: TilingSelection,
) -> ResolvedTiling:
    """Resolve one complete selection without returning to request semantics."""
    runtime = spec.resolve(problem, selection)
    return ResolvedTiling(spec.contract, selection, runtime)


def _int_mapping(name: str, values: Optional[Mapping[str, int]]) -> Dict[str, int]:
    """Validate and copy one structured integer parameter mapping."""
    try:
        raw = dict(values or {})
    except (TypeError, ValueError) as exc:
        raise TypeError(f"tiling.{name} must be a mapping of str -> int") from exc
    out = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise TypeError(f"tiling.{name} keys must be strings, got {key!r}")
        if not isinstance(value, Integral) or isinstance(value, bool):
            raise TypeError(
                f"tiling.{name}[{key!r}] must be an integer, got {value!r}")
        out[key] = int(value)
    return out


def normalize_request(request: TilingRequest, contract: TilingContract) -> TilingRequest:
    """Assign every requested field to its contract-declared role."""
    inner = _int_mapping("inner_block", request.inner_block)
    geometry = _int_mapping("tile_geometry", request.tile_geometry)

    def place(raw_name: str, value: int, declared_role: Optional[str] = None) -> None:
        """Place one validated field into its contract-declared role."""
        name = raw_name
        if name in contract.inner_block_fields:
            role, target = "inner_block", inner
        elif name in contract.tile_geometry_fields:
            role, target = "tile_geometry", geometry
        else:
            raise ValueError(
                f"contract has no tiling field {raw_name!r}; "
                f"inner={sorted(contract.inner_block_fields)}, "
                f"geometry={sorted(contract.tile_geometry_fields)}")
        if declared_role is not None and role != declared_role:
            raise ValueError(
                f"{raw_name!r} belongs to {role}, not {declared_role}, for "
                "this contract")
        if name in target and target[name] != value:
            raise ValueError(f"tiling field {name!r} has conflicting values")
        target[name] = value

    explicit_inner = inner.copy()
    explicit_geometry = geometry.copy()
    inner.clear()
    geometry.clear()
    for name, value in explicit_inner.items():
        place(name, value, "inner_block")
    for name, value in explicit_geometry.items():
        place(name, value, "tile_geometry")
    return replace(request, inner_block=inner or None,
                   tile_geometry=geometry or None)


def validate_spec(
    op_type: str,
    spec: OpTilingSpec,
    expected: TilingContract,
    expected_key: Optional[str] = None,
) -> None:
    """Validate a tiling plugin before resolving it for a concrete op."""
    key = getattr(spec, "key", None)
    if not isinstance(key, str) or not key:
        raise TypeError(f"tiling spec for op_type={op_type!r} must have a non-empty key")
    if expected_key is not None and key != expected_key:
        raise ValueError(
            f"tiling spec {key!r} cannot replace {expected_key!r} for "
            f"op_type={op_type!r}")
    if not callable(getattr(spec, "resolve", None)):
        raise TypeError(
            f"tiling spec {key!r} for op_type={op_type!r} must define resolve()"
        )
    actual = getattr(spec, "contract", None)
    if not isinstance(actual, TilingContract):
        raise TypeError(
            f"tiling spec {key!r} for op_type={op_type!r} must declare "
            "a TilingContract"
        )
    if actual != expected:
        raise ValueError(
            f"tiling spec {key!r} is incompatible with op_type={op_type!r}: "
            f"expected contract {expected!r}, got {actual!r}"
        )


def validate_resolved_tiling(
    op_type: str,
    spec: OpTilingSpec,
    resolved: ResolvedTiling,
    expected: TilingContract,
) -> ResolvedTiling:
    """Validate and normalize the result returned by ``spec.resolve``."""
    spec_key = spec.key
    if not isinstance(resolved, ResolvedTiling):
        raise TypeError(
            f"tiling spec {spec_key!r} for op_type={op_type!r} must return "
            f"ResolvedTiling, got {type(resolved).__name__}"
        )
    if resolved.contract != expected:
        raise ValueError(
            f"tiling spec {spec_key!r} for op_type={op_type!r} returned "
            f"contract={resolved.contract!r}; expected {expected!r}"
        )
    if (
        not isinstance(resolved.tilecnt, Integral)
        or isinstance(resolved.tilecnt, bool)
        or int(resolved.tilecnt) <= 0
    ):
        raise ValueError(
            f"tiling spec {spec_key!r} for op_type={op_type!r} returned invalid "
            f"tilecnt={resolved.tilecnt!r}; expected a positive integer"
        )
    packed_args = bytes(resolved.packed_args)
    if len(packed_args) != expected.packed_size:
        raise ValueError(
            f"tiling spec {spec_key!r} for op_type={op_type!r} returned "
            f"{len(packed_args)} packed bytes; expected {expected.packed_size}"
        )
    try:
        inner_block = dict(resolved.selection.inner_block)
        tile_geometry = dict(resolved.selection.tile_geometry)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"tiling spec {spec_key!r} for op_type={op_type!r} returned "
            "an invalid selection mapping"
        ) from exc
    if frozenset(inner_block) != expected.inner_block_fields:
        raise ValueError(
            f"tiling spec {spec_key!r} returned inner block fields "
            f"{sorted(inner_block)!r}; expected {sorted(expected.inner_block_fields)!r}"
        )
    if frozenset(tile_geometry) != expected.tile_geometry_fields:
        raise ValueError(
            f"tiling spec {spec_key!r} returned tile geometry fields "
            f"{sorted(tile_geometry)!r}; expected {sorted(expected.tile_geometry_fields)!r}"
        )
    for key, value in {**inner_block, **tile_geometry, **dict(resolved.runtime.args)}.items():
        if not isinstance(value, Integral) or isinstance(value, bool):
            raise TypeError(
                f"tiling spec {spec_key!r} for op_type={op_type!r} returned "
                f"non-integer tiling value {key}={value!r}"
            )
    return ResolvedTiling(
        contract=expected,
        selection=TilingSelection(
            inner_block={key: int(value) for key, value in inner_block.items()},
            tile_geometry={key: int(value) for key, value in tile_geometry.items()}),
        runtime=RuntimeTiling(
            args={key: int(value) for key, value in resolved.runtime.args.items()},
            tilecnt=int(resolved.tilecnt)),
    )


def validate_user_tiling_fields(
    op_type: str,
    tiling: TilingRequest,
    contract: "TilingContract",
) -> None:
    """Reject a pin the contract does not expose, by name.

    This is where a typo or a config copied from another op is caught, and the
    message has to be enough to fix it without reading the contract.
    """
    try:
        normalize_request(tiling, contract)
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"op_type={op_type!r}: {exc}") from exc


def validate_resolved_assertions(
    op_type: str,
    spec_key: str,
    tiling: TilingRequest,
    resolved: ResolvedTiling,
    contract: Optional["TilingContract"] = None,
) -> None:
    """Confirm what the caller asked for actually came out.

    InnerBlock and TileGeometry requests are both assertions on the resolved
    selection. A mismatch means the selected spec cannot produce the request.
    """
    normalized = normalize_request(tiling, contract) if contract is not None else tiling
    requested = {**dict(normalized.inner_block or {}),
                 **dict(normalized.tile_geometry or {})}
    produced = {**dict(resolved.inner_block), **dict(resolved.tile_geometry)}
    for name, value in sorted(requested.items()):
        if name in produced and produced[name] == value:
            continue
        role = ("InnerBlock" if contract is not None and
                name in contract.inner_block_fields else "TileGeometry")
        raise ValueError(
            f"{name}={value} does not match spec {spec_key!r} result "
            f"{produced.get(name)!r} for op_type={op_type!r}; it is a {role} "
            "request that this spec cannot satisfy."
        )


def coerce_tiling(
    contract: TilingContract,
    tiling: Optional[TilingRequest] = None,
    **fields: Optional[int],
) -> TilingRequest:
    """Merge ``tiling=`` with the flat ``BLOCK_*=`` kwargs a ``make_*`` collected.

    The flat spelling wins: it is written at the call site, while ``tiling=``
    is usually a shared object.  Setting the same name both ways is an error
    rather than a silent preference.
    """
    base = normalize_request(tiling or TilingRequest(), contract)
    given = {name: int(value) for name, value in fields.items()
             if value is not None}
    unknown = sorted(set(given) - contract.fields)
    if unknown:
        raise ValueError(
            f"contract has no tiling fields {unknown}; "
            f"known fields are {sorted(contract.fields)}")
    clashing = sorted(set(given) & base.pinned_names())
    if clashing:
        raise ValueError(
            f"{clashing} set both as a keyword and in tiling=; drop one so the "
            "intended value is unambiguous"
        )
    inner = {name: value for name, value in given.items()
             if name in contract.inner_block_fields}
    geometry = {name: value for name, value in given.items()
                if name in contract.tile_geometry_fields}
    return base.with_inner_block(**inner).with_tile_geometry(**geometry)


def pack_i32(*values: int) -> bytes:
    """Encode integers as a little-endian int32 sequence."""
    return struct.pack("<" + "i" * len(values), *[int(v) for v in values])
