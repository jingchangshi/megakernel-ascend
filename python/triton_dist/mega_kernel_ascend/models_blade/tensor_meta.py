# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Model-agnostic tensor metadata, parameter specs, and shape-only helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Tuple

import torch

_NEXT_PTR = 0x100000
_FALLBACK_CONTEXT_GETTER: Optional[Callable[[], Any]] = None


def register_context_getter(getter: Optional[Callable[[], Any]]) -> None:
    """Register an optional ambient context lookup for legacy callers."""
    global _FALLBACK_CONTEXT_GETTER
    _FALLBACK_CONTEXT_GETTER = getter


def resolve_context(ctx: Any = None) -> Any:
    """Return explicit ``ctx`` if given, otherwise query the ambient hook."""
    if ctx is not None:
        return ctx
    if _FALLBACK_CONTEXT_GETTER is not None:
        return _FALLBACK_CONTEXT_GETTER()
    return None


def _reserve_storage(nbytes: int) -> int:
    """Reserve disjoint synthetic address ranges, including large weights."""
    global _NEXT_PTR
    pointer = _NEXT_PTR
    _NEXT_PTR += max(0x10000, ((nbytes + 0xFFFF) // 0x10000) * 0x10000)
    return pointer


def _product(values: Sequence[int]) -> int:
    """Return the product of shape extents for metadata view validation."""
    result = 1
    for value in values:
        result *= int(value)
    return result


def _dtype_size(dtype: torch.dtype) -> int:
    """Return the byte width used by shape-only resource accounting."""
    if dtype in (torch.float8_e4m3fn, torch.float8_e5m2,
                 getattr(torch, "float8_e8m0fnu", object()), torch.uint8,
                 torch.int8, torch.bool):
        return 1
    if dtype in (torch.float16, torch.bfloat16, torch.int16, torch.uint16):
        return 2
    if dtype in (torch.float32, torch.int32):
        return 4
    if dtype in (torch.float64, torch.int64):
        return 8
    return 2


@dataclass(frozen=True)
class ParameterSpec:
    """Describe a checkpoint name and the physical representation a kernel reads."""
    name: str
    shape: tuple
    dtype: torch.dtype
    layout: str = "plain"


class ShapeTensor:
    """Small tensor metadata object accepted by graph registration and tiling."""

    def __init__(self, shape: Sequence[int], dtype: torch.dtype = torch.bfloat16,
                 *, name: str = "", value: Any = None, no_reuse: bool = False):
        self.shape = tuple(int(x) for x in shape)
        self.dtype = dtype
        self.layout = "contiguous"
        self.name = name
        self._value = value
        self._ptr = _reserve_storage(self.nbytes)
        self._allocation = self
        self._device = torch.device("cpu")
        # Some control/data paths must keep a distinct physical allocation
        # even when the tile DAG proves a local lifetime gap.  The marker is
        # stored on the allocation root so all metadata views share it.
        self._no_reuse = bool(no_reuse)
        # Shape-only tensors carry metadata and synthetic addresses.  They
        # must never be mistaken for executable host tensors, but AscendC
        # host tiling is allowed to inspect their shape/dtype without a real
        # NPU allocation.
        self._shape_only = True

    def mark_no_reuse(self) -> "ShapeTensor":
        """Pin this logical allocation during graph storage planning."""
        self._allocation._no_reuse = True
        return self

    @property
    def ndim(self) -> int:
        """Return the logical rank."""
        return len(self.shape)

    def numel(self) -> int:
        """Return the logical element count without allocating storage."""
        result = 1
        for extent in self.shape:
            result *= max(int(extent), 0)
        return result

    def element_size(self) -> int:
        """Return scalar width for footprint and resource estimates."""
        return _dtype_size(self.dtype)

    @property
    def nbytes(self) -> int:
        """Return the logical storage size."""
        return self.numel() * self.element_size()

    def data_ptr(self) -> int:
        """Return a stable synthetic pointer for graph identity."""
        return self._ptr

    def stride(self) -> Tuple[int, ...]:
        """Return contiguous strides or the strides of a transposed view."""
        if hasattr(self, "_strides"):
            return self._strides
        values, running = [], 1
        for extent in reversed(self.shape):
            values.append(running)
            running *= max(int(extent), 1)
        return tuple(reversed(values))

    def swapaxes(self, axis0: int, axis1: int) -> "ShapeTensor":
        """Describe a transposed output view without allocating a token buffer."""
        if not -self.ndim <= axis0 < self.ndim or not -self.ndim <= axis1 < self.ndim:
            raise IndexError("swapaxes axis out of range")
        axis0, axis1 = axis0 % self.ndim, axis1 % self.ndim
        shape, strides = list(self.shape), list(self.stride())
        shape[axis0], shape[axis1] = shape[axis1], shape[axis0]
        strides[axis0], strides[axis1] = strides[axis1], strides[axis0]
        view = ShapeTensor(shape, self.dtype, name=self.name)
        view._ptr, view._allocation, view._device = self._ptr, self._allocation, self._device
        view._strides = tuple(strides)
        return view

    def reshape(self, *shape) -> "ShapeTensor":
        """Return a metadata view with the same synthetic storage identity."""
        if hasattr(self, "_strides"):
            raise ValueError("reshape of a transposed ShapeTensor requires materialization")
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        shape = tuple(int(value) for value in shape)
        if any(value < -1 for value in shape):
            raise ValueError("reshape dimensions must be non-negative or -1")
        unknown = [index for index, value in enumerate(shape) if value == -1]
        if len(unknown) > 1:
            raise ValueError("ShapeTensor.reshape accepts at most one -1")
        known = 1
        for value in shape:
            if value != -1:
                known *= value
        if unknown:
            if known == 0 or self.numel() % known:
                raise ValueError("reshape dimensions do not match numel")
            shape = shape[:unknown[0]] + (self.numel() // known,) + shape[unknown[0] + 1:]
        if self.numel() != _product(shape):
            raise ValueError("reshape dimensions do not match numel")
        view = ShapeTensor(shape, self.dtype, name=self.name, value=self._value)
        view._ptr = self._ptr
        view._allocation = self._allocation
        view._device = self._device
        return view

    def __getitem__(self, key):
        """Return a leading-dimension metadata view (EP expert shard)."""
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError("ShapeTensor only supports a leading-dim slice")
        if self.ndim == 0:
            raise IndexError("cannot slice a scalar ShapeTensor")
        start, stop, _ = key.indices(self.shape[0])
        if stop < start:
            raise IndexError("slice stop precedes start")
        if (start, stop) == (0, self.shape[0]):
            return self
        shape = (stop - start,) + self.shape[1:]
        view = ShapeTensor(shape, self.dtype, name=self.name, value=self._value)
        view._ptr = self._ptr + start * self.stride()[0] * self.element_size()
        view._allocation = self._allocation
        view._device = self._device
        if hasattr(self, "_strides"):
            view._strides = self._strides
        return view

    def is_contiguous(self) -> bool:
        """Check layout metadata, including transposed output views."""
        expected = 1
        for extent, stride in zip(reversed(self.shape), reversed(self.stride())):
            if extent == 0:
                return True
            if extent != 1 and stride != expected:
                return False
            expected *= extent
        return True

    def detach(self) -> "ShapeTensor":
        """Return an alias; shape metadata carries no autograd state."""
        return self.reshape(self.shape)

    def as_strided(self, size, stride, storage_offset=None) -> "ShapeTensor":
        """Support the same-layout aliases used by in-place AscendC entries."""
        if (tuple(size) != self.shape or tuple(stride) != self.stride()
                or storage_offset not in (None, 0)):
            raise ValueError("ShapeTensor.as_strided only supports same-layout aliases")
        return self.reshape(self.shape)

    def view(self, dtype):
        """Reinterpret equal-width metadata storage for signed/unsigned ABI aliases."""
        if _dtype_size(dtype) != self.element_size():
            raise ValueError("metadata dtype views require equal scalar widths")
        view = ShapeTensor(self.shape, dtype, name=self.name, value=self._value)
        view._ptr = self._ptr
        view._allocation = self._allocation
        view._device = self._device
        return view

    def reinterpret(self, dtype):
        """A raw workspace byte view; no device conversion is performed."""
        size = _dtype_size(dtype)
        if self.nbytes % size:
            raise ValueError("unaligned byte reinterpretation")
        view = ShapeTensor((self.nbytes // size,), dtype, name=self.name)
        view._ptr, view._allocation, view._device = self._ptr, self._allocation, self._device
        return view

    def item(self):
        """Return the scalar payload used by shape-only metadata tensors."""
        if self.numel() == 1 and self._value is not None:
            return self._value
        raise ValueError("ShapeTensor.item() requires an explicit scalar value")

    @property
    def device(self):
        """Expose a CPU device so graph construction remains host-only."""
        return self._device


def tensor(shape: Sequence[int], dtype: torch.dtype = torch.bfloat16,
           *, name: str = "", value: Any = None,
           no_reuse: bool = False, ctx: Any = None) -> ShapeTensor:
    """Allocate through ``ctx`` (or active ambient context), else construct metadata."""
    active = resolve_context(ctx)
    if active is not None:
        return active.tensor(shape, dtype, name=name, value=value,
                             no_reuse=no_reuse)
    return ShapeTensor(shape, dtype=dtype, name=name, value=value,
                       no_reuse=no_reuse)


def rows(value: ShapeTensor) -> int:
    """Flatten all dimensions except the final feature dimension."""
    return max(value.numel() // max(int(value.shape[-1]), 1), 1)


def workspace(name: str, size: int, *, ctx: Any = None):
    """Use the native default or an explicit runtime byte-size override."""
    active = resolve_context(ctx)
    if active is not None and hasattr(active, "workspace"):
        return active.workspace(name, size)
    return tensor((size,), torch.uint8, name=name, ctx=active)


__all__ = [
    "ParameterSpec",
    "ShapeTensor",
    "tensor",
    "rows",
    "workspace",
    "register_context_getter",
    "resolve_context",
    "_reserve_storage",
    "_product",
    "_dtype_size",
]
