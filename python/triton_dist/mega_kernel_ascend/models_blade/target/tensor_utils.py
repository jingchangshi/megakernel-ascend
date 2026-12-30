# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L0 pure tensor-metadata, shape-view, and byte-overlap helpers shared by tiling plugins.

Zero dependencies on higher layers (operators, ir, planning, scheduling, runtime, serving,
models, or legacy memory/input_shapes/model_builder) and zero device probes on import.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from .spec import MAX_BYTES


def _dtype(dtype):
    from triton_dist.mega_triton_kernel.core.op_graph import DType as _OpDType, dtype_size

    names = {
        "float16": 0,
        "half": 0,
        "bfloat16": 1,
        "float32": 2,
        "float": 2,
        "int32": 3,
        "int": 3,
        "int64": 4,
        "long": 4,
        "float8_e4m3fn": 5,
        "float8_e8m0fnu": 6,
        "int8": 7,
        "uint8": 8,
        "bool": 8,
    }
    if str(dtype).removeprefix("torch.") == "float8_e4m3fnuz":
        raise ValueError("float8_e4m3fnuz is not equivalent to FP8_E4M3 (float8_e4m3fn)")
    value = dtype if isinstance(dtype, int) else names.get(str(dtype).removeprefix("torch."), -1)
    dtype_size(value)
    return _OpDType(value)


def _validate_desc(desc):
    size = desc.bytes()
    if int(desc.layout) not in (0, 1):
        raise ValueError("invalid tensor layout")
    if len(desc.stride) != len(desc.shape) or any(
        type(s) is not int or not 0 <= s <= MAX_BYTES for s in desc.stride
    ):
        raise ValueError("tensor strides must match shape and be nonnegative int64 values")
    return size


def _desc(shape, dtype, layout=0, strides=None):
    from triton_dist.mega_triton_kernel.core.op_graph import LayoutTag, TensorDesc

    layout = LayoutTag(layout)
    shape = list(shape)
    desc = TensorDesc(
        shape=shape,
        dtype=_dtype(dtype),
        layout=layout,
        stride=TensorDesc.default_stride(shape, layout) if strides is None else list(strides),
    )
    _validate_desc(desc)
    return desc


@dataclass(frozen=True, eq=False)
class TensorRef:
    """Managed logical storage with no eager device allocation."""

    name: str
    shape: tuple
    dtype: object
    device: object
    owner: object
    layout: int = 0
    strides: tuple = None
    pool_hint: int = 1
    init_data: bytes = None

    def __post_init__(self):
        desc = _desc(self.shape, self.dtype, self.layout, self.strides)
        object.__setattr__(self, "shape", tuple(desc.shape))
        object.__setattr__(self, "strides", tuple(desc.stride))
        if int(self.pool_hint) not in (0, 1, 3, 4):
            raise ValueError("TensorRef requires a managed GM or SHMEM pool")
        if self.init_data is not None:
            if int(self.pool_hint) in (3, 4):
                raise ValueError("SHMEM initialization belongs to the borrowed heap, not tensor init_data")
            if not isinstance(self.init_data, bytes) or len(self.init_data) > desc.bytes():
                raise ValueError("init_data must be bytes within the tensor byte capacity")

    @property
    def ndim(self):
        return len(self.shape)

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        from triton_dist.mega_triton_kernel.core.op_graph import dtype_size

        return dtype_size(_dtype(self.dtype))

    @property
    def nbytes(self):
        return self.numel() * self.element_size()

    def stride(self, dim=None):
        return self.strides if dim is None else self.strides[dim]

    def is_contiguous(self):
        from triton_dist.mega_triton_kernel.core.op_graph import TensorDesc

        return list(self.strides) == TensorDesc.default_stride(self.shape)

    def data_ptr(self):
        raise RuntimeError("TensorRef has no data_ptr; prepare() binds its storage")


def canonical_tensor(tensor):
    """Source capture identity: follow the complete Python _base chain."""
    tensor = getattr(tensor, "_td_physical_tensor", tensor)
    while getattr(tensor, "_base", None) is not None:
        tensor = tensor._base
    return tensor


def storage_key(tensor):
    tensor = getattr(tensor, "_td_physical_tensor", tensor)
    if isinstance(tensor, TensorRef):
        return ("logical", id(tensor))
    storage = getattr(tensor, "untyped_storage", None)
    return ("storage", storage()._cdata) if storage else ("object", id(canonical_tensor(tensor)))


def storage_offset(tensor):
    tensor = getattr(tensor, "_td_physical_tensor", tensor)
    fn = getattr(tensor, "storage_offset", None)
    return int(fn()) if fn else 0


def tensors_overlap(a, b):
    """Byte-range validation that also works after capture discards storage."""
    a, b = getattr(a, "_td_physical_tensor", a), getattr(b, "_td_physical_tensor", b)
    if a.device != b.device or not a.numel() or not b.numel():
        return False
    if isinstance(a, TensorRef) or isinstance(b, TensorRef):
        return a is b
    if hasattr(a, "untyped_storage") and hasattr(b, "untyped_storage"):
        if storage_key(a) == storage_key(b):
            a_start, b_start = storage_offset(a) * a.element_size(), storage_offset(b) * b.element_size()
        elif not a.untyped_storage().nbytes() or not b.untyped_storage().nbytes():
            return False
        else:
            a_start, b_start = a.data_ptr(), b.data_ptr()
    else:
        a_start, b_start = a.data_ptr(), b.data_ptr()
    return (
        a_start < b_start + b.numel() * b.element_size()
        and b_start < a_start + a.numel() * a.element_size()
    )


def normalize_input_shapes(inputs, overrides=None):
    """Source capture normalization, with unchanged inputs filled positionally."""
    normalized = {}
    for index, shape in (overrides or {}).items():
        index = int(index)
        if not 0 <= index < len(inputs):
            raise IndexError(f"input shape override index {index} is outside the {len(inputs)} inputs")
        normalized[index] = tuple(int(dim) for dim in shape)
    return (
        tuple(normalized.get(i, tuple(int(dim) for dim in tensor.shape)) for i, tensor in enumerate(inputs))
        if normalized
        else ()
    )


def physical_tensor(tensor):
    return tensor.tensor if isinstance(tensor, InputShapeView) else tensor


def tensor_layout(tensor):
    from triton_dist.mega_triton_kernel.core.op_graph import LayoutTag, TensorDesc

    tensor = tensor.descriptor if isinstance(tensor, InputShapeView) else tensor
    layout = getattr(tensor, "layout", None)
    if isinstance(layout, int):
        return LayoutTag(layout)
    strides = tuple(tensor.stride())
    if (
        strides != tuple(TensorDesc.default_stride(tensor.shape))
        and strides == tuple(TensorDesc.default_stride(tensor.shape, LayoutTag.ColMajor))
    ):
        return LayoutTag.ColMajor
    return LayoutTag.RowMajor


@dataclass(frozen=True, eq=False)
class InputShapeView:
    """TensorDesc-like view used only by schema/tiling and dependency analysis."""

    tensor: object
    shape: tuple
    descriptor: object = None

    def __post_init__(self):
        from triton_dist.mega_triton_kernel.core.op_graph import TensorDesc

        object.__setattr__(self, "shape", tuple(self.shape))
        descriptor = self.tensor if self.descriptor is None else self.descriptor
        object.__setattr__(self, "descriptor", descriptor)
        strides = (
            descriptor.stride()
            if tuple(descriptor.shape) == self.shape
            else TensorDesc.default_stride(self.shape, tensor_layout(descriptor))
        )
        object.__setattr__(self, "_strides", tuple(strides))

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def _td_physical_tensor(self):
        return self.tensor

    def numel(self):
        return math.prod(self.shape)

    @property
    def nbytes(self):
        return self.numel() * self.element_size()

    def stride(self, dim=None):
        return self._strides if dim is None else self._strides[dim]

    def is_contiguous(self):
        from triton_dist.mega_triton_kernel.core.op_graph import TensorDesc

        return self._strides == tuple(TensorDesc.default_stride(self.shape))

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "tensor"), name)


def input_view(tensor, index, shapes, descriptor=None):
    if index >= len(shapes):
        return tensor
    descriptor = tensor if descriptor is None else descriptor
    shape = tuple(shapes[index])
    if (
        tuple(descriptor.shape) == shape == tuple(tensor.shape)
        and tuple(descriptor.stride()) == tuple(tensor.stride())
    ):
        return tensor
    return InputShapeView(physical_tensor(tensor), shape, descriptor)


def resolve_input_tensors(inputs, shapes=(), descriptors=None):
    return tuple(
        input_view(tensor, i, shapes, None if descriptors is None else descriptors[i])
        for i, tensor in enumerate(inputs)
    )
