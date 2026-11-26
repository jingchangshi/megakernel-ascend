# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Per-input metadata views; registered tensors always describe physical storage."""
from dataclasses import dataclass
import math


def normalize_input_shapes(inputs, overrides=None):
    """Source capture normalization, with unchanged inputs filled positionally.

    Shape products need not equal the allocation's element count: packed U8
    weights are a source-supported use.
    """
    normalized = {}
    for index, shape in (overrides or {}).items():
        index = int(index)
        if not 0 <= index < len(inputs):
            raise IndexError(f"input shape override index {index} is outside the {len(inputs)} inputs")
        normalized[index] = tuple(int(dim) for dim in shape)
    return tuple(normalized.get(i, tuple(int(dim) for dim in tensor.shape))
                 for i, tensor in enumerate(inputs)) if normalized else ()


def physical_tensor(tensor):
    return tensor.tensor if isinstance(tensor, InputShapeView) else tensor


def tensor_layout(tensor):
    from triton_dist.mega_triton_kernel.core.op_graph import LayoutTag, TensorDesc
    tensor = tensor.descriptor if isinstance(tensor, InputShapeView) else tensor
    layout = getattr(tensor, "layout", None)
    if isinstance(layout, int):
        return LayoutTag(layout)
    strides = tuple(tensor.stride())
    if (strides != tuple(TensorDesc.default_stride(tensor.shape)) and
            strides == tuple(TensorDesc.default_stride(tensor.shape, LayoutTag.ColMajor))):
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
        strides = (descriptor.stride() if tuple(descriptor.shape) == self.shape else
                   TensorDesc.default_stride(self.shape, tensor_layout(descriptor)))
        object.__setattr__(self, "_strides", tuple(strides))

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def _td_physical_tensor(self):
        # Byte-range/owner helpers must never use logical element counts.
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
    if tuple(descriptor.shape) == shape == tuple(tensor.shape) and tuple(descriptor.stride()) == tuple(tensor.stride()):
        return tensor
    return InputShapeView(physical_tensor(tensor), shape, descriptor)


def resolve_input_tensors(inputs, shapes=(), descriptors=None):
    return tuple(input_view(tensor, i, shapes, None if descriptors is None else descriptors[i])
                 for i, tensor in enumerate(inputs))
