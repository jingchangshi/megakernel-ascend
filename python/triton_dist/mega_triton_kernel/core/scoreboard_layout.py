# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Physical layout and single-source constants for the Ascend tile scoreboard.

Background
----------
Each logical operator instance ``(layer_id, task_id)`` produces ``num_tiles``
output tiles. On Ascend, AIC and AIV workers synchronize via a compact 1D
scoreboard buffer and a flat dependency range table:

  * Host side: ``enque_tasks_ascend`` computes a deterministic 1D prefix-sum
    base address ``op_sb_base[(layer_id, task_id)]`` across all queued ops,
    allocates a 1D compact logical scoreboard of length ``total_logical_slots``,
    stores ``task_sb_base`` directly in slot ``[1]`` of each Ascend task
    descriptor, and encodes each dependency as a flat half-open interval
    ``[dep_base + start_tiles, dep_base + end_tiles)``.
  * Kernel side: Ascend ``Scoreboard`` multiplies logical slot indices by
    ``SLOT_STRIDE = tl.constexpr(ASCEND_SCOREBOARD_SLOT_STRIDE)`` inside
    ``wait_deps`` and ``release_tile``. ``TASK_ID``/``NUM_TILES`` grid bounds
    are eliminated completely.

Static Hardware Constant
------------------------
``ASCEND_SCOREBOARD_SLOT_STRIDE = 1`` is statically baked as a single source of
truth (no environment-variable switches). On Ascend 950, direct device
store/load synchronization primitives (``dl.ascend.st_dev``) permit compact
stride ``1``; changing isolation granularity for hardware experiments requires
editing only this constant, which automatically invalidates ``_dsl_src`` and the
``compile_dispatch`` cache. ``_slot_stride_of`` and explicit ``slot_stride`` on
``ScoreboardLayout`` are retained for offline strided-view unit tests.
"""

import torch

# Number of int32 words per dependency entry: (start_slot, end_slot).
SCOREBOARD_DEP_STRIDE: int = 2

# Hardware-preset int32 stride per logical scoreboard slot on Ascend 950.
ASCEND_SCOREBOARD_SLOT_STRIDE: int = 1


def _is_npu_device(device) -> bool:
    """True when the target is an Ascend NPU. An explicit device is matched by
    name only; when None, fall back to probing torch_npu."""
    if device is not None:
        return "npu" in str(device)
    return hasattr(torch, "npu") and torch.npu.is_available()


def _logical_strides(shape) -> tuple:
    """Logical row-major strides of ``shape`` (element units)."""
    strides = [1] * len(shape)
    prod = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = prod
        prod *= int(shape[i])
    return tuple(strides)


def _slot_stride_of(cacheline_bytes: int, itemsize: int) -> int:
    """int32 cells per logical scoreboard slot (>= 1; 1 == contiguous layout).

    Kept as a pure helper so strided-view geometry math can be unit-tested
    offline without device hardware.
    """
    if cacheline_bytes <= 0 or itemsize <= 0:
        return 1
    return max(1, cacheline_bytes // itemsize)


class ScoreboardLayout:
    """Physical buffer & view manager for the tile scoreboard.

    Attributes
    ----------
    logical_shape : tuple       logical shape (e.g. ``(total_logical_slots,)``)
    logical_strides : tuple     logical row-major strides (used by deps encoding)
    slot_stride : int           number of int32 cells per logical slot (>= 1)
    buffer : torch.Tensor|None  underlying 1D physical buffer when ``slot_stride > 1``
    tensor : torch.Tensor       contiguous tensor when ``slot_stride == 1``, else
                                strided view over ``buffer``
    """

    def __init__(self, logical_shape, device=None, *, slot_stride=None, dtype=torch.int32):
        self.logical_shape = tuple(int(x) for x in logical_shape)
        self.logical_strides = _logical_strides(self.logical_shape)
        self.itemsize = torch.tensor(0, dtype=dtype).element_size()

        if slot_stride is None:
            resolved_stride = ASCEND_SCOREBOARD_SLOT_STRIDE if _is_npu_device(device) else 1
        else:
            resolved_stride = int(slot_stride)
            if resolved_stride < 1:
                raise ValueError(f"slot_stride must be >= 1, got {resolved_stride}")
        self.slot_stride = resolved_stride

        num_slots = 1
        for d in self.logical_shape:
            num_slots *= d
        self.num_slots = num_slots

        dev = device
        if dev is None:
            if hasattr(torch, "npu") and torch.npu.is_available():
                dev = "npu:%d" % torch.npu.current_device()
            else:
                dev = torch.cuda.current_device()

        if self.slot_stride == 1:
            self.buffer = None
            self._tensor = torch.zeros(self.logical_shape, dtype=dtype, device=dev)
        else:
            self.buffer = torch.zeros(self.num_slots * self.slot_stride, dtype=dtype, device=dev)
            padded_strides = tuple(s * self.slot_stride for s in self.logical_strides)
            self._tensor = torch.as_strided(self.buffer, size=self.logical_shape, stride=padded_strides)

    @property
    def tensor(self):
        return self._tensor

    @property
    def slot_stride(self) -> int:
        return self._slot_stride

    @slot_stride.setter
    def slot_stride(self, value: int):
        self._slot_stride = int(value)

    def logical_slot(self, indices) -> int:
        """Logical coordinates -> flat logical slot index."""
        if not isinstance(indices, (tuple, list)):
            indices = (indices,)
        assert len(indices) == len(self.logical_shape), (indices, self.logical_shape)
        return sum(i * s for i, s in zip(indices, self.logical_strides))

    def __repr__(self):
        return (f"ScoreboardLayout(logical_shape={self.logical_shape}, "
                f"slot_stride={self.slot_stride}, view_strides={tuple(self.tensor.stride())})")


__all__ = [
    "ASCEND_SCOREBOARD_SLOT_STRIDE",
    "SCOREBOARD_DEP_STRIDE",
    "ScoreboardLayout",
    "_logical_strides",
    "_slot_stride_of",
]
