# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Cacheline-isolated physical layout for the tile scoreboard on Ascend.

Background
----------
The Triton-distributed tile scoreboard consists of several tile slots per
(layer, task); a slot value of ``TILE_READY_SIGNAL`` means that tile has
completed. On Ascend, AIC tasks write signals with ``dl.ascend.st_dev/st_io``
while AIV tasks may use plain ``tl.store``; when multiple cores (AIC / AIV /
mixed) execute concurrently and adjacent slots land in the same hardware
cacheline, ``st_io`` writes from different cores stomp on each other, and the
direct-write semantics of ``st_dev`` on 910B/910C require 128B address
alignment -- otherwise it may appear that nothing was written to the given
address at all, causing dependents to misjudge readiness.

Solution (this module + the Ascend Scoreboard aggregate class)
--------------------------------------------------------------
All logical coordinates (deps table ``[l, r)`` ranges, the ``tile_id`` passed
to release, layer/task indices) keep the "one slot == one logical unit"
semantics unchanged; each logical slot is merely mapped to an exclusive
cacheline-aligned cell in the physical buffer::

    physical_flat_idx = logical_flat_idx * slot_stride
    slot_stride       = cacheline_bytes // itemsize    # e.g. 256 B / 4 B = 64

So a scoreboard with logical shape=[L, T, P] (layer, task, tile) has a
physical buffer of L*T*P*slot_stride int32 elements, presented via
``as_strided`` as shape=[L, T, P] / stride=[T*P*ss, P*ss, ss] -- i.e. "each
logical element owns a full cacheline". The difference from the contiguous
layout is encapsulated in two places:

  * Host side: this module allocates the buffer and builds the strided view;
    when the scheduler encodes deps it uses ``logical_strides`` (pure logical
    row-major, exactly identical to the old contiguous layout).
  * Kernel side: the Ascend Scoreboard aggregate class
    (mega_triton_kernel/kernels/task_context.py) multiplies logical
    offsets by ``SLOT_STRIDE`` inside wait_deps / task_scoredboard_start /
    release_tile before touching memory. Task kernels (linear.py /
    activation.py, etc.) only call ``scoreboard.release_tile(tbi, tile_id)``
    / ``wait_deps(tbi)`` and are completely unaware of the physical layout.

Switch
------
Environment variable ``TRITON_ASCEND_SCOREBOARD_CACHELINE_BYTES``
(default ``DEFAULT_CACHELINE_BYTES = 4`` on NPU, giving ``slot_stride = 1``
contiguous layout; set to ``128`` or ``256`` to isolate slots per cacheline):
  * 256    -> slot_stride = 64, each slot owns an exclusive 256 B cell;
  * 128    -> slot_stride = 32;
  * 0 / 4  -> slot_stride = 1, degenerating to the fully contiguous original
              layout.
Non-NPU devices (CUDA, CPU, etc.) force slot_stride = 1, matching upstream
behavior.
"""

import os

import torch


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

    Kept as a pure function so the layout math can be unit-tested without
    touching a device.  ``cacheline_bytes <= 0`` or ``itemsize <= 0`` forces
    the degenerate contiguous layout; a cacheline smaller than one element
    also degrades to slot_stride 1.
    """
    if cacheline_bytes <= 0 or itemsize <= 0:
        return 1
    return max(1, cacheline_bytes // itemsize)


class ScoreboardLayout:
    """One-cacheline-per-slot physical layout of the tile scoreboard.

    Attributes
    ----------
    logical_shape : tuple       logical shape (L, T, P)
    logical_strides : tuple     logical row-major strides (used by deps
                                encoding, consistent with the contiguous layout)
    slot_stride : int           number of int32 cells per logical slot (>= 1)
    buffer : torch.Tensor|None  physical buffer (None when slot_stride == 1;
                                allocate the view directly instead)
    tensor : torch.Tensor       scoreboard for DSL / debugging: when
                                slot_stride > 1 this is the as_strided view
                                [L, T, P]/(T*P*ss, P*ss, ss), otherwise the
                                contiguous [L, T, P].
    """

    DEFAULT_CACHELINE_BYTES = 4
    ENV_CACHELINE = "TRITON_ASCEND_SCOREBOARD_CACHELINE_BYTES"

    def __init__(self, logical_shape, device=None, cacheline_bytes=None, dtype=torch.int32):
        self.logical_shape = tuple(int(x) for x in logical_shape)
        self.logical_strides = _logical_strides(self.logical_shape)
        self.itemsize = torch.tensor(0, dtype=dtype).element_size()
        if cacheline_bytes is None:
            if self.ENV_CACHELINE in os.environ:
                cacheline_bytes = int(os.environ[self.ENV_CACHELINE])
            elif _is_npu_device(device):
                cacheline_bytes = self.DEFAULT_CACHELINE_BYTES
            else:
                cacheline_bytes = 0
        # No cacheline padding on non-NPU devices (keeps byte-for-byte parity
        # with the upstream CUDA path).
        if not _is_npu_device(device):
            cacheline_bytes = 0
        self.cacheline_bytes = max(0, int(cacheline_bytes))
        # A cacheline smaller than a whole number of elements degrades to the
        # minimum of 1 (= contiguous layout).
        self.slot_stride = _slot_stride_of(self.cacheline_bytes, self.itemsize)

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
        """(layer, task, tile, ...) -> flat logical slot index (used by deps /
        kernels)."""
        if not isinstance(indices, (tuple, list)):
            indices = (indices,)
        assert len(indices) == len(self.logical_shape), (indices, self.logical_shape)
        return sum(i * s for i, s in zip(indices, self.logical_strides))

    def __repr__(self):
        return (f"ScoreboardLayout(logical_shape={self.logical_shape}, "
                f"slot_stride={self.slot_stride}, view_strides={tuple(self.tensor.stride())})")


__all__ = ["ScoreboardLayout", "_logical_strides", "_slot_stride_of"]
