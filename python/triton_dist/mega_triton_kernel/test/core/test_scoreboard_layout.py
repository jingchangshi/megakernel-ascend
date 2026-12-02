# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-side unit tests for the Ascend cacheline-isolated scoreboard layout."""

import os

import pytest
import torch

from triton_dist.mega_triton_kernel.core.scoreboard_layout import (
    ScoreboardLayout,
    _logical_strides,
    _slot_stride_of,
)


def test_slot_stride_pure_math():
    assert _slot_stride_of(256, 4) == 64
    assert _slot_stride_of(128, 4) == 32
    assert _slot_stride_of(64, 4) == 16
    assert _slot_stride_of(0, 4) == 1
    assert _slot_stride_of(4, 4) == 1
    assert _slot_stride_of(2, 4) == 1
    assert _slot_stride_of(0, 0) == 1


def test_logical_strides_row_major():
    assert _logical_strides((2, 3, 4)) == (12, 4, 1)
    assert _logical_strides((5,)) == (1,)
    assert _logical_strides((1,)) == (1,)


def test_layout_cpu_contiguous_matches_plain_tensor():
    layout = ScoreboardLayout(logical_shape=(2, 3, 4), device="cpu")
    assert layout.slot_stride == 1
    assert layout.logical_strides == (12, 4, 1)
    assert layout.buffer is None
    assert tuple(layout.tensor.shape) == (2, 3, 4)
    assert layout.tensor.is_contiguous()
    assert layout.logical_slot((1, 2, 3)) == 1 * 12 + 2 * 4 + 3
    assert layout.logical_slot([0, 0, 0]) == 0
    assert layout.logical_slot((1, 2, 3)) == 23


def test_env_knob_is_npu_only():
    os.environ["TRITON_ASCEND_SCOREBOARD_CACHELINE_BYTES"] = "256"
    try:
        layout = ScoreboardLayout(logical_shape=(2, 2, 2), device="cpu")
        assert layout.slot_stride == 1
    finally:
        os.environ.pop("TRITON_ASCEND_SCOREBOARD_CACHELINE_BYTES", None)


def test_as_strided_cacheline_mapping_math():
    logical_shape = (2, 2, 3)
    ss = 64
    logical_strides = _logical_strides(logical_shape)
    buf = torch.zeros(2 * 2 * 3 * ss, dtype=torch.int32)
    view = torch.as_strided(buf, size=logical_shape,
                            stride=tuple(s * ss for s in logical_strides))
    logical_flat = sum(i * s for i, s in zip((1, 1, 2), logical_strides))
    view[1, 1, 2] = 123
    assert buf[logical_flat * ss].item() == 123
    buf.zero_()
    view[0, 0, 0] = 7
    view[0, 0, 1] = 8
    assert buf[0].item() == 7
    assert buf[1].item() == 0
    assert buf[ss].item() == 8


def test_layout_strided_view_on_npu_when_available():
    torch_npu = pytest.importorskip("torch_npu")
    if not torch_npu.npu.is_available():
        pytest.skip("no NPU runtime on this host")
    layout = ScoreboardLayout(logical_shape=(2, 2, 2), device="npu:0", cacheline_bytes=256)
    assert layout.slot_stride == 64
    assert layout.buffer is not None
    assert tuple(layout.tensor.shape) == (2, 2, 2)
    assert tuple(layout.tensor.stride()) == (64 * 4, 64 * 2, 64)
    assert layout.logical_slot((1, 0, 1)) == 1 * 4 + 0 * 2 + 1
