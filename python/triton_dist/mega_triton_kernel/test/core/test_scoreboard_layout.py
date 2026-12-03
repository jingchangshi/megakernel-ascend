# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-side unit tests for the Ascend compact 1D scoreboard layout."""

import os

import pytest
import torch

from triton_dist.mega_triton_kernel.core import scoreboard_layout
from triton_dist.mega_triton_kernel.core.scoreboard_layout import (
    ASCEND_SCOREBOARD_SLOT_STRIDE,
    SCOREBOARD_DEP_STRIDE,
    ScoreboardLayout,
    _logical_strides,
    _slot_stride_of,
)


def test_static_scoreboard_constants_single_source():
    assert SCOREBOARD_DEP_STRIDE == 2
    assert ASCEND_SCOREBOARD_SLOT_STRIDE == 1
    assert not hasattr(ScoreboardLayout, "ENV_CACHELINE")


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


def test_layout_cpu_compact_1d_matches_plain_tensor():
    layout = ScoreboardLayout(logical_shape=(10,), device="cpu")
    assert layout.slot_stride == 1
    assert layout.logical_strides == (1,)
    assert layout.buffer is None
    assert tuple(layout.tensor.shape) == (10,)
    assert layout.tensor.is_contiguous()
    assert layout.logical_slot(4) == 4
    assert layout.logical_slot([0]) == 0


def test_env_var_no_longer_affects_layout(monkeypatch):
    monkeypatch.setenv("TRITON_ASCEND_SCOREBOARD_CACHELINE_BYTES", "256")
    cpu_layout = ScoreboardLayout(logical_shape=(8,), device="cpu")
    assert cpu_layout.slot_stride == 1
    assert cpu_layout.buffer is None

    # Mock NPU name check with torch CPU allocation to ensure NPU path also
    # honors static ASCEND_SCOREBOARD_SLOT_STRIDE instead of any env var.
    monkeypatch.setattr(scoreboard_layout, "_is_npu_device", lambda dev: True)
    orig_zeros = torch.zeros
    monkeypatch.setattr(
        scoreboard_layout.torch,
        "zeros",
        lambda *args, **kwargs: orig_zeros(*args, **{**kwargs, "device": "cpu"}),
    )
    npu_layout = ScoreboardLayout(logical_shape=(8,), device="npu:0")
    assert npu_layout.slot_stride == ASCEND_SCOREBOARD_SLOT_STRIDE == 1


def test_explicit_slot_stride_strided_view_math():
    layout = ScoreboardLayout(logical_shape=(6,), device="cpu", slot_stride=64)
    assert layout.slot_stride == 64
    assert layout.buffer is not None
    assert tuple(layout.buffer.shape) == (6 * 64,)
    assert tuple(layout.tensor.shape) == (6,)
    assert tuple(layout.tensor.stride()) == (64,)

    layout.tensor[3] = 99
    assert layout.buffer[3 * 64].item() == 99
    assert layout.buffer[3 * 64 + 1].item() == 0

    with pytest.raises(ValueError, match="slot_stride must be >= 1"):
        ScoreboardLayout(logical_shape=(4,), device="cpu", slot_stride=0)


def test_layout_strided_view_on_npu_when_available():
    torch_npu = pytest.importorskip("torch_npu")
    if not torch_npu.npu.is_available():
        pytest.skip("no NPU runtime on this host")
    layout = ScoreboardLayout(logical_shape=(8,), device="npu:0", slot_stride=64)
    assert layout.slot_stride == 64
    assert layout.buffer is not None
    assert tuple(layout.tensor.shape) == (8,)
    assert tuple(layout.tensor.stride()) == (64,)
    assert layout.logical_slot(5) == 5
