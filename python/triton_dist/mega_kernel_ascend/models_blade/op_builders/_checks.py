# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Stateless operand validation guards shared by Blade op builders."""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from ..memory import tensors_overlap

if TYPE_CHECKING:
    import torch


def _assert_same_npu(op_name: str, tensors: Sequence[torch.Tensor]) -> None:
    """Reject host pointers and cross-device tensor registration."""
    # Shape-only graph construction uses metadata tensors with synthetic
    # addresses. Vendor host tiling consumes only shape/dtype through
    # OpTilingContext; no device pointer is registered or launched here. A
    # graph may legitimately mix those metadata operands with caller-owned
    # persistent NPU weights, so validate only the real tensors in that case.
    real_tensors = [tensor for tensor in tensors
                    if not getattr(tensor, "_shape_only", False)]
    if not real_tensors:
        return
    devices = tuple(tensor.device for tensor in real_tensors)
    expected = devices[0]
    assert expected.type == "npu", (
        f"{op_name} requires all tensors on one NPU, got {devices}")
    assert all(device == expected for device in devices[1:]), (
        f"{op_name} requires all tensors on the same NPU, got {devices}")


def _assert_no_io_overlap(op_name: str, inputs, outputs) -> None:
    """Reject outputs aliasing inputs or each other. Contiguous tensors
    occupy one byte interval; data_ptr() includes storage offsets, so
    disjoint views of the same allocation stay legal."""
    for i, output in enumerate(outputs):
        if any(tensors_overlap(output, other) for other in (*inputs, *outputs[:i])):
            raise ValueError(
                f"{op_name} outputs must not overlap inputs or other "
                f"outputs")


__all__ = ["_assert_no_io_overlap", "_assert_same_npu"]
