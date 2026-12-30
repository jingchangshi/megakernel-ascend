# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""TD indexing, gather, and scatter op builders."""
from __future__ import annotations

from typing import Optional, Sequence, TYPE_CHECKING

import torch

from .. import _checks

if TYPE_CHECKING:
    from ...tiling.selector import TilingOptions
    from ...tiling.types import TilingRequest


class TDIndexGatherScatterBuilderMixin:
    """TD indexing, gather, and scatter op builders."""

    def make_gather_v2(
        self,
        weight: torch.Tensor,
        indices: torch.Tensor,
        output: torch.Tensor,
        *,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Gather weight[V, N] rows into output[M, N] using indices[M].

        Weight/output support BF16, FP16, and FP32; indices support int32 and int64.
        The caller must supply indices in [0, V); values are not bounds-checked.
        """
        return self._register_op(
            "gather_v2",
            [[weight, indices], [output]],
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_index(
        self,
        x: torch.Tensor,
        indices: torch.Tensor,
        y: torch.Tensor,
        y_before: Optional[torch.Tensor] = None,
        *,
        support_negative: bool = True,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Select x[D, N] rows into y[M, N] using indices[M] (aclnnIndex on dim 0).

        ``y[m, :] = x[indices[m], :]``. x/y are BF16, INT32 or INT64; indices are int32
        or int64. INT32 follows the Ascend C kernel: ``y_before`` (required)
        receives the selected row and ``y`` receives it plus one. BF16 writes y
        only and takes no ``y_before``. INT64 accepts either a raw single
        output or the same original/plus-one pair as INT32. With ``support_negative`` an index in
        [-D, 0) counts from the end. An index outside the accepted range leaves
        its output rows untouched instead of raising. All tensors must be on
        NPU; outputs must not overlap inputs or each other.
        """
        assert x.ndim == 2 and indices.ndim == 1
        assert x.dtype in (
            torch.bfloat16,
            torch.int32,
            torch.int64,
        ), f"unsupported index x dtype: {x.dtype}"
        assert indices.dtype in (
            torch.int32,
            torch.int64,
        ), f"unsupported index indices dtype: {indices.dtype}"
        if x.dtype == torch.int32:
            assert y_before is not None, "INT32 index writes y_before; pass it"
            outputs = [y, y_before]
        elif x.dtype == torch.int64:
            outputs = [y] if y_before is None else [y, y_before]
        else:
            assert y_before is None, "BF16 index writes y only"
            outputs = [y]
        for output in outputs:
            assert output.shape == (indices.numel(), x.shape[1])
            assert output.dtype == x.dtype
        tensors = (x, indices, *outputs)
        assert all(t.device == x.device for t in tensors)
        assert all(t.is_contiguous() for t in tensors)
        if x.device.type != "npu":
            raise ValueError("index tensors must be on NPU")
        _checks._assert_no_io_overlap("index", [x, indices], outputs)
        return self._register_op(
            "index",
            [[x, indices], outputs],
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"support_negative": bool(support_negative)},
        )

    def make_index_3d(
        self,
        x: torch.Tensor,
        idx0: torch.Tensor,
        idx1: torch.Tensor,
        output: torch.Tensor,
        *,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Gather x[D0, D1, N] rows into output[M, N] using idx0[M] and idx1[M].

        ``output[m, :] = x[idx0[m], idx1[m], :]``. x/output support BF16, FP16,
        and FP32; indices support int32 and int64. The caller must supply
        idx0 in [0, D0) and idx1 in [0, D1); values are not bounds-checked.
        """
        return self._register_op(
            "index_3d",
            [[x, idx0, idx1], [output]],
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_scatter_update(
        self,
        data: torch.Tensor,
        indices: torch.Tensor,
        updates: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Update unique rows of ``data`` in place from ``updates``."""
        del layer_id
        assert data.ndim == 2 and updates.ndim == 2
        assert indices.ndim == 2 and indices.shape == (updates.shape[0], 1)
        assert updates.shape[1] == data.shape[1]
        assert indices.dtype in (torch.int32, torch.int64)
        assert data.dtype == updates.dtype
        assert data.dtype in (torch.float16, torch.bfloat16, torch.float32,
                              torch.float8_e4m3fn, torch.int8, torch.uint8)
        assert data.is_contiguous() and indices.is_contiguous() and updates.is_contiguous()
        assert data.device == indices.device == updates.device, (
            f"data, indices and updates must be on the same device, "
            f"got {data.device}, {indices.device} and {updates.device}")
        return self._register_op(
            "scatter_update",
            [[data, indices, updates], [data]],
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_scatter_update_scalar(
        self,
        data: torch.Tensor,
        updates: torch.Tensor,
        y: torch.Tensor,
        index: int,
        layer_id: int = 0,
        op_name: str = "scatter_update_scalar",
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register a row replacement selected by one scalar index."""
        del layer_id
        assert data.ndim == updates.ndim == y.ndim == 2
        assert data.shape == y.shape
        assert updates.shape == (1, data.shape[1])
        assert data.shape[0] > 0 and data.shape[1] > 0
        assert data.dtype == updates.dtype == y.dtype
        assert (
            data.dtype in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
                torch.int8,
                torch.uint8,
                torch.int32,
                torch.int64,
            )
            or "float8_e4m3" in str(data.dtype)
            or "float8_e8m0" in str(data.dtype)
        ), f"unsupported scatter_update_scalar dtype: {data.dtype}"
        assert data.device == updates.device == y.device
        assert data.is_contiguous() and updates.is_contiguous() and y.is_contiguous()

        index = int(index)
        rows = int(data.shape[0])
        if not -rows <= index < rows:
            raise ValueError(
                f"scatter_update_scalar index {index} is out of range for "
                f"{rows} rows; expected [-{rows}, {rows - 1}]"
            )
        return self._register_op(
            "scatter_update_scalar",
            [[data, updates], [y]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS, "BLOCK_N": BLOCK_N},
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"index": index},
        )


__all__ = ["TDIndexGatherScatterBuilderMixin"]
