# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""AscendC indexing, gather, and scatter op builders."""
from __future__ import annotations

from typing import Optional, Sequence, TYPE_CHECKING

import torch

from .. import _checks

if TYPE_CHECKING:
    from ...tiling.selector import TilingOptions
    from ...tiling.types import TilingRequest


class AscendCIndexGatherScatterBuilderMixin:
    """AscendC indexing, gather, and scatter op builders."""

    def make_ascendc_gather_v2(
        self,
        x: torch.Tensor,
        indices: torch.Tensor,
        y: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_gather_v2",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route gather (embedding lookup): y = x[indices]
        (gather_v2_impl device entry)."""
        del layer_id
        assert x.ndim == 2 and indices.ndim <= 2 and y.ndim == 2
        assert y.shape[1] == x.shape[1]
        assert y.shape[0] == indices.numel()
        tiling_data = self._ascendc_tiling("gather_v2", [x, indices], [y])
        assert x.is_contiguous() and indices.is_contiguous() and y.is_contiguous()
        return self._register_op(
            "ascendc_gather_v2", [[x, indices], [y]], wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.perCoreElements)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_index(
        self,
        x: torch.Tensor,
        indices: torch.Tensor,
        y: torch.Tensor,
        y_before: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_index",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route leading-dim index_select (index_impl device
        entry): yBefore[m] = x[indices[m]]; INT32 x additionally gets
        y = yBefore + 1 (the position+1 convention), BF16 x gets a pure
        copy with y_before left unwritten by the kernel.
        """
        del layer_id
        assert x.ndim == 2 and indices.ndim == 1
        assert y.shape == y_before.shape == (indices.shape[0], x.shape[1])
        assert y.dtype == y_before.dtype == x.dtype
        assert x.dtype in (torch.int32, torch.bfloat16), (
            f"ascendc_index x must be int32 or bfloat16, got {x.dtype}")
        assert indices.dtype in (torch.int32, torch.int64)
        tiling_data = self._ascendc_tiling("index", [x, indices],
                                           [y, y_before])
        assert x.is_contiguous() and indices.is_contiguous()
        assert y.is_contiguous() and y_before.is_contiguous()
        _checks._assert_no_io_overlap(
            "ascendc_index", [x, indices], [y, y_before])
        return self._register_op(
            "ascendc_index", [[x, indices], [y, y_before]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.perCoreElements)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_index_3d(
        self,
        x: torch.Tensor,
        indices: torch.Tensor,
        y: torch.Tensor,
        y_before: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_index_3d",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route 3-D index_select (index_impl device entry,
        index_3d schema): y[m] = x[indices[m]] over [D, H, W] with the
        [H, W] tail flattened to inner = H * W. Same INT32 dual-output
        convention as the 2-D schema."""
        del layer_id
        assert x.ndim == 3 and indices.ndim == 1
        assert y.shape == y_before.shape == (
            indices.shape[0], x.shape[1], x.shape[2])
        assert y.dtype == y_before.dtype == x.dtype
        assert x.dtype in (torch.int32, torch.bfloat16), (
            f"ascendc_index_3d x must be int32 or bfloat16, got {x.dtype}")
        assert indices.dtype in (torch.int32, torch.int64)
        tiling_data = self._ascendc_tiling("index_3d", [x, indices],
                                           [y, y_before])
        assert x.is_contiguous() and indices.is_contiguous()
        assert y.is_contiguous() and y_before.is_contiguous()
        _checks._assert_no_io_overlap(
            "ascendc_index_3d", [x, indices], [y, y_before])
        return self._register_op(
            "ascendc_index_3d", [[x, indices], [y, y_before]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.perCoreElements)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_scatter_update(
        self,
        data: torch.Tensor,
        indices: torch.Tensor,
        updates: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_scatter_update",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route scatter: data[indices[i]] = updates[i], strictly
        in-place, blockrt calling convention (no update tensor; the output
        is an alias manufactured from data -- the kernel writes through the
        data buffer only, the vendor y ios slot is dead). data is both
        input and output, making this op the tensor's re-producer in the
        graph."""
        del layer_id
        assert data.ndim == 2 and updates.ndim == 2
        assert updates.shape[1] == data.shape[1]
        update_out = data.detach().as_strided(data.shape, data.stride())
        tiling_data = self._ascendc_tiling(
            "scatter_update", [data, indices, updates], [update_out])
        assert data.is_contiguous() and indices.is_contiguous() and updates.is_contiguous() and update_out.is_contiguous()
        return self._register_op(
            "ascendc_scatter_update", [[data, indices, updates], [update_out]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.updateBlockRows)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_scatter_update_scalar(
        self,
        data: torch.Tensor,
        index: int,
        updates: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_scatter_update_scalar",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route scalar-row scatter (scatter_update_scalar_impl
        device entry): data[index, :] = updates[0, :], strictly in-place
        blockrt calling convention -- the kernel copies every data row to
        y and replaces row ``index``, so the output is an alias
        manufactured from data and data stays the tensor's re-producer in
        the graph. Negative indices wrap (index -> index + totalRows).
        The row index rides as the ``index`` attr, not a tensor slot."""
        del layer_id
        assert data.ndim == 2 and updates.ndim == 2
        assert updates.shape == (1, data.shape[1])
        assert updates.dtype == data.dtype
        index = int(index)
        rows = int(data.shape[0])
        if not -rows <= index < rows:
            raise ValueError(
                f"scatter_update_scalar index {index} is out of range for "
                f"{rows} rows; expected [-{rows}, {rows - 1}]")
        update_out = data.detach().as_strided(data.shape, data.stride())
        attrs = {"index": index}
        tiling_data = self._ascendc_tiling(
            "scatter_update_scalar", [data, updates], [update_out],
            attrs=attrs)
        assert data.is_contiguous() and updates.is_contiguous()
        assert update_out.is_contiguous()
        return self._register_op(
            "ascendc_scatter_update_scalar",
            [[data, updates], [update_out]], wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.totalRows)},
            tiling_options=tiling_options, configs=configs,
            extra_params=attrs)


__all__ = ["AscendCIndexGatherScatterBuilderMixin"]
