# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for fused SwiGLU plus microscaling group quant."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..types import (
    ResourceEstimate,
    WorkEstimate,
    cdiv,
)
from ._base import RowTilingSpec
from ._contracts import row_contract


ROW_REDUCE_V1 = row_contract()


@dataclass(frozen=True)
class SwigluGroupQuantSpec(RowTilingSpec):
    """Row-window scheduling and resident UB model for swiglu_group_quant.

    The compiled column block must stay a multiple of the 32-element
    microscaling group so group reductions never straddle a column block.
    """

    key = "swiglu_group_quant.rows"
    policy_version = "v1"
    contract = ROW_REDUCE_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 8, "BLOCK_N": 256})
    _row_tiles = (16, 32, 64)
    _include_default_candidate = True

    def estimate_resources(self, problem, inner_block):
        """Estimate resident fp32 intermediates, group state, and scale bytes."""
        rows = int(inner_block["BLOCK_M"])
        cols = int(inner_block["BLOCK_N"])
        depth = int(self.buffer_depths["ub"])
        cells = rows * cols
        groups = (cells + 31) // 32
        converted_inputs = cells * 2 * 4
        fp32_intermediates = cells * (4 + 2)
        cell_metadata = cells * 1
        column_state = groups * (4 + 4 + 4)
        pipelined = (
            converted_inputs + fp32_intermediates
            + cell_metadata + column_state
        )
        reduction_state = rows * 2 * 4
        row_metadata = rows * (8 + 1)
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=pipelined * depth + reduction_state + row_metadata,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        """Model the kernel's inner-loop rounding on top of the row window.

        Each dispatched tile iterates ``ceil(TILE_ROWS / BLOCK_M)`` row blocks
        regardless of the final tile's tail (the kernel masks, it does not
        shrink the trip count), and the column loop runs
        ``ceil(N / BLOCK_N)`` compiled blocks, so executed work follows
        ``tilecnt * ceil(TILE_ROWS / BLOCK_M) * BLOCK_M * ceil(N / BLOCK_N)
        * BLOCK_N`` while ``tile_volume`` follows one full column pass of a
        single tile.
        """
        del runtime
        m, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_m = int(selection.inner_block["BLOCK_M"])
        block_n = int(selection.inner_block["BLOCK_N"])
        tiles = cdiv(m, tile_rows)
        executed_rows = tiles * cdiv(tile_rows, block_m) * block_m
        executed_cols = cdiv(n, block_n) * block_n
        padding = executed_rows * executed_cols - m * n
        return WorkEstimate(
            logical_work=m * n,
            executed_work=executed_rows * executed_cols,
            tile_volume=tile_rows * n,
            padding=padding,
        )


SWIGLU_GROUP_QUANT = SwigluGroupQuantSpec()
TILING_SPECS = (SWIGLU_GROUP_QUANT,)
