# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling for fused FP32 RMSNorm and dynamic MXFP8 quantization."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..types import ResourceEstimate, TileFootprint, WorkEstimate, cdiv
from ._base import RowTilingSpec
from ._contracts import row_contract


MX_BLOCK_SIZE = 32


@dataclass(frozen=True)
class RmsNormDynamicMxfp8Spec(RowTilingSpec):
    """Whole-row reduction scheduling with streamed column blocks."""

    key = "rms_norm_dynamic_mxfp8.rows"
    policy_version = "v1"
    contract = row_contract()
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 8, "BLOCK_N": 256})
    _row_tiles = (1, 2, 4, 8, 16)
    _include_default_candidate = True

    def estimate_resources(self, problem, inner_block):
        """Estimate the largest live pass-2 block and reduction state."""
        rows = int(inner_block["BLOCK_M"])
        cols = int(inner_block["BLOCK_N"])
        cells = rows * cols

        # Conservative live set per cell:
        #   FP32 input                 4 bytes
        #   FP32 BF16-boundary value   4 bytes
        #   FP32 gamma                 4 bytes
        #   FP32 normalized value      4 bytes
        #   BF16 normalized value      2 bytes
        #   FP32 quantization value    4 bytes
        #   FP8 output                 1 byte
        #   INT64 offset               8 bytes
        #   Boolean mask               1 byte
        #   Total                     32 bytes
        per_cell = 4 + 4 + 4 + 4 + 2 + 4 + 1 + 8 + 1
        groups = rows * cdiv(cols, MX_BLOCK_SIZE)
        per_group = 4 + 4 + 1 + 4
        per_row = 4 * 3
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=cells * per_cell + groups * per_group + rows * per_row,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None
            ),
        )

    def estimate_work(self, problem, selection, runtime):
        """Charge two X reads, one Gamma read, Y write, and scale writes."""
        del runtime
        m, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_m = int(selection.inner_block["BLOCK_M"])
        block_n = int(selection.inner_block["BLOCK_N"])

        full_tasks, tail_rows = divmod(m, tile_rows)
        row_blocks = full_tasks * cdiv(tile_rows, block_m) + cdiv(
            tail_rows, block_m
        )
        padded_cols = cdiv(n, block_n) * block_n
        logical = 4 * m * n + m * cdiv(n, MX_BLOCK_SIZE)
        executed_rows = row_blocks * block_m
        executed = (
            4 * executed_rows * padded_cols
            + executed_rows * cdiv(padded_cols, MX_BLOCK_SIZE)
        )
        largest_rows = cdiv(min(m, tile_rows), block_m) * block_m
        tile_volume = (
            4 * largest_rows * padded_cols
            + largest_rows * cdiv(padded_cols, MX_BLOCK_SIZE)
        )
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=tile_volume,
            padding=executed - logical,
        )

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        """Return the clamped row window; Gamma is shared by every tile."""
        del role, index
        args = resolved.runtime.args
        total_rows = int(args["M"])
        tile_rows = int(args["TILE_ROWS"])
        row_start = int(tile_id) * tile_rows
        if row_start >= total_rows:
            return None

        shape = tuple(int(extent) for extent in tensor.shape)
        if len(shape) < 2:
            return TileFootprint.whole(tensor)
        if shape[0] != total_rows:
            return None
        rows = min(tile_rows, total_rows - row_start)
        return TileFootprint(
            (row_start,) + (0,) * (len(shape) - 1),
            (rows,) + shape[1:],
        )


RMS_NORM_DYNAMIC_MXFP8 = RmsNormDynamicMxfp8Spec()
TILING_SPECS = (RMS_NORM_DYNAMIC_MXFP8,)
