# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for fused add plus RMS normalization."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..types import (
    ResourceEstimate,
    TilingSelection,
)
from ._base import RowTilingSpec
from ._contracts import row_contract


ROW_REDUCE_V1 = row_contract()


@dataclass(frozen=True)
class AddRMSNormSpec(RowTilingSpec):
    """Row-reduce scheduling and resident UB model for add_rms_norm."""

    key = "add_rms_norm.rows"
    policy_version = "v2"
    contract = ROW_REDUCE_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 32, "BLOCK_N": 128})
    _row_tiles = (1, 2, 4, 8, 16)
    _include_default_candidate = True

    def estimate_resources(self, problem, inner_block):
        """Estimate resident FP32 intermediates, metadata, and reduction state."""
        rows = int(inner_block["BLOCK_M"])
        cols = int(inner_block["BLOCK_N"])
        depth = int(self.buffer_depths["ub"])
        cells = rows * cols
        converted_inputs = cells * 2 * 4
        fp32_intermediates = cells * 3 * 4
        cell_metadata = cells * (8 + 1)
        column_state = cols * (4 + 8 + 1)
        pipelined = (
            converted_inputs + fp32_intermediates
            + cell_metadata + column_state
        )
        # partial_sq persists across column blocks; it is not part of the
        # double-buffered input/output working set. The final row sum and
        # rstd are FP32 row vectors.
        reduction_state = cells * 4 + rows * 2 * 4
        row_metadata = rows * (8 + 1)
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=pipelined * depth + reduction_state + row_metadata,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def _work_tile_volume(
        self, selection: TilingSelection, tile_rows: int
    ) -> int:
        """Include the compiled column block in row-reduction tile work."""
        cols = int(selection.inner_block["BLOCK_N"])
        return tile_rows * cols


ADD_RMS_NORM = AddRMSNormSpec()
TILING_SPECS = (ADD_RMS_NORM,)
