# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for fused add plus RMS normalization."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..types import (
    ResourceEstimate,
    WorkEstimate,
    cdiv,
)
from ..hardware import fits_hardware
from ._base import RowTilingSpec
from ._contracts import row_contract
from ._selection import fixed_inner_candidates, fixed_selection


ROW_REDUCE_V1 = row_contract()


def reduction_mode(rows: int, width: int) -> int:
    """Preserve the validated GLM modes and the general accumulation order."""
    if width == 6144:
        return 1 if rows <= 16 else 2
    return 0


@dataclass(frozen=True)
class AddRMSNormSpec(RowTilingSpec):
    """Row-reduce scheduling and resident UB model for add_rms_norm."""

    key = "add_rms_norm.rows"
    policy_version = "v4"
    contract = ROW_REDUCE_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    _row_tiles = (1, 2, 4, 8, 16)
    _include_default_candidate = True

    def _inner_block(self, problem):
        rows, width = self._shape(problem)
        block = {"BLOCK_M": min(32, 1 << (max(rows, 1) - 1).bit_length()),
                 "BLOCK_N": 64 if reduction_mode(rows, width) else 128}
        while problem.hardware is not None and block["BLOCK_M"] > 1 and not fits_hardware(
                problem.hardware, self.estimate_resources(problem, block))[0]:
            block["BLOCK_M"] //= 2
        return block

    def baseline(self, problem, request):
        return fixed_selection(
            request, self.contract, self._inner_block(problem),
            self._default_geometry(problem))

    def generate_inner_blocks(self, problem, request):
        return fixed_inner_candidates(
            request, self.contract, self._inner_block(problem))

    def resolve(self, problem, selection):
        if dict(selection.inner_block) != self._inner_block(problem):
            raise ValueError("add_rms_norm InnerBlock does not match the selected row block")
        return super().resolve(problem, selection)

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
        # Conservatively include lane accumulators and scalar reduction state.
        reduction_state = cells * 4 + rows * 2 * 4
        row_metadata = rows * (8 + 1)
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=pipelined * depth + reduction_state + row_metadata,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        m, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_m = int(selection.inner_block["BLOCK_M"])
        chunk = int(selection.inner_block["BLOCK_N"])
        padded_n = cdiv(n, chunk) * chunk
        full_tiles, tail_rows = divmod(m, tile_rows)
        executed_rows = full_tiles * cdiv(tile_rows, block_m) * block_m
        if tail_rows:
            executed_rows += cdiv(tail_rows, block_m) * block_m
        return WorkEstimate(
            logical_work=m * n,
            executed_work=executed_rows * padded_n,
            tile_volume=cdiv(min(m, tile_rows), block_m) * block_m * padded_n,
            padding=executed_rows * padded_n - m * n,
        )


ADD_RMS_NORM = AddRMSNormSpec()
TILING_SPECS = (ADD_RMS_NORM,)
