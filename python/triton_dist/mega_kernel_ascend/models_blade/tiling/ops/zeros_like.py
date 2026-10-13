# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the zero-fill kernel."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..types import ResourceEstimate, WorkEstimate, cdiv
from ._base import RowTilingSpec
from ._contracts import row_contract


ZEROS_LIKE_ROWS_V1 = row_contract()


@dataclass(frozen=True)
class ZerosLikeRowsSpec(RowTilingSpec):
    """Row-window scheduling for a kernel that writes but never reads."""

    key = "zeros_like.rows"
    policy_version = "v1"
    contract = ZEROS_LIKE_ROWS_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 32, "BLOCK_N": 256})
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)

    def estimate_work(self, problem, selection, runtime):
        """Estimate the vector work the inner blocks really execute.

        The row base's estimate counts whole rows, but this kernel walks whole
        BLOCK_M row blocks and BLOCK_N column blocks, and a partial block is
        masked yet still executed. Rounding at the block level is what makes
        the TILE_ROWS candidates differ: every window up to BLOCK_M executes
        one full row block, so a one-row window costs the same per tile as a
        32-row one while dispatching many more tiles.
        """
        m, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_m = int(selection.inner_block["BLOCK_M"])
        block_n = int(selection.inner_block["BLOCK_N"])
        rows_per_tile = cdiv(tile_rows, block_m) * block_m
        cols_per_tile = cdiv(n, block_n) * block_n
        logical = m * n
        executed = int(runtime.tilecnt) * rows_per_tile * cols_per_tile
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=rows_per_tile * cols_per_tile,
            padding=executed - logical,
        )

    def estimate_resources(self, problem, inner_block):
        """Estimate UB for the output block only; the input is never loaded."""
        sizes = [int(t.element_size()) for t in problem.outputs]
        rows = int(inner_block["BLOCK_M"])
        cols = int(inner_block["BLOCK_N"])
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=rows * cols * sum(sizes) * self.buffer_depths["ub"],
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )


TILING_SPECS = (ZerosLikeRowsSpec(),)
