# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for column-wise ConcatD."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..types import (
    PackedLayout,
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingContract,
    WorkEstimate,
    cdiv,
)
from ._base import RowTilingSpec


CONCAT_D_ROWS_V1 = TilingContract(
    packed_layout=PackedLayout(fields=("M", "N1", "N2", "TILE_ROWS")),
    inner_block_fields=frozenset({"BLOCK_M", "BLOCK_N"}),
    tile_geometry_fields=frozenset({"TILE_ROWS"}),
)


@dataclass(frozen=True)
class ConcatDRowsSpec(RowTilingSpec):
    """Row-window scheduling for two-input column concatenation."""

    key = "concat_d.rows"
    policy_version = "v1"
    contract = CONCAT_D_ROWS_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 32, "BLOCK_N": 256})
    _row_tiles = (32, 64, 96, 128, 160, 192, 224)

    def _default_geometry(self, problem):
        """Round the baseline row window to complete compiled row blocks."""
        rows = int(super()._default_geometry(problem)["TILE_ROWS"])
        block_m = int(self.fixed_inner_block["BLOCK_M"])
        return {"TILE_ROWS": cdiv(rows, block_m) * block_m}

    @staticmethod
    def _dimensions(problem):
        x1, x2 = problem.inputs
        return int(x1.shape[0]), int(x1.shape[1]), int(x2.shape[1])

    def _shape(self, problem):
        """Return output rows and total output width for row candidate policy."""
        m, n1, n2 = self._dimensions(problem)
        return m, n1 + n2

    def resolve(self, problem, selection):
        """Pack both input widths and derive row-window dispatch."""
        m, n1, n2 = self._dimensions(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        if tile_rows <= 0:
            raise ValueError(f"TILE_ROWS must be positive, got {tile_rows}")
        return RuntimeTiling(
            args={"M": m, "N1": n1, "N2": n2, "TILE_ROWS": tile_rows},
            tilecnt=max(cdiv(m, tile_rows), 1),
        )

    def estimate_resources(self, problem, inner_block):
        """Estimate one streamed BF16 input/output block and index metadata."""
        rows = int(inner_block["BLOCK_M"])
        cols = int(inner_block["BLOCK_N"])
        element_bytes = int(problem.inputs[0].element_size())
        cells = rows * cols
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=cells * element_bytes * 2 + cells * (8 + 1),
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        """Model the two independently rounded column-copy loops."""
        m, n1, n2 = self._dimensions(problem)
        block_m = int(selection.inner_block["BLOCK_M"])
        block_n = int(selection.inner_block["BLOCK_N"])
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        executed_rows = int(runtime.tilecnt) * cdiv(tile_rows, block_m) * block_m
        rounded_width = cdiv(n1, block_n) * block_n + cdiv(n2, block_n) * block_n
        logical = m * (n1 + n2)
        executed = executed_rows * rounded_width
        return WorkEstimate(logical, executed,
                            cdiv(tile_rows, block_m) * block_m * rounded_width,
                            executed - logical)

    def tile_footprint(self, resolved, tile_id, tensor, *, role, index):
        """Map one tile to the same row window for each differently-wide tensor."""
        del role, index
        m = int(resolved.runtime.args["M"])
        tile_rows = int(resolved.runtime.args["TILE_ROWS"])
        row_start = int(tile_id) * tile_rows
        shape = tuple(int(extent) for extent in tensor.shape)
        if len(shape) != 2 or shape[0] != m:
            return None
        return TileFootprint((row_start, 0), (tile_rows, shape[1]))


CONCAT_D_ROWS = ConcatDRowsSpec()
TILING_SPECS = (CONCAT_D_ROWS,)
