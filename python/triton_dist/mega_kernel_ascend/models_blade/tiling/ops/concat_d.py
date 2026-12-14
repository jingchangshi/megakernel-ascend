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
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 8, "BLOCK_N": 2048})

    def _default_geometry(self, problem):
        """Mirror AscendC's split across at most 24 row windows."""
        rows, _ = self._shape(problem)
        return {"TILE_ROWS": max(1, cdiv(rows, 24))}

    def _geometry_candidates(self, problem, inner_block):
        return (self._default_geometry(problem),)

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
        """Two BF16 DMA buffers, independent of the runtime row count."""
        cols = int(inner_block["BLOCK_N"])
        element_bytes = int(problem.inputs[0].element_size())
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=self.buffer_depths["ub"] * int(inner_block["BLOCK_M"]) * cols * element_bytes,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        """Each live element is copied once, including partial chunks."""
        m, n1, n2 = self._dimensions(problem)
        logical = m * (n1 + n2)
        rows = min(m, int(runtime.args["TILE_ROWS"]))
        return WorkEstimate(logical, logical, rows * (n1 + n2), 0)

    def tile_footprint(self, resolved, tile_id, tensor, *, role, index):
        """Map one tile to the same row window for each differently-wide tensor."""
        del role, index
        m = int(resolved.runtime.args["M"])
        tile_rows = int(resolved.runtime.args["TILE_ROWS"])
        row_start = int(tile_id) * tile_rows
        shape = tuple(int(extent) for extent in tensor.shape)
        if len(shape) != 2 or shape[0] != m or row_start >= m:
            return None
        return TileFootprint((row_start, 0), (min(tile_rows, m - row_start), shape[1]))


CONCAT_D_ROWS = ConcatDRowsSpec()
TILING_SPECS = (CONCAT_D_ROWS,)
