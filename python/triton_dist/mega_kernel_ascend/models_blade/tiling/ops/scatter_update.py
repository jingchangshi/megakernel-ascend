# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for in-place row scatter updates."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..types import (
    PackedLayout, ResourceEstimate, RuntimeTiling, TileFootprint,
    TilingContract, TilingProblem, TilingSelection, WorkEstimate, cdiv,
)
from ._base import RowTilingSpec
from ._selection import fixed_selection


SCATTER_UPDATE_ROWS_V1 = TilingContract(
    packed_layout=PackedLayout(fields=("K", "N", "TILE_ROWS")),
    inner_block_fields=frozenset({"BLOCK_M", "BLOCK_N"}),
    tile_geometry_fields=frozenset({"TILE_ROWS"}),
)


@dataclass(frozen=True)
class ScatterUpdateSpec(RowTilingSpec):
    """Tile the update rows; target rows are selected by runtime indices."""

    key = "scatter_update.rows"
    policy_version = "v5-single-row"
    contract = SCATTER_UPDATE_ROWS_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 8, "BLOCK_N": 128})
    _row_tiles = (1, 2, 4, 8, 16)

    def _shape(self, problem: TilingProblem) -> tuple[int, int]:
        updates = problem.inputs[2]
        return int(updates.shape[0]), int(updates.shape[1])

    def _ascendc_tile_rows(self, problem):
        """Read the vendor row window for the matching AscendC operation."""
        try:
            from .ascendc._ext_loader import load_op_tiling_ext, make_ctx

            ctx = make_ctx("scatter_update", list(problem.inputs),
                           list(problem.outputs))
            ext = load_op_tiling_ext("scatter_update")
            td, _ = ext.scatter_update_tiling(ctx)
            tile_rows = int(td.updateBlockRows)
            return tile_rows if tile_rows > 0 else None
        except (OSError, RuntimeError, TypeError, ValueError, AttributeError):
            return None

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        k, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        if tile_rows <= 0:
            raise ValueError(f"TILE_ROWS must be positive, got {tile_rows}")
        return RuntimeTiling(
            args={"K": k, "N": n, "TILE_ROWS": tile_rows},
            tilecnt=cdiv(k, tile_rows),
        )

    def baseline(self, problem, request):
        tile_rows = request.tile_geometry.get("TILE_ROWS")
        if tile_rows is None:
            tile_rows = self._ascendc_tile_rows(problem)
        inner = dict(self.fixed_inner_block)
        if tile_rows is not None:
            k, _ = self._shape(problem)
            rows = max(1, min(k, tile_rows))
            inner["BLOCK_M"] = min(128, max(1, 1 << (rows - 1).bit_length()))
        pinned = request.inner_block.get("BLOCK_M")
        if pinned in (1, 2, 4, 8, 16, 32, 64, 128):
            inner["BLOCK_M"] = pinned
        geometry = (self._default_geometry(problem) if tile_rows is None
                    else {"TILE_ROWS": tile_rows})
        return fixed_selection(request, self.contract, inner, geometry)

    def generate_inner_blocks(self, problem, request):
        return (self.baseline(problem, request).inner_block,)

    def generate_tile_geometries(self, problem, inner_block, request):
        if not request.tile_geometry:
            tile_rows = self._ascendc_tile_rows(problem)
            if tile_rows is not None:
                return ({"TILE_ROWS": tile_rows},)
        return super().generate_tile_geometries(problem, inner_block, request)

    def estimate_resources(self, problem, inner_block):
        rows = int(inner_block["BLOCK_M"])
        cols = int(inner_block["BLOCK_N"])
        value_bytes = int(problem.inputs[2].element_size())
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=rows * cols * value_bytes * self.buffer_depths["ub"]
                     + rows * int(problem.inputs[1].element_size()),
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        """Account for the complete inner blocks executed by every tile."""
        k, n = self._shape(problem)
        block_m = int(selection.inner_block["BLOCK_M"])
        block_n = int(selection.inner_block["BLOCK_N"])
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        rows_per_tile = cdiv(tile_rows, block_m) * block_m
        executed_rows = int(runtime.tilecnt) * rows_per_tile
        rounded_n = cdiv(n, block_n) * block_n
        logical = k * n
        executed = executed_rows * rounded_n
        return WorkEstimate(
            logical, executed, rows_per_tile * rounded_n, executed - logical)

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        # The data rows touched by a tile depend on indices, not tile_id.
        if role == "output" or index == 0:
            return None
        rows = int(resolved.runtime.args["TILE_ROWS"])
        if len(tensor.shape) == 1:
            return TileFootprint((int(tile_id) * rows,), (rows,))
        return TileFootprint((int(tile_id) * rows, 0),
                             (rows, int(tensor.shape[1])))


SCATTER_UPDATE = ScatterUpdateSpec()
TILING_SPECS = (SCATTER_UPDATE,)
