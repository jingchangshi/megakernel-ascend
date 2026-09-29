# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Row tiling for SharedForAdd; the shared operand is a whole-tensor input."""

from dataclasses import dataclass

from ..types import TileFootprint, WorkEstimate, cdiv
from .add import ElementwiseRowsSpec


@dataclass(frozen=True)
class SharedForAddSpec(ElementwiseRowsSpec):
    key = "shared_for_add.rows"

    def _shape(self, problem):
        if len(problem.inputs) != 2 or len(problem.outputs) != 1:
            raise ValueError("shared_for_add expects 2 inputs and 1 output")
        lhs, shared = problem.inputs
        (y,) = problem.outputs
        if tuple(lhs.shape) != tuple(shared.shape) or tuple(lhs.shape) != tuple(
            y.shape
        ):
            raise ValueError(
                "shared_for_add inputs and output must have the same shape"
            )
        return super()._shape(problem)

    def estimate_work(self, problem, selection, runtime):
        """Count BLOCK_M x BLOCK_N trips, not just TILE_ROWS * N.

        The kernel loops ``range(0, TILE_ROWS, BLOCK_M)`` and
        ``range(0, N, BLOCK_N)`` on every tile and only masks the tail, so
        TILE_ROWS=4 still pays a full 32x256 block. Inherited row-window
        work would charge 4*256 and make small tiles look cheaper.
        """
        del runtime
        m, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_m = int(selection.inner_block["BLOCK_M"])
        block_n = int(selection.inner_block["BLOCK_N"])
        tiles = cdiv(m, tile_rows)
        executed_rows = tiles * cdiv(tile_rows, block_m) * block_m
        executed_cols = cdiv(n, block_n) * block_n
        logical = m * n
        executed = executed_rows * executed_cols
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=cdiv(tile_rows, block_m) * block_m * executed_cols,
            padding=executed - logical,
        )

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        """x and y use the row window; shared is readable by every tile."""
        if role == "input" and index == 1:
            return TileFootprint.whole(tensor)
        return super().tile_footprint(resolved, tile_id, tensor, role=role, index=index)


SHARED_FOR_ADD = SharedForAddSpec()
TILING_SPECS = (SHARED_FOR_ADD,)
