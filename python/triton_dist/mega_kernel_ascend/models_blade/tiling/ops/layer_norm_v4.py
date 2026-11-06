# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

from dataclasses import dataclass
from types import MappingProxyType

from ..types import ResourceEstimate, WorkEstimate, cdiv
from ._base import RowTilingSpec
from ._contracts import row_contract


@dataclass(frozen=True)
class LayerNormV4Spec(RowTilingSpec):

    key = "layer_norm_v4.rows"
    policy_version = "v1"
    contract = row_contract()
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType(
        {
            "BLOCK_M": 1,
            "BLOCK_N": 256,
        }
    )
    _row_tiles = (8, 16, 24, 32)
    _include_default_candidate = True

    def _shape(self, problem):
        x, _, _, _ = problem.inputs
        m, n = map(int, x.shape)
        if n <= 0:
            raise ValueError("LayerNormV4 requires N > 0")
        return m, n

    def _default_geometry(self, problem):
        """Round scheduler row tiles to the compiled row block."""
        rows = super()._default_geometry(problem)["TILE_ROWS"]
        block_m = int(self.fixed_inner_block["BLOCK_M"])
        return {"TILE_ROWS": cdiv(rows, block_m) * block_m}

    def _geometry_candidates(self, problem, inner_block):
        m, _ = self._shape(problem)
        block_m = int(inner_block["BLOCK_M"])
        # largest reasonable auto solution
        max_rows = cdiv(m, block_m) * block_m
        for candidate in super()._geometry_candidates(problem, inner_block):
            # Round to a complete compiled row block.
            rows = cdiv(candidate["TILE_ROWS"], block_m) * block_m
            # Cap the candidate to at most max_rows
            yield {"TILE_ROWS": min(rows, max_rows)}

    def estimate_resources(self, problem, inner_block):
        cols = int(inner_block["BLOCK_N"])
        rows = int(inner_block["BLOCK_M"])

        fp32_vectors = 8 * rows * cols * 4
        address_and_mask = rows * cols * (8 + 1)
        scalar_state = 128 + rows * 4 * 4
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=fp32_vectors + address_and_mask + scalar_state,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None
            ),
        )

    def estimate_work(self, problem, selection, runtime):
        del runtime
        m, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_m = int(selection.inner_block["BLOCK_M"])
        block_n = int(selection.inner_block["BLOCK_N"])

        full_tasks, tail_rows = divmod(m, tile_rows)
        row_blocks = full_tasks * cdiv(tile_rows, block_m) + cdiv(tail_rows, block_m)
        padded_cols = cdiv(n, block_n) * block_n
        logical = 3 * m * n
        executed = 3 * row_blocks * block_m * padded_cols
        largest_task_rows = cdiv(min(m, tile_rows), block_m) * block_m
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=3 * largest_task_rows * padded_cols,
            padding=executed - logical,
        )


LAYER_NORM_V4 = LayerNormV4Spec()
TILING_SPECS = (LAYER_NORM_V4,)
