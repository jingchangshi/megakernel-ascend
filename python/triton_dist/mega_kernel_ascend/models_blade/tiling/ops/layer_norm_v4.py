# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

from dataclasses import dataclass
from types import MappingProxyType

from ..types import ResourceEstimate, WorkEstimate, cdiv
from ._base import RowTilingSpec
from ._contracts import row_contract
from ._selection import fixed_selection


@dataclass(frozen=True)
class LayerNormV4Spec(RowTilingSpec):

    key = "layer_norm_v4.rows"
    policy_version = "v2"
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
    # At width 128 the A5 two-pass UB tiler fits 70 to 123 rows across the
    # supported dtype pairs. 64 is the largest full power-of-two row batch.
    _max_batch_rows = 64
    _row_tiles = (8, 16, 24, 32)
    _include_default_candidate = True

    def _shape(self, problem):
        x, _, _, _ = problem.inputs
        m, n = map(int, x.shape)
        if n <= 0:
            raise ValueError("LayerNormV4 requires N > 0")
        return m, n

    def _batch_geometry(self, problem):
        # Keep AscendC's 24-way row split. Dispatch long chunks as independent
        # UB-sized tasks so the remaining vector cores can process them.
        rows = self._default_geometry(problem)["TILE_ROWS"]
        return {"TILE_ROWS": min(rows, self._max_batch_rows)}

    def baseline(self, problem, request):
        _, width = self._shape(problem)
        if width != 128 or request.get("BLOCK_N") == 256:
            return super().baseline(problem, request)

        geometry = self._batch_geometry(problem)
        tile_rows = request.get("TILE_ROWS") or geometry["TILE_ROWS"]
        batch = min(max(1, tile_rows), self._max_batch_rows)
        block = {"BLOCK_M": 1 if request.get("BLOCK_M") == 1 else batch, "BLOCK_N": width}
        capacity = problem.hardware.ub_bytes if problem.hardware else None
        if capacity is not None and self.estimate_resources(problem, block).ub_bytes > capacity:
            return super().baseline(problem, request)
        return fixed_selection(request, self.contract, block, geometry)

    def generate_inner_blocks(self, problem, request):
        return (self.baseline(problem, request).inner_block,)

    def _geometry_candidates(self, problem, inner_block):
        if inner_block["BLOCK_N"] == 128:
            yield self._batch_geometry(problem)
            return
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

        if cols == 128:
            rows = 1 << (rows - 1).bit_length()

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
        compiled_rows = (1 << (block_m - 1).bit_length()) if block_n == 128 else block_m
        executed = 3 * row_blocks * compiled_rows * padded_cols
        largest_task_rows = cdiv(min(m, tile_rows), block_m) * compiled_rows
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=3 * largest_task_rows * padded_cols,
            padding=executed - logical,
        )


LAYER_NORM_V4 = LayerNormV4Spec()
TILING_SPECS = (LAYER_NORM_V4,)
