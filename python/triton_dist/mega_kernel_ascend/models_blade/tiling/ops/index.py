# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Contract, row scheduling, and indirect-read footprints for Index."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..types import (
    PackedLayout,
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingContract,
    TilingProblem,
    TilingSelection,
    WorkEstimate,
    cdiv,
)
from ._base import RowTilingSpec


# The row ABI plus D, which the kernel needs to wrap negative indices and to
# skip indices that remain out of range.
INDEX_ROWS_V1 = TilingContract(
    packed_layout=PackedLayout(fields=("M", "N", "TILE_ROWS", "D")),
    inner_block_fields=frozenset({"BLOCK_M", "BLOCK_N"}),
    tile_geometry_fields=frozenset({"TILE_ROWS"}),
)


@dataclass(frozen=True)
class IndexRowsSpec(RowTilingSpec):
    """Partition output rows; each row copies the x row its index selects."""

    key = "index.rows"
    policy_version = "v2"
    contract = INDEX_ROWS_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    # Scalar index loads require single-row iterations; TILE_ROWS controls
    # how many such iterations belong to one task.
    fixed_inner_block = MappingProxyType({"BLOCK_M": 1, "BLOCK_N": 256})
    _row_tiles = (1, 2, 4, 8, 16, 32)
    _include_default_candidate = True

    def _dims(self, problem: TilingProblem) -> tuple[int, int, int]:
        """Validate x[D, N] and indices[M] against y[M, N](, y_before); return M, N, D."""
        if len(problem.inputs) != 2 or len(problem.outputs) not in (1, 2):
            raise ValueError(f"{self.key} expects 2 inputs and 1 or 2 outputs")
        x, indices = problem.inputs
        if x.ndim != 2 or indices.ndim != 1:
            raise ValueError(f"{self.key} expects x[D, N] and indices[M]")
        d, n = map(int, x.shape)
        m = int(indices.numel())
        if any(extent <= 0 or extent > 2**31 - 1 for extent in (d, m, n)):
            raise ValueError(f"{self.key} dimensions must be positive int32 values")
        x_bytes = int(x.element_size())
        # Catalog probes expose dtype names; real tensors expose torch.dtype.
        # Normalize both explicitly, never infer a dtype from its byte width.
        x_dtype = str(x.dtype).removeprefix("torch.")
        index_dtype = str(indices.dtype).removeprefix("torch.")
        value_sizes = {"bfloat16": 2, "int32": 4, "int64": 8}
        index_sizes = {"int32": 4, "int64": 8}
        if x_dtype not in value_sizes or x_bytes != value_sizes[x_dtype]:
            raise ValueError(f"{self.key} x must be BF16, INT32 or INT64")
        if (index_dtype not in index_sizes
                or int(indices.element_size()) != index_sizes[index_dtype]):
            raise ValueError(f"{self.key} indices must be int32 or int64")
        # INT64 also supports a raw single output for token/position lookup.
        dual = x_dtype == "int32" or (x_dtype == "int64" and len(problem.outputs) == 2)
        expected = ("y", "y_before") if dual else ("y",)
        if len(problem.outputs) != len(expected):
            raise ValueError(
                f"{self.key} with {x_bytes}-byte x expects outputs "
                f"{', '.join(expected)}, got {len(problem.outputs)}"
            )
        for name, output in zip(expected, problem.outputs):
            if (tuple(output.shape) != (m, n) or output.element_size() != x_bytes
                    or str(output.dtype).removeprefix("torch.") != x_dtype):
                raise ValueError(
                    f"{self.key} {name} must be [M, N] = {(m, n)} with x's dtype"
                )
        return m, n, d

    def _shape(self, problem: TilingProblem) -> tuple[int, int]:
        m, n, _ = self._dims(problem)
        return m, n

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Pack the row window together with the indexed extent D."""
        m, n, d = self._dims(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        if tile_rows <= 0:
            raise ValueError(f"TILE_ROWS must be positive, got {tile_rows}")
        return RuntimeTiling(
            args={"M": m, "N": n, "TILE_ROWS": tile_rows, "D": d},
            tilecnt=cdiv(m, tile_rows),
        )

    def estimate_resources(self, problem, inner_block):
        """Hold one x block (and x + 1 for dual outputs), int64 offsets and mask."""
        cells = int(inner_block["BLOCK_M"]) * int(inner_block["BLOCK_N"])
        x_bytes = int(problem.inputs[0].element_size())
        value_bytes = 2 * x_bytes if len(problem.outputs) == 2 else x_bytes
        return ResourceEstimate(
            engine=self.engine,
            # 32 bytes hold the scalar index read once per row.
            ub_bytes=cells * (value_bytes + 8 + 1) + 32,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None
            ),
        )

    def estimate_work(self, problem, selection, runtime):
        """Count column-block lanes over the rows visited by the kernel."""
        del runtime
        m, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_n = int(selection.inner_block["BLOCK_N"])
        padded_cols = cdiv(n, block_n) * block_n
        logical = m * n
        # BLOCK_M=1 and row_end is clamped to M, so row padding is not executed.
        executed = m * padded_cols
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=min(m, tile_rows) * padded_cols,
            padding=executed - logical,
        )

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        """
        Describe the data dependency
        y[i, j] (and y_before[i, j]) = x[indices[i], j]
        """
        # Any row of x may be selected, so every tile depends on all of it.
        if role == "input" and index == 0:
            return TileFootprint.whole(tensor)
        rows = int(resolved.runtime.args["TILE_ROWS"])
        start = int(tile_id) * rows
        if role == "input" and index == 1:
            return TileFootprint((start,), (rows,))
        if role == "output" and index in (0, 1):
            return TileFootprint((start, 0), (rows, int(tensor.shape[1])))
        return None


INDEX_ROWS = IndexRowsSpec()
TILING_SPECS = (INDEX_ROWS,)
