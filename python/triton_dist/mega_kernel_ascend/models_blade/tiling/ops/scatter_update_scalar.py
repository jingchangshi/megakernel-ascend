# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Row tiling for scalar row scatter-update."""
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
    cdiv,
)
from ._base import RowTilingSpec


SCATTER_UPDATE_SCALAR_ROWS_V1 = TilingContract(
    packed_layout=PackedLayout(fields=("INDEX", "M", "N", "TILE_ROWS")),
    inner_block_fields=frozenset({"BLOCK_M", "BLOCK_N"}),
    tile_geometry_fields=frozenset({"TILE_ROWS"}),
)


@dataclass(frozen=True)
class ScatterUpdateScalarRowsSpec(RowTilingSpec):
    """Partition output rows while carrying the scalar index in runtime args."""

    key = "scatter_update_scalar.rows"
    policy_version = "v1"
    contract = SCATTER_UPDATE_SCALAR_ROWS_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 32, "BLOCK_N": 256})
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)

    def _shape(self, problem: TilingProblem) -> tuple[int, int]:
        """Validate the two-dimensional data and update-row shapes."""
        if len(problem.inputs) != 2 or len(problem.outputs) != 1:
            raise ValueError(
                f"{self.key} expects two inputs and one output"
            )
        data, updates = problem.inputs
        output = problem.outputs[0]
        if data.ndim != 2:
            raise ValueError(
                f"{self.key} expects 2-D data, got {tuple(data.shape)}"
            )
        m, n = (int(data.shape[0]), int(data.shape[1]))
        if m <= 0 or n <= 0:
            raise ValueError(
                f"{self.key} requires non-empty data, got {tuple(data.shape)}"
            )
        if tuple(updates.shape) != (1, n):
            raise ValueError(
                f"{self.key} expects updates shape (1, {n}), "
                f"got {tuple(updates.shape)}"
            )
        if tuple(output.shape) != (m, n):
            raise ValueError(
                f"{self.key} expects output shape {(m, n)}, "
                f"got {tuple(output.shape)}"
            )
        return m, n

    def _index(self, problem: TilingProblem, m: int) -> int:
        """Read and validate the build-time scalar attribute."""
        value = (problem.semantic_attrs.get("index")
                 if problem.semantic_attrs else None)
        if value is None:
            raise ValueError(
                f"{self.key} requires semantic_attrs['index']"
            )
        index = int(value)
        if not -m <= index < m:
            raise ValueError(
                f"scatter_update_scalar index {index} is out of range for "
                f"{m} rows; expected [-{m}, {m - 1}]"
            )
        if not -(2**31) <= index <= 2**31 - 1:
            raise ValueError(
                f"scatter_update_scalar index {index} does not fit int32"
            )
        return index

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Pack the scalar index, shape, and selected row window."""
        m, n = self._shape(problem)
        index = self._index(problem, m)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        if tile_rows <= 0:
            raise ValueError(f"TILE_ROWS must be positive, got {tile_rows}")
        return RuntimeTiling(
            args={
                "INDEX": index,
                "M": m,
                "N": n,
                "TILE_ROWS": tile_rows,
            },
            tilecnt=cdiv(m, tile_rows),
        )

    def estimate_resources(self, problem, inner_block):
        """Estimate data/output blocks, one update vector, and masks."""
        block_m = int(inner_block["BLOCK_M"])
        block_n = int(inner_block["BLOCK_N"])
        data_bytes = int(problem.inputs[0].element_size())
        output_bytes = int(problem.outputs[0].element_size())
        cells = block_m * block_n
        ub_bytes = cells * (data_bytes + output_bytes + 8 + 1)
        ub_bytes += block_n * data_bytes
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=ub_bytes,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None
            ),
        )

    def tile_footprint(self, resolved, tile_id, tensor, *, role, index):
        """Describe row windows and conservatively depend on the update row."""
        m = int(resolved.runtime.args["M"])
        n = int(resolved.runtime.args["N"])
        tile_rows = int(resolved.runtime.args["TILE_ROWS"])
        shape = tuple(int(extent) for extent in tensor.shape)
        if role == "input" and index == 1 and shape == (1, n):
            return TileFootprint.whole(tensor)
        if shape == (m, n):
            return TileFootprint(
                (int(tile_id) * tile_rows, 0),
                (tile_rows, n),
            )
        return None


SCATTER_UPDATE_SCALAR_ROWS = ScatterUpdateScalarRowsSpec()
TILING_SPECS = (SCATTER_UPDATE_SCALAR_ROWS,)

