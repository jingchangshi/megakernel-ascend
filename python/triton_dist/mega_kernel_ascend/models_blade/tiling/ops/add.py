# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugins for row-wise and flattened add kernels."""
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
    TilingRequest,
    TilingSelection,
    WorkEstimate,
    cdiv,
)
from ._base import FixedInnerBlockSpec, RowTilingSpec
from ._contracts import row_contract
from ._selection import fixed_selection


ELEMENTWISE_1D_V1 = TilingContract(
    packed_layout=PackedLayout(
        # The fields define args[0]=N and args[1]=TILE_N.
        fields=("N", "TILE_N"),
    ),
    # BLOCK_N is compiled into add_1d_compute's inner column loop.
    inner_block_fields=frozenset({"BLOCK_N"}),
    # TILE_N is the runtime width covered by one dispatched tile.
    tile_geometry_fields=frozenset({"TILE_N"}),
)
ELEMENTWISE_ROWS_V1 = row_contract()


@dataclass(frozen=True)
class Elementwise1DSpec(FixedInnerBlockSpec):
    """Flattened-row elementwise scheduling with a runtime N window."""

    key = "add.1d"
    policy_version = "v1"
    contract = ELEMENTWISE_1D_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_N": 256})
    _tiles = (256, 512, 1024, 128, 2048)

    def _shape(self, problem: TilingProblem) -> tuple[int, int]:
        """Return flattened row count and trailing dimension width."""
        ref = problem.outputs[0] if problem.outputs else problem.inputs[0]
        n = int(ref.shape[-1]) if ref.ndim else int(ref.numel())
        rows = max(int(ref.numel()) // max(n, 1), 1)
        return rows, n

    def _default_geometry(self, problem):
        """Return the baseline one-dimensional tile width."""
        del problem
        return {"TILE_N": 256}

    def _geometry_candidates(self, problem, inner_block):
        """Return ordered one-dimensional tile-width candidates."""
        del problem, inner_block
        return ({"TILE_N": value} for value in self._tiles)

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Derive the one-dimensional runtime ABI and total tile count."""
        rows, n = self._shape(problem)
        tile_n = int(selection.tile_geometry["TILE_N"])
        block_n = int(selection.inner_block["BLOCK_N"])
        if tile_n <= 0 or tile_n % block_n:
            raise ValueError(
                f"TILE_N must be a positive multiple of BLOCK_N={block_n}, "
                f"got {tile_n}")
        return RuntimeTiling(
            args={"N": n, "TILE_N": tile_n},
            tilecnt=rows * cdiv(n, tile_n),
        )

    def estimate_resources(self, problem, inner_block):
        """Estimate double-buffered UB storage for one inner vector block."""
        sizes = [int(t.element_size())
                 for t in (*problem.inputs, *problem.outputs)]
        block_n = int(inner_block["BLOCK_N"])
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=block_n * sum(sizes) * self.buffer_depths["ub"],
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        """Estimate padded element work for the selected tile width."""
        logical = int(problem.outputs[0].numel())
        tile_n = int(selection.tile_geometry["TILE_N"])
        padding = int(runtime.tilecnt) * tile_n - logical
        return WorkEstimate(logical, logical + padding, tile_n, padding)

    def tile_footprint(
        self, resolved, tile_id, tensor, *, role="input", index=0
    ):
        """Map a tile id to its flattened-row column window."""
        del role, index
        n = int(resolved.runtime.args["N"])
        tile_n = int(resolved.runtime.args["TILE_N"])
        shape = tuple(int(x) for x in tensor.shape)
        if not shape or shape[-1] != n or tile_n <= 0:
            return None
        num_tiles_n = cdiv(n, tile_n)
        row_id, n_tile_id = divmod(int(tile_id), num_tiles_n)
        n_start = n_tile_id * tile_n
        if len(shape) == 1:
            return TileFootprint((n_start,), (tile_n,))
        leading = list(shape[:-1])
        indices = [0] * len(leading)
        for axis in range(len(leading) - 1, -1, -1):
            extent = max(leading[axis], 1)
            indices[axis] = row_id % extent
            row_id //= extent
        return TileFootprint(
            tuple(indices) + (n_start,),
            (1,) * len(leading) + (tile_n,),
        )


@dataclass(frozen=True)
class ElementwiseRowsSpec(RowTilingSpec):
    """Row-window elementwise scheduling used by add-like kernels."""

    key = "add.rows"
    policy_version = "v1"
    contract = ELEMENTWISE_ROWS_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 32, "BLOCK_N": 256})
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)

    def estimate_resources(self, problem, inner_block):
        """Estimate double-buffered UB storage for one row inner block."""
        sizes = [int(t.element_size())
                 for t in (*problem.inputs, *problem.outputs)]
        rows = int(inner_block["BLOCK_M"])
        cols = int(inner_block["BLOCK_N"])
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=rows * cols * sum(sizes) * self.buffer_depths["ub"],
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

@dataclass(frozen=True)
class AddRowsSpec(ElementwiseRowsSpec):
    """Use wide contiguous blocks for BF16 add's long rows."""

    policy_version = "v2-contiguous-wide"

    def baseline(self, problem, request):
        request = TilingRequest.from_triton_config(request, self.contract)
        _, cols = self._shape(problem)
        if problem.op_type != "add" or cols < 1024:
            return super().baseline(problem, request)
        # Accept existing explicit pins for the two-dimensional implementation.
        if request.inner_block and all(
            self.fixed_inner_block.get(name) == value
            for name, value in request.inner_block.items()
        ):
            return super().baseline(problem, request)
        inner = {"BLOCK_M": 1, "BLOCK_N": min(8192, 1 << (cols - 1).bit_length())}
        return fixed_selection(request, self.contract, inner, self._default_geometry(problem))

    def generate_inner_blocks(self, problem, request):
        return (self.baseline(problem, request).inner_block,)


ADD_1D = Elementwise1DSpec()
ADD_ROWS = AddRowsSpec()
TILING_SPECS = (ADD_1D, ADD_ROWS)
