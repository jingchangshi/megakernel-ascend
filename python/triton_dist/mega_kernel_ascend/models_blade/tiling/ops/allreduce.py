# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the fused one-shot allreduce kernel."""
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
from ._base import FixedInnerBlockSpec


ALLREDUCE_1D_V1 = TilingContract(
    packed_layout=PackedLayout(
        # The fields define args[0]=N and args[1]=TILE_N.
        fields=("N", "TILE_N"),
    ),
    # BLOCK_N is compiled into allreduce_compute's column chunks.
    inner_block_fields=frozenset({"BLOCK_N"}),
    # TILE_N is the runtime width reduced by one dispatched tile.
    tile_geometry_fields=frozenset({"TILE_N"}),
)

# Keep at least one 4 KiB window per tile so small tensors do not turn into
# tiny DMA transfers just to fill every resident block.
ALLREDUCE_BLOCK_N = 8192
MIN_TILE_N = ALLREDUCE_BLOCK_N


def _pow2_ceil(value: int, floor: int = 256) -> int:
    """Smallest power of two >= ``value`` (and >= ``floor``)."""
    result = max(int(floor), 1)
    while result < int(value):
        result <<= 1
    return result


def _budget(problem: TilingProblem) -> int:
    return max(1, int(problem.intended_block_dim))


def _tile_n_for_budget(n: int, budget: int) -> int:
    """Largest useful window that still keeps tilecnt <= the block budget."""
    return max(MIN_TILE_N, _pow2_ceil(cdiv(max(n, 1), max(budget, 1)), 256))


@dataclass(frozen=True)
class AllReduce1DSpec(FixedInnerBlockSpec):
    """Fused push/wait/reduce scheduling with a runtime N window."""

    key = "allreduce.1d"
    policy_version = "v1"
    contract = ALLREDUCE_1D_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_N": ALLREDUCE_BLOCK_N})

    def _numel(self, problem: TilingProblem) -> int:
        """Return the flattened element count of the reduced tensor."""
        ref = problem.outputs[0] if problem.outputs else problem.inputs[0]
        return int(ref.numel())

    def _default_geometry(self, problem):
        """One tile per window, sized so tilecnt fits the resident budget."""
        return {"TILE_N": _tile_n_for_budget(self._numel(problem), _budget(problem))}

    def _geometry_candidates(self, problem, inner_block):
        """Offer the budget-sized window and a few larger (fewer-tile) ones."""
        del inner_block
        base = _tile_n_for_budget(self._numel(problem), _budget(problem))
        values = []
        for value in (base, base * 2, base * 4, base * 8):
            value = min(value, max(base, 262144))
            if value not in values:
                values.append(value)
        return ({"TILE_N": value} for value in values)

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Derive the runtime ABI and reject tile counts above the budget."""
        n = self._numel(problem)
        tile_n = int(selection.tile_geometry["TILE_N"])
        block_n = int(selection.inner_block["BLOCK_N"])
        if tile_n <= 0 or tile_n % block_n:
            raise ValueError(
                f"TILE_N must be a positive multiple of BLOCK_N={block_n}, "
                f"got {tile_n}")
        tilecnt = cdiv(n, tile_n)
        budget = _budget(problem)
        if tilecnt > budget:
            raise ValueError(
                f"allreduce needs {tilecnt} co-resident tiles but the block "
                f"budget is {budget}; increase block_size (TILE_N) to at most "
                f"{budget} tiles")
        return RuntimeTiling(
            args={"N": n, "TILE_N": tile_n},
            tilecnt=tilecnt,
        )

    def estimate_resources(self, problem, inner_block):
        """Estimate double-buffered UB storage for one column chunk."""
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
        logical = self._numel(problem)
        tile_n = int(selection.tile_geometry["TILE_N"])
        padding = int(runtime.tilecnt) * tile_n - logical
        return WorkEstimate(logical, logical + padding, tile_n, padding)

    def tile_footprint(
        self, resolved, tile_id, tensor, *, role="input", index=0
    ):
        """Data tensors use the tile window; workspaces stay whole."""
        n = int(resolved.runtime.args["N"])
        tile_n = int(resolved.runtime.args["TILE_N"])
        shape = tuple(int(x) for x in tensor.shape)
        if (not shape or tensor.numel() != n or shape[-1] != n
                or tile_n <= 0):
            return TileFootprint.whole(tensor)
        num_tiles_n = cdiv(n, tile_n)
        row_id, n_tile_id = divmod(int(tile_id), num_tiles_n)
        n_start = n_tile_id * tile_n
        n_size = min(tile_n, n - n_start)
        if len(shape) == 1:
            return TileFootprint((n_start,), (n_size,))
        leading = list(shape[:-1])
        indices = [0] * len(leading)
        for axis in range(len(leading) - 1, -1, -1):
            extent = max(leading[axis], 1)
            indices[axis] = row_id % extent
            row_id //= extent
        return TileFootprint(
            tuple(indices) + (n_start,),
            (1,) * len(leading) + (n_size,),
        )


@dataclass(frozen=True)
class PlannedAllReduce1DSpec(AllReduce1DSpec):
    """The native protocol publishes the entire input before reducing tiles."""

    key = "planned_allreduce.1d"
    fixed_inner_block = MappingProxyType({"BLOCK_N": 256})
    _tiles = (256, 512, 1024, 2048)

    def _default_geometry(self, problem):
        return {"TILE_N": 1024}

    def _geometry_candidates(self, problem, inner_block):
        return ({"TILE_N": value} for value in self._tiles)

    def resolve(self, problem, selection):
        n = self._numel(problem)
        tile_n = int(selection.tile_geometry["TILE_N"])
        block_n = int(selection.inner_block["BLOCK_N"])
        if tile_n <= 0 or tile_n % block_n:
            raise ValueError(f"TILE_N must be a positive multiple of BLOCK_N={block_n}, got {tile_n}")
        return RuntimeTiling(args={"N": n, "TILE_N": tile_n}, tilecnt=cdiv(n, tile_n))

    def estimate_resources(self, problem, inner_block):
        del inner_block
        hardware = getattr(problem, "hardware", None)
        return ResourceEstimate(engine=self.engine,
                                ub_bytes=getattr(hardware, "ub_bytes", None) or 512 * 1024,
                                aiv_parallelism_limit=getattr(hardware, "aiv_count", None))

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        if role == "input":
            return TileFootprint.whole(tensor)
        return super().tile_footprint(resolved, tile_id, tensor, role=role, index=index)


ALLREDUCE_1D = AllReduce1DSpec()
PLANNED_ALLREDUCE_1D = PlannedAllReduce1DSpec()
TILING_SPECS = (ALLREDUCE_1D, PLANNED_ALLREDUCE_1D)
