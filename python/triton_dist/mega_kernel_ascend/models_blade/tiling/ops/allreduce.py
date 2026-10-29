# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the flattened allreduce kernel."""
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


@dataclass(frozen=True)
class AllReduce1DSpec(FixedInnerBlockSpec):
    """Flattened allreduce scheduling with a runtime N window."""

    key = "allreduce.1d"
    policy_version = "v1"
    contract = ALLREDUCE_1D_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_N": 256})
    _tiles = (256, 512, 1024, 2048)

    def _numel(self, problem: TilingProblem) -> int:
        """Return the flattened element count of the reduced tensor."""
        ref = problem.outputs[0] if problem.outputs else problem.inputs[0]
        return int(ref.numel())

    def _default_geometry(self, problem):
        """Return the baseline one-dimensional tile width."""
        del problem
        return {"TILE_N": 1024}

    def _geometry_candidates(self, problem, inner_block):
        """Return ordered one-dimensional tile-width candidates."""
        del problem, inner_block
        return ({"TILE_N": value} for value in self._tiles)

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Derive the one-dimensional runtime ABI and total tile count."""
        n = self._numel(problem)
        tile_n = int(selection.tile_geometry["TILE_N"])
        block_n = int(selection.inner_block["BLOCK_N"])
        if tile_n <= 0 or tile_n % block_n:
            raise ValueError(
                f"TILE_N must be a positive multiple of BLOCK_N={block_n}, "
                f"got {tile_n}")
        return RuntimeTiling(
            args={"N": n, "TILE_N": tile_n},
            tilecnt=cdiv(n, tile_n),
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
        """Stage/sync inputs are whole-tensor; output uses the tile window."""
        if role == "input":
            del resolved, tile_id
            return TileFootprint.whole(tensor)
        n = int(resolved.runtime.args["N"])
        tile_n = int(resolved.runtime.args["TILE_N"])
        shape = tuple(int(x) for x in tensor.shape)
        if (not shape or tensor.numel() != n or shape[-1] != n
                or tile_n <= 0):
            return None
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


ALLREDUCE_1D = AllReduce1DSpec()


@dataclass(frozen=True)
class AllReducePublish1DSpec(AllReduce1DSpec):
    """One non-waiting publisher supplies all reduction windows."""

    key = "allreduce_publish.1d"
    contract = TilingContract(
        packed_layout=PackedLayout(fields=("N", "TILE_N")),
        tile_geometry_fields=frozenset({"TILE_N"}),
    )
    fixed_inner_block = MappingProxyType({})

    def _numel(self, problem):
        return int(problem.inputs[0].numel())

    def resolve(self, problem, selection):
        n = self._numel(problem)
        tile_n = int(selection.tile_geometry["TILE_N"])
        if n <= 0 or tile_n <= 0:
            raise ValueError("allreduce publisher needs positive N and TILE_N")
        return RuntimeTiling(args={"N": n, "TILE_N": tile_n}, tilecnt=1)

    def estimate_resources(self, problem, inner_block):
        del problem, inner_block
        # The wrapper submits scalar-address transfers without local vector
        # arrays. The shared SHMEM runtime owns its transfer buffers.
        return ResourceEstimate(engine=self.engine, ub_bytes=0,
                                aiv_parallelism_limit=1)

    def estimate_work(self, problem, selection, runtime):
        del runtime
        n = self._numel(problem)
        tile_n = int(selection.tile_geometry["TILE_N"])
        executed = cdiv(n, tile_n) * tile_n
        return WorkEstimate(n, executed, executed, executed - n)

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        del resolved, tile_id, role, index
        return TileFootprint.whole(tensor)


ALLREDUCE_PUBLISH_1D = AllReducePublish1DSpec()
TILING_SPECS = (ALLREDUCE_1D, ALLREDUCE_PUBLISH_1D)
