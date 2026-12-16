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
from ._selection import fixed_inner_candidates, fixed_selection


ALLREDUCE_1D_V1 = TilingContract(
    packed_layout=PackedLayout(
        # args[0]=N; tilecnt=rank count and each tile is a flat balanced slice.
        fields=("N",),
    ),
    # BLOCK_N is compiled into allreduce_compute's column chunks.
    inner_block_fields=frozenset({"BLOCK_N"}),
    tile_geometry_fields=frozenset(),
)

# Column chunk used by the Triton helper's copy loop.
ALLREDUCE_BLOCK_N = 8192
# UB budget and per-rank slot width used by the reduce kernel.
ALLREDUCE_UB_BYTES = 248 * 1024
# int32 words per flag/epoch slot (mirrors kernels/allreduce.py).
SYNC_FLAG_STRIDE = 16


def allreduce_sync_words(world_size: int, tilecnt: int) -> int:
    return (int(world_size) + int(tilecnt) * (int(world_size) + 1)) * SYNC_FLAG_STRIDE


def _budget(problem: TilingProblem) -> int:
    return max(1, int(problem.intended_block_dim))


def _world_size(problem: TilingProblem) -> int:
    return max(1, int((problem.semantic_attrs or {}).get("world_size", 1)))


@dataclass(frozen=True)
class AllReduce1DSpec(FixedInnerBlockSpec):
    """One flat balanced slice per rank-sized tile."""

    key = "allreduce.1d"
    policy_version = "v1"
    contract = ALLREDUCE_1D_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_N": ALLREDUCE_BLOCK_N})

    def _inner_block(self, problem: TilingProblem) -> MappingProxyType:
        world_size = _world_size(problem)
        block_n = (ALLREDUCE_UB_BYTES // world_size // 32) * 32 // 2
        return MappingProxyType({"BLOCK_N": block_n})

    def baseline(self, problem: TilingProblem, request) -> TilingSelection:
        return fixed_selection(
            request, self.contract, self._inner_block(problem),
            self._default_geometry(problem))

    def generate_inner_blocks(self, problem: TilingProblem, request):
        return fixed_inner_candidates(
            request, self.contract, self._inner_block(problem))

    def _numel(self, problem: TilingProblem) -> int:
        ref = problem.outputs[0] if problem.outputs else problem.inputs[0]
        return int(ref.numel())

    def _default_geometry(self, problem):
        del problem
        return {}

    def _geometry_candidates(self, problem, inner_block):
        del problem, inner_block
        return ({},)

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        del selection
        n = self._numel(problem)
        if n <= 0:
            raise ValueError("allreduce requires nonempty input")
        tilecnt = _world_size(problem)
        budget = _budget(problem)
        if tilecnt > budget:
            raise ValueError(
                f"allreduce needs {tilecnt} co-resident tiles but the block "
                f"budget is {budget}")
        return RuntimeTiling(
            args={"N": n},
            tilecnt=tilecnt,
        )

    def estimate_resources(self, problem, inner_block):
        world_size = _world_size(problem)
        block_n = int(inner_block["BLOCK_N"])
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=world_size * block_n * 2,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        del selection
        logical = self._numel(problem)
        tilecnt = max(int(runtime.tilecnt), 1)
        return WorkEstimate(logical, logical, cdiv(logical, tilecnt), 0)

    def tile_footprint(
        self, resolved, tile_id, tensor, *, role="input", index=0
    ):
        n = int(resolved.runtime.args["N"])
        tilecnt = max(int(resolved.tilecnt), 1)
        # Tile 0 copies the whole input into stage, so every tile must be
        # ordered after the complete input. Only the output is sliced.
        if role == "output" and index == 0 and tuple(tensor.shape) and tensor.numel() == n:
            base, extra = divmod(n, tilecnt)
            start = int(tile_id) * base + min(int(tile_id), extra)
            count = base + (1 if int(tile_id) < extra else 0)
            return TileFootprint.from_flat_interval(tensor.shape, start, start + count)
        return TileFootprint.whole(tensor)


ALLREDUCE_1D = AllReduce1DSpec()
TILING_SPECS = (ALLREDUCE_1D,)
