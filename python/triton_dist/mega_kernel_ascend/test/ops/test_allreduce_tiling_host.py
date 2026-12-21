# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_allreduce_tiling_host
# CONDITION: ASCEND

"""Metadata checks for the flat balanced allreduce partition."""
import struct

from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    ResolvedTiling, TileFootprint, TilingProblem, TilingRequest,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.allreduce import (
    ALLREDUCE_1D,
)


class _Tensor:
    def __init__(self, shape, width=2):
        self.shape = tuple(shape) if isinstance(shape, (tuple, list)) else (shape,)
        self.ndim = len(self.shape)
        self.width = width

    def numel(self):
        result = 1
        for dim in self.shape:
            result *= dim
        return result

    def element_size(self):
        return self.width


def _problem(shape, world_size, budget):
    x = _Tensor(shape)
    n = x.numel()
    stage = _Tensor((world_size * n,))
    sync = _Tensor((world_size + world_size * (world_size + 1)) * 16, 4)
    y = _Tensor(shape)
    return TilingProblem("allreduce", (x, stage, sync), (y,), None, budget,
                         semantic_attrs={"world_size": world_size})


def _chunk(n, ranks, tile):
    base, extra = divmod(n, ranks)
    return tile * base + min(tile, extra), base + (1 if tile < extra else 0)


def test_allreduce_stage_contracts():
    for shape, world_size, budget in (
        ((5, 8), 2, 8),
        ((1, 1024), 2, 8),
        ((10, 6144), 8, 8),
    ):
        problem = _problem(shape, world_size, budget)
        selection = ALLREDUCE_1D.baseline(problem, TilingRequest())
        runtime = ALLREDUCE_1D.resolve(problem, selection)
        result = ResolvedTiling(ALLREDUCE_1D.contract, selection, runtime)
        n = problem.inputs[0].numel()
        assert result.packed_args == struct.pack("<i", n)
        assert result.tilecnt == world_size
        assert result.runtime.args == {"N": n}
        work = ALLREDUCE_1D.estimate_work(problem, selection, runtime)
        assert work.logical_work == work.executed_work == n
        y = problem.outputs[0]
        covered = 0
        for tile in range(result.tilecnt):
            output = ALLREDUCE_1D.tile_footprint(
                result, tile, y, role="output", index=0)
            start, count = _chunk(n, result.tilecnt, tile)
            assert output == TileFootprint.from_flat_interval(
                y.shape, start, start + count)
            covered += count
        assert covered == n


def test_allreduce_rejects_oversubscribed_tiles():
    problem = _problem((1, 4096), 8, 4)
    selection = ALLREDUCE_1D.baseline(problem, TilingRequest())
    try:
        ALLREDUCE_1D.resolve(problem, selection)
    except ValueError as error:
        assert "budget" in str(error)
    else:
        raise AssertionError("over-budget rank tiles were accepted")


def main():
    test_allreduce_stage_contracts()
    test_allreduce_rejects_oversubscribed_tiles()
    print("[PASS] test_allreduce_stage_contracts")
    print("[PASS] test_allreduce_rejects_oversubscribed_tiles")


if __name__ == "__main__":
    main()
