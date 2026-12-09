# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_allreduce_tiling_host
# CONDITION: ASCEND

"""Metadata checks for the fused one-shot allreduce stage in the Ascend test env."""
import struct

from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    ResolvedTiling, TilingProblem, TilingRequest,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.allreduce import (
    ALLREDUCE_1D,
)


class _Tensor:
    def __init__(self, size, width=2):
        self.shape, self.ndim, self.width = (size,), 1, width

    def numel(self):
        return self.shape[0]

    def element_size(self):
        return self.width


def _problem(n, world_size, budget):
    x = _Tensor(n)
    stage = _Tensor(world_size * n)
    sync = _Tensor((2 * world_size + 1) * budget * 16, 4)
    y = _Tensor(n)
    return TilingProblem("allreduce", (x, stage, sync), (y,), None, budget)


def test_allreduce_stage_contracts():
    # Tail windows, a single window, and a tile count at the resident budget.
    for n, world_size, tile_n, budget in (
        (1, 1, 8192, 1),
        (1024, 2, 8192, 2),
        (65537, 8, 8192, 128),
    ):
        problem = _problem(n, world_size, budget)
        request = TilingRequest(tile_geometry={"TILE_N": tile_n})
        selection = ALLREDUCE_1D.baseline(problem, request)
        runtime = ALLREDUCE_1D.resolve(problem, selection)
        result = ResolvedTiling(ALLREDUCE_1D.contract, selection, runtime)
        assert result.packed_args == struct.pack("<ii", n, tile_n)
        assert result.tilecnt == (n + tile_n - 1) // tile_n
        work = ALLREDUCE_1D.estimate_work(problem, selection, runtime)
        assert work.executed_work >= work.logical_work == n
        y = problem.outputs[0]
        for tile in range(result.tilecnt):
            output = ALLREDUCE_1D.tile_footprint(
                result, tile, y, role="output", index=0)
            start = tile * tile_n
            assert output.start_indices == (start,)
            assert output.sizes == (min(tile_n, n - start),)


def test_allreduce_rejects_oversubscribed_tiles():
    # The fused pipeline needs every tile co-resident; reject over-budget.
    problem = _problem(65537, 8, 2)
    request = TilingRequest(tile_geometry={"TILE_N": 8192})
    selection = ALLREDUCE_1D.baseline(problem, request)
    try:
        ALLREDUCE_1D.resolve(problem, selection)
    except ValueError as error:
        assert "budget" in str(error)
    else:
        raise AssertionError("over-budget tilecnt was accepted")


def main():
    """Run the checks through testFramework's direct Python entry point."""
    test_allreduce_stage_contracts()
    test_allreduce_rejects_oversubscribed_tiles()
    print("[PASS] test_allreduce_stage_contracts")
    print("[PASS] test_allreduce_rejects_oversubscribed_tiles")


if __name__ == "__main__":
    main()
