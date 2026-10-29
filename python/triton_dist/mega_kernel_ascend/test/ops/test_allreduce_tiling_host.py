# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_allreduce_tiling_host
# CONDITION: ASCEND

"""Metadata checks for the publish -> reduction stages in the Ascend test environment."""
import struct

from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    ResolvedTiling, TilingProblem, TilingRequest,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.allreduce import (
    ALLREDUCE_1D, ALLREDUCE_PUBLISH_1D,
)


class _Tensor:
    def __init__(self, size, width=2):
        self.shape, self.ndim, self.width = (size,), 1, width

    def numel(self):
        return self.shape[0]

    def element_size(self):
        return self.width


def test_allreduce_stage_contracts():
    # Include tail windows and more reduction tiles than resident AIVs.
    for n, world_size, tile_n in ((1, 1, 256), (1024, 2, 1024), (65537, 8, 1024)):
        x, stage, sync, y = (_Tensor(n), _Tensor(world_size * n),
                            _Tensor(4096, 4), _Tensor(n))
        publish = TilingProblem("allreduce_publish", (x,), (stage, sync), None, 2)
        reduce = TilingProblem("allreduce", (stage, sync), (y,), None, 2)
        request = TilingRequest(tile_geometry={"TILE_N": tile_n})
        resolved = []
        for spec, problem in ((ALLREDUCE_PUBLISH_1D, publish),
                              (ALLREDUCE_1D, reduce)):
            selection = spec.baseline(problem, request)
            runtime = spec.resolve(problem, selection)
            result = ResolvedTiling(spec.contract, selection, runtime)
            assert result.packed_args == struct.pack("<ii", n, tile_n)
            work = spec.estimate_work(problem, selection, runtime)
            assert work.executed_work >= work.logical_work == n
            resolved.append(result)
        assert resolved[0].tilecnt == 1
        assert resolved[1].tilecnt == (n + tile_n - 1) // tile_n
        assert not resolved[0].inner_block
        for index, tensor in enumerate((stage, sync)):
            written = ALLREDUCE_PUBLISH_1D.tile_footprint(
                resolved[0], 0, tensor, role="output", index=index)
            read = ALLREDUCE_1D.tile_footprint(
                resolved[1], resolved[1].tilecnt - 1,
                tensor, role="input", index=index)
            assert written == read
            assert written.start_indices == (0,)
            assert written.sizes == tensor.shape
        for tile in range(resolved[1].tilecnt):
            output = ALLREDUCE_1D.tile_footprint(
                resolved[1], tile, y, role="output", index=0)
            start = tile * tile_n
            assert output.start_indices == (start,)
            assert output.sizes == (min(tile_n, n - start),)


def main():
    """Run the checks through testFramework's direct Python entry point."""
    test_allreduce_stage_contracts()
    print("[PASS] test_allreduce_stage_contracts")


if __name__ == "__main__":
    main()
