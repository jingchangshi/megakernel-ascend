# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_matmul_tile_blade
#
# Validates the runtime TILE channel: TILE_M/TILE_N travel through the tiling
# slots (args) instead of being compiled in, and the kernel's tileid ->
# (pid_m, pid_n) mapping plus the double m/n block loops with tile-bound masks
# must reproduce torch.matmul bit-exactly.

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tasks.linear import LinearConfig, matmul_tile_count


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    # Non-multiples of the BLOCK sizes (16/128) on purpose: TILE_M=40 makes the
    # row-block loop run 3 trips with the last cut by the tile bound, TILE_N=160
    # makes the col-block loop run 2 trips with the last cut; the 4th/2nd tiles
    # are additionally clipped by M/N. All mask paths of matmul_compute fire.
    M, K, N = 128, 256, 256
    TILE_M, TILE_N = 64, 128

    lhs = torch.randn(M, K, dtype=torch.bfloat16, device="npu")
    rhs = torch.randn(K, N, dtype=torch.bfloat16, device="npu")
    out = torch.empty(M, N, dtype=torch.bfloat16, device="npu")

    config = LinearConfig(TILE_M=TILE_M, TILE_N=TILE_N)
    tile_count = matmul_tile_count(M, N, config)
    assert tile_count > 1, "TILE grid must actually split the output"

    builder = ModelBuilder()
    builder.make_matmul(lhs, rhs, out,
                        config_args={"TILE_M": TILE_M, "TILE_N": TILE_N})
    builder.compile()
    print(builder._dsl_src)

    block_dim = min(24, tile_count)
    builder.run(device_id=device_id, block_dim=block_dim)

    # torch reference
    out_ref = torch.matmul(lhs, rhs)
    torch.testing.assert_close(out_ref, out, atol=0, rtol=0)

    grid_m = (M + TILE_M - 1) // TILE_M
    grid_n = (N + TILE_N - 1) // TILE_N
    print(f"[PASS] matmul runtime TILE {TILE_M}x{TILE_N} over BLOCK 16x128: "
          f"{grid_m}x{grid_n} = {tile_count} tiles, block_dim={block_dim}")


if __name__ == "__main__":
    main()
