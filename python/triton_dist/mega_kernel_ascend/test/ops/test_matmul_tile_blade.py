# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_matmul_tile_blade
#
# Validates the runtime TILE channel: TILE_M/TILE_N travel through the tiling
# slots (args) instead of being compiled in, and the kernel's tileid ->
# (pid_m, pid_n) mapping must reproduce torch.matmul bit-exactly. The outer
# geometry is deliberately larger than the compiled inner block.

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    # Multiple tiles prove tileid is decoded using values loaded from args.
    M, K, N = 256, 512, 256
    BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K = 64, 128, 64
    TILE_M, TILE_N = 128, 256

    lhs = torch.randn(M, K, dtype=torch.bfloat16, device="npu")
    rhs = torch.randn(K, N, dtype=torch.bfloat16, device="npu")
    out = torch.empty(M, N, dtype=torch.bfloat16, device="npu")

    tile_count = ((M + TILE_M - 1) // TILE_M) * ((N + TILE_N - 1) // TILE_N)
    assert tile_count > 1, "TILE grid must actually split the output"

    builder = ModelBuilder()
    builder.make_matmul(lhs, rhs, out,
                        BLOCK_SIZE_M=BLOCK_SIZE_M,
                        BLOCK_SIZE_N=BLOCK_SIZE_N,
                        BLOCK_SIZE_K=BLOCK_SIZE_K,
                        TILE_M=TILE_M, TILE_N=TILE_N)
    resolved = builder.tiling_table()[0]
    assert resolved.inner_block == {
        "BLOCK_SIZE_M": BLOCK_SIZE_M,
        "BLOCK_SIZE_N": BLOCK_SIZE_N,
        "BLOCK_SIZE_K": BLOCK_SIZE_K,
    }
    assert resolved.tile_geometry == {"TILE_M": TILE_M, "TILE_N": TILE_N}
    compile_exported(builder)
    print(builder._dsl_src)

    builder.run(device_id=device_id)

    # torch reference
    out_ref = torch.matmul(lhs, rhs)
    torch.testing.assert_close(out_ref, out, atol=0, rtol=0)

    grid_m = (M + TILE_M - 1) // TILE_M
    grid_n = (N + TILE_N - 1) // TILE_N
    print(f"[PASS] matmul runtime TILE {TILE_M}x{TILE_N}: "
          f"{grid_m}x{grid_n} = {tile_count} tiles")


if __name__ == "__main__":
    main()
