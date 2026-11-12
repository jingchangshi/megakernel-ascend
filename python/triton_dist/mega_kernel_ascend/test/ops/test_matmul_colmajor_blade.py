# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade smoke test for the column-major-weight matmul operator.
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_matmul_colmajor_blade

import os

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


M, K, N = 128, 256, 256
# ``matmul_colmajor`` currently reuses the NK/weight-transposed tiling
# contract, whose compiled inner block is fixed by ``matmul.mn.nk``.
BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K = 16, 128, 128
TILE_M, TILE_N = 16, 128


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "matmul_colmajor_compute(ios, args, tileid, tilecnt," in op_src
    assert "linear_compute(" not in op_src
    assert f"BLOCK_SIZE_M={BLOCK_SIZE_M}" in op_src
    assert f"BLOCK_SIZE_N={BLOCK_SIZE_N}" in op_src
    assert f"BLOCK_SIZE_K={BLOCK_SIZE_K}" in op_src
    assert resolved.inner_block == {
        "BLOCK_SIZE_M": BLOCK_SIZE_M,
        "BLOCK_SIZE_N": BLOCK_SIZE_N,
        "BLOCK_SIZE_K": BLOCK_SIZE_K,
    }
    assert resolved.tile_geometry == {"TILE_M": TILE_M, "TILE_N": TILE_N}
    assert resolved.tilecnt == cdiv(M, TILE_M) * cdiv(N, TILE_N)


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    a = torch.randn(M, K, dtype=torch.bfloat16, device="npu")
    weight = torch.randn(N, K, dtype=torch.bfloat16, device="npu")
    output = torch.empty(M, N, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_matmul_colmajor(
        a, weight, output,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        TILE_M=TILE_M,
        TILE_N=TILE_N,
    )
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)
    builder.run(device_id=device_id)
    builder.finalize()

    torch.testing.assert_close(torch.matmul(a, weight.t()), output, atol=0, rtol=0)
    print(f"[PASS] matmul_colmajor precision check passed ({M}x{K}) @ ({N}x{K}).T")


if __name__ == "__main__":
    main()
