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
    assert f"K={K}" in op_src
    assert resolved.inner_block == {
        "BLOCK_SIZE_M": BLOCK_SIZE_M,
        "BLOCK_SIZE_N": BLOCK_SIZE_N,
        "BLOCK_SIZE_K": BLOCK_SIZE_K,
    }
    assert resolved.tile_geometry == {"TILE_M": TILE_M, "TILE_N": TILE_N}
    assert resolved.tilecnt == cdiv(M, TILE_M) * cdiv(N, TILE_N)


def check_tails(device_id):
    # Reuse one dispatch with different tail shapes. The last case has
    # one valid column in its last tile and a partial second K panel.
    cases = ((17, 131, 267, 8, 10), (7, 35, 99, 32, 3), (33, 193, 579, 4, 6))
    builder = ModelBuilder()
    checks = []
    try:
        for m, n, k, budget, count in cases:
            a = torch.randint(-4, 5, (m, k)).bfloat16().npu()
            weight = torch.randint(-4, 5, (n, k)).bfloat16().npu()
            output = torch.empty((m, n), dtype=torch.bfloat16, device="npu")
            op = builder.make_matmul_colmajor(a, weight, output, tile_count=budget)
            assert builder.tiling_table()[op].tilecnt == count
            checks.append((output, a @ weight.t()))
        compile_exported(builder)
        for _ in range(5):
            for output, _expected in checks:
                output.fill_(float("nan"))
            builder.run(device_id=device_id)
            for output, expected in checks:
                torch.testing.assert_close(output, expected, atol=0, rtol=0)
    finally:
        builder.finalize()
    print("[PASS] matmul_colmajor provider windows and M/N/K tails")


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
    check_tails(device_id)


if __name__ == "__main__":
    main()
