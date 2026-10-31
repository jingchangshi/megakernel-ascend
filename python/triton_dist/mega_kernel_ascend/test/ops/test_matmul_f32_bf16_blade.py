# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Fixed-tiling NPU smoke for BF16-input/FP32-output NK matmul."""

import struct

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


M, K, N = 130, 193, 257
BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K = 64, 128, 64
TILE_M, TILE_N = 128, 256


def check_codegen(builder: ModelBuilder, src: str) -> None:
    """Check Cube codegen and the shared six-int runtime ABI."""
    resolved = builder.tiling_table()[0]
    assert "matmul_f32_bf16_compute(ios, args, tileid, tilecnt," in src
    assert f"BLOCK_SIZE_M={BLOCK_SIZE_M}" in src
    assert f"BLOCK_SIZE_N={BLOCK_SIZE_N}" in src
    assert f"BLOCK_SIZE_K={BLOCK_SIZE_K}" in src
    assert resolved.tilecnt == cdiv(M, TILE_M) * cdiv(N, TILE_N)
    assert struct.unpack("<6i", resolved.packed_args) == (
        M, N, K, TILE_M, TILE_N, cdiv(N, TILE_N))


def main() -> None:
    """Compile, launch, and compare the FP32-input matmul."""
    device_id = 0
    device = f"npu:{device_id}"
    torch.npu.set_device(device_id)
    torch.manual_seed(20260929)
    a = torch.randn((M, K), dtype=torch.bfloat16, device=device)
    b = torch.randn((N, K), dtype=torch.bfloat16, device=device)
    expected = a.float() @ b.float().T
    output = torch.empty((M, N), dtype=torch.float32, device=device)

    builder = ModelBuilder(platform="950")
    builder.make_matmul_f32_bf16(
        a, b, output,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        TILE_M=TILE_M,
        TILE_N=TILE_N,
    )
    src = builder.compile()
    check_codegen(builder, src)
    try:
        builder.run(device_id=device_id)
        torch.testing.assert_close(
            output, expected, atol=0.125, rtol=0.125, equal_nan=True)
    finally:
        builder.finalize()
    print("[PASS] matmul_f32_bf16 fixed tiling", flush=True)


if __name__ == "__main__":
    main()
