# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Fixed-tiling NPU smoke for contiguous KN MXFP8 matmul."""

import struct

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


# Deliberately irregular dimensions exercise both outer tile axes and tails.
# The fixed geometry dispatches 17 x 5 = 85 tiles.
M, K, N = 257, 289, 259
BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K = 16, 64, 64
TILE_M, TILE_N = 16, 64


def _inputs(device):
    """Create contiguous E4M3 operands and per-32 E8M0 scales."""
    torch.manual_seed(20260927)
    a_cpu = (torch.randn(M, K) / 4).to(torch.float8_e4m3fn)
    weight_cpu = (torch.randn(K, N) / 4).to(torch.float8_e4m3fn)
    logical_groups = (K + 31) // 32
    scale_groups = ((logical_groups + 1) // 2) * 2
    a_scale_cpu = torch.randint(124, 128, (M, scale_groups), dtype=torch.int8)
    weight_scale_cpu = torch.randint(
        124, 128, (N, scale_groups), dtype=torch.int8)
    a_factor = torch.exp2(a_scale_cpu.float() - 127).repeat_interleave(32, 1)
    weight_factor = torch.exp2(
        weight_scale_cpu.float() - 127).repeat_interleave(32, 1).T
    expected = ((a_cpu.float() * a_factor[:, :K]) @
                (weight_cpu.float() * weight_factor[:K])).to(torch.bfloat16)
    return (
        a_cpu.to(device),
        weight_cpu.to(device),
        a_scale_cpu.to(device),
        weight_scale_cpu.to(device),
        expected.to(device),
    )


def check_codegen(builder: ModelBuilder, src: str) -> None:
    """Check the KN specialization and six-int runtime ABI."""
    resolved = builder.tiling_table()[0]
    assert "matmul_mxfp8_compute(ios, args, tileid, tilecnt," in src
    assert "WEIGHT_NK=False" in src
    assert f"BLOCK_SIZE_M={BLOCK_SIZE_M}" in src
    assert f"BLOCK_SIZE_N={BLOCK_SIZE_N}" in src
    assert f"BLOCK_SIZE_K={BLOCK_SIZE_K}" in src
    assert cdiv(M, TILE_M) > 1 and cdiv(N, TILE_N) > 1
    assert resolved.tilecnt == cdiv(M, TILE_M) * cdiv(N, TILE_N)
    assert struct.unpack("<6i", resolved.packed_args) == (
        M, N, K, TILE_M, TILE_N, cdiv(N, TILE_N))


def main() -> None:
    """Compile, launch, and compare the contiguous KN variant."""
    device_id = 0
    device = f"npu:{device_id}"
    torch.npu.set_device(device_id)
    a, weight, a_scale, weight_scale, expected = _inputs(device)
    output = torch.empty((M, N), dtype=torch.bfloat16, device=device)

    builder = ModelBuilder(platform="950")
    builder.make_matmul_mxfp8(
        a,
        weight,
        a_scale,
        weight_scale,
        output,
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
    print("[PASS] matmul_mxfp8 KN fixed tiling", flush=True)


if __name__ == "__main__":
    main()
