# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Fixed-tiling NPU smoke for model-side [N,K] MXFP8 weight."""

import argparse
import struct

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


# Deliberately irregular M/N dimensions exercise both outer tile axes and
# tails. K remains MXFP8 pair-aligned and leaves a 64-element L0 tail.
# The fixed geometry dispatches 17 x 3 = 51 tiles.
M, K, N = 257, 320, 259
BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K = 16, 128, 128
TILE_M, TILE_N = 16, 128


def _inputs(device):
    """Create the exact contiguous model-side weight and scale layouts."""
    torch.manual_seed(20260928)
    a_cpu = (torch.randn(M, K) / 4).to(torch.float8_e4m3fn)
    weight_cpu = (torch.randn(N, K) / 4).to(torch.float8_e4m3fn)
    logical_groups = (K + 31) // 32
    scale_groups = ((logical_groups + 1) // 2) * 2
    a_scale_cpu = torch.randint(124, 128, (M, scale_groups), dtype=torch.int8)
    weight_scale_cpu = torch.randint(
        124, 128, (N, scale_groups), dtype=torch.int8)
    a_factor = torch.exp2(a_scale_cpu.float() - 127).repeat_interleave(32, 1)
    weight_factor = torch.exp2(
        weight_scale_cpu.float() - 127).repeat_interleave(32, 1)
    expected = ((a_cpu.float() * a_factor[:, :K]) @
                (weight_cpu.float() * weight_factor[:, :K]).T).to(torch.bfloat16)
    return (
        a_cpu.to(device),
        weight_cpu.to(device),
        a_scale_cpu.to(device),
        weight_scale_cpu.to(device),
        expected.to(device),
    )


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Check the model-layout specialization and packed runtime values."""
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    assert "mxfp8_pipeline(ios, args, tileid, tilecnt," in op_src
    assert "MANUAL=True" in op_src
    assert "WEIGHT_NK=" not in op_src
    assert "WEIGHT_NZ=" not in op_src
    assert f"BM={BLOCK_SIZE_M}" in op_src
    assert f"BN={BLOCK_SIZE_N}" in op_src
    assert f"BK={BLOCK_SIZE_K}" in op_src
    assert cdiv(M, TILE_M) > 1 and cdiv(N, TILE_N) > 1
    assert resolved.tilecnt == cdiv(M, TILE_M) * cdiv(N, TILE_N)
    assert struct.unpack("<6i", resolved.packed_args) == (
        M, N, K, TILE_M, TILE_N, cdiv(N, TILE_N))


def main() -> None:
    """Compile, launch, and compare the direct model-weight variant."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-only", action="store_true")
    options = parser.parse_args()
    device_id = 0
    device = f"npu:{device_id}"
    torch.npu.set_device(device_id)
    a, weight, a_scale, weight_scale, expected = _inputs(device)
    output = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device=device)

    builder = ModelBuilder(platform="950")
    builder.make_matmul_mxfp8_colmajor(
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
    try:
        src, op_src = compile_exported(builder)
        check_codegen(builder, src, op_src=op_src)
        if options.compile_only:
            print("[PASS] matmul_mxfp8_colmajor compile only", flush=True)
            return
        builder.run(device_id=device_id)
        assert torch.isfinite(output).all().item(), "nonfinite or unwritten MXFP8 output"
        torch.testing.assert_close(
            output, expected, atol=0.125, rtol=0.125, equal_nan=True)
    finally:
        builder.finalize()
    print("[PASS] matmul_mxfp8_colmajor fixed tiling", flush=True)


if __name__ == "__main__":
    main()
