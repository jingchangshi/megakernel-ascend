# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Fixed-tiling NPU smoke for AscendC-compatible Cube-NZ MXFP8 matmul."""

import argparse
import struct

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


# M is irregular and N is NZ-aligned but not tile-aligned, so both outer tile
# axes and their tails are exercised. K has one full block and a 64-wide tail.
# The fixed geometry dispatches 17 x 3 = 51 tiles.
M, K, N = 257, 320, 288
BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K = 16, 128, 256
TILE_M, TILE_N = 16, 128


def pack_nz(weight_nk):
    """Pack logical output-major [N,K] into [N/32,K/16,16,32]."""
    n, k = map(int, weight_nk.shape)
    if n % 32 or k % 16:
        raise ValueError("MXFP8 NZ packing requires N%32=0 and K%16=0")
    return weight_nk.reshape(n // 32, 32, k // 16, 16).permute(
        0, 2, 3, 1).contiguous()


def _inputs(device, case="random"):
    """Create E4M3 operands, including the physical Cube-NZ weight."""
    torch.manual_seed(20260927)
    a_cpu = (torch.randn(M, K) / 4).to(torch.float8_e4m3fn)
    weight_nk_cpu = (torch.randn(N, K) / 4).to(torch.float8_e4m3fn)
    weight_nz_cpu = pack_nz(weight_nk_cpu)
    logical_groups = (K + 31) // 32
    scale_groups = ((logical_groups + 1) // 2) * 2
    a_scale_cpu = torch.randint(124, 128, (M, scale_groups), dtype=torch.int8)
    weight_scale_cpu = torch.randint(
        124, 128, (N, scale_groups), dtype=torch.int8)
    if case == "unit-scales":
        # Preserve lane-varying data while removing the MX scale contribution.
        a_scale_cpu.fill_(127)
        weight_scale_cpu.fill_(127)
    elif case == "ones":
        a_cpu = torch.ones((M, K), dtype=torch.float32).to(torch.float8_e4m3fn)
        weight_nk_cpu = torch.ones((N, K), dtype=torch.float32).to(torch.float8_e4m3fn)
        a_scale_cpu.fill_(127)
        weight_scale_cpu.fill_(127)
        weight_nz_cpu = pack_nz(weight_nk_cpu)
    a_factor = torch.exp2(a_scale_cpu.float() - 127).repeat_interleave(32, 1)
    weight_factor = torch.exp2(
        weight_scale_cpu.float() - 127).repeat_interleave(32, 1)
    expected = ((a_cpu.float() * a_factor[:, :K]) @
                (weight_nk_cpu.float() * weight_factor[:, :K]).T)
    return (
        a_cpu.to(device),
        weight_nz_cpu.to(device),
        a_scale_cpu.to(device),
        weight_scale_cpu.to(device),
        expected.to(device),
    )


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Check the NZ/FP32 specialization and six-int runtime ABI."""
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    assert "matmul_mxfp8_compute(ios, args, tileid, tilecnt," in op_src
    assert "WEIGHT_NK=False" in op_src
    assert "WEIGHT_NZ=True" in op_src
    assert "OUTPUT_BF16=False" in op_src
    assert f"BLOCK_SIZE_M={BLOCK_SIZE_M}" in op_src
    assert f"BLOCK_SIZE_N={BLOCK_SIZE_N}" in op_src
    assert f"BLOCK_SIZE_K={BLOCK_SIZE_K}" in op_src
    assert cdiv(M, TILE_M) > 1 and cdiv(N, TILE_N) > 1
    assert resolved.tilecnt == cdiv(M, TILE_M) * cdiv(N, TILE_N)
    assert struct.unpack("<6i", resolved.packed_args) == (
        M, N, K, TILE_M, TILE_N, cdiv(N, TILE_N))


def main() -> None:
    """Compile, launch, and compare the Cube-NZ variant."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--case", choices=("random", "unit-scales", "ones"), default="random")
    options = parser.parse_args()
    device_id = 0
    device = f"npu:{device_id}"
    torch.npu.set_device(device_id)
    a, weight, a_scale, weight_scale, expected = _inputs(device, options.case)
    # An unwritten tail must fail the finite-output assertion deterministically.
    output = torch.full((M, N), float("nan"), dtype=torch.float32, device=device)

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
    try:
        src, op_src = compile_exported(builder)
        check_codegen(builder, src, op_src=op_src)
        if options.compile_only:
            print("[PASS] matmul_mxfp8 NZ compile only", flush=True)
            return
        builder.run(device_id=device_id)
        assert torch.isfinite(output).all().item(), "nonfinite or unwritten MXFP8 output"
        tolerance = 0.0 if options.case == "ones" else 0.125
        torch.testing.assert_close(
            output, expected, atol=tolerance, rtol=tolerance)
    finally:
        builder.finalize()
    print(f"[PASS] matmul_mxfp8 NZ fixed tiling case={options.case}", flush=True)


if __name__ == "__main__":
    main()
