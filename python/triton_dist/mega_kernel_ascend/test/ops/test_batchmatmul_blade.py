# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_batchmatmul_blade
# CONDITION: ASCEND

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


# Multiple MX groups and partial M/N/K tiles exercise masked Cube matmul.
BATCH, M, N, K = 2, 17, 130, 162
BLOCK_M, BLOCK_N, BLOCK_K = 16, 32, 64
TILE_M, TILE_N = 32, 64
FP4_LUT = torch.tensor([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
])


def _pack_weight4bit_nz(codes):
    """Pack logical [B,K,N] E2M1 codes into CATLASS Weight4BitnZ."""
    batch, k, n = codes.shape
    k_pad = (k + 31) // 32 * 32
    n_pad = (n + 15) // 16 * 16
    padded = torch.zeros(batch, n_pad, k_pad, dtype=torch.uint8)
    padded[:, :n, :k] = codes.permute(0, 2, 1)
    nz = padded.reshape(batch, n_pad // 16, 16, k_pad // 32, 32)
    nz = nz.permute(0, 3, 1, 2, 4).contiguous()
    return (nz[..., 0::2] | (nz[..., 1::2] << 4)).contiguous()


def make_inputs():
    torch.manual_seed(20260924)
    a_cpu = torch.randint(-2, 3, (BATCH, M, K), dtype=torch.float32).to(
        torch.float8_e4m3fn)
    codes = torch.randint(0, 16, (BATCH, K, N), dtype=torch.uint8)
    packed_b_cpu = _pack_weight4bit_nz(codes)
    scale_k = (K + 63) // 64 * 2
    scale_a_cpu = torch.randint(125, 128, (BATCH, M, scale_k), dtype=torch.uint8)
    scale_b_cpu = torch.randint(125, 128, (BATCH, N, scale_k), dtype=torch.uint8)
    output = torch.empty(BATCH, M, N, dtype=torch.bfloat16, device="npu")
    tensors = (
        a_cpu.npu(), packed_b_cpu.npu(), scale_a_cpu.npu(),
        scale_b_cpu.npu(), output,
    )
    return tensors, (a_cpu, codes, scale_a_cpu, scale_b_cpu)


def reference(cpu_inputs):
    a, codes, scale_a, scale_b = cpu_inputs
    groups = torch.arange(K) // 32
    a_scale = torch.pow(2.0, scale_a.float() - 127.0)[:, :, groups]
    b_scale = torch.pow(2.0, scale_b.float() - 127.0)[:, :, groups]
    a_dequant = a.float() * a_scale
    b_dequant = FP4_LUT[codes.long()] * b_scale.permute(0, 2, 1)
    return torch.matmul(a_dequant, b_dequant).to(torch.bfloat16)


def check_result(output, cpu_inputs):
    torch.testing.assert_close(
        output.cpu(), reference(cpu_inputs), rtol=0.02, atol=1.0)


def main() -> None:
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)
    (a, b, scale_a, scale_b, output), cpu_inputs = make_inputs()

    builder = ModelBuilder()
    op_id = builder.make_batchmatmul(
        a, b, scale_a, scale_b, output,
        BLOCK_SIZE_M=BLOCK_M, BLOCK_SIZE_N=BLOCK_N,
        BLOCK_SIZE_K=BLOCK_K, TILE_M=TILE_M, TILE_N=TILE_N,
    )
    source, op_src = compile_exported(builder)
    assert "batchmatmul_compute(" in op_src
    assert f"BLOCK_SIZE_M={BLOCK_M}" in op_src
    assert f"BLOCK_SIZE_N={BLOCK_N}" in op_src
    assert f"BLOCK_SIZE_K={BLOCK_K}" in op_src
    resolved = builder.tiling_table()[op_id]
    assert builder.tile_dependency_gap() is None
    assert struct.unpack("<11i", resolved.packed_args) == (
        BATCH, M, N, K, 192, 144, 6,
        TILE_M, TILE_N, 1, 3,
    )

    builder.run(device_id=device_id)
    check_result(output, cpu_inputs)
    builder.finalize()
    print("[PASS] batchmatmul manual tiling precision check")


if __name__ == "__main__":
    main()
