# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# End-to-end NPU test: ModelBuilder.make_matmul_lmhead -> compile -> run, assert vs torch.
# Run: python test_matmul_lmhead.py

import os
import struct

import torch
from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


# Non-square weights expose accidental [K,N] validation in the wrapper.
# Use more than one compiled M block so the runtime M loop is exercised.
M, K, N = 18, 256, 512
BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K = 16, 128, 512
TILE_N = 128


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    assert "matmul_lmhead_compute(ios, args, tileid, tilecnt," in op_src
    assert f"BLOCK_SIZE_M={BLOCK_SIZE_M}" in op_src
    assert f"BLOCK_SIZE_N={BLOCK_SIZE_N}" in op_src
    assert f"BLOCK_SIZE_K={BLOCK_SIZE_K}" in op_src
    assert resolved.inner_block == {
        "BLOCK_SIZE_M": BLOCK_SIZE_M,
        "BLOCK_SIZE_N": BLOCK_SIZE_N,
        "BLOCK_SIZE_K": BLOCK_SIZE_K,
    }
    assert resolved.tile_geometry == {"TILE_M": 16, "TILE_N": TILE_N}
    assert resolved.tilecnt == ((M + 15) // 16) * ((N + TILE_N - 1) // TILE_N)
    assert struct.unpack("<6i", resolved.packed_args) == (
        M, N, K, 16, TILE_N, (N + TILE_N - 1) // TILE_N)


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"

    device_id = 0
    torch.npu.set_device(device_id)
    print("torch.npu.set_device: success")

    dtype = torch.bfloat16
    print(f"Testing matmul_lmhead: M={M}, K={K}, N={N}")

    a = torch.randn(M, K, dtype=dtype, device="npu")
    b = torch.randn(N, K, dtype=dtype, device="npu")
    output = torch.empty(M, N, dtype=dtype, device="npu")

    builder = ModelBuilder()
    print("ModelBuilder: success")

    builder.make_matmul_lmhead(a, b, output, TILE_N=TILE_N)
    print("make_matmul_lmhead: success")

    _, op_src = compile_exported(builder)
    print("compile: success")
    assert "if dispatch_type == 0:" in builder._dsl_src
    check_codegen(builder, builder._dsl_src, op_src=op_src)
    print(builder._dsl_src)

    builder.run(device_id=device_id)
    print("run: success")

    output_ref = torch.matmul(a, b.T)
    torch.testing.assert_close(output_ref, output, atol=0, rtol=0)
    print(f"[PASS] lmhead precision check passed ({M}x{K}) @ ({K}x{N})")

if __name__ == "__main__":
    main()
