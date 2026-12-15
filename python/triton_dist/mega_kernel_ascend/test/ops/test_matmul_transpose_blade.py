# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke: make_matmul_transpose -> static tiling -> codegen.
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_matmul_transpose_blade

import os
import struct

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


# GLM value projection shape family: M tokens, BATCH heads, K latent, N value
# head dim. M is deliberately not a multiple of TILE_M so the last row tile is
# partial, and N is smaller than one compiled column block.
M, BATCH, K, N = 37, 8, 512, 128
BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K = 64, 256, 64
TILE_M, TILE_N = 128, 256
TILECNT = BATCH * cdiv(M, TILE_M) * cdiv(N, TILE_N)


def reference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute the interleaved batched matmul with plain torch ops.

    ``a`` is [M, BATCH, K] so moving the batch axis to the front yields the
    per-head matrices ``bmm`` expects; the result moves back to [M, BATCH, N].
    """
    return torch.bmm(a.transpose(0, 1).float(), b.float()).transpose(0, 1)


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Assert generated source and the packed-args ABI, which need no device."""
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "matmul_transpose_compute(ios, args, tileid, tilecnt," in op_src
    assert f"BLOCK_SIZE_M={BLOCK_SIZE_M}" in op_src
    assert f"BLOCK_SIZE_N={BLOCK_SIZE_N}" in op_src
    assert f"BLOCK_SIZE_K={BLOCK_SIZE_K}" in op_src
    assert "if dispatch_type == 0:" in src
    assert "WORKERS=0" in op_src  # A partial M panel must not prefetch across jobs.
    assert resolved.inner_block == {
        "BLOCK_SIZE_M": BLOCK_SIZE_M,
        "BLOCK_SIZE_N": BLOCK_SIZE_N,
        "BLOCK_SIZE_K": BLOCK_SIZE_K,
    }
    assert resolved.tile_geometry == {"TILE_M": TILE_M, "TILE_N": TILE_N}
    assert resolved.tilecnt == TILECNT
    # Field order here is the order matmul_transpose_compute reads args.
    assert struct.unpack("<8i", resolved.packed_args) == (
        M, N, K, BATCH, TILE_M, TILE_N, cdiv(M, TILE_M), cdiv(N, TILE_N))


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    a = torch.randn(M, BATCH, K, dtype=torch.bfloat16, device="npu")
    b = torch.randn(BATCH, K, N, dtype=torch.bfloat16, device="npu")
    out = torch.empty(M, BATCH, N, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_matmul_transpose(a, b, out)
    # Two jobs share each worker. The second M panel and final K panel are partial.
    x = torch.randn(97, BATCH, 640, dtype=torch.bfloat16, device="npu")
    w = torch.randn(BATCH, 640, N, dtype=torch.bfloat16, device="npu")
    tail = torch.empty(97, BATCH, N, dtype=torch.bfloat16, device="npu")
    op_id = builder.make_matmul_transpose(x, w, tail)
    assert builder.tiling_table()[op_id].tilecnt == BATCH
    # Nine independent jobs on six workers. Only three have a second weight panel to prefetch.
    u = torch.randn(157, 3, 512, dtype=torch.bfloat16, device="npu")
    v = torch.randn(3, 512, 256, dtype=torch.bfloat16, device="npu")
    uneven = torch.empty(157, 3, 256, dtype=torch.bfloat16, device="npu")
    op_id = builder.make_matmul_transpose(u, v, uneven)
    assert builder.tiling_table()[op_id].tilecnt == 6
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)

    print(f"[OK] megakernel matmul_transpose codegen registered "
          f"matmul_transpose_compute ({M}x{BATCH}x{K} @ {BATCH}x{K}x{N}, bf16)")

    builder.run(device_id=device_id)

    # bf16 multiply-accumulate over K=512 needs a tolerance; the reference
    # accumulates in fp32 exactly as the kernel does.
    torch.testing.assert_close(
        out.float(), reference(a, b), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(tail.float(), reference(x, w), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(uneven.float(), reference(u, v), atol=2e-2, rtol=2e-2)
    print(f"[PASS] matmul_transpose precision check passed "
          f"({M}x{BATCH}x{K} @ {BATCH}x{K}x{N}, bf16)")


if __name__ == "__main__":
    main()
