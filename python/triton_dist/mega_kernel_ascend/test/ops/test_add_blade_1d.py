# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke for add tiled over the last dimension.

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


M, N = 128, 768
BLOCK_N, TILE_N = 256, 512


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    assert f"add_1d_compute(ios, args, tileid, tilecnt, BLOCK_N={BLOCK_N})" in op_src
    assert resolved.inner_block == {"BLOCK_N": BLOCK_N}
    assert resolved.tile_geometry == {"TILE_N": TILE_N}
    assert resolved.tilecnt == M * ((N + TILE_N - 1) // TILE_N)
    assert struct.unpack("<2i", resolved.packed_args) == (N, TILE_N)


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    lhs = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    rhs = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    out = torch.empty(M, N, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_add_1d(lhs, rhs, out, TILE_N=TILE_N)
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)

    builder.run(device_id=device_id)
    builder.finalize()
    torch.testing.assert_close(lhs + rhs, out, atol=0, rtol=0)
    print(f"[PASS] add 1-D precision check passed ({M}x{N}, bf16)")


if __name__ == "__main__":
    main()
