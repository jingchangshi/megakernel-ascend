# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke: make_add -> codegen (op_id if/elif -> add_compute).
# Tensors are auto-declared by ModelBuilder; no declare_tensor needed.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_add_blade

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


M, N = 128, 256
# Default row geometry distributes M across the compatibility launch width.
TILE_ROWS, TILECNT = 6, 22


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Assert the generated source, which needs no device.

    Kept separate from the NPU numerical check so device-free callers can
    validate generated source and the packed-args ABI.
    """
    if op_src is None:
        op_src = src
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "add_compute(ios, args, tileid, tilecnt, BLOCK_M=32, BLOCK_N=256)" in op_src
    assert "if dispatch_type == 0:" in src
    resolved = builder.tiling_table()[0]
    assert resolved.inner_block == {"BLOCK_M": 32, "BLOCK_N": 256}
    assert resolved.tile_geometry == {"TILE_ROWS": TILE_ROWS}
    assert resolved.tilecnt == TILECNT
    assert struct.unpack("<3i", resolved.packed_args) == (M, N, TILE_ROWS)


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    lhs = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    rhs = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    out = torch.empty(M, N, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_add(lhs, rhs, out)
    _, op_src = compile_exported(builder)
    check_codegen(builder, builder._dsl_src, op_src=op_src)

    print(f"[OK] megakernel add codegen registered add_compute ({M}x{N}, bf16)")
    print(builder._dsl_src)

    builder.run(device_id=device_id)

    add_out_ref = lhs + rhs
    torch.testing.assert_close(add_out_ref, out, atol=0, rtol=0)
    print(f"[PASS] add precision check passed ({M}x{N}, bf16)")


if __name__ == "__main__":
    main()
