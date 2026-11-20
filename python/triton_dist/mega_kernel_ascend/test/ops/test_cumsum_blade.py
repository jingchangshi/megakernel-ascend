# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_cumsum_blade
# CONDITION: ASCEND

import os
import struct
import torch
from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


ROWS, COLS = 3, 67
BLOCK_N = 32
BLOCK_M = 32
TILE_ROWS, TILECNT = 1, ROWS


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Validate both integer specializations and the row-tiling ABI."""
    if op_src is None:
        op_src = src
    assert "cumsum_compute(ios, args, tileid, tilecnt" in op_src
    assert "DTYPE=tl.int32" in op_src
    assert "DTYPE=tl.int64" in op_src
    assert "if dispatch_type == 1:" in src

    for resolved in builder.tiling_table().values():
        assert resolved.inner_block == {
            "BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N}
        assert resolved.tile_geometry == {"TILE_ROWS": TILE_ROWS}
        assert resolved.tilecnt == TILECNT
        assert struct.unpack("<3i", resolved.packed_args) == (
            ROWS, COLS, TILE_ROWS)


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)
    shape = (ROWS, COLS)
    cases = []
    for dtype in (torch.int32, torch.int64):
        input = torch.randint(-3, 4, shape, dtype=dtype, device="npu")
        output = torch.empty(shape, dtype=dtype, device="npu")
        cases.append((input, output))

    builder = ModelBuilder()
    for input, output in cases:
        builder.make_cumsum(input, output, dim=-1)
    _, op_src = compile_exported(builder)
    check_codegen(builder, builder._dsl_src, op_src=op_src)
    builder.run(device_id=device_id)
    for input, output in cases:
        # Keep the reference dtype explicit: torch.cumsum otherwise promotes
        # integer inputs and makes the precision check compare different types.
        expected = torch.cumsum(input, dim=-1, dtype=input.dtype)
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
    print(f"[PASS] cumsum precision check passed ({shape}, int32/int64)")


if __name__ == "__main__":
    main()
