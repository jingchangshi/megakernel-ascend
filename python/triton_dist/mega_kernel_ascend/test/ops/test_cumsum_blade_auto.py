# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_cumsum_blade_auto
# CONDITION: ASCEND

import os
import struct

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)


ROWS, COLS = 53, 67
HARDWARE = "950"


def make_builder() -> ModelBuilder:
    return ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned(HARDWARE),
    )


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    if op_src is None:
        op_src = src
    assert "cumsum_compute(ios, args, tileid, tilecnt" in op_src
    resolved = builder.tiling_table()[0]
    tile_rows = resolved.tile_geometry["TILE_ROWS"]
    assert resolved.inner_block == {"BLOCK_M": 32, "BLOCK_N": 32}
    assert 0 < tile_rows <= ROWS
    assert resolved.tilecnt == cdiv(ROWS, tile_rows)
    assert struct.unpack("<3i", resolved.packed_args) == (
        ROWS, COLS, tile_rows)
    decision = builder.tiling_report()[0]
    assert decision.origin == "provisional"
    assert decision.candidate_count > 1
    assert decision.hardware_source == "pinned"


def main() -> None:
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    input_tensor = torch.randint(
        -3, 4, (ROWS, COLS), dtype=torch.int32, device="npu")
    output = torch.empty(ROWS, COLS, dtype=torch.int32, device="npu")

    builder = make_builder()
    builder.make_cumsum(input_tensor, output, dim=-1)
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)
    builder.run(device_id=device_id)
    builder.finalize()

    expected = torch.cumsum(input_tensor, dim=-1, dtype=input_tensor.dtype)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)


if __name__ == "__main__":
    main()
