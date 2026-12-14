# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_concat_d_blade_auto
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


ROWS, X1_COLS, X2_COLS = 53, 2051, 3073
HARDWARE = "950"


def make_builder() -> ModelBuilder:
    """Create a deterministic analytical auto-tiling builder."""
    return ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned(HARDWARE),
    )


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Verify ConcatD codegen and its auto-selected row geometry."""
    if op_src is None:
        op_src = src
    assert "concat_d_compute(ios, args, tileid, tilecnt" in op_src
    assert "N1=" not in op_src
    resolved = builder.tiling_table()[0]
    tile_rows = resolved.tile_geometry["TILE_ROWS"]
    assert resolved.inner_block == {"BLOCK_M": 8, "BLOCK_N": 2048}
    assert tile_rows == cdiv(ROWS, 24)
    assert resolved.tilecnt == cdiv(ROWS, tile_rows)
    assert struct.unpack("<4i", resolved.packed_args) == (
        ROWS, X1_COLS, X2_COLS, tile_rows)
    decision = builder.tiling_report()[0]
    assert decision.origin == "provisional"
    assert decision.candidate_count == 1
    assert decision.hardware_source == "pinned"


def main() -> None:
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    x1 = torch.randn(ROWS, X1_COLS, dtype=torch.bfloat16, device="npu")
    x2 = torch.randn(ROWS, X2_COLS, dtype=torch.bfloat16, device="npu")
    output = torch.empty(
        ROWS, X1_COLS + X2_COLS, dtype=torch.bfloat16, device="npu")

    builder = make_builder()
    builder.make_concat_d(x1, x2, output)
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)
    builder.run(device_id=device_id)
    builder.finalize()

    torch.testing.assert_close(output, torch.cat((x1, x2), dim=1), atol=0, rtol=0)
    print(f"[PASS] concat_d auto-tiling precision check passed ({ROWS} rows)")


if __name__ == "__main__":
    main()
