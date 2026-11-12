# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_abs_blade_auto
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


ROWS, COLS = 53, 257
HARDWARE = "950"


def make_builder() -> ModelBuilder:
    """Create a deterministic analytical auto-tiling builder."""
    return ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned(HARDWARE),
    )


def check_codegen(builder: ModelBuilder, src: str) -> None:
    """Verify both dtype branches were selected through auto tiling."""
    assert "abs_compute(ios, args, tileid, tilecnt" in src
    assert "DTYPE=tl.int32" in src
    assert "DTYPE=tl.float32" in src
    for op_id, resolved in builder.tiling_table().items():
        tile_rows = resolved.tile_geometry["TILE_ROWS"]
        assert resolved.inner_block == {"BLOCK_M": 32, "BLOCK_N": 256}
        assert 0 < tile_rows <= ROWS
        assert resolved.tilecnt == cdiv(ROWS, tile_rows)
        assert struct.unpack("<3i", resolved.packed_args) == (
            ROWS, COLS, tile_rows)
        decision = builder.tiling_report()[op_id]
        assert decision.origin == "provisional"
        assert decision.candidate_count > 1
        assert decision.hardware_source == "pinned"


def main() -> None:
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    values = torch.arange(
        ROWS * COLS, dtype=torch.int32, device="npu").reshape(ROWS, COLS)
    values = torch.where(values % 2 == 0, values, -values)
    inputs = [
        values.to(dtype=dtype)
        for dtype in (torch.int32, torch.float32)
    ]
    outputs = [torch.empty_like(value) for value in inputs]

    builder = make_builder()
    for input_tensor, output in zip(inputs, outputs):
        builder.make_abs(input_tensor, output)
    _, op_src = compile_exported(builder)
    check_codegen(builder, op_src)
    builder.run(device_id=device_id)
    builder.finalize()

    for input_tensor, output in zip(inputs, outputs):
        torch.testing.assert_close(output, torch.abs(input_tensor), atol=0, rtol=0)
    print(f"[PASS] abs auto-tiling precision check passed ({ROWS}x{COLS})")


if __name__ == "__main__":
    main()
