# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel test: make_concat_d -> run -> torch.cat reference.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_concat_d_blade
# CONDITION: ASCEND

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def main() -> None:
    """Validate multi-chunk columns and a partial final row tile."""
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    rows, x1_cols, x2_cols = 53, 2051, 3073
    x1 = torch.randn(rows, x1_cols, dtype=torch.bfloat16, device="npu")
    x2 = torch.randn(rows, x2_cols, dtype=torch.bfloat16, device="npu")
    output = torch.empty(rows, x1_cols + x2_cols,
                         dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_concat_d(x1, x2, output)
    _, op_src = compile_exported(builder)
    assert "concat_d_compute(ios, args, tileid, tilecnt" in op_src
    assert "if dispatch_type == 0:" in builder._dsl_src
    assert "N1=" not in op_src
    resolved = builder.tiling_table()[0]
    tile_rows = resolved.tile_geometry["TILE_ROWS"]
    assert struct.unpack("<4i", resolved.packed_args) == (
        rows, x1_cols, x2_cols, tile_rows)

    builder.run(device_id=device_id)
    expected = torch.cat((x1, x2), dim=1)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    print(f"[PASS] concat_d precision check passed ({rows}x{x1_cols} + {rows}x{x2_cols})")


if __name__ == "__main__":
    main()
