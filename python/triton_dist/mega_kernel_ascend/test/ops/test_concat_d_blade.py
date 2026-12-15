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
    """Validate contiguous single rows, strided windows and partial tiles."""
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    builder = ModelBuilder()
    cases = []
    for rows, n1, n2, tile_rows, tiles in (
        (9, 6144, 6144, 1, 9),
        (1, 6144, 6144, 1, 1),
        (8, 6144, 6144, 1, 8),
        (120, 6144, 6144, 5, 24),
        (25, 4097, 2050, 2, 13),
        (1, 16384, 16384, 1, 1),
        (1, 16385, 2047, 1, 1),
        (2, 17, 16385, 1, 2),
        (53, 2051, 3073, 3, 18),
        (1, 4103, 17, 1, 1),
        (2, 31, 4096, 1, 2),
        (211, 33, 2051, 9, 24),
    ):
        x1 = torch.randn(rows, n1, dtype=torch.bfloat16, device="npu")
        x2 = torch.randn(rows, n2, dtype=torch.bfloat16, device="npu")
        output = torch.empty(rows, n1 + n2, dtype=torch.bfloat16, device="npu")
        op_id = builder.make_concat_d(x1, x2, output)
        resolved = builder.tiling_table()[op_id]
        assert resolved.tilecnt == tiles
        assert resolved.tile_geometry["TILE_ROWS"] == tile_rows
        assert struct.unpack("<4i", resolved.packed_args) == (rows, n1, n2, tile_rows)
        cases.append((x1, x2, output))

    _, op_src = compile_exported(builder)
    assert "concat_d_compute(ios, args, tileid, tilecnt" in op_src
    assert "if dispatch_type == 0:" in builder._dsl_src
    assert "N1=" not in op_src

    builder.run(device_id=device_id)
    for x1, x2, output in cases:
        torch.testing.assert_close(output, torch.cat((x1, x2), dim=1), atol=0, rtol=0)
        print(f"[PASS] concat_d rows={x1.shape[0]} widths={x1.shape[1]}+{x2.shape[1]}")
    builder.finalize()


if __name__ == "__main__":
    main()
