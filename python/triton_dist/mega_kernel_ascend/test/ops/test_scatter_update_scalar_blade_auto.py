# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_scatter_update_scalar_blade_auto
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


M, N = 53, 257
INDEX = -1
HARDWARE = "950"


def make_builder() -> ModelBuilder:
    """Create a deterministic analytical auto-tiling builder."""
    return ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned(HARDWARE),
    )


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Validate generated code and the selected provisional tiling."""
    if op_src is None:
        op_src = src
    assert "scatter_update_scalar_compute(ios, args, tileid, tilecnt" in op_src
    assert "DTYPE=tl.bfloat16" in op_src
    resolved = builder.tiling_table()[0]
    tile_rows = resolved.tile_geometry["TILE_ROWS"]
    assert resolved.inner_block == {"BLOCK_M": 32, "BLOCK_N": 256}
    assert 0 < tile_rows <= M
    assert resolved.tilecnt == cdiv(M, tile_rows)
    assert struct.unpack("<4i", resolved.packed_args) == (
        INDEX,
        M,
        N,
        tile_rows,
    )

    decision = builder.tiling_report()[0]
    assert decision.origin == "provisional"
    assert decision.candidate_count > 1
    assert decision.hardware_source == "pinned"


def main() -> None:
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    data = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    updates = torch.randn(1, N, dtype=torch.bfloat16, device="npu")
    output = torch.full_like(data, float("nan"))
    expected = data.clone()
    expected[INDEX, :] = updates[0, :]

    builder = make_builder()
    builder.make_scatter_update_scalar(data, updates, output, index=INDEX)
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)
    builder.run(device_id=device_id)

    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    builder.finalize()
    print(
        f"[PASS] scatter_update_scalar auto-tiling precision check passed "
        f"({M}x{N}, bf16, index={INDEX})"
    )


if __name__ == "__main__":
    main()
