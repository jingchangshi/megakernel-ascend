# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel: make_zeros_like -> auto tiling -> codegen -> run.
#
# Counterpart of test_zeros_like_blade.py using searched tiling instead of
# defaults.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_zeros_like_blade_auto

import os

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)
from triton_dist.mega_kernel_ascend.test.ops.test_zeros_like_blade import M, N


# Pinned so the device-free build path is deterministic.
HARDWARE = "950"


def make_builder() -> ModelBuilder:
    """Auto tiling against a fixed profile, shared by both halves of the file."""
    return ModelBuilder(tiling_options=TilingOptions(prune=True),
                        hardware=HardwareProfile.pinned(HARDWARE))


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Assert generated source and resolved tiling without a device."""
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    tile_rows = resolved.tile_geometry["TILE_ROWS"]

    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert (
        "zeros_like_compute(ios, args, tileid, tilecnt, BLOCK_M=32, BLOCK_N=256, DTYPE=tl.int32)"
        in op_src
    )
    assert "if dispatch_type == 0:" in src

    # Searching may move the geometry, but never the compiled InnerBlock.
    assert resolved.inner_block == {"BLOCK_M": 32, "BLOCK_N": 256}

    # Every row must belong to a tile, including the tail.
    assert 0 < tile_rows <= M
    assert resolved.tilecnt == cdiv(M, tile_rows)
    assert (resolved.tilecnt - 1) * tile_rows < M

    # More than one candidate proves the search path was exercised.
    decision = builder.tiling_report()[0]
    assert decision.origin == "provisional", decision.origin
    assert decision.candidate_count > 1, decision.candidate_count
    assert decision.rationale
    assert decision.hardware_source == "pinned", decision.hardware_source


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    input = torch.randint(-1000, 1000, (M, N), dtype=torch.int32, device="npu")
    input_ref = input.clone()
    # Pre-fill the output so a kernel that writes nothing fails the check.
    output = torch.randint(-1000, 1000, (M, N), dtype=torch.int32, device="npu")

    builder = make_builder()
    builder.make_zeros_like(input, output)
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)

    resolved = builder.tiling_table()[0]
    print(f"[OK] megakernel zeros_like auto tiling chose "
          f"TILE_ROWS={resolved.tile_geometry['TILE_ROWS']} -> "
          f"{resolved.tilecnt} tiles ({M}x{N}, int32)")

    builder.run(device_id=device_id)
    builder.finalize()

    torch.testing.assert_close(output, torch.zeros_like(input_ref), atol=0, rtol=0)
    # The Ascend C kernel never reads or writes x; make sure this one does not either.
    torch.testing.assert_close(input, input_ref, atol=0, rtol=0)
    print("[OK] megakernel zeros_like auto tiling numerical check passed")


if __name__ == "__main__":
    main()
