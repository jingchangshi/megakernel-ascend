# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel: make_zeros_like -> codegen (op_id if/elif -> zeros_like_compute)
# -> run -> torch.zeros_like reference.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_zeros_like_blade

import os
import struct

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


M, N = 53, 5121
# Pinned rather than left to the plugin baseline, so the assertions below check
# the contract instead of today's default-geometry policy. 53 rows is not a
# multiple of 8, so the last row tile stays partial, and 5121 columns leave a
# one-element tail in the final compiled column block.
TILE_ROWS = 8
TILECNT = cdiv(M, TILE_ROWS)


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Assert the generated source and packed-args ABI, which need no device."""
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    block_m = resolved.inner_block["BLOCK_M"]
    block_n = resolved.inner_block["BLOCK_N"]

    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    # Derived from the resolved selection: codegen must inject what was chosen.
    assert (
        f"zeros_like_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={block_m}, BLOCK_N={block_n}, DTYPE=tl.int32)"
    ) in op_src
    assert "if dispatch_type == 0:" in src

    assert frozenset(resolved.inner_block) == {"BLOCK_M", "BLOCK_N"}
    assert resolved.tile_geometry == {"TILE_ROWS": TILE_ROWS}
    assert resolved.tilecnt == TILECNT
    # The pinned geometry must cover every row and leave a partial last tile.
    assert (resolved.tilecnt - 1) * TILE_ROWS < M
    assert struct.unpack("<3i", resolved.packed_args) == (M, N, TILE_ROWS)


def test_cpu_output_rejected():
    """Reject host output before registering an NPU kernel or needing a device."""
    input = torch.ones((2, 3), dtype=torch.int32, device="cpu")
    output = torch.ones_like(input)
    try:
        ModelBuilder.make_zeros_like(None, input, output)
    except AssertionError as error:
        assert "zeros_like output must be on an NPU" in str(error)
    else:
        raise AssertionError("CPU output was accepted by zeros_like")
    torch.testing.assert_close(output, torch.ones_like(output))


def main():
    test_cpu_output_rejected()
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    input = torch.randint(-1000, 1000, (M, N), dtype=torch.int32, device="npu")
    input_ref = input.clone()
    # Pre-fill the output so a kernel that writes nothing fails the check.
    output = torch.randint(-1000, 1000, (M, N), dtype=torch.int32, device="npu")

    builder = ModelBuilder()
    builder.make_zeros_like(input, output, TILE_ROWS=TILE_ROWS)
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)

    print(f"[OK] megakernel zeros_like codegen registered zeros_like_compute "
          f"({M}x{N}, int32, TILE_ROWS={TILE_ROWS} -> {TILECNT} tiles)")

    builder.run(device_id=device_id)
    builder.finalize()

    torch.testing.assert_close(output, torch.zeros_like(input_ref), atol=0, rtol=0)
    # The Ascend C kernel never reads or writes x; make sure this one does not either.
    torch.testing.assert_close(input, input_ref, atol=0, rtol=0)
    print(f"[PASS] zeros_like precision check passed ({M}x{N}, int32)")


if __name__ == "__main__":
    main()
