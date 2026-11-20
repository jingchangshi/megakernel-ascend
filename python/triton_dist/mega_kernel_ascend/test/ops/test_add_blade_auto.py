# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke: make_add -> auto tiling -> codegen.
#
# Counterpart of test_add_blade.py using searched tiling instead of defaults.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_add_blade_auto

import os

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)
from triton_dist.mega_kernel_ascend.test.ops.test_add_blade import M, N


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
    assert "add_compute(ios, args, tileid, tilecnt, BLOCK_M=32, BLOCK_N=256)" in op_src
    assert "if dispatch_type == 0:" in src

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

    lhs = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    rhs = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    out = torch.empty(M, N, dtype=torch.bfloat16, device="npu")

    builder = make_builder()
    builder.make_add(lhs, rhs, out)
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)

    resolved = builder.tiling_table()[0]
    print(f"[OK] megakernel add auto tiling chose "
          f"TILE_ROWS={resolved.tile_geometry['TILE_ROWS']} -> "
          f"{resolved.tilecnt} tiles ({M}x{N}, bf16)")
    print(src)

    builder.run(device_id=device_id)
    builder.finalize()


    torch.testing.assert_close(lhs + rhs, out, atol=0, rtol=0)
    print("[OK] megakernel add auto tiling numerical check passed")



if __name__ == "__main__":
    main()
