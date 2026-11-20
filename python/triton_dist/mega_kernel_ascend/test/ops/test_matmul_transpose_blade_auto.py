# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel: make_matmul_transpose -> auto tiling -> codegen.
#
# Counterpart of test_matmul_transpose_blade.py using searched tiling instead
# of the plugin baseline.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_matmul_transpose_blade_auto

import os

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)
from triton_dist.mega_kernel_ascend.test.ops.test_matmul_transpose_blade import reference


# Pinned so the device-free build path is deterministic.
HARDWARE = "950"

# A prefill-sized M, unlike the decode-sized M the fixed test uses. The plugin
# drops row windows the shape cannot fill, so a small M leaves one legal
# geometry and there is nothing for the search to choose between; 300 rows keep
# several windows legal while still ending in a partial tile. N stays at one
# value head dim, the width the GLM projection really has.
M, BATCH, K, N = 300, 8, 512, 128


def make_builder() -> ModelBuilder:
    """Auto tiling against a fixed profile, shared by both halves of the file."""
    return ModelBuilder(tiling_options=TilingOptions(prune=True),
                        hardware=HardwareProfile.pinned(HARDWARE))


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Assert generated source and resolved tiling without a device."""
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    block_m = resolved.inner_block["BLOCK_SIZE_M"]
    block_n = resolved.inner_block["BLOCK_SIZE_N"]
    block_k = resolved.inner_block["BLOCK_SIZE_K"]
    tile_m = resolved.tile_geometry["TILE_M"]
    tile_n = resolved.tile_geometry["TILE_N"]

    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "matmul_transpose_compute(ios, args, tileid, tilecnt," in op_src
    assert "if dispatch_type == 0:" in src

    # Codegen must inject what the search resolved, whatever it picked.
    assert f"BLOCK_SIZE_M={block_m}" in op_src
    assert f"BLOCK_SIZE_N={block_n}" in op_src
    assert f"BLOCK_SIZE_K={block_k}" in op_src

    # Contract invariants rather than one recorded winner: the inner blocks are
    # compiled, so they must be powers of two and divide the outer window.
    assert all(value > 0 and value & (value - 1) == 0
               for value in (block_m, block_n, block_k))
    assert tile_m % block_m == 0 and tile_n % block_n == 0

    # Every (batch, row, column) block must belong to exactly one tile.
    assert resolved.tilecnt == BATCH * cdiv(M, tile_m) * cdiv(N, tile_n)
    assert (cdiv(M, tile_m) - 1) * tile_m < M
    assert (cdiv(N, tile_n) - 1) * tile_n < N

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

    a = torch.randn(M, BATCH, K, dtype=torch.bfloat16, device="npu")
    b = torch.randn(BATCH, K, N, dtype=torch.bfloat16, device="npu")
    out = torch.empty(M, BATCH, N, dtype=torch.bfloat16, device="npu")

    builder = make_builder()
    builder.make_matmul_transpose(a, b, out)
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)

    resolved = builder.tiling_table()[0]
    print(f"[OK] megakernel matmul_transpose auto tiling chose "
          f"TILE_M={resolved.tile_geometry['TILE_M']} "
          f"TILE_N={resolved.tile_geometry['TILE_N']} -> "
          f"{resolved.tilecnt} tiles")

    builder.run(device_id=device_id)
    builder.finalize()

    torch.testing.assert_close(
        out.float(), reference(a, b), atol=2e-2, rtol=2e-2)
    print("[OK] megakernel matmul_transpose auto tiling numerical check passed")


if __name__ == "__main__":
    main()
