# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Analytical auto-tiling smoke for scalar equality (aclnnGeScalar "=="
# branch). Runs the same op as test_equal_blade_1d.py but with
# TilingOptions(prune=True): the equal.1d candidate space (baseline block
# width and its 2x/4x coarsenings) is ordered by the cost model instead of
# being pinned by the caller. Invariants are asserted from resolved values,
# never from a hard-coded winner.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_equal_blade_1d_auto
# CONDITION: ASCEND

import struct

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)


N = 769  # prime-sized tail shape: exercises ragged block and chunk tails
SCALAR = 3
HARDWARE = "950"


def make_builder() -> ModelBuilder:
    """Create a deterministic analytical auto-tiling builder."""
    return ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned(HARDWARE),
    )


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Validate codegen and per-op auto decisions against resolved values."""
    if op_src is None:
        op_src = src
    assert "equal_scalar_1d_compute(ios, args, tileid, tilecnt" in op_src
    assert "BLOCK_N=256" in op_src
    assert "SCALAR=" not in op_src  # scalar rides the args data path
    resolved = builder.tiling_table()[0]
    block_size = resolved.tile_geometry["BLOCK_SIZE"]
    assert block_size > 0 and N % block_size != 0  # tail shape stays ragged
    assert resolved.inner_block == {"BLOCK_N": 256}
    tiles = cdiv(N, block_size)
    assert resolved.tilecnt == tiles
    assert struct.unpack("<q3i", resolved.packed_args) == (SCALAR, N, block_size, tiles)
    decision = builder.tiling_report()[0]
    assert decision.origin == "provisional"
    assert decision.candidate_count > 1
    assert decision.hardware_source == "pinned"


def main() -> None:
    device_id = 0
    torch.npu.set_device(device_id)

    x = torch.arange(N, dtype=torch.int32, device="npu")
    out = torch.zeros(N, dtype=torch.int8, device="npu")
    builder = make_builder()
    builder.make_equal_scalar_1d(x, out, scalar_value=SCALAR)
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)
    builder.run(device_id=device_id)
    builder.finalize()

    ref = (x.cpu() == SCALAR).to(torch.int8)
    torch.testing.assert_close(ref, out.cpu(), atol=0, rtol=0)
    print(f"[PASS] equal auto-tiling precision check passed (N={N}, "
          f"BLOCK_SIZE={builder.tiling_table()[0].tile_geometry['BLOCK_SIZE']})")


if __name__ == "__main__":
    main()
