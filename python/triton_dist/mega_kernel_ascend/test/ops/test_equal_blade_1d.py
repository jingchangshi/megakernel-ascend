# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke for scalar equality (aclnnGeScalar "==" branch):
# y[i] = (x[i] == scalar_value) ? 1 : 0. Input x is INT32/INT64; output y is INT8
# with the same shape as x, holding a 0/1 mask (one byte per element). The
# scalar rides the runtime args data path packed by the equal.1d tiling
# spec (scalarValue, numElement, blockSize, numCore); only BLOCK_N stays
# compile-time.
#
# HardwareProfile.pinned("950") fixes intended_block_dim at the profile's
# aic_count (28); the equal.1d spec derives its maxCore from that profile,
# so full-core and ragged shapes need no reshape and no hardcoded N (flat
# [N] tensors dispatch directly).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_equal_blade_1d
# CONDITION: ASCEND

import struct

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile


BLOCK_N = 256
HARDWARE = "950"


def make_builder() -> ModelBuilder:
    """Builder pinned to the 950 profile: intended_block_dim follows the
    profile's aic_count, so run() needs no block_dim."""
    return ModelBuilder(hardware=HardwareProfile.pinned(HARDWARE))


def reference_split(n: int, max_core: int) -> tuple[int, int]:
    """numCore = min(N, maxCore), blockSize = ceil(N / numCore); the tile
    count is ceil(N / blockSize)."""
    num_core = min(n, max_core) or 1
    block = (n + num_core - 1) // num_core
    return (n + block - 1) // block, block


def check_codegen(
    builder: ModelBuilder,
    src: str,
    scalar: int,
    n: int,
    tiles: int,
    block: int,
    dtype=torch.int32,
    *,
    op_src=None,
) -> None:
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    assert (
        f"equal_scalar_1d_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_N={BLOCK_N}, DTYPE=tl.{str(dtype).removeprefix('torch.')})"
    ) in op_src
    assert resolved.inner_block == {"BLOCK_N": BLOCK_N}
    assert resolved.tile_geometry == {"BLOCK_SIZE": block}
    assert resolved.tilecnt == tiles
    assert struct.unpack("<q3i", resolved.packed_args) == (scalar, n, block, tiles)


def check_result(x: torch.Tensor, out: torch.Tensor, scalar: int) -> None:
    # y must be INT8 (0/1 mask) with the same shape as the input.
    assert out.shape == x.shape
    assert out.dtype == torch.int8
    # Host-side comparison: .cpu() syncs the device and surfaces any kernel
    # fault at this exact call; the golden never touches another NPU op.
    ref = (x.cpu() == scalar).to(torch.int8)
    # mask comparison: no tolerance allowed
    torch.testing.assert_close(ref, out.cpu(), atol=0, rtol=0)


def run_single(x: torch.Tensor, scalar: int,
               tiles: int, block: int) -> torch.Tensor:
    """One op, one builder: compile, codegen/tiling checks, run, finalize."""
    out = torch.zeros(x.shape, dtype=torch.int8, device="npu")
    builder = make_builder()
    builder.make_equal_scalar_1d(x, out, scalar_value=scalar)
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, scalar, x.numel(), tiles, block, x.dtype, op_src=op_src)
    builder.run(device_id=0)
    builder.finalize()
    return out


def main() -> None:
    device_id = 0
    torch.npu.set_device(device_id)
    cores = HardwareProfile.pinned(HARDWARE).aic_count

    # Case 1: N=16, x[i]=i (0..15), scalar=3 -> only i==3 is True (equal
    # branch), all others False (not-equal branch). numCore=16, blockSize=1.
    tiles, block = reference_split(16, cores)
    x1 = torch.arange(16, dtype=torch.int32, device="npu")
    out1 = run_single(x1, 3, tiles, block)
    check_result(x1, out1, 3)
    assert int(out1.sum().item()) == 1
    assert out1[3].item() == 1
    print(f"[PASS] equal scalar N=16: only i==3 is True "
          f"({tiles} tiles on {cores} cores)")

    # Case 2: full-core split -- N = 2 * aic_count (950: 56) so every core
    # owns a contiguous 2-element block; tilecnt == cores saturates the die.
    tiles, block = reference_split(2 * cores, cores)
    x2 = torch.arange(2 * cores, dtype=torch.int32, device="npu")
    out2 = run_single(x2, 3, tiles, block)
    check_result(x2, out2, 3)
    assert int(out2.sum().item()) == 1
    assert out2[3].item() == 1
    print(f"[PASS] equal scalar N={2 * cores}: {tiles} cores x contiguous "
          f"{block}-element blocks")

    # Case 3: ragged tail -- N=48 does not divide the core count: 24 tiles
    # of 2 contiguous elements.
    tiles, block = reference_split(48, cores)
    x3 = torch.arange(48, dtype=torch.int32, device="npu")
    out3 = run_single(x3, 3, tiles, block)
    check_result(x3, out3, 3)
    assert int(out3.sum().item()) == 1
    print(f"[PASS] equal scalar ragged N=48: {tiles} contiguous "
          f"{block}-element tiles")

    # Case 4: negative scalar -- int32 args carry the two's-complement bit
    # pattern, so a negative scalar compares correctly against signed input.
    tiles, block = reference_split(48, cores)
    x4 = torch.arange(-8, 40, dtype=torch.int32, device="npu")
    out4 = run_single(x4, -3, tiles, block)
    check_result(x4, out4, -3)
    assert int(out4.sum().item()) == 1
    print("[PASS] equal scalar negative scalar=-3 over N=48")

    # Same low word, different high word: a truncated INT32 load or scalar
    # must fail. Include signed limits and a ragged vector/tile tail.
    values = [3, 2**40 + 3, -(2**40) + 3, -(2**63), 2**63 - 1] * 155
    x5 = torch.tensor(values, dtype=torch.int64, device="npu")
    tiles, block = reference_split(len(values), cores)
    for scalar in (3, 2**40 + 3, -(2**40) + 3, -(2**63), 2**63 - 1):
        out5 = run_single(x5, scalar, tiles, block)
        check_result(x5, out5, scalar)
    print("[PASS] equal INT64 high words, signed limits and ragged tails")


if __name__ == "__main__":
    main()
