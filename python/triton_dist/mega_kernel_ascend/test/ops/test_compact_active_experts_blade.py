# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke: make_compact_active_experts -> static tiling -> codegen.
# Tensors are auto-declared by ModelBuilder; no declare_tensor needed.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_compact_active_experts_blade
# CONDITION: ASCEND

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


N = 259  # Multi-block input with a partial final scan block.
BLOCK_N, TILECNT = 128, 1
CASE_SIZES = (N, 0, 1, BLOCK_N)
SENTINEL = -12345


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Assert the static compaction ABI and dtype specializations without an NPU."""
    if op_src is None:
        op_src = src
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    table = builder.tiling_table()
    assert len(table) == 2 * len(CASE_SIZES)
    for dtype_index, dtype_name in enumerate(("int32", "int64")):
        assert (
            f"compact_active_experts_compute(ios, args, tileid, tilecnt, "
            f"BLOCK_N={BLOCK_N}, DTYPE=tl.{dtype_name})"
        ) in op_src
        for case_index, n in enumerate(CASE_SIZES):
            op_id = dtype_index * len(CASE_SIZES) + case_index
            resolved = table[op_id]
            assert resolved.inner_block == {"BLOCK_N": BLOCK_N}
            assert resolved.tile_geometry == {}
            assert resolved.tilecnt == TILECNT
            assert struct.unpack("<i", resolved.packed_args) == (n,)


def make_cases():
    """Allocate int32/int64 inputs for tails, empty input, and block boundaries."""
    cases = []
    for dtype in (torch.int32, torch.int64):
        for n in CASE_SIZES:
            counts = torch.zeros(n, dtype=dtype, device="npu")
            output = torch.full((n + 1,), SENTINEL, dtype=torch.int32, device="npu")
            cases.append((counts, output))
    return cases


def check_numerics(builder: ModelBuilder, cases, device_id: int) -> None:
    """Compare repeated graph runs with torch, including the untouched suffix."""
    for pattern in ("none", "all", "mixed", "empty_middle", "last_only"):
        print(f"[RUN] compact_active_experts: preparing pattern={pattern}", flush=True)
        references = []
        for counts, output in cases:
            n = counts.numel()
            values = torch.arange(n, dtype=counts.dtype) % 5 - 2
            if pattern == "none":
                values.fill_(0)
            elif pattern == "all":
                values.fill_(1)
            elif pattern == "empty_middle":
                # Packed output must carry across a completely inactive chunk.
                values.fill_(0)
                if n:
                    values[0] = 1
                if n > 2 * BLOCK_N:
                    values[2 * BLOCK_N] = 2
            elif pattern == "last_only":
                # Exercise one-element copy-out from a partial final chunk.
                values.fill_(0)
                if n:
                    values[-1] = 1
            elif counts.dtype == torch.int64 and n:
                values[0] = 1 << 40
                if n > 1:
                    values[1] = -(1 << 40)
            counts.copy_(values)
            output.fill_(SENTINEL)
            experts = torch.nonzero(values > 0, as_tuple=True)[0].to(torch.int32)
            expected = torch.full((n + 1,), SENTINEL, dtype=torch.int32)
            expected[0] = experts.numel()
            expected[1:experts.numel() + 1] = experts
            references.append(expected)
        # Blade launches on its own stream. Finish PyTorch's input copies and
        # sentinel fills before handing these buffers to that stream.
        torch.npu.synchronize(device_id)
        print(f"[RUN] compact_active_experts: launching pattern={pattern}", flush=True)
        builder.run(device_id=device_id)
        # Surface device execution errors here rather than at output.cpu().
        torch.npu.synchronize(device_id)
        for (_, output), expected in zip(cases, references):
            torch.testing.assert_close(output.cpu(), expected, atol=0, rtol=0)
        print(f"[OK] compact_active_experts: pattern={pattern}", flush=True)


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    cases = make_cases()
    builder = ModelBuilder()
    try:
        for counts, output in cases:
            builder.make_compact_active_experts(counts, output, BLOCK_N=BLOCK_N)
        src, op_src = compile_exported(builder)
        check_codegen(builder, src, op_src=op_src)

        print(f"[OK] megakernel compact_active_experts codegen registered "
              f"compact_active_experts_compute (sizes={CASE_SIZES}, int32/int64)")
        print(src)

        check_numerics(builder, cases, device_id)
    finally:
        builder.finalize()
    print("[OK] megakernel compact_active_experts numerical check passed")


if __name__ == "__main__":
    main()
