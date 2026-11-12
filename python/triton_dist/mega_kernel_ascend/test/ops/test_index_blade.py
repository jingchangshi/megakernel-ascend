# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Run Index NPU examples; each case runs in a separate process."""

# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_index_blade

import argparse
import os
import struct
import subprocess
import sys

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile

# name: (D, M, N, value dtype, index dtype, support_negative, TILE_ROWS)
CASES = {
    "bf16-rows": (11, 19, 6144, torch.bfloat16, torch.int32, True, 3),
    "int32-tail": (7, 19, 513, torch.int32, torch.int64, True, 5),
    "bf16-no-negative": (6, 13, 257, torch.bfloat16, torch.int64, False, 4),
    "int64-tail": (7, 19, 513, torch.int64, torch.int64, True, 5),
    "int64-i32-indices": (5, 11, 257, torch.int64, torch.int32, True, 3),
    "int64-raw": (7, 19, 513, torch.int64, torch.int64, True, 5),
    "unit": (1, 1, 1, torch.int32, torch.int32, True, 8),
}
DEFAULT_CASES = (
    "bf16-rows",
    "int32-tail",
    "bf16-no-negative",
    "int64-tail",
    "int64-raw",
)
# Prefilled into every output row, so a row the kernel must skip keeps it and
# an empty kernel cannot pass.
STALE = 37


def make_indices(d, m, dtype, support_negative):
    """Random indices plus both ends, negatives, and values that stay invalid."""
    low = -d if support_negative else 0
    indices = torch.randint(low, d, (m,), dtype=dtype)
    for i, value in enumerate((d - 1, 0, -1, -d, d, -d - 1)):
        if i < m:
            indices[i] = value
    return indices


def reference(x, indices, support_negative):
    """Return the rows each index selects (STALE where it is skipped) and the mask."""
    d = x.shape[0]
    rows = indices.long()
    if support_negative:
        rows = torch.where(rows < 0, rows + d, rows)
    valid = (rows >= 0) & (rows < d)
    selected = torch.full((indices.numel(), x.shape[1]), STALE, dtype=x.dtype)
    selected[valid] = x[rows[valid]]
    return selected, valid


def guarded_output(m, n, dtype, device):
    """Return an [M, N] output view with one guard row on each side."""
    guarded = torch.full((m + 2, n), STALE, dtype=dtype, device=device)
    guarded[0].fill_(17)
    guarded[-1].fill_(-19)
    return guarded, guarded[1:-1]


def assert_bitwise(actual, expected):
    bits = torch.int16 if actual.element_size() == 2 else torch.int32
    assert torch.equal(actual.cpu().view(bits), expected.view(bits))


def check_codegen(
    builder,
    src,
    op_id,
    *,
    m,
    n,
    d,
    tile_rows,
    dtype,
    index_dtype,
    support_negative,
    add_one,
    op_src=None,
):
    """Cross-check the resolved tiling against the packed ABI and the emitted call."""
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[op_id]
    block_m = resolved.inner_block["BLOCK_M"]
    block_n = resolved.inner_block["BLOCK_N"]
    call = (
        f"index_compute(ios, args, tileid, tilecnt, BLOCK_M={block_m}, "
        f"BLOCK_N={block_n}, "
        f"DTYPE=tl.{str(dtype).removeprefix('torch.')}, "
        f"INDEX_DTYPE={'tl.int64' if index_dtype == torch.int64 else 'tl.int32'}, "
        f"ADD_ONE={int(add_one)}, SUPPORT_NEGATIVE={int(support_negative)})"
    )
    assert call in op_src, op_src
    assert resolved.tile_geometry == {"TILE_ROWS": tile_rows}
    assert resolved.tilecnt == (m + tile_rows - 1) // tile_rows
    assert struct.unpack("<4i", resolved.packed_args) == (m, n, tile_rows, d)


def run_case(case, *, auto=False):
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.manual_seed(0)
    device = "npu"
    d, m, n, dtype, index_dtype, support_negative, tile_rows = CASES[case]
    if dtype in (torch.int32, torch.int64):
        x_cpu = torch.randint(-1000, 1000, (d, n), dtype=dtype)
    else:
        x_cpu = torch.randn(d, n, dtype=dtype)
    if dtype == torch.int64:
        x_cpu += 2**40
        x_cpu[0, 0] = 2**63 - 1  # add-one must wrap at INT64 width
        x_cpu[-1, -1] = -(2**63)
    indices_cpu = make_indices(d, m, index_dtype, support_negative)
    selected, valid = reference(x_cpu, indices_cpu, support_negative)
    x = x_cpu.to(device)
    indices = indices_cpu.to(device)

    y_guarded, y = guarded_output(m, n, dtype, device)
    checks = [(y_guarded, selected)]
    y_before = None
    if dtype in (torch.int32, torch.int64) and case != "int64-raw":
        before_guarded, y_before = guarded_output(m, n, dtype, device)
        plus_one = selected.clone()
        plus_one[valid] += 1
        checks = [(y_guarded, plus_one), (before_guarded, selected)]

    builder = ModelBuilder(prune=auto, hardware=HardwareProfile.pinned("950"))
    try:
        tiling = {} if auto else {"TILE_ROWS": tile_rows}
        op_id = builder.make_index(
            x, indices, y, y_before, support_negative=support_negative, **tiling
        )
        resolved = builder.tiling_table()[op_id]
        if auto:
            decision = builder.tiling_report()[op_id]
            assert decision.origin == "provisional", decision.origin
            assert decision.candidate_count > 1, decision.candidate_count
            assert decision.fallback_reason is None, decision.fallback_reason
            print(f"[AUTO] candidates={decision.candidate_count}", flush=True)
        print(
            f"[TILING] TILE_ROWS={resolved.tile_geometry['TILE_ROWS']}, "
            f"tasks={resolved.tilecnt}",
            flush=True,
        )
        src, op_src = compile_exported(builder)
        if not auto:
            check_codegen(
                builder,
                src,
                op_id,
                m=m,
                n=n,
                d=d,
                tile_rows=tile_rows,
                dtype=dtype,
                index_dtype=index_dtype,
                support_negative=support_negative,
                add_one=y_before is not None,
                op_src=op_src,
            )
        torch.npu.synchronize()
        builder.run(device_id=x.device.index)
        for guarded, expected in checks:
            assert_bitwise(guarded[1:-1], expected)
            assert torch.equal(guarded[0].cpu(), torch.full((n,), 17, dtype=dtype))
            assert torch.equal(guarded[-1].cpu(), torch.full((n,), -19, dtype=dtype))
        assert torch.equal(x.cpu(), x_cpu)
        assert torch.equal(indices.cpu(), indices_cpu)
        print(
            f"[PASS] {case}: x={d}x{n}, rows={m} ({int((~valid).sum())} skipped), "
            f"{dtype}/{index_dtype}, support_negative={support_negative}, "
            f"bitwise exact, guards intact, auto={auto}",
            flush=True,
        )
    finally:
        builder.finalize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("default", "all", *CASES), default="default")
    parser.add_argument("--auto", action="store_true")
    options = parser.parse_args()
    if options.case in CASES:
        run_case(options.case, auto=options.auto)
        return
    cases = DEFAULT_CASES if options.case == "default" else CASES
    failed = []
    for case in cases:
        command = [
            sys.executable,
            "-u",
            "-m",
            "triton_dist.mega_kernel_ascend.test.ops.test_index_blade",
            "--case",
            case,
        ]
        if options.auto:
            command.append("--auto")
        try:
            result = subprocess.run(command, timeout=240)
            if result.returncode:
                failed.append(case)
        except subprocess.TimeoutExpired:
            failed.append(f"{case} (timeout)")
    if failed:
        sys.exit(f"Failed cases: {', '.join(failed)}")
    print(f"[PASS] all {len(cases)} cases")


if __name__ == "__main__":
    main()
