# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Run Index3D NPU examples; each case runs in a separate process."""

# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_index_3d_blade

import argparse
import os
import subprocess
import sys

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile

# name: (D0, D1, M, N, value dtype, index dtype, TILE_ROWS)
CASES = {
    "embedding": (8, 11, 19, 6144, torch.bfloat16, torch.int32, 3),
    "fp32-tail": (5, 7, 19, 513, torch.float32, torch.int64, 5),
    "fp16-tail": (6, 5, 13, 257, torch.float16, torch.int32, 3),
    "unit": (1, 1, 1, 1, torch.bfloat16, torch.int64, 8),
}
DEFAULT_CASES = ("embedding", "fp32-tail", "fp16-tail")


def run_case(case, *, auto=False):
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.manual_seed(0)
    device = "npu"
    d0, d1, m, n, dtype, index_dtype, tile_rows = CASES[case]
    x_cpu = torch.randn(d0, d1, n, dtype=dtype)
    idx0_cpu = torch.randint(d0, (m,), dtype=index_dtype)
    idx1_cpu = torch.randint(d1, (m,), dtype=index_dtype)
    for i, value in enumerate((d0 - 1, 0, d0 - 1, d0 // 2)):
        if i < m:
            idx0_cpu[i] = value
    for i, value in enumerate((d1 - 1, 0, d1 - 1, d1 // 2)):
        if i < m:
            idx1_cpu[i] = value
    x = x_cpu.to(device)
    idx0 = idx0_cpu.to(device)
    idx1 = idx1_cpu.to(device)
    guarded = torch.full((m + 2, n), float("nan"), dtype=dtype, device=device)
    guarded[0].fill_(17)
    guarded[-1].fill_(-19)
    y = guarded[1:-1]

    reference = x_cpu[idx0_cpu.long(), idx1_cpu.long()]
    builder = ModelBuilder(prune=auto, hardware=HardwareProfile.pinned("950"))
    try:
        tiling = {} if auto else {"TILE_ROWS": tile_rows}
        op_id = builder.make_index_3d(x, idx0, idx1, y, **tiling)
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
        compile_exported(builder)
        torch.npu.synchronize()
        builder.run(device_id=x.device.index)
        bit_dtype = torch.int16 if y.element_size() == 2 else torch.int32
        assert torch.equal(y.cpu().view(bit_dtype), reference.view(bit_dtype))
        torch.testing.assert_close(guarded[0].cpu(), torch.full((n,), 17, dtype=dtype))
        torch.testing.assert_close(
            guarded[-1].cpu(), torch.full((n,), -19, dtype=dtype)
        )
        print(
            f"[PASS] {case}: x={d0}x{d1}x{n}, tokens={m}, {dtype}/{index_dtype}, "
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
            "triton_dist.mega_kernel_ascend.test.ops.test_index_3d_blade",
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
