# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Run GatherV2 NPU examples; each case runs in a separate process."""

# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_gather_v2_blade

import argparse
import os
import subprocess
import sys

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile

CASES = {
    "embedding": (37, 11, 6144, torch.bfloat16, torch.int32, 3),
    "fp32-tail": (17, 19, 513, torch.float32, torch.int64, 5),
    "fp16-tail": (23, 13, 257, torch.float16, torch.int32, 3),
    "unit": (1, 1, 1, torch.bfloat16, torch.int64, 8),
    "wide": (5, 9, 49153, torch.bfloat16, torch.int32, 8),
    "bits16": (4, 9, 31, torch.float16, torch.int64, 13),
    "bits32": (4, 9, 31, torch.float32, torch.int32, 13),
    "asc-shape": (154880, 8, 6144, torch.bfloat16, torch.int32, 1),
}
DEFAULT_CASES = ("embedding", "fp32-tail", "fp16-tail")


def run_case(case, *, auto=False):
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.manual_seed(0)
    device = "npu"
    v, m, n, dtype, index_dtype, tile_rows = CASES[case]
    weight_cpu = torch.randn(v, n, dtype=dtype)
    indices_cpu = torch.randint(v, (m,), dtype=index_dtype)
    # First/last vocabulary entries, repetition, and descending IDs.
    for i, value in enumerate((v - 1, 0, v - 1, v // 2)):
        if i < m:
            indices_cpu[i] = value
    if case.startswith("bits"):
        # Include signed zero, infinities, NaN payloads, and subnormal words.
        words = (
            [0, -32768, 31744, -1024, 32257, 1, -1]
            if dtype == torch.float16
            else [0, -(2**31), 2139095040, -8388608, 2143289345, 1, -1]
        )
        bit_dtype = torch.int16 if dtype == torch.float16 else torch.int32
        raw = torch.tensor(words, dtype=bit_dtype).repeat((v * n + 6) // 7)
        weight_cpu = raw[: v * n].reshape(v, n).view(dtype)
    weight = weight_cpu.to(device)
    indices = indices_cpu.to(device)
    # Guard rows detect writes beyond the assigned output; NaNs catch gaps.
    guarded = torch.full((m + 2, n), float("nan"), dtype=dtype, device=device)
    guarded[0].fill_(17)
    guarded[-1].fill_(-19)
    y = guarded[1:-1]

    reference = weight_cpu.index_select(0, indices_cpu.long())
    builder = ModelBuilder(prune=auto, hardware=HardwareProfile.pinned("950"))
    try:
        op_id = builder.make_gather_v2(
            weight, indices, y, **({} if auto else {"TILE_ROWS": tile_rows})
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
        compile_exported(builder)
        torch.npu.synchronize()
        builder.run(device_id=weight.device.index)
        # Compare integer views, including NaN payloads and signed-zero bits.
        bit_dtype = torch.int16 if y.element_size() == 2 else torch.int32
        assert torch.equal(y.cpu().view(bit_dtype), reference.view(bit_dtype))
        torch.testing.assert_close(guarded[0].cpu(), torch.full((n,), 17, dtype=dtype))
        torch.testing.assert_close(
            guarded[-1].cpu(), torch.full((n,), -19, dtype=dtype)
        )
        print(
            f"[PASS] {case}: weight={v}x{n}, tokens={m}, {dtype}/{index_dtype}, "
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
            "triton_dist.mega_kernel_ascend.test.ops.test_gather_v2_blade",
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
