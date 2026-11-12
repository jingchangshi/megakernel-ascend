# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Run all SelectV2 NPU cases, each in a separate process.

Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_select_v2_blade
"""

import argparse
import os
import subprocess
import sys

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile

# name: (rows, columns, value dtype, condition dtype)
CASES = {
    "bf16": (256, 6144, torch.bfloat16, torch.bool),
    "int32-tail": (19, 513, torch.int32, torch.uint8),
    "unit": (1, 1, torch.bfloat16, torch.bool),
}


def run_case(case="bf16", *, use_auto_config=True):
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(0)
    torch.manual_seed(0)
    m, n, dtype, cond_dtype = CASES[case]
    cond_cpu = torch.tensor([0, 1, 2, 255], dtype=torch.uint8)
    cond_cpu = cond_cpu.repeat((m + 3) // 4)[:m].to(cond_dtype)
    if dtype == torch.int32:
        true_cpu = torch.randint(-(2**31), 2**31 - 1, (m, n), dtype=dtype)
        false_cpu = torch.randint(-(2**31), 2**31 - 1, (m, n), dtype=dtype)
    else:
        true_cpu = torch.randn(m, n).to(dtype)
        false_cpu = torch.randn(m, n).to(dtype)
    reference = torch.where(cond_cpu[:, None] != 0, true_cpu, false_cpu)
    cond, true_val, false_val = [t.to("npu:0") for t in (cond_cpu, true_cpu, false_cpu)]
    guarded = torch.full((m + 2, n), 17, dtype=dtype, device="npu:0")
    output = guarded[1:-1]
    builder = ModelBuilder(
        prune=use_auto_config, hardware=HardwareProfile.pinned("950")
    )
    try:
        tiling_fields = {} if use_auto_config else {"TILE_ROWS": 3}
        op_id = builder.make_select_v2(
            cond,
            true_val,
            false_val,
            output,
            **tiling_fields,
        )
        resolved = builder.tiling_table()[op_id]
        if use_auto_config:
            decision = builder.tiling_report()[op_id]
            assert decision.candidate_count > 1, decision.candidate_count
            assert decision.fallback_reason is None, decision.fallback_reason
            print(
                f"[AUTO] considered {decision.candidate_count} candidates", flush=True
            )
        else:
            assert resolved.tile_geometry["TILE_ROWS"] == 3
            assert resolved.tilecnt == (m + 2) // 3
        print(
            f"[TILING] TILE_ROWS={resolved.tile_geometry['TILE_ROWS']}, "
            f"tasks={resolved.tilecnt}",
            flush=True,
        )
        compile_exported(builder)
        torch.npu.synchronize()
        builder.run(device_id=0)
        bit_dtype = torch.int16 if dtype == torch.bfloat16 else torch.int32
        assert torch.equal(output.cpu().view(bit_dtype), reference.view(bit_dtype))
        assert torch.all(guarded[0].cpu() == 17)
        assert torch.all(guarded[-1].cpu() == 17)
        print(f"[PASS] {case}: {m}x{n}, bitwise exact, guards intact", flush=True)
    finally:
        builder.finalize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", *CASES), default="all")
    options = parser.parse_args()
    if options.case in CASES:
        run_case(options.case)
        return
    # Blade resets the device after a launch, so isolate cases in subprocesses.
    failed = []
    for case in CASES:
        command = [
            sys.executable,
            "-u",
            "-m",
            "triton_dist.mega_kernel_ascend.test.ops.test_select_v2_blade",
            "--case",
            case,
        ]
        try:
            if subprocess.run(command, timeout=240).returncode:
                failed.append(case)
        except subprocess.TimeoutExpired:
            failed.append(f"{case} (timeout)")
    if failed:
        sys.exit(f"Failed cases: {', '.join(failed)}")
    print(f"[PASS] all {len(CASES)} cases")


if __name__ == "__main__":
    main()
