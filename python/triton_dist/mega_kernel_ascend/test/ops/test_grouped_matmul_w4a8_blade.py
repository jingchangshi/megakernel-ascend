# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Small MX W4A8 examples; each NPU case runs in a separate process."""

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
    "balanced": ([16, 16, 16, 16], 128, 256),
    "tails-empty": ([0, 3, 0, 17, 1, 0], 80, 96),
    "unit": ([0, 1, 0], 16, 32),
    "balanced-tails": ([0, 147, 23], 288, 352),
    "large-k": ([0, 65, 16], 48, 3104),
    "large-n": ([65, 3, 146], 2064, 384),
}
FP4_VALUES = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


def make_inputs(counts, n, k):
    """Create actual encoded inputs; no NPU quantizer is used by the oracle."""
    m, g, pairs = sum(counts), len(counts), (k + 63) // 64
    x = (torch.randn(m, k) * 2).to(torch.float8_e4m3fn)
    codes = torch.randint(0, 16, (g, n, k), dtype=torch.uint8)
    # gen_data.py::trans_nd2nz, then pack adjacent K nibbles.
    nz = codes.reshape(g, n // 16, 16, k // 32, 32).permute(0, 3, 1, 2, 4)
    w = (nz[..., 0::2] | (nz[..., 1::2] << 4)).contiguous()
    sa = torch.randint(123, 130, (m, pairs, 2), dtype=torch.uint8)
    sb = torch.randint(123, 130, (g, n, pairs, 2), dtype=torch.uint8)
    if k % 64:
        # The unused member of the last E8M0 pair must not affect the dot.
        sa[:, -1, 1] = 255
        sb[:, :, -1, 1] = 255
    endpoints = torch.tensor(counts, dtype=torch.int64).cumsum(0)
    active = torch.tensor([g, *range(g)], dtype=torch.int32)
    depend = torch.empty(g, dtype=torch.int64)
    return x, w, endpoints, sa, sb, active, depend


def reference(x, w, endpoints, sa, sb, active, depend):
    """Independent CPU decode and scaled matmul in FP64."""
    m, k = x.shape
    g, _, nb, _, _ = w.shape
    n = nb * 16
    nz = torch.stack((w & 15, w >> 4), dim=-1).flatten(-2)
    codes = nz.permute(0, 2, 3, 1, 4).reshape(g, n, k)
    weights = torch.tensor(FP4_VALUES, dtype=torch.float64)[codes.long()]
    a_scale = torch.exp2(sa.flatten(-2).double() - 127).repeat_interleave(32, dim=-1)[:, :k]
    b_scale = torch.exp2(sb.flatten(-2).double() - 127).repeat_interleave(32, dim=-1)[:, :, :k]
    a = x.view(torch.float8_e4m3fn).float().double() * a_scale
    b = weights * b_scale
    out = torch.empty(m, n, dtype=torch.float64)
    start = 0
    for expert, end in enumerate(endpoints.tolist()):
        out[start:end] = a[start:end] @ b[expert].T
        start = end
    return out.to(torch.bfloat16)


def run_case(case="balanced", *, auto=False, device=1):
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(device)
    torch.manual_seed(19)
    counts, n, k = CASES[case]
    cpu = make_inputs(counts, n, k)
    ref = reference(*cpu)
    inputs = [t.to(f"npu:{device}") for t in cpu]
    guarded = torch.full(
        (sum(counts) + 2, n), 17.0, dtype=torch.bfloat16, device=f"npu:{device}"
    )
    y = guarded[1:-1]
    y.fill_(float("nan"))
    expert = torch.empty(len(counts), dtype=torch.int64, device=y.device)
    builder = ModelBuilder(prune=auto, hardware=HardwareProfile.pinned("950"))
    try:
        op = builder.make_grouped_matmul_w4a8(*inputs, y, expert)
        resolved = builder.tiling_table()[op]
        if auto:
            decision = builder.tiling_report()[op]
            assert decision.candidate_count == 1 and decision.fallback_reason is None, decision
        print(
            f"[TILING] {case}: {dict(resolved.runtime.args)}, tasks={resolved.tilecnt}", flush=True
        )
        compile_exported(builder)
        torch.npu.synchronize()
        builder.run(device_id=device)
        actual = y.cpu()
        torch.testing.assert_close(actual, ref, atol=0.002, rtol=0.002)
        assert torch.all(guarded[0].cpu() == 17) and torch.all(guarded[-1].cpu() == 17)
        print(
            f"[PASS] {case}: max_abs={(actual.float()-ref.float()).abs().max().item():.6g}; guards intact",
            flush=True,
        )
    finally:
        builder.finalize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", *CASES), default="all")
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--device", type=int, default=1)
    options = parser.parse_args()
    if options.case != "all":
        run_case(options.case, auto=options.auto, device=options.device)
        return
    failed = []
    for case in CASES:
        command = [
            sys.executable,
            "-u",
            "-m",
            "triton_dist.mega_kernel_ascend.test.ops.test_grouped_matmul_w4a8_blade",
            "--case",
            case,
            "--device",
            str(options.device),
        ]
        if options.auto:
            command.append("--auto")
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
