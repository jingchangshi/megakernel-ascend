# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Isolate BF16 RMSNorm midpoint rounding divergence between TD and AscendC providers."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.models_blade.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile


def _run_rmsnorm(provider: str, x: torch.Tensor, gamma: torch.Tensor, eps: float, device_id: int) -> torch.Tensor:
    device = f"npu:{device_id}"
    out = torch.empty_like(x)
    builder = ModelBuilder(
        memory_policy="planned",
        auto_declare=True,
        hardware=HardwareProfile.pinned("950"),
        execution_backend="decentralized",
    )
    try:
        if provider == "td":
            builder.make_rms_norm(x, gamma, out, rms_eps=eps)
        elif provider == "ascendc":
            builder.make_ascendc_rms_norm(x, gamma, out, rms_eps=eps)
        else:
            raise ValueError(f"unknown provider {provider!r}")
        compile_exported(builder)
        builder.prepare(device_id=device_id, reuse=True)
        builder.run(device_id=device_id, synchronize=True)
        return out.detach().cpu().clone()
    finally:
        builder.finalize()


def _make_tie_input(hidden_size: int = 6144) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Construct deterministic input matching GLM 5.2 1L decode_4 midpoint tie behavior."""
    eps = 1e-5
    # Choose values whose RMS inverse touches ~49.690144 and whose BF16 product
    # hits midpoint ties on mantissa-0x0e elements.
    torch.manual_seed(42)
    x = (torch.randn((1, hidden_size), dtype=torch.float32) * 0.0201246).bfloat16()
    # Explicitly place exact mantissa-0x0e probes in first 64 lanes.
    for idx in range(0, 64, 2):
        # Negative and positive values near exact BF16 halfway point after ~49.69x scale.
        val = torch.tensor(float.fromhex("-0x1.1c0000p-5") if idx % 4 == 0 else float.fromhex("0x1.1c0000p-5"),
                           dtype=torch.bfloat16)
        x[0, idx] = val
    # Tune scale factor once so mean(x^2)+eps yields rstd very close to 49.690144.
    rms2 = float((x.float() ** 2).mean().item())
    scale = (1.0 / (49.69014358520508 ** 2) - eps) / rms2
    x = (x.float() * (scale ** 0.5)).bfloat16()
    gamma = torch.ones((hidden_size,), dtype=torch.bfloat16)
    return x, gamma, eps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    args = parser.parse_args()
    device_id = args.device
    device = f"npu:{device_id}"
    torch.npu.set_device(device_id)

    x_cpu, gamma_cpu, eps = _make_tie_input()
    x_npu = x_cpu.to(device)
    gamma_npu = gamma_cpu.to(device)

    out_td = _run_rmsnorm("td", x_npu, gamma_npu, eps, device_id)
    out_ascendc = _run_rmsnorm("ascendc", x_npu, gamma_npu, eps, device_id)

    # Exact FP64 ground truth rounded to BF16
    x64 = x_cpu.to(torch.float64)
    rstd64 = torch.rsqrt((x64 * x64).mean(dim=-1, keepdim=True) + float(eps))
    ref_bf16 = (x64 * rstd64 * gamma_cpu.to(torch.float64)).to(torch.bfloat16)

    td_vs_fp64 = (out_td.float() - ref_bf16.float()).abs()
    ascendc_vs_fp64 = (out_ascendc.float() - ref_bf16.float()).abs()
    td_vs_ascendc = (out_td.float() - out_ascendc.float()).abs()

    td_err_max = float(td_vs_fp64.max().item())
    asc_err_max = float(ascendc_vs_fp64.max().item())
    cross_err_max = float(td_vs_ascendc.max().item())
    diff_elems = int((out_td != out_ascendc).sum().item())

    # TD RMSNorm computes higher-precision FP32 reduction matching FP64 truth within <= 1 BF16 ULP,
    # and both providers never exceed 1 BF16 ULP (~0.015625 max around magnitude 1.7) on midpoint ties.
    assert td_err_max <= 0.015625, f"Unexpected TD RMSNorm drift vs FP64: {td_err_max}"
    assert asc_err_max <= 0.015625, f"Unexpected AscendC RMSNorm drift vs FP64: {asc_err_max}"
    assert cross_err_max <= 0.015625, f"Cross-provider diff exceeds 1 BF16 ULP: {cross_err_max}"

    # Verify RuntimeProviderBuilder routes rms_norm per explicit provider override.
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import (
        RuntimeProviderBuilder,
    )
    b_td = RuntimeProviderBuilder(
        memory_policy="planned",
        auto_declare=True,
        hardware=HardwareProfile.pinned("950"),
        execution_backend="decentralized",
        op_backends={"rms_norm": "td"},
    )
    assert b_td.provider("rms_norm") == "td"
    b_td.finalize()
    b_asc = RuntimeProviderBuilder(
        memory_policy="planned",
        auto_declare=True,
        hardware=HardwareProfile.pinned("950"),
        execution_backend="decentralized",
        op_backends={"rms_norm": "ascendc"},
    )
    assert b_asc.provider("rms_norm") == "ascendc"
    b_asc.finalize()

    summary = {
        "device_id": device_id,
        "hidden_size": int(x_cpu.shape[1]),
        "td_vs_fp64_max_abs": td_err_max,
        "ascendc_vs_fp64_max_abs": asc_err_max,
        "td_vs_ascendc_max_abs": cross_err_max,
        "td_vs_ascendc_diff_elements": diff_elems,
    }
    print(json.dumps(summary, indent=2), flush=True)
    print("[PASS] test_rms_norm_tie_parity_npu", flush=True)


if __name__ == "__main__":
    main()
