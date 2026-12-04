# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Device tests for Blade ModelBuilder graphs on the decentralized static executor."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.models_blade.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile

_FORBIDDEN_RUNTIME_LIBS = (
    "libaicpu_manager",
    "libmega",
    "libdefault_callback",
    "libskip_inactive_callback",
    "libprint_callback",
)


def _assert_clean_process_maps() -> None:
    maps_text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
    matched = sorted({
        line.strip().split()[-1]
        for line in maps_text.splitlines()
        if any(token in line for token in _FORBIDDEN_RUNTIME_LIBS)
    })
    assert not matched, f"Decentralized execution loaded forbidden AICPU/callback libs: {matched}"


def _matmul_rope_ref(x: torch.Tensor, w: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    bs, h = x.shape[0], w.shape[0]
    qc, qn = w.shape[1], w.shape[2]
    qr = sin.shape[1]
    seg = x.view(bs, h, qc + qr)
    ref = torch.empty((bs, h, qn + qr), dtype=torch.float32, device=x.device)
    x_qc = seg[:, :, :qc].to(torch.bfloat16).float()
    ref[:, :, :qn] = torch.einsum("mhk,hkn->mhn", x_qc, w.float())
    half = qr // 2
    x_qr = seg[:, :, qc:].to(torch.bfloat16).float()
    even, odd = x_qr[:, :, 0::2], x_qr[:, :, 1::2]
    rope = torch.empty((bs, h, qr), dtype=torch.float32, device=x.device)
    rope[:, :, 0::2] = even * cos[:, :half].float().unsqueeze(1) - odd * sin[:, :half].float().unsqueeze(1)
    rope[:, :, 1::2] = odd * cos[:, half:].float().unsqueeze(1) + even * sin[:, half:].float().unsqueeze(1)
    ref[:, :, qn:] = rope
    return ref.to(torch.bfloat16)


def test_planned_connected_ta_and_ascendc(device_id: int) -> None:
    """Execute a connected TA + AscendC AIC/AIV/MIX Blade graph without AICPU."""
    device = torch.device(f"npu:{device_id}")
    hw = HardwareProfile.pinned("950")
    torch.manual_seed(0)

    rows, width = 16, 512  # width = 4 * (64 + 64) for matmul_rope
    heads, k_dim, n_dim, rope_dim = 4, 64, 128, 64
    x0 = torch.randn((rows, width), dtype=torch.bfloat16, device=device)
    x1 = torch.randn((rows, width), dtype=torch.bfloat16, device=device)
    residual = torch.randn((rows, width), dtype=torch.bfloat16, device=device)
    gamma = torch.rand((width,), dtype=torch.float32, device=device) + 0.5
    w = torch.randn((width, width), dtype=torch.bfloat16, device=device)

    rope_w = torch.randn((heads, k_dim, n_dim), dtype=torch.bfloat16, device=device)
    sin = torch.randn((rows, rope_dim), dtype=torch.bfloat16, device=device)
    cos = torch.randn((rows, rope_dim), dtype=torch.bfloat16, device=device)
    rope_bias = torch.randn((rows * heads, n_dim + rope_dim), dtype=torch.bfloat16, device=device)

    builder = ModelBuilder(
        memory_policy="planned",
        auto_declare=True,
        hardware=hw,
        execution_backend="decentralized",
    )
    try:
        h_add = builder.intermediate("h_add", like=x0)
        h_norm = builder.intermediate("h_norm", like=x0)
        h_res = builder.intermediate("h_res", like=x0)
        h_rstd = builder.intermediate("h_rstd", shape=(rows, 1), dtype=torch.float32, device=device)
        mm_out = builder.intermediate("mm_out", shape=(rows, width), dtype=torch.float32, device=device)
        rope_out = builder.intermediate(
            "rope_out", shape=(rows, heads, n_dim + rope_dim), dtype=torch.bfloat16, device=device
        )
        branch_sum = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
        final_out = torch.empty((rows * heads, n_dim + rope_dim), dtype=torch.bfloat16, device=device)

        builder.make_add(x0, x1, h_add)
        builder.make_ascendc_add_rms_norm(h_add, residual, gamma, h_norm, h_res, h_rstd, rms_eps=1e-5)
        builder.make_matmul_f32_bf16(
            h_norm, w, mm_out,
            BLOCK_SIZE_M=64, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64,
            TILE_M=64, TILE_N=128,
        )
        builder.make_ascendc_add(h_norm, h_res, branch_sum)
        builder.make_matmul_rope(mm_out, rope_w, sin, cos, rope_out, TILE_M=16, TILE_HEADS=2)
        builder.make_ascendc_add(rope_out.reshape(rows * heads, n_dim + rope_dim), rope_bias, final_out)

        compile_exported(builder)
        mem_report = builder.prepare(device_id=device_id, reuse=True)
        assert mem_report["pools"]["Recyclable"] > 0
        builder.run(device_id=device_id, synchronize=True)

        sum_xy = x0 + x1
        added = sum_xy + residual
        inv_rms = torch.rsqrt(added.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        expected_norm = (added.float() * inv_rms * gamma.unsqueeze(0)).to(torch.bfloat16)
        expected_mm = expected_norm.float() @ w.float().T
        expected_branch = expected_norm + added
        expected_rope = _matmul_rope_ref(expected_mm, rope_w, sin, cos)
        expected_final = expected_rope.reshape(rows * heads, n_dim + rope_dim) + rope_bias

        torch.testing.assert_close(branch_sum, expected_branch, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(final_out, expected_final, atol=5e-2, rtol=5e-2)
        report = builder.runtime_report()
        assert report["execution_backend"] == "decentralized"
        assert report["launch_count"] == 1
        assert report["expected_gen"] == 1
        _assert_clean_process_maps()
    finally:
        builder.finalize()


def test_fork_join_reuse_and_rebind(device_id: int) -> None:
    """Verify planned Recyclable memory reuse, repeated replay, and external rebinding."""
    device = torch.device(f"npu:{device_id}")
    hw = HardwareProfile.pinned("950")
    x = torch.full((256,), -2, device=device, dtype=torch.bfloat16)
    rhs = torch.ones_like(x)
    out = torch.empty_like(x)

    builder = ModelBuilder(
        memory_policy="planned",
        auto_declare=True,
        hardware=hw,
        intended_block_dim=8,
        execution_backend="decentralized",
    )
    try:
        h = [builder.intermediate(f"h{i}", like=x) for i in range(4)]
        builder.make_add_1d(x, rhs, h[0], TILE_N=256)
        builder.make_add_1d(h[0], rhs, h[1], TILE_N=256)
        builder.make_add_1d(h[1], rhs, h[2], TILE_N=256)
        builder.make_add_1d(h[2], rhs, h[3], TILE_N=256)
        builder.make_add_1d(h[3], h[1], out, TILE_N=256)

        compile_exported(builder)
        mem = builder.prepare(device_id=device_id, reuse=True)
        assert mem["saved_bytes"] > 0, f"expected Recyclable reuse, got {mem}"

        for step in range(3):
            x.fill_(float(step - 1))
            builder.run(device_id=device_id, synchronize=True)
            h0 = x + rhs
            h1 = h0 + rhs
            h2 = h1 + rhs
            h3 = h2 + rhs
            torch.testing.assert_close(out, h3 + h1, atol=0, rtol=0)

        x_alt = torch.full_like(x, 5.0)
        out_alt = torch.empty_like(out)
        for step in range(2):
            x_alt.fill_(float(step + 5))
            builder.update_external_addrs(((x, x_alt), (out, out_alt)))
            builder.run_prepared(device_id=device_id)
            builder.synchronize()
            h0 = x_alt + rhs
            h1 = h0 + rhs
            h2 = h1 + rhs
            h3 = h2 + rhs
            torch.testing.assert_close(out_alt, h3 + h1, atol=0, rtol=0)

        report = builder.runtime_report()
        assert report["launch_count"] == 5
        assert report["expected_gen"] == 5
        _assert_clean_process_maps()
    finally:
        builder.finalize()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    args = parser.parse_args()
    torch.npu.set_device(args.device)

    test_planned_connected_ta_and_ascendc(args.device)
    test_fork_join_reuse_and_rebind(args.device)
    print(f"[PASS] test_blade_decentralized_graphs_npu (device={args.device})", flush=True)


if __name__ == "__main__":
    main()
