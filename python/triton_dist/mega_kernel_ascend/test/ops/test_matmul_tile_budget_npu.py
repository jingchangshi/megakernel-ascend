# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Device correctness test for hardware-aware strided-matmul tile budgets."""
from __future__ import annotations

import argparse
import json
import os

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.models_blade.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile


def _run_fp8_transb(
    *,
    device_id: int,
    M: int,
    N: int,
    K: int,
    intended_block_dim: int,
    max_tiles: int | None,
) -> tuple[torch.Tensor, int]:
    device = f"npu:{device_id}"
    torch.manual_seed(17)
    a_f32 = (torch.randn((M, K), dtype=torch.float32) * 0.25)
    b_f32 = (torch.randn((N, K), dtype=torch.float32) * 0.25)
    a = a_f32.to(torch.float8_e4m3fn).to(device)
    b = b_f32.to(torch.float8_e4m3fn).to(device)
    sa = torch.full((M, K // 32), 127, dtype=torch.uint8).to(device)
    sb = torch.full((N, K // 32), 127, dtype=torch.uint8).to(device)
    c_poison = torch.full((M, N), 0x7FFF, dtype=torch.int16)
    c = torch.empty((M, N), dtype=torch.bfloat16, device=device)
    c.view(torch.int16).copy_(c_poison)

    builder = ModelBuilder(
        memory_policy="planned",
        auto_declare=True,
        hardware=HardwareProfile.pinned("950"),
        intended_block_dim=intended_block_dim,
        matmul_max_tiles=max_tiles,
    )
    try:
        op_id = builder.make_ascendc_matmul_mxfp8_colmajor(a, b, sa, sb, c)
        tilecnt = int(builder._tiling[op_id].tilecnt)
        tn = int(builder._tiling[op_id].runtime.args["TN"])
        if N >= 32:
            assert tn % 32 == 0, f"M={M} N={N} K={K} budget={max_tiles}: non-32-aligned TN={tn}"
        compile_exported(builder)
        builder.prepare(device_id=device_id, reuse=True)
        builder.run(device_id=device_id, synchronize=True)
        # Repeat invocation to verify clean overwrite with zero state corruption.
        c.view(torch.int16).copy_(c_poison)
        builder.run(device_id=device_id, synchronize=True)
        return c.detach().cpu().clone(), tilecnt
    finally:
        builder.finalize()


def _run_lmhead(
    *,
    device_id: int,
    M: int,
    N: int,
    K: int,
    intended_block_dim: int,
    max_tiles: int | None,
) -> tuple[torch.Tensor, int]:
    device = f"npu:{device_id}"
    torch.manual_seed(29)
    a = (torch.randn((M, K), dtype=torch.float32) * 0.05).bfloat16().to(device)
    b = (torch.randn((N, K), dtype=torch.float32) * 0.05).bfloat16().to(device)
    c_poison = torch.full((M, N), 0x7FFF, dtype=torch.int16)
    c = torch.empty((M, N), dtype=torch.bfloat16, device=device)
    c.view(torch.int16).copy_(c_poison)

    builder = ModelBuilder(
        memory_policy="planned",
        auto_declare=True,
        hardware=HardwareProfile.pinned("950"),
        intended_block_dim=intended_block_dim,
        matmul_max_tiles=max_tiles,
    )
    try:
        op_id = builder.make_ascendc_matmul_lmhead(a, b, c)
        tilecnt = int(builder._tiling[op_id].tilecnt)
        compile_exported(builder)
        builder.prepare(device_id=device_id, reuse=True)
        builder.run(device_id=device_id, synchronize=True)
        c.view(torch.int16).copy_(c_poison)
        builder.run(device_id=device_id, synchronize=True)
        return c.detach().cpu().clone(), tilecnt
    finally:
        builder.finalize()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    args = parser.parse_args()
    device_id = args.device
    torch.npu.set_device(device_id)

    summary = {"device_id": device_id, "fp8_transb": [], "lmhead": []}

    # 1) matmulA5_fp8_transB: N=6144, K=8192 across M in {1, 7, 8, 32} and tail shapes.
    for M in (1, 7, 8, 32):
        ref32, tc32 = _run_fp8_transb(
            device_id=device_id, M=M, N=6144, K=8192, intended_block_dim=28, max_tiles=32
        )
        assert tc32 == 32, f"expected 32, got {tc32}"
        assert torch.isfinite(ref32).all()
        exp_28 = 24
        for bdim, budget, exp_tc in (
            (28, None, exp_28),
            (16, None, 16),
            (28, 24, 24),
            (28, 56, 48),
        ):
            out, tc = _run_fp8_transb(
                device_id=device_id, M=M, N=6144, K=8192, intended_block_dim=bdim, max_tiles=budget
            )
            assert tc == exp_tc, f"M={M} bdim={bdim} budget={budget}: got tc={tc}, expected {exp_tc}"
            assert torch.isfinite(out).all()
            diff = float((out.float() - ref32.float()).abs().max().item())
            assert diff == 0.0, f"fp8 M={M} tc={tc} diff vs tc=32: {diff}"
            summary["fp8_transb"].append({"M": M, "bdim": bdim, "budget": budget, "tilecnt": tc, "max_abs_vs_32": diff})

    # 1b) matmulA5_fp8_transB TP=8 small-N regression: N=512, K=6144 across M in {1, 8, 32}.
    # Verifies max_tiles=28/24 stay 32-aligned (TN=32 for M<=16, TN=96 for M=32) with finite outputs.
    for M, exp_natural_tc in ((1, 16), (8, 16), (32, 6)):
        ref32, tc32 = _run_fp8_transb(
            device_id=device_id, M=M, N=512, K=6144, intended_block_dim=28, max_tiles=32
        )
        assert tc32 == exp_natural_tc, f"N=512 M={M} budget=32: got tc={tc32}, expected {exp_natural_tc}"
        assert torch.isfinite(ref32).all(), f"N=512 M={M} budget=32 produced nonfinite output"
        for bdim, budget, exp_tc, require_exact in (
            (28, None, exp_natural_tc, True),
            (28, 24, exp_natural_tc, True),
            (28, 4, 4, False),
        ):
            out, tc = _run_fp8_transb(
                device_id=device_id, M=M, N=512, K=6144, intended_block_dim=bdim, max_tiles=budget
            )
            assert tc == exp_tc, f"N=512 M={M} bdim={bdim} budget={budget}: got tc={tc}, expected {exp_tc}"
            assert torch.isfinite(out).all(), f"N=512 M={M} budget={budget} produced nonfinite output"
            diff = float((out.float() - ref32.float()).abs().max().item())
            if require_exact:
                assert diff == 0.0, f"N=512 M={M} tc={tc} diff vs tc={tc32}: {diff}"
            else:
                assert diff <= 0.25, f"N=512 M={M} tc={tc} diff vs tc={tc32}: {diff}"
            summary["fp8_transb"].append({"M": M, "N": 512, "bdim": bdim, "budget": budget, "tilecnt": tc, "max_abs_vs_32": diff})

    # 2) matmul_lmheadA5: N=6144, K=6144 with M in {1, 7, 32} plus N=77440, K=6144.
    for M, N, exp_56 in ((1, 6144, 48), (7, 6144, 48), (32, 6144, 56), (8, 77440, 56)):
        ref32, tc32 = _run_lmhead(
            device_id=device_id, M=M, N=N, K=6144, intended_block_dim=28, max_tiles=32
        )
        assert tc32 == 32, f"expected 32, got {tc32}"
        assert torch.isfinite(ref32).all()
        for bdim, budget, exp_tc in (
            (28, None, 28),
            (16, None, 16),
            (28, 24, 24),
            (28, 56, exp_56),
        ):
            out, tc = _run_lmhead(
                device_id=device_id, M=M, N=N, K=6144, intended_block_dim=bdim, max_tiles=budget
            )
            assert tc == exp_tc, f"lmhead M={M} N={N} bdim={bdim} budget={budget}: got {tc}, expected {exp_tc}"
            assert torch.isfinite(out).all()
            diff = float((out.float() - ref32.float()).abs().max().item())
            assert diff == 0.0, f"lmhead M={M} N={N} tc={tc} diff vs tc=32: {diff}"
            summary["lmhead"].append({"M": M, "N": N, "bdim": bdim, "budget": budget, "tilecnt": tc, "max_abs_vs_32": diff})

    print(json.dumps(summary, indent=2))
    print("[PASS] test_matmul_tile_budget_npu")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
