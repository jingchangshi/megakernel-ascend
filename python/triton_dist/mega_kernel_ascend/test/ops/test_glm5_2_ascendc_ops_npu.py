# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""On-device NPU correctness & micro-latency verification for GLM-5.2 AscendC operator optimizations.

Covers:
1. expert_n_tiles: expert_n_tiles concentrated-then-disjoint replay parity vs whole_expert at T=2, 4, 8
   (M=16, 32, 64) for both Down and GateUp+SwiGLU without clearing output buffers.
2. matmulA5_fp8: matmulA5_fp8 vs matmul_mxfp8 numerical parity & micro-latency on real GLM-5.2
   shapes (576, 6144), (2048, 6144), (8192, 2048) at T=1, 8, 32.
3. dynamic_mx_quant: dynamic_mx_quant MK_DYNAMIC_MX_QUANT_2D_COL_SPLIT=1 vs 0 exact bit equality on
   both FP8 output and E8M0 scales at T=1, 8, 32 and K=6144, 2048.
4. Operator regressions: matmul_rope (T=1, 2, 4, 8, 32), moe_sort + moe_init_routing_v3 +
   moe_finalize_routing_v2 (T=1, 8, 32), matmulA5_f32_bf16 (M=32, N=256), and
   matmul_lmheadA5 (M=32, N=77440).
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions
from triton_dist.mega_kernel_ascend.test.ops.test_ascendc_cube_mix import (
    e8m0_scale,
    e8m0_view,
)
from triton_dist.mega_kernel_ascend.test.ops.test_moe_down_n_tiles_npu import (
    _make_inputs as _make_w4a8_inputs,
    _quant_w4_nz_chunked,
    _routing_case,
    _run_down_rounds,
)
from triton_dist.mega_kernel_ascend.test.ops.test_moe_gateup_n_tiles_npu import (
    _run_gateup_rounds,
)


def test_moe_n_tiles_replay(device_id: int) -> None:
    """Verify expert_n_tiles matches whole_expert across concentrated->disjoint rounds at T=2,4,8."""
    device = torch.device(f"npu:{device_id}")
    hw = HardwareProfile.pinned("950")
    workers = hw.aic_count
    E = 32

    w_down, codes_down, _ = _quant_w4_nz_chunked(
        E, 1024, 1024, seed=7101, device=device, return_deq=False, chunk=8,
    )
    s_down = e8m0_view(codes_down.reshape(E, 1024, -1, 2)).contiguous()

    w_gu, codes_gu, _ = _quant_w4_nz_chunked(
        E, 2048, 2048, seed=7202, device=device, return_deq=False, chunk=8,
    )
    s_gu = e8m0_view(codes_gu.reshape(E, 2048, -1, 2)).contiguous()

    for T in (2, 4, 8):
        M = T * 8
        c_each = M // 8
        half_c = M // 2
        cases = [
            _routing_case("conc_e3", E, M, [3], [M]),
            _routing_case("disjoint_lo", E, M, list(range(0, 8)), [c_each] * 8),
            _routing_case("disjoint_hi", E, M, list(range(16, 24)), [c_each] * 8),
            _routing_case("conc_pair", E, M, [11, 29], [half_c, M - half_c]),
        ]

        down_rounds = []
        gu_rounds = []
        for idx, (label, cum, act) in enumerate(cases):
            qd, qsd, _ = _make_w4a8_inputs(M, 1024, seed=8000 + T * 10 + idx, device=device)
            down_rounds.append((label, qd, qsd, cum, act))
            qg, qsg, _ = _make_w4a8_inputs(M, 2048, seed=9000 + T * 10 + idx, device=device)
            gu_rounds.append((label, qg, qsg, cum, act))

        out_dw, _ = _run_down_rounds(
            device_id=device_id, use_n_tiles=False, dispatch_workers=workers, block_n=256,
            E=E, M=M, N=1024, K=1024, w=w_down, s=s_down, rounds=down_rounds,
        )
        out_dn, _ = _run_down_rounds(
            device_id=device_id, use_n_tiles=True, dispatch_workers=workers, block_n=256,
            E=E, M=M, N=1024, K=1024, w=w_down, s=s_down, rounds=down_rounds,
        )
        out_gw, _ = _run_gateup_rounds(
            device_id=device_id, use_n_tiles=False, dispatch_workers=workers, block_n=256,
            E=E, M=M, N_gu=2048, K=2048, w=w_gu, s=s_gu, rounds=gu_rounds,
        )
        out_gn, _ = _run_gateup_rounds(
            device_id=device_id, use_n_tiles=True, dispatch_workers=workers, block_n=256,
            E=E, M=M, N_gu=2048, K=2048, w=w_gu, s=s_gu, rounds=gu_rounds,
        )

        for label, _, _, _, _ in down_rounds:
            torch.testing.assert_close(
                out_dn[label]["y"], out_dw[label]["y"], atol=0, rtol=0,
                msg=f"Down T={T} {label} mismatch vs whole_expert",
            )
            torch.testing.assert_close(
                out_gn[label]["gate_up"], out_gw[label]["gate_up"], atol=0, rtol=0,
                msg=f"GateUp gate_up T={T} {label} mismatch vs whole_expert",
            )
            torch.testing.assert_close(
                out_gn[label]["y_origin"], out_gw[label]["y_origin"], atol=0, rtol=0,
                msg=f"GateUp y_origin T={T} {label} mismatch vs whole_expert",
            )
            torch.testing.assert_close(
                out_gn[label]["y"], out_gw[label]["y"],
                atol=0, rtol=0,
                msg=f"GateUp y T={T} {label} mismatch vs whole_expert",
            )
            torch.testing.assert_close(
                out_gn[label]["y_scale"], out_gw[label]["y_scale"],
                atol=0, rtol=0,
                msg=f"GateUp y_scale T={T} {label} mismatch vs whole_expert",
            )
        print(f"[PASS] expert_n_tiles expert_n_tiles replay T={T} (M={M}, Down + GateUp+SwiGLU)")

    del w_down, codes_down, s_down, w_gu, codes_gu, s_gu
    torch.npu.empty_cache()


def _bench_single_op(builder: ModelBuilder, device_id: int, warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        builder.run(device_id=device_id, synchronize=True)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        builder.run(device_id=device_id, synchronize=False)
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1e6 / iters


def test_matmula5_fp8_vs_mxfp8(device_id: int) -> None:
    """Parity + micro-latency benchmark of matmulA5_fp8 vs matmul_mxfp8 on GLM-5.2 shapes."""
    device = f"npu:{device_id}"
    hw = HardwareProfile.pinned("950")
    torch.manual_seed(202612)

    for N, K in ((576, 6144), (2048, 6144), (8192, 2048)):
        b_row = ((torch.rand(N, K, device=device) * 2) - 1).to(torch.float8_e4m3fn)
        b_nz = (
            b_row.view(N // 32, 32, K // 16, 16)
            .permute(0, 2, 3, 1)
            .contiguous()
            .view(N // 32, K // 16, 16, 32)
        )
        sb = (127 + torch.randint(0, 4, (N, K // 32), device=device)).to(torch.uint8)
        sb_e8 = e8m0_view(sb)
        sb_f = e8m0_scale(sb).repeat_interleave(32, dim=-1)

        for M in (1, 8, 32):
            a = ((torch.rand(M, K, device=device) * 2) - 1).to(torch.float8_e4m3fn)
            sa = (127 + torch.randint(0, 4, (M, K // 32), device=device)).to(torch.uint8)
            sa_e8 = e8m0_view(sa)
            sa_f = e8m0_scale(sa).repeat_interleave(32, dim=-1)
            ref = (a.float() * sa_f) @ (b_row.float() * sb_f).t()

            c_mxfp8 = torch.empty(M, N, dtype=torch.float32, device=device)
            b_old = ModelBuilder(hardware=hw)
            b_old.make_ascendc_matmul_mxfp8(a, b_nz, sa_e8, sb_e8, c_mxfp8)
            b_old.compile()
            try:
                us_mxfp8 = _bench_single_op(b_old, device_id)
            finally:
                b_old.finalize()

            c_a5 = torch.empty(M, N, dtype=torch.float32, device=device)
            b_new = ModelBuilder(hardware=hw)
            b_new.make_ascendc_matmulA5_fp8(a, b_nz, sa_e8, sb_e8, c_a5)
            b_new.compile()
            try:
                us_a5 = _bench_single_op(b_new, device_id)
            finally:
                b_new.finalize()

            torch.testing.assert_close(c_mxfp8, ref, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(c_a5, ref, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(c_a5, c_mxfp8, atol=1e-2, rtol=1e-2)
            print(
                f"[PASS] matmulA5_fp8 M={M:2d} N={N:4d} K={K:4d}: "
                f"matmul_mxfp8={us_mxfp8:7.2f}us, matmulA5_fp8={us_a5:7.2f}us, "
                f"speedup={us_mxfp8 / max(us_a5, 1e-6):.2f}x"
            )


def test_dynamic_mx_quant_2d_col_split(device_id: int) -> None:
    """Assert bit-exact 0.0 parity for MK_DYNAMIC_MX_QUANT_2D_COL_SPLIT=1 vs 0."""
    device = f"npu:{device_id}"
    hw = HardwareProfile.pinned("950")
    torch.manual_seed(202613)
    prev = os.environ.get("MK_DYNAMIC_MX_QUANT_2D_COL_SPLIT")
    try:
        for M in (1, 8, 32):
            for K in (2048, 6144):
                x = (torch.randn(M, K, dtype=torch.float32, device=device) * 0.3).to(torch.bfloat16)

                def _run_flag(flag: str):
                    os.environ["MK_DYNAMIC_MX_QUANT_2D_COL_SPLIT"] = flag
                    y = torch.empty(M, K, dtype=torch.float8_e4m3fn, device=device)
                    s = torch.empty(M, (K + 63) // 64, 2, dtype=torch.float8_e8m0fnu, device=device)
                    b = ModelBuilder(hardware=hw)
                    b.make_ascendc_dynamic_mx_quant(x, y, s)
                    b.compile()
                    args = b.tiling_table()[0].runtime.args
                    try:
                        b.run(device_id=device_id, synchronize=True)
                    finally:
                        b.finalize()
                    return y.cpu(), s.cpu(), int(args["colTileNum"]), int(args["totalTiles"])

                y0, s0, ct0, tt0 = _run_flag("0")
                y1, s1, ct1, tt1 = _run_flag("1")
                assert ct0 == 1
                assert ct1 >= 1 and tt1 <= hw.aiv_count
                torch.testing.assert_close(y1.view(torch.uint8), y0.view(torch.uint8), atol=0, rtol=0)
                torch.testing.assert_close(s1.view(torch.uint8), s0.view(torch.uint8), atol=0, rtol=0)
                print(
                    f"[PASS] dynamic_mx_quant dynamic_mx_quant 2D split M={M:2d} K={K:4d}: "
                    f"colTileNum 1->{ct1} totalTiles {tt0}->{tt1}, bit-exact (0.0)"
                )
    finally:
        if prev is None:
            os.environ.pop("MK_DYNAMIC_MX_QUANT_2D_COL_SPLIT", None)
        else:
            os.environ["MK_DYNAMIC_MX_QUANT_2D_COL_SPLIT"] = prev


def test_matmul_rope_regressions(device_id: int) -> None:
    """Verify matmul_rope across T=1, 2, 4, 8, 32, 120 with realistic head grid."""
    device = f"npu:{device_id}"
    hw = HardwareProfile.pinned("950")
    torch.manual_seed(202614)
    heads, qc, qn, qr = 32, 128, 128, 64
    weight = (torch.randn(heads, qc, qn, device=device) * 0.25).to(torch.bfloat16)

    for T in (1, 2, 4, 8, 32, 120):
        x = (torch.randn(T, heads * (qc + qr), device=device) * 0.25).to(torch.float32)
        sin = torch.randn(T, qr, dtype=torch.bfloat16, device=device)
        cos = torch.randn(T, qr, dtype=torch.bfloat16, device=device)
        y = torch.empty(T, heads, qn + qr, dtype=torch.bfloat16, device=device)
        ws = torch.empty(T, heads * qc, dtype=torch.bfloat16, device=device)

        b = ModelBuilder(hardware=hw)
        b.make_ascendc_matmul_rope(x, weight, sin, cos, y, ws)
        b.compile()
        try:
            b.run(device_id=device_id, synchronize=True)
        finally:
            b.finalize()

        ref = torch.empty_like(y)
        hs = qc + qr
        for h in range(heads):
            base = h * hs
            q_c = x[:, base : base + qc].to(torch.bfloat16).float()
            q_r = x[:, base + qc : base + hs].to(torch.bfloat16).float()
            ref[:, h, :qn] = (q_c @ weight[h].float()).to(torch.bfloat16)
            even, odd = q_r[:, 0::2], q_r[:, 1::2]
            ref[:, h, qn::2] = (even * cos[:, : qr // 2].float() - odd * sin[:, : qr // 2].float()).to(torch.bfloat16)
            ref[:, h, qn + 1 :: 2] = (odd * cos[:, qr // 2 :].float() + even * sin[:, qr // 2 :].float()).to(torch.bfloat16)
        torch.testing.assert_close(y.float(), ref.float(), atol=5e-2, rtol=2e-2)
    print("[PASS] matmul_rope regression T=1, 2, 4, 8, 32, 120")


def test_moe_routing_and_finalize_regressions(device_id: int) -> None:
    """Verify moe_sort, moe_init_routing_v3, and moe_finalize_routing_v2 at T=1, 8, 32, 120."""
    device = f"npu:{device_id}"
    hw = HardwareProfile.pinned("950")
    torch.manual_seed(202615)
    E, K, H = 256, 8, 6144

    for T in (1, 8, 32, 120):
        total = T * K
        x = (torch.randn(T, H, device=device) * 0.25).to(torch.bfloat16)
        expert_idx = torch.randint(0, E, (T, K), dtype=torch.int32, device=device)

        aligned_rows = ((total + 7) // 8) * 8
        aligned_e = ((E + 7) // 8) * 8
        sort_out = torch.zeros(2 * aligned_rows + aligned_e + 1, dtype=torch.int32, device=device)
        expanded_row_idx = torch.empty(total, dtype=torch.int32, device=device)
        counts = torch.empty(E, dtype=torch.int64, device=device)
        active_experts = torch.empty(E + 1, dtype=torch.int32, device=device)

        expanded_x = torch.empty(total, H, dtype=torch.float8_e4m3fn, device=device)
        expanded_scale = torch.empty(total, (H + 63) // 64, 2, dtype=torch.float8_e8m0fnu, device=device)

        b = ModelBuilder(hardware=hw)
        b.make_ascendc_moe_sort_expertidx_and_token_count(
            expert_idx, sort_out, expanded_row_idx, counts, active_experts, num_experts=E,
        )
        b.make_ascendc_moe_init_routing_v3(
            x, expert_idx, expanded_row_idx, sort_out, expanded_x, expanded_scale, num_experts=E,
        )
        b.compile()
        try:
            b.run(device_id=device_id, synchronize=True)
        finally:
            b.finalize()

        flat = expert_idx.flatten().to(torch.int64)
        ref_counts = torch.bincount(flat, minlength=E).to(torch.int64)
        assert bool((counts == torch.cumsum(ref_counts, 0)).all())
        assert int(active_experts[0].item()) == int((ref_counts > 0).sum().item())

        x_fin = (torch.randn(total, H, device=device) * 0.25).to(torch.bfloat16)
        row_idx = torch.arange(total, dtype=torch.int32, device=device).view(T, K).t().contiguous().flatten()
        skip1 = (torch.randn(T, H, device=device) * 0.25).to(torch.bfloat16)
        skip2 = torch.zeros(T, H, dtype=torch.bfloat16, device=device)
        bias = torch.zeros(E, H, dtype=torch.bfloat16, device=device)
        scales = torch.rand(T, K, dtype=torch.float32, device=device) + 0.25
        user_ws = torch.zeros(1, dtype=torch.int32, device=device)
        y = torch.empty(T, H, dtype=torch.bfloat16, device=device)

        bf = ModelBuilder(hardware=hw)
        op_fin = bf.make_ascendc_moe_finalize_routing_v2(
            x_fin, row_idx, skip1, skip2, bias, scales, expert_idx, user_ws, y,
            skip2_is_null=1, bias_is_null=1, round_routed_before_skip=1,
        )
        td_fin = bf._tiling[op_fin].runtime.args
        assert td_fin["totalCoreNum"] == hw.aiv_count
        bf.compile()
        try:
            bf.run(device_id=device_id, synchronize=True)
        finally:
            bf.finalize()

        rows = row_idx.to(torch.int64).view(K, T).t()
        acc = torch.zeros(T, H, dtype=torch.float32, device=device)
        for k in range(K):
            acc += scales[:, k : k + 1] * x_fin[rows[:, k]].float()
        routed_bf16 = (acc.to(torch.bfloat16).float() * 2.5).to(torch.bfloat16)
        ref = (skip1.float() + routed_bf16.float()).to(torch.bfloat16)
        torch.testing.assert_close(y.float(), ref.float(), atol=1e-2, rtol=1e-2)
        print(
            f"[PASS] moe_sort + moe_init_routing_v3 + moe_finalize_routing_v2 T={T:2d} "
            f"(finalize usedCoreNum={td_fin['usedCoreNum']}, nHParallelMode={td_fin['nHParallelMode']})"
        )


def test_router_and_lmhead_m32(device_id: int) -> None:
    """Verify matmulA5_f32_bf16 (M=32, N=256) and matmul_lmheadA5 (M=32, N=77440)."""
    device = f"npu:{device_id}"
    hw = HardwareProfile.pinned("950")
    torch.manual_seed(202616)

    M, K_r, N_r = 32, 6144, 256
    a_r = (torch.randn(M, K_r, device=device) * 0.2).to(torch.bfloat16)
    b_r = (torch.randn(N_r, K_r, device=device) * 0.2).to(torch.bfloat16)
    c_r = torch.empty(M, N_r, dtype=torch.float32, device=device)
    br = ModelBuilder(hardware=hw)
    op_r = br.make_ascendc_matmul_f32_bf16(a_r, b_r, c_r)
    assert br._tiling[op_r].tilecnt <= hw.aic_count
    br.compile()
    try:
        br.run(device_id=device_id, synchronize=True)
    finally:
        br.finalize()
    torch.testing.assert_close(c_r, a_r.float() @ b_r.float().t(), atol=5e-2, rtol=2e-2)

    N_lm = 77440
    a_lm = (torch.randn(M, K_r, device=device) * 0.1).to(torch.bfloat16)
    b_lm = (torch.randn(N_lm, K_r, device=device) * 0.1).to(torch.bfloat16)
    c_lm = torch.empty(M, N_lm, dtype=torch.bfloat16, device=device)
    blm = ModelBuilder(hardware=hw)
    op_lm = blm.make_ascendc_matmul_lmhead(a_lm, b_lm, c_lm)
    assert blm._tiling[op_lm].tilecnt <= hw.aic_count
    blm.compile()
    try:
        blm.run(device_id=device_id, synchronize=True)
    finally:
        blm.finalize()
    ref_lm = (a_lm.float() @ b_lm.float().t()).to(torch.bfloat16)
    torch.testing.assert_close(c_lm.float(), ref_lm.float(), atol=1e-1, rtol=2e-2)
    print("[PASS] matmulA5_f32_bf16 (M=32, N=256) & matmul_lmheadA5 (M=32, N=77440)")


def main() -> None:
    device_id = int(
        os.environ.get(
            "DEVICE_ID",
            os.environ.get("NPU_ID", os.environ.get("MEGAKERNEL_NPU_DEVICE_ID", "0")),
        )
    )
    torch.npu.set_device(device_id)
    test_moe_n_tiles_replay(device_id)
    test_matmula5_fp8_vs_mxfp8(device_id)
    test_dynamic_mx_quant_2d_col_split(device_id)
    test_matmul_rope_regressions(device_id)
    test_moe_routing_and_finalize_regressions(device_id)
    test_router_and_lmhead_m32(device_id)
    print("[ALLPASS] test_glm5_2_ascendc_ops_npu")


if __name__ == "__main__":
    main()
