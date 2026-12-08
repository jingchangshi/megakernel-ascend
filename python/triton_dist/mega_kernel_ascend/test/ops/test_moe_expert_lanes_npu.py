# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""On-device NPU correctness & parity tests for parameterized MoE expert lanes (28 vs 32)."""
from __future__ import annotations

import argparse
import os

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions
from triton_dist.mega_kernel_ascend.test.ops.test_ascendc_cube_mix import (
    e8m0_view,
    mx_dequant,
    mx_quant,
    quant_w4_nz,
)


def _cpu_moe_chain_ref(
    *,
    expanded_x_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    routing_cpu: torch.Tensor,
    topk_w: torch.Tensor,
    up_deq_cpu: torch.Tensor,
    down_deq_cpu: torch.Tensor,
    skip1: torch.Tensor,
    row_idx_cpu: torch.Tensor,
    cumulative_cpu: torch.Tensor,
    active_cpu: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute independent CPU reference for grouped gateup+swiglu+down+finalize from exact sort."""
    total = routing_cpu.numel()
    a_up = mx_dequant(
        expanded_x_fp8.cpu(),
        scale_a.cpu().view(torch.uint8).reshape(total, -1),
    )

    ends = cumulative_cpu.tolist()
    act_cnt = int(active_cpu[0])
    gate_up = torch.zeros((total, up_deq_cpu.shape[1]), dtype=torch.float32)
    for exp_id in active_cpu[1:act_cnt + 1].tolist():
        s0 = ends[exp_id - 1] if exp_id else 0
        s1 = ends[exp_id]
        gate_up[s0:s1] = a_up[s0:s1] @ up_deq_cpu[exp_id].t()

    gate, up = gate_up.to(torch.bfloat16).float().chunk(2, -1)
    swiglu = (gate / (1.0 + torch.exp(-gate)) * up).to(torch.bfloat16)
    inter_q, inter_qs = mx_quant(swiglu.float())
    a_dn = mx_dequant(inter_q, inter_qs)

    down_ref = torch.zeros((total, down_deq_cpu.shape[1]), dtype=torch.float32)
    for exp_id in active_cpu[1:act_cnt + 1].tolist():
        s0 = ends[exp_id - 1] if exp_id else 0
        s1 = ends[exp_id]
        down_ref[s0:s1] = a_dn[s0:s1] @ down_deq_cpu[exp_id].t()
    down_bf16 = down_ref.to(torch.bfloat16)

    n_tokens, topk = routing_cpu.shape
    rows = row_idx_cpu.to(torch.int64).view(topk, n_tokens).t()
    acc = torch.zeros((n_tokens, down_deq_cpu.shape[1]), dtype=torch.float32)
    for k in range(topk):
        acc += topk_w.cpu()[:, k:k + 1] * down_bf16[rows[:, k]].float()
    routed_bf16 = acc.to(torch.bfloat16).float()
    scaled_bf16 = (routed_bf16 * 2.5).to(torch.bfloat16).float()
    final_ref = (skip1.cpu().to(torch.bfloat16).float() + scaled_bf16).to(torch.bfloat16)
    return down_bf16, final_ref


def _build_routing_matrix(T: int, K: int, E: int, active: int, *, skewed: bool = False, offset: int = 0) -> torch.Tensor:
    """Build deterministic legal routing matrix with exact `active` distinct expert IDs."""
    total = T * K
    assert 1 <= active <= min(total, E)
    selected = [(offset + i * 7) % E for i in range(E)][:E]
    unique_ids = []
    seen = set()
    for val in selected:
        if val not in seen:
            seen.add(val)
            unique_ids.append(val)
        if len(unique_ids) == active:
            break
    if not skewed or active == 1:
        vals = [unique_ids[i % active] for i in range(total)]
    else:
        hot_rows = total - (active - 1)
        vals = [unique_ids[0]] * hot_rows + unique_ids[1:]
    mat = torch.tensor(vals, dtype=torch.int32).reshape(T, K)
    assert len(set(vals)) == active
    return mat


def _run_moe_chain_case(
    *,
    device_id: int,
    lanes: int,
    T: int,
    K: int,
    E: int,
    H: int,
    M_E: int,
    x_in: torch.Tensor,
    skip1: torch.Tensor,
    topk_w: torch.Tensor,
    up_w: torch.Tensor,
    up_s: torch.Tensor,
    down_w: torch.Tensor,
    down_s: torch.Tensor,
    up_deq_cpu: torch.Tensor,
    down_deq_cpu: torch.Tensor,
    routings: list[tuple[str, torch.Tensor]],
    unfused: bool = False,
) -> dict[str, dict[str, torch.Tensor]]:
    device = torch.device(f"npu:{device_id}")
    hw = HardwareProfile.pinned("950")
    total = T * K
    aligned = ((total + 7) // 8) * 8

    expert_idx = torch.zeros((T, K), dtype=torch.int32, device=device)
    skip_empty = torch.empty((0, H), dtype=torch.bfloat16, device=device)
    bias_empty = torch.empty((0, H), dtype=torch.bfloat16, device=device)

    order = torch.full((2 * aligned + 512,), -999, dtype=torch.int32, device=device)
    inverse = torch.full((total,), -888, dtype=torch.int32, device=device)
    cumulative = torch.full((E,), 777777, dtype=torch.int64, device=device)
    active = torch.full((E + 1,), -444, dtype=torch.int32, device=device)
    expanded = torch.empty((total, H), dtype=torch.float8_e4m3fn, device=device)
    exp_scale = torch.empty((total, H // 64, 2), dtype=torch.uint8, device=device)
    gate_up = torch.empty((total, 2 * M_E), dtype=torch.bfloat16, device=device)
    q = torch.empty((total, M_E), dtype=torch.float8_e4m3fn, device=device)
    qs = torch.empty((total, M_E // 64, 2), dtype=torch.uint8, device=device)
    y_origin = torch.empty((total, M_E), dtype=torch.bfloat16, device=device)
    ready_up = torch.zeros((E,), dtype=torch.int64, device=device)
    ready_swi = torch.zeros((E,), dtype=torch.int64, device=device)
    down_out = torch.full((total, H), 3.0, dtype=torch.bfloat16, device=device)
    ready_dn = torch.zeros((E,), dtype=torch.int64, device=device)
    finalize_ws = torch.zeros((16 * 1024 * 1024 // 4,), dtype=torch.int32, device=device)
    final_out = torch.full((T, H), -5.0, dtype=torch.bfloat16, device=device)

    builder = ModelBuilder(
        memory_policy="external",
        hardware=hw,
        tiling_options=TilingOptions(prune=False),
    )
    results: dict[str, dict[str, torch.Tensor]] = {}
    try:
        builder.make_ascendc_moe_sort_expertidx_and_token_count(
            expert_idx, order, inverse, cumulative, active,
        )
        init_op = builder.make_ascendc_moe_init_routing_v3(
            x_in, expert_idx, inverse, order, expanded, exp_scale, num_experts=E,
        )
        if unfused:
            # Reuse grouped_matmul_down for gate_up projection to match the
            # skip-inactive callback's unfused 3-op chain ABI.
            up_op = builder.make_ascendc_grouped_matmul_down(
                expanded, up_w, cumulative, exp_scale, up_s, active, active,
                gate_up, ready_up, expert_tile_count=lanes,
            )
            builder.make_ascendc_swiglu_group_quant(
                gate_up, cumulative, ready_up, q, qs, y_origin, ready_swi,
                expert_tile_count=lanes,
            )
            down_op = builder.make_ascendc_grouped_matmul_down(
                q, down_w, cumulative, qs, down_s, active, ready_swi,
                down_out, ready_dn, expert_tile_count=lanes,
            )
        else:
            up_op = builder.make_ascendc_grouped_matmul_gateup_swiglu_quant(
                expanded, up_w, cumulative, exp_scale, up_s, active, active,
                gate_up, q, qs, y_origin, ready_up, expert_tile_count=lanes,
            )
            down_op = builder.make_ascendc_grouped_matmul_down(
                q, down_w, cumulative, qs, down_s, active, ready_up,
                down_out, ready_dn, expert_tile_count=lanes,
            )
        builder.make_ascendc_moe_finalize_routing_v2(
            down_out, inverse, skip1, skip_empty, bias_empty, topk_w, expert_idx,
            finalize_ws, final_out, skip2_is_null=1, bias_is_null=1,
            round_routed_before_skip=1,
        )

        builder.register_inactive_expert_group(init_op, up_op, down_op)
        cb_meta = builder.configure_inactive_expert_dispatch(True)
        assert cb_meta["moe_experts_per_tile"] == lanes, (
            f"expected moe_experts_per_tile={lanes}, got {cb_meta}"
        )
        run_kwargs: dict = {
            "device_id": device_id,
            "synchronize": True,
            "callback_path": "libskip_inactive_callback.so",
            "aicpu_block_dim": 1,
            "num_experts": cb_meta["num_experts"],
            "skip_steps": cb_meta["skip_steps"],
            "moe_experts_per_tile": cb_meta["moe_experts_per_tile"],
            "inactive_expert_groups": cb_meta["inactive_expert_groups"],
        }

        builder.compile()

        for label, routing_cpu in routings:
            expert_idx.copy_(routing_cpu.to(device))
            builder.run(**run_kwargs)

            flat = routing_cpu.flatten().to(torch.int64)
            ref_counts = torch.bincount(flat, minlength=E).to(torch.int64)
            ref_cumsum = torch.cumsum(ref_counts, 0)
            ref_active = torch.nonzero(ref_counts > 0).flatten().to(torch.int32)
            assert int(active[0].item()) == ref_active.numel()
            assert bool((active[1:ref_active.numel() + 1].cpu() == ref_active).all())
            assert bool((cumulative.cpu() == ref_cumsum).all())

            if label == routings[0][0] or "check_ref" in label:
                down_ref, final_ref = _cpu_moe_chain_ref(
                    expanded_x_fp8=expanded,
                    scale_a=exp_scale,
                    routing_cpu=routing_cpu,
                    topk_w=topk_w,
                    up_deq_cpu=up_deq_cpu,
                    down_deq_cpu=down_deq_cpu,
                    skip1=skip1,
                    row_idx_cpu=inverse.cpu(),
                    cumulative_cpu=ref_cumsum,
                    active_cpu=torch.cat([torch.tensor([ref_active.numel()], dtype=torch.int32), ref_active]),
                )
                torch.testing.assert_close(down_out.cpu().float(), down_ref.float(), rtol=1 / 32, atol=1 / 32)
                torch.testing.assert_close(final_out.cpu().float(), final_ref.float(), rtol=1 / 16, atol=0.5)

            results[label] = {
                "final_out": final_out.cpu().clone(),
                "down_out": down_out.cpu().clone(),
                "gate_up": gate_up.cpu().clone(),
                "q": q.view(torch.uint8).cpu().clone(),
                "qs": qs.cpu().clone(),
                "cumulative": cumulative.cpu().clone(),
                "active_experts": active.cpu().clone(),
            }
    finally:
        builder.finalize()
    return results


def _assert_bit_exact_suite(lhs_name: str, lhs: dict, rhs_name: str, rhs: dict) -> None:
    keys = ("final_out", "down_out", "gate_up", "q", "qs", "cumulative", "active_experts")
    assert set(lhs.keys()) == set(rhs.keys())
    for label in lhs:
        for key in keys:
            t0, t1 = lhs[label][key], rhs[label][key]
            torch.testing.assert_close(
                t0, t1, atol=0, rtol=0,
                msg=f"{lhs_name} vs {rhs_name} mismatch on [{label}].{key}",
            )


def run_moe_expert_lanes_npu(device_id: int) -> None:
    device = torch.device(f"npu:{device_id}")
    E, H, M_E, K = 256, 6144, 128, 8

    torch.manual_seed(17)
    up_w, up_codes, up_deq = quant_w4_nz(torch.randn(E, 2 * M_E, H, device=device) * 0.25)
    up_s = e8m0_view(up_codes.reshape(E, 2 * M_E, -1, 2))
    up_deq_cpu = up_deq.cpu()
    down_w, down_codes, down_deq = quant_w4_nz(torch.randn(E, H, M_E, device=device) * 0.25)
    down_s = e8m0_view(down_codes.reshape(E, H, -1, 2))
    down_deq_cpu = down_deq.cpu()

    suite_configs = [
        (
            1,
            [
                ("T1_act8_check_ref", _build_routing_matrix(1, K, E, 8)),
                ("T1_act1_shrink_check_ref", _build_routing_matrix(1, K, E, 1, offset=19)),
                ("T1_act8_disjoint", _build_routing_matrix(1, K, E, 8, offset=200)),
            ],
            False,
        ),
        (
            8,
            [
                ("T8_act64_unif_check_ref", _build_routing_matrix(8, K, E, 64)),
                ("T8_act29_wrap", _build_routing_matrix(8, K, E, 29, skewed=True, offset=5)),
                ("T8_act28_exact_check_ref", _build_routing_matrix(8, K, E, 28, skewed=True, offset=13)),
                ("T8_act27_under", _build_routing_matrix(8, K, E, 27, offset=100)),
                ("T8_act8_shrink", _build_routing_matrix(8, K, E, 8, skewed=True, offset=228)),
                ("T8_act1_shrink_check_ref", _build_routing_matrix(8, K, E, 1, offset=251)),
                ("T8_act33_regrow", _build_routing_matrix(8, K, E, 33, skewed=True, offset=77)),
                ("T8_act32_exact", _build_routing_matrix(8, K, E, 32, offset=16)),
                ("T8_act28_band2", _build_routing_matrix(8, K, E, 28, offset=128)),
            ],
            False,
        ),
        (
            32,
            [
                ("T32_act256_all_check_ref", _build_routing_matrix(32, K, E, 256)),
                ("T32_act64_skew_check_ref", _build_routing_matrix(32, K, E, 64, skewed=True, offset=11)),
                ("T32_act33_wrap", _build_routing_matrix(32, K, E, 33, offset=42)),
                ("T32_act32_exact", _build_routing_matrix(32, K, E, 32, skewed=True, offset=88)),
                ("T32_act29_wrap", _build_routing_matrix(32, K, E, 29, offset=140)),
                ("T32_act28_exact", _build_routing_matrix(32, K, E, 28, skewed=True, offset=180)),
                ("T32_act27_under", _build_routing_matrix(32, K, E, 27, offset=215)),
                ("T32_act1_shrink_check_ref", _build_routing_matrix(32, K, E, 1, offset=3)),
            ],
            False,
        ),
        (
            8,
            [
                ("T8_unfused_act64_check_ref", _build_routing_matrix(8, K, E, 64)),
                ("T8_unfused_act29_skew", _build_routing_matrix(8, K, E, 29, skewed=True, offset=21)),
                ("T8_unfused_act8_shrink_check_ref", _build_routing_matrix(8, K, E, 8, offset=173)),
            ],
            True,
        ),
    ]

    for T, routings, unfused in suite_configs:
        x_in = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
        skip1 = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.1).contiguous()
        topk_w = torch.full((T, K), 1.0 / K, dtype=torch.float32, device=device).contiguous()

        runs = {}
        for lanes in (32, 28):
            runs[lanes] = _run_moe_chain_case(
                device_id=device_id,
                lanes=lanes,
                T=T,
                K=K,
                E=E,
                H=H,
                M_E=M_E,
                x_in=x_in,
                skip1=skip1,
                topk_w=topk_w,
                up_w=up_w,
                up_s=up_s,
                down_w=down_w,
                down_s=down_s,
                up_deq_cpu=up_deq_cpu,
                down_deq_cpu=down_deq_cpu,
                routings=routings,
                unfused=unfused,
            )

        _assert_bit_exact_suite(
            f"aicpu28(T={T},unfused={unfused})", runs[28],
            f"aicpu32(T={T},unfused={unfused})", runs[32],
        )
        print(
            f"[PASS] MoE lane bit-exact parity (28 vs 32): "
            f"T={T}, unfused={unfused}, cases={[name for name, _ in routings]}",
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    run_moe_expert_lanes_npu(args.device)
    print("[PASS] test_moe_expert_lanes_npu")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
