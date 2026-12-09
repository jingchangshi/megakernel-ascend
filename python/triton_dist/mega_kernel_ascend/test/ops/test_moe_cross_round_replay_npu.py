# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""On-device cross-round MoE routing/sort and end-to-end chain replay verification."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import tempfile

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from triton_dist.language.extra.ascend.device_export import DeviceFunction
from triton_dist.mega_kernel_ascend.models_blade.compiler import ensure_mega_backend_registered
from triton_dist.mega_kernel_ascend.models_blade.decentralized_runner import (
    OpSpec,
    TaskSpec,
    build_static_schedule,
    compile_decentralized_kernel,
    validate_static_schedule_invariants,
)
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions
from triton_dist.mega_kernel_ascend.test.ops.test_ascendc_cube_mix import (
    e8m0_view,
    mx_dequant,
    mx_quant,
    quant_w4_nz,
)

_ARCH = "Ascend950PR_9579"


@triton.jit
def _dirty_ub_aiv(ios, args, tileid, tilecnt):
    """Leave non-zero int64 / float32 residues across 64 KB of AIV0 UB before moe_sort."""
    io = ios.to(tl.pointer_type(tl.uint64))
    seed_ptr = tl.load(io).to(tl.pointer_type(tl.int64))
    out_ptr = tl.load(io + 1).to(tl.pointer_type(tl.int64))
    # Touch 4096 int64s (32 KB) in UB with non-zero bits before exiting.
    offs = tl.arange(0, 4096)
    vals = tl.load(seed_ptr + offs)
    acc = vals * 3 + 0x10203
    tl.store(out_ptr + offs, acc)


def _compile_ta_aiv(fn, symbol: str, tmpdir: Path, arch: str = _ARCH) -> DeviceFunction:
    lib = triton.compile(
        ASTSource(fn, {"ios": "u64", "args": "u64", "tileid": "i32", "tilecnt": "i32"}),
        target=GPUTarget("npu", arch, 0),
        options={
            "disable_auto_inject_block_sync": True,
            "num_stages": 1,
            "emit": "obj",
            "output_file": str(tmpdir / f"{symbol}.o"),
            "export_symbol": symbol,
        },
    )
    return DeviceFunction(lib, "aiv", arch)


def _routing_sequences(num_tokens: int, topk: int, num_experts: int) -> list[tuple[str, torch.Tensor]]:
    """Build >32 legal routing matrices covering many->few, few->many, disjoint, and cycle-back."""
    rng = random.Random(202603)
    patterns: list[tuple[str, list[int]]] = []
    # 1) Start with max distinct experts (min(T*K, E)), then shrink sharply and grow back
    max_distinct = min(num_tokens * topk, num_experts)
    init_vals = [i % max_distinct for i in range(num_tokens * topk)]
    patterns.append(("init_many", init_vals))
    patterns.append(("shrink_to_1", [3 for _ in range(num_tokens * topk)]))
    if max_distinct >= 16:
        patterns.append(("grow_to_16", [i % 16 for i in range(num_tokens * topk)]))
    patterns.append(("shrink_to_2", [7 if (i & 1) else 251 for i in range(num_tokens * topk)]))
    patterns.append(("grow_max", [i % max_distinct for i in range(num_tokens * topk)]))
    # 2) Same active count across disjoint expert ID bands
    band_size = min(8, max_distinct)
    for step_base in (0, 64, 128, 192, 248):
        patterns.append((
            f"disjoint_band_{step_base}",
            [(step_base + (i % band_size)) % num_experts for i in range(num_tokens * topk)],
        ))
    # 3) Fill to >= 36 rounds alternating high -> low -> random -> disjoint -> return to init
    step = 0
    while len(patterns) < 35:
        target_active = (1, 4, 2, 16, 1, 8, 32, 3, max_distinct)[step % 9]
        target_active = max(1, min(target_active, num_experts))
        chosen = sorted(rng.sample(range(num_experts), target_active))
        vals = [chosen[i % target_active] for i in range(num_tokens * topk)]
        patterns.append((f"rand_{step}_act_{target_active}", vals))
        step += 1
    patterns.append(("return_init", list(init_vals)))

    out: list[tuple[str, torch.Tensor]] = []
    for label, vals in patterns:
        assert len(vals) == num_tokens * topk
        assert len(set(vals)) >= 1
        out.append((label, torch.tensor(vals, dtype=torch.int32).reshape(num_tokens, topk)))
    return out


def test_standalone_sort_ub_residue_replay(device_id: int) -> None:
    """Run 36+ cross-round routing changes right after UB-polluting AIV0 op with reused buffers."""
    device = torch.device(f"npu:{device_id}")
    hw = HardwareProfile.pinned("950")
    E, K = 256, 8

    for T in (8, 1):
        total = T * K
        # Allocate fixed capacity buffers; poison once before round 1 and NEVER zero between rounds.
        expert_idx = torch.zeros((T, K), dtype=torch.int32, device=device)
        sort_out = torch.full((total * 2 + E * 2,), -777, dtype=torch.int32, device=device)
        expanded_row_idx = torch.full((total,), -555, dtype=torch.int32, device=device)
        counts = torch.full((E,), 1234567, dtype=torch.int64, device=device)
        active_experts = torch.full((E + 1,), -333, dtype=torch.int32, device=device)

        ub_seed = torch.arange(1, 4097, dtype=torch.int64, device=device) * 977 + 13
        ub_out = torch.empty((4096,), dtype=torch.int64, device=device)

        # Also test two sequential moe_sort tasks in the SAME kernel launch on AIV0
        # (simulating Layer L and Layer L+1 sharing physical AIV0 UB without launch boundary).
        expert_idx_b = torch.zeros((T, K), dtype=torch.int32, device=device)
        sort_out_b = torch.full((total * 2 + E * 2,), -777, dtype=torch.int32, device=device)
        expanded_row_idx_b = torch.full((total,), -555, dtype=torch.int32, device=device)
        counts_b = torch.full((E,), 1234567, dtype=torch.int64, device=device)
        active_experts_b = torch.full((E + 1,), -333, dtype=torch.int32, device=device)

        probe_builder = ModelBuilder(memory_policy="external", hardware=hw)
        probe_builder.make_ascendc_moe_sort_expertidx_and_token_count(
            expert_idx, sort_out, expanded_row_idx, counts, active_experts
        )
        sort_args = probe_builder._tiling[0].packed_args
        sort_tilecnt = int(probe_builder._tiling[0].tilecnt)
        assert sort_tilecnt == 1
        probe_builder.finalize()

        with tempfile.TemporaryDirectory(prefix=f"moe_sort_ub_t{T}_") as tmp:
            fn_dirty = _compile_ta_aiv(_dirty_ub_aiv, "dirty_ub_aiv", Path(tmp), _ARCH)
            ops = [
                OpSpec(op_id=0, name="dirty_ub_aiv", core_mode="aiv", device_fn=fn_dirty),
                OpSpec(
                    op_id=1,
                    name="moe_sort",
                    core_mode="aiv",
                    ascendc_symbol="dtile_ascendc_moe_sort_expertidx_and_token_count",
                ),
            ]
            # Bind both tasks sequentially on (core_group=0, role="aiv0") so moe_sort
            # inherits the physical UB left behind by _dirty_ub_aiv.
            tasks = [
                TaskSpec(
                    task_id=0,
                    op_name="dirty_ub_aiv",
                    core_group=0,
                    role="aiv0",
                    ios_ptrs=(ub_seed.data_ptr(), ub_out.data_ptr()),
                    args_bytes=b"",
                    tile_id=0,
                    tile_count=1,
                    deps=(),
                ),
                TaskSpec(
                    task_id=1,
                    op_name="moe_sort",
                    core_group=0,
                    role="aiv0",
                    ios_ptrs=(
                        expert_idx.data_ptr(),
                        sort_out.data_ptr(),
                        expanded_row_idx.data_ptr(),
                        counts.data_ptr(),
                        active_experts.data_ptr(),
                    ),
                    args_bytes=sort_args,
                    tile_id=0,
                    tile_count=1,
                    deps=(0,),
                ),
                TaskSpec(
                    task_id=2,
                    op_name="moe_sort",
                    core_group=0,
                    role="aiv0",
                    ios_ptrs=(
                        expert_idx_b.data_ptr(),
                        sort_out_b.data_ptr(),
                        expanded_row_idx_b.data_ptr(),
                        counts_b.data_ptr(),
                        active_experts_b.data_ptr(),
                    ),
                    args_bytes=sort_args,
                    tile_id=0,
                    tile_count=1,
                    deps=(1,),
                ),
            ]
            compiled = compile_decentralized_kernel(
                ops, launch_mode="mix", slot_stride=16, use_dcci=True,
            )
            sched = build_static_schedule(
                tasks, ops, num_core_groups=1, launch_mode="mix",
                completion_mode="per_role", slot_stride=16, device=device, include_debug=False,
            )
            validate_static_schedule_invariants(sched, tasks, ops)

            sequences = _routing_sequences(T, K, E)
            active_counts_seen = set()
            shrink_cpu = torch.full((T, K), 3, dtype=torch.int32)
            expert_idx_b.copy_(shrink_cpu.to(device))
            for r, (label, routing_cpu) in enumerate(sequences, start=1):
                expert_idx.copy_(routing_cpu.to(device))
                # Alternate second task between shrink(1 expert) and disjoint(1 expert=200)
                if r % 2 == 1:
                    second_cpu = torch.full((T, K), 3, dtype=torch.int32)
                else:
                    second_cpu = torch.full((T, K), 200, dtype=torch.int32)
                expert_idx_b.copy_(second_cpu.to(device))
                compiled.launch(sched, expected_gen=r)
                torch.npu.synchronize()

                # Check back-to-back Task 2 (shrink on same AIV0 core in same launch!)
                ref_b = torch.bincount(second_cpu.flatten().to(torch.int64), minlength=E).to(torch.int64)
                ref_b_cum = torch.cumsum(ref_b, 0)
                ref_b_act = torch.nonzero(ref_b > 0).flatten().to(torch.int32)
                assert int(active_experts_b[0].item()) == ref_b_act.numel(), (
                    f"[T={T} round={r} {label}->same_launch_task2] activeCount mismatch: "
                    f"got={int(active_experts_b[0].item())}, expected={ref_b_act.numel()}, "
                    f"first_ids={active_experts_b[:10].cpu().tolist()}"
                )
                assert bool((counts_b.cpu() == ref_b_cum).all()), (
                    f"[T={T} round={r} {label}->same_launch_task2] cumulative UB residue corruption! "
                    f"got[:10]={counts_b[:10].cpu().tolist()} vs expected[:10]={ref_b_cum[:10].tolist()}"
                )

                flat = routing_cpu.flatten().to(torch.int64)
                ref_counts = torch.bincount(flat, minlength=E).to(torch.int64)
                ref_cumsum = torch.cumsum(ref_counts, 0)
                ref_active = torch.nonzero(ref_counts > 0).flatten().to(torch.int32)
                active_counts_seen.add(ref_active.numel())

                got_active_cnt = int(active_experts[0].item())
                assert got_active_cnt == ref_active.numel(), (
                    f"[T={T} round={r} {label}] activeCount mismatch: "
                    f"got={got_active_cnt}, expected={ref_active.numel()}, "
                    f"active_prefix={active_experts[:10].cpu().tolist()}"
                )
                got_active_ids = active_experts[1:got_active_cnt + 1].cpu()
                assert bool((got_active_ids == ref_active).all()), (
                    f"[T={T} round={r} {label}] activeExperts prefix mismatch: "
                    f"got={got_active_ids.tolist()}, expected={ref_active.tolist()}"
                )
                got_counts = counts.cpu()
                assert bool((got_counts == ref_cumsum).all()), (
                    f"[T={T} round={r} {label}] cumulative groupList mismatch! "
                    f"first bad idx={(got_counts != ref_cumsum).nonzero()[:5].flatten().tolist()} "
                    f"got={got_counts[(got_counts != ref_cumsum).nonzero()[:5].flatten()].tolist()} "
                    f"expected={ref_cumsum[(got_counts != ref_cumsum).nonzero()[:5].flatten()].tolist()}"
                )
                perm = sort_out[total:2 * total].cpu().to(torch.int64)
                sorted_exp = sort_out[:total].cpu().to(torch.int64)
                assert bool((sorted_exp == flat[perm]).all()), f"[T={T} round={r} {label}] sorted_exp != flat[perm]"
                inv = torch.empty_like(perm)
                inv[perm] = torch.arange(total, dtype=torch.int64)
                ref_row_idx = inv.view(T, K).t().contiguous().flatten().to(torch.int32)
                got_row_idx = expanded_row_idx.cpu()
                assert bool((got_row_idx == ref_row_idx).all()), f"[T={T} round={r} {label}] expandedRowIdx mismatch"

            print(
                f"[PASS] standalone UB-polluted moe_sort T={T},K={K}: "
                f"{len(sequences)} rounds, distinct_active_counts={sorted(active_counts_seen)}",
                flush=True,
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

    N, K = routing_cpu.shape
    rows = row_idx_cpu.to(torch.int64).view(K, N).t()
    acc = torch.zeros((N, down_deq_cpu.shape[1]), dtype=torch.float32)
    for k in range(K):
        acc += topk_w.cpu()[:, k:k + 1] * down_bf16[rows[:, k]].float()
    routed_bf16 = acc.to(torch.bfloat16).float()
    scaled_bf16 = (routed_bf16 * 2.5).to(torch.bfloat16).float()
    final_ref = (skip1.cpu().to(torch.bfloat16).float() + scaled_bf16).to(torch.bfloat16)
    return down_bf16, final_ref


def test_planned_moe_chain_cross_round_replay(device_id: int) -> None:
    """Run persistent decentralized ModelBuilder MoE chain across 32 dynamic routing rounds."""
    device = torch.device(f"npu:{device_id}")
    hw = HardwareProfile.pinned("950")
    E, H, M_E, T, K = 256, 6144, 128, 8, 8
    total = T * K
    aligned = ((total + 7) // 8) * 8

    torch.manual_seed(11)
    x_in = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    expert_idx = torch.zeros((T, K), dtype=torch.int32, device=device)
    topk_w = (torch.full((T, K), 1.0 / K, dtype=torch.float32, device=device)).contiguous()
    skip1 = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.1).contiguous()
    skip_empty = torch.empty((0, H), dtype=torch.bfloat16, device=device)
    bias_empty = torch.empty((0, H), dtype=torch.bfloat16, device=device)

    up_w, up_codes, up_deq = quant_w4_nz(torch.randn(E, 2 * M_E, H, device=device) * 0.25)
    up_s = e8m0_view(up_codes.reshape(E, 2 * M_E, -1, 2))
    up_deq_cpu = up_deq.cpu()
    down_w, down_codes, down_deq = quant_w4_nz(torch.randn(E, H, M_E, device=device) * 0.25)
    down_s = e8m0_view(down_codes.reshape(E, H, -1, 2))
    down_deq_cpu = down_deq.cpu()

    # Sentinel-initialized outputs reused across all rounds without clearing between launches.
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
    down_out = torch.full((total, H), 3.0, dtype=torch.bfloat16, device=device)
    ready_dn = torch.zeros((E,), dtype=torch.int64, device=device)
    finalize_ws = torch.zeros((16 * 1024 * 1024 // 4,), dtype=torch.int32, device=device)
    final_out = torch.full((T, H), -5.0, dtype=torch.bfloat16, device=device)

    builder = ModelBuilder(
        memory_policy="external",
        hardware=hw,
        tiling_options=TilingOptions(prune=False),
        execution_backend="decentralized",
    )
    try:
        builder.make_ascendc_moe_sort_expertidx_and_token_count(expert_idx, order, inverse, cumulative, active)
        builder.make_ascendc_moe_init_routing_v3(x_in, expert_idx, inverse, order, expanded, exp_scale, E)
        builder.make_ascendc_grouped_matmul_gateup_swiglu_quant(
            expanded, up_w, cumulative, exp_scale, up_s, active, active,
            gate_up, q, qs, y_origin, ready_up, expert_tile_count=32,
        )
        builder.make_ascendc_grouped_matmul_down(
            q, down_w, cumulative, qs, down_s, active, ready_up,
            down_out, ready_dn, expert_tile_count=32,
        )
        builder.make_ascendc_moe_finalize_routing_v2(
            down_out, inverse, skip1, skip_empty, bias_empty, topk_w, expert_idx,
            finalize_ws, final_out, skip2_is_null=1, bias_is_null=1, round_routed_before_skip=1,
        )
        builder.compile()

        sequences = _routing_sequences(T, K, E)[:32]
        for label, routing_cpu in sequences:
            expert_idx.copy_(routing_cpu.to(device))
            builder.run(device_id=device_id, synchronize=True)

            flat = routing_cpu.flatten().to(torch.int64)
            ref_counts = torch.bincount(flat, minlength=E).to(torch.int64)
            ref_cumsum = torch.cumsum(ref_counts, 0)
            ref_active = torch.nonzero(ref_counts > 0).flatten().to(torch.int32)
            assert int(active[0].item()) == ref_active.numel(), f"[{label}] activeCount {active[0].item()} != {ref_active.numel()}"
            assert bool((active[1:ref_active.numel() + 1].cpu() == ref_active).all()), f"[{label}] active prefix mismatch"
            assert bool((cumulative.cpu() == ref_cumsum).all()), f"[{label}] cumulative mismatch"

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
            # Check finalize isolation at strict 1/32 tolerance and end-to-end chain within 2-stage MX compounding.
            rows_cpu = inverse.cpu().to(torch.int64).view(K, T).t()
            down_got_cpu = down_out.cpu()
            acc_iso = torch.zeros((T, H), dtype=torch.float32)
            for k_idx in range(K):
                acc_iso += topk_w.cpu()[:, k_idx:k_idx + 1] * down_got_cpu[rows_cpu[:, k_idx]].float()
            final_iso = (skip1.cpu().to(torch.bfloat16).float() + (acc_iso.to(torch.bfloat16).float() * 2.5).to(torch.bfloat16).float()).to(torch.bfloat16)
            torch.testing.assert_close(final_out.cpu().float(), final_iso.float(), rtol=1 / 32, atol=1 / 32)
            torch.testing.assert_close(final_out.cpu().float(), final_ref.float(), rtol=1 / 16, atol=0.5)
        print(f"[PASS] Persistent decentralized MoE end-to-end chain ({len(sequences)} rounds, no buffer zeroing)", flush=True)
    finally:
        builder.finalize()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    ensure_mega_backend_registered()
    test_standalone_sort_ub_residue_replay(args.device)
    test_planned_moe_chain_cross_round_replay(args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
