# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""On-device NPU correctness, canary, replay, and concurrent y_scale tests for MoE GateUp N-tiles."""
from __future__ import annotations

import argparse
import os

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.models_blade.compiler import ensure_mega_backend_registered
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions
from triton_dist.mega_kernel_ascend.test.ops.test_ascendc_cube_mix import (
    e8m0_view,
    mx_dequant,
    mx_quant,
    quant_w4_nz,
)
from triton_dist.mega_kernel_ascend.test.ops.test_grouped_matmul_w4a8_swiglu_quant_blade import (
    dequantize,
    mx_quantize,
)


def _routing_case(label: str, E: int, M: int, expert_ids: list[int], counts: list[int]):
    """Build deterministic grouped activation metadata for MoE GateUp tests."""
    assert len(expert_ids) == len(counts)
    assert sum(counts) <= M
    cum = torch.zeros((E,), dtype=torch.int64)
    if counts:
        prev = 0
        count_map = dict(zip(expert_ids, counts))
        for eid in range(E):
            prev += count_map.get(eid, 0)
            cum[eid] = prev
    act = torch.zeros((E + 1,), dtype=torch.int32)
    act[0] = len(expert_ids)
    for idx, eid in enumerate(expert_ids):
        act[1 + idx] = eid
    return label, cum, act


def _make_inputs(M: int, K: int, seed: int, device: torch.device):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_f = torch.randn((M, K), generator=gen, dtype=torch.float32) * 0.25
    q, q_codes = mx_quant(x_f.to(device))
    qs = e8m0_view(q_codes.reshape(M, K // 64, 2))
    x_deq_cpu = mx_dequant(q.cpu(), q_codes.cpu()).float()
    return q.contiguous(), qs.contiguous(), x_deq_cpu


def _quant_w4_nz_chunked(
    E: int, N: int, K: int, *, seed: int, device: torch.device, return_deq: bool = True, chunk: int = 8
):
    """Quantize [E, N, K] weights via quant_w4_nz in small expert chunks to bound NPU HBM."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    k_blk = K // 32
    n_blk = (N + 15) // 16
    bytes_per_expert = k_blk * n_blk * 16 * 16
    w_out = torch.zeros((E, k_blk, n_blk, 16, 32), dtype=torch.uint8, device=device)
    codes_out = torch.empty((E, N, K // 32), dtype=torch.uint8, device=device)
    deq_out = torch.empty((E, N, K), dtype=torch.bfloat16) if return_deq else None
    w_out_flat = w_out.view(-1)
    for e0 in range(0, E, chunk):
        e1 = min(E, e0 + chunk)
        w_cpu = torch.randn((e1 - e0, N, K), generator=gen, dtype=torch.float32) * 0.25
        wc, cc, dc = quant_w4_nz(w_cpu.to(device))
        chunk_bytes = (e1 - e0) * bytes_per_expert
        w_out_flat[e0 * bytes_per_expert : e1 * bytes_per_expert].copy_(wc.view(-1)[:chunk_bytes])
        codes_out[e0:e1].copy_(cc)
        if deq_out is not None:
            deq_out[e0:e1].copy_(dc[:, :N, :].cpu().to(torch.bfloat16))
        del w_cpu, wc, cc, dc
    torch.npu.empty_cache()
    return w_out, codes_out, deq_out


def _cpu_gateup_ref(
    x_deq_cpu: torch.Tensor,
    w_deq_cpu: torch.Tensor,
    cum_cpu: torch.Tensor,
    act_cpu: torch.Tensor,
    M: int,
    N_gu: int,
):
    I = N_gu // 2
    ref_gu = torch.zeros((M, N_gu), dtype=torch.bfloat16)
    a_cnt = int(act_cpu[0].item())
    for ordinal in range(a_cnt):
        eid = int(act_cpu[1 + ordinal].item())
        end = int(cum_cpu[eid].item())
        start = 0 if eid == 0 else int(cum_cpu[eid - 1].item())
        if end > start:
            ref_gu[start:end] = (x_deq_cpu[start:end] @ w_deq_cpu[eid].float().t()).to(torch.bfloat16)
    gu_f = ref_gu.float()
    act_p, up_p = gu_f[:, :I], gu_f[:, I:]
    ref_yo = (act_p / (1.0 + torch.exp(-act_p)) * up_p).to(torch.bfloat16)
    return ref_gu, ref_yo


def _run_gateup_rounds(
    *,
    device_id: int,
    use_n_tiles: bool,
    dispatch_workers: int,
    block_n: int,
    E: int,
    M: int,
    N_gu: int,
    K: int,
    w: torch.Tensor,
    s: torch.Tensor,
    rounds: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    guard_elems: int = 0,
    num_partitions: int = 1,
):
    device = torch.device(f"npu:{device_id}")
    hw = HardwareProfile.pinned("950")
    I = N_gu // 2

    q_buf = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=device)
    qs_buf = e8m0_view(torch.empty((M, K // 64, 2), dtype=torch.uint8, device=device))
    cum_buf = torch.zeros((E,), dtype=torch.int64, device=device)
    act_buf = torch.zeros((E + 1,), dtype=torch.int32, device=device)
    dep_buf = torch.zeros((E,), dtype=torch.int64, device=device)
    ready_buf = torch.zeros((E,), dtype=torch.int64, device=device)

    sentinel_bf16 = 13.5
    sentinel_u8 = 0x5A
    gu_arena = torch.full((guard_elems + M * N_gu + guard_elems,), sentinel_bf16, dtype=torch.bfloat16, device=device)
    gu_buf = gu_arena[guard_elems : guard_elems + M * N_gu].view(M, N_gu)
    y_arena = torch.full((guard_elems + M * I + guard_elems,), sentinel_u8, dtype=torch.uint8, device=device)
    y_buf = y_arena[guard_elems : guard_elems + M * I].view(M, I).view(torch.float8_e4m3fn)
    ys_arena = torch.full(
        (guard_elems + M * (I // 32) + guard_elems,), sentinel_u8, dtype=torch.uint8, device=device
    )
    ys_buf = e8m0_view(ys_arena[guard_elems : guard_elems + M * (I // 32)].view(M, I // 64, 2))
    yo_arena = torch.full((guard_elems + M * I + guard_elems,), sentinel_bf16, dtype=torch.bfloat16, device=device)
    yo_buf = yo_arena[guard_elems : guard_elems + M * I].view(M, I)

    builder = ModelBuilder(
        memory_policy="external",
        hardware=hw,
        tiling_options=TilingOptions(prune=False),
        execution_backend="decentralized",
    )
    outputs = {}
    meta = {}
    try:
        if use_n_tiles:
            builder.make_ascendc_grouped_matmul_gateup_swiglu_quant_n_tiles(
                q_buf, w, cum_buf, qs_buf, s, act_buf, dep_buf,
                gu_buf, y_buf, ys_buf, yo_buf, ready_buf,
                dispatch_workers=dispatch_workers, block_n=block_n,
                num_partitions=num_partitions,
            )
            expected_sym = "dtile_ascendc_grouped_matmul_w4a8_swiglu_n_tiles"
        else:
            builder.make_ascendc_grouped_matmul_gateup_swiglu_quant(
                q_buf, w, cum_buf, qs_buf, s, act_buf, dep_buf,
                gu_buf, y_buf, ys_buf, yo_buf, ready_buf,
                expert_tile_count=dispatch_workers,
            )
            expected_sym = "dtile_ascendc_grouped_matmul_w4a8_swiglu"
        builder.compile()

        catalog = builder._decentralized_catalog
        syms = [op.ascendc_symbol for op in catalog.ops]
        assert syms == [expected_sym], f"expected [{expected_sym}], got {syms}"
        meta["symbol"] = syms[0]

        for r_idx, (label, q_r, qs_r, cum_r, act_r) in enumerate(rounds):
            q_buf.copy_(q_r)
            qs_buf.view(torch.uint8).copy_(qs_r.view(torch.uint8))
            cum_buf.copy_(cum_r.to(device))
            act_buf.copy_(act_r.to(device))
            if r_idx == 0:
                gu_arena.fill_(sentinel_bf16)
                y_arena.fill_(sentinel_u8)
                ys_arena.fill_(sentinel_u8)
                yo_arena.fill_(sentinel_bf16)
            builder.run(device_id=device_id, synchronize=True)
            torch.npu.synchronize()
            if r_idx == 0:
                meta["logical_tasks"] = len(builder._runtime_session._tasks)

            if guard_elems > 0:
                torch.testing.assert_close(
                    gu_arena[:guard_elems].cpu(),
                    torch.full((guard_elems,), sentinel_bf16, dtype=torch.bfloat16), atol=0, rtol=0,
                )
                torch.testing.assert_close(
                    gu_arena[guard_elems + M * N_gu :].cpu(),
                    torch.full((guard_elems,), sentinel_bf16, dtype=torch.bfloat16), atol=0, rtol=0,
                )
                assert bool((y_arena[:guard_elems].cpu() == sentinel_u8).all())
                assert bool((y_arena[guard_elems + M * I :].cpu() == sentinel_u8).all())
                assert bool((ys_arena[:guard_elems].cpu() == sentinel_u8).all())
                assert bool((ys_arena[guard_elems + M * (I // 32) :].cpu() == sentinel_u8).all())
                torch.testing.assert_close(
                    yo_arena[:guard_elems].cpu(),
                    torch.full((guard_elems,), sentinel_bf16, dtype=torch.bfloat16), atol=0, rtol=0,
                )
                torch.testing.assert_close(
                    yo_arena[guard_elems + M * I :].cpu(),
                    torch.full((guard_elems,), sentinel_bf16, dtype=torch.bfloat16), atol=0, rtol=0,
                )

            active_cnt = int(act_r[0].item())
            active_rows = int(cum_r[-1].item()) if active_cnt > 0 else 0
            outputs[label] = {
                "gate_up": gu_buf.cpu().clone(),
                "y": y_buf.view(torch.uint8).cpu().clone(),
                "y_e4m3": y_buf.cpu().clone(),
                "y_scale": ys_buf.view(torch.uint8).cpu().clone(),
                "y_origin": yo_buf.cpu().clone(),
                "active_rows": active_rows,
            }
    finally:
        builder.finalize()
    return outputs, meta


def run_moe_gateup_n_tiles_npu(device_id: int) -> None:
    torch.npu.set_device(device_id)
    ensure_mega_backend_registered()
    device = torch.device(f"npu:{device_id}")
    hw = HardwareProfile.pinned("950")
    workers = hw.aic_count

    for shape_tag, E, M, K, I in (
        ("TP2_I1024", 256, 8, 6144, 1024),
        ("TP1_I2048", 256, 8, 6144, 2048),
    ):
        N_gu = 2 * I
        w, codes, w_deq_cpu = _quant_w4_nz_chunked(
            E, N_gu, K, seed=(501 if I == 1024 else 602), device=device, return_deq=True,
        )
        s = e8m0_view(codes.reshape(E, N_gu, -1, 2)).contiguous()

        # Standard topk=8 bands + empty drain + 32 concurrent-row y_scale stress rounds
        # (active=1 with rows=8 AND rows=1 hammers sub-32B DataCopyPad yScale writes across cores).
        cases = [
            _routing_case("std_unique_band_0_7", E, M, [0, 1, 2, 3, 4, 5, 6, 7], [1] * 8),
            _routing_case("std_unique_band_248_255", E, M, [248, 249, 250, 251, 252, 253, 254, 255], [1] * 8),
            _routing_case("boundary_empty_act0_drain", E, M, [], []),
            _routing_case("std_unique_strided_8", E, M, [5, 39, 73, 107, 141, 175, 209, 243], [1] * 8),
        ]
        for r in range(16):
            eid = (r * 13 + 7) % E
            cases.append(_routing_case(f"stress_rows8_r{r:02d}", E, M, [eid], [8]))
            cases.append(_routing_case(f"stress_rows1_r{r:02d}", E, M, [eid], [1]))
        cases.append(_routing_case("replay_back_to_0_7", E, M, [0, 1, 2, 3, 4, 5, 6, 7], [1] * 8))

        rounds = []
        refs = {}
        for idx, (label, cum, act) in enumerate(cases):
            q_r, qs_r, x_deq = _make_inputs(M, K, seed=2000 + idx, device=device)
            rounds.append((label, q_r, qs_r, cum, act))
            refs[label] = _cpu_gateup_ref(x_deq, w_deq_cpu, cum, act, M, N_gu)

        out_whole, meta_whole = _run_gateup_rounds(
            device_id=device_id, use_n_tiles=False, dispatch_workers=workers, block_n=256,
            E=E, M=M, N_gu=N_gu, K=K, w=w, s=s, rounds=rounds, guard_elems=2048,
        )
        assert meta_whole["symbol"] == "dtile_ascendc_grouped_matmul_w4a8_swiglu"

        for bn in (256, 128):
            out_nt, meta_nt = _run_gateup_rounds(
                device_id=device_id, use_n_tiles=True, dispatch_workers=workers, block_n=bn,
                E=E, M=M, N_gu=N_gu, K=K, w=w, s=s, rounds=rounds, guard_elems=2048,
            )
            assert meta_nt["symbol"] == "dtile_ascendc_grouped_matmul_w4a8_swiglu_n_tiles"
            assert meta_nt["logical_tasks"] == workers

            for label, _, _, _, _ in rounds:
                for key in ("gate_up", "y", "y_scale", "y_origin"):
                    torch.testing.assert_close(
                        out_nt[label][key], out_whole[label][key], atol=0, rtol=0,
                        msg=f"{shape_tag}[bn={bn}][{label}] output={key} not bit-exact vs whole_expert",
                    )
                active_rows = out_nt[label]["active_rows"]
                if active_rows > 0:
                    ref_gu, ref_yo = refs[label]
                    torch.testing.assert_close(
                        out_nt[label]["gate_up"][:active_rows].float(),
                        ref_gu[:active_rows].float(),
                        atol=1 / 16, rtol=1 / 32,
                        msg=f"{shape_tag}[bn={bn}][{label}] gate_up CPU ref mismatch",
                    )
                    torch.testing.assert_close(
                        out_nt[label]["y_origin"][:active_rows].float(),
                        ref_yo[:active_rows].float(),
                        atol=1 / 16, rtol=1 / 32,
                        msg=f"{shape_tag}[bn={bn}][{label}] y_origin CPU ref mismatch",
                    )
                    ref_y_q, ref_s_q = mx_quantize(out_nt[label]["y_origin"][:active_rows])
                    got_codes = out_nt[label]["y_scale"][:active_rows]
                    torch.testing.assert_close(
                        got_codes, ref_s_q, atol=0, rtol=0,
                        msg=f"{shape_tag}[bn={bn}][{label}] y_scale vs CANN OCP ref",
                    )
                    got_deq = dequantize(out_nt[label]["y_e4m3"][:active_rows], got_codes)
                    ref_deq = dequantize(ref_y_q, ref_s_q)
                    unit = torch.exp2(ref_s_q.reshape(active_rows, -1).float() - 127.0).repeat_interleave(32, -1)
                    torch.testing.assert_close(
                        got_deq / unit, ref_deq / unit, atol=0.125, rtol=0.125,
                        msg=f"{shape_tag}[bn={bn}][{label}] y vs CANN OCP ref",
                    )
            print(f"[PASS] {shape_tag} bn={bn}: {len(rounds)} rounds all 4 outputs bit-exact (0.0) & ref-checked")
        del w, codes, s, w_deq_cpu, out_whole
        torch.npu.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device-id", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    args = parser.parse_args()
    run_moe_gateup_n_tiles_npu(args.device_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
