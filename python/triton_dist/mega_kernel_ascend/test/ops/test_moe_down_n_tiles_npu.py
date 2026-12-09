# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""On-device NPU correctness, canary, replay, and cache tests for MoE Down N-tiles."""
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


def _routing_case(label: str, E: int, M: int, expert_ids: list[int], counts: list[int]):
    """Build deterministic grouped activation metadata for MoE Down tests."""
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


def _cpu_down_ref(
    x_deq_cpu: torch.Tensor,
    w_deq_cpu: torch.Tensor,
    cum_cpu: torch.Tensor,
    act_cpu: torch.Tensor,
    M: int,
    N: int,
) -> torch.Tensor:
    ref = torch.zeros((M, N), dtype=torch.bfloat16)
    a_cnt = int(act_cpu[0].item())
    for ordinal in range(a_cnt):
        eid = int(act_cpu[1 + ordinal].item())
        end = int(cum_cpu[eid].item())
        start = 0 if eid == 0 else int(cum_cpu[eid - 1].item())
        if end > start:
            ref[start:end] = (x_deq_cpu[start:end] @ w_deq_cpu[eid].float().t()).to(torch.bfloat16)
    return ref


def _run_down_rounds(
    *,
    device_id: int,
    use_n_tiles: bool,
    dispatch_workers: int,
    block_n: int,
    E: int,
    M: int,
    N: int,
    K: int,
    w: torch.Tensor,
    s: torch.Tensor,
    rounds: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    guard_elems: int = 0,
    sentinel_val: float = 13.5,
    num_partitions: int = 1,
):
    device = torch.device(f"npu:{device_id}")
    hw = HardwareProfile.pinned("950")

    q_buf = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=device)
    qs_buf = e8m0_view(torch.empty((M, K // 64, 2), dtype=torch.uint8, device=device))
    cum_buf = torch.zeros((E,), dtype=torch.int64, device=device)
    act_buf = torch.zeros((E + 1,), dtype=torch.int32, device=device)
    dep_buf = torch.zeros((E,), dtype=torch.int64, device=device)
    ready_buf = torch.zeros((E,), dtype=torch.int64, device=device)

    arena = torch.full((guard_elems + M * N + guard_elems,), sentinel_val, dtype=torch.bfloat16, device=device)
    y_buf = arena[guard_elems : guard_elems + M * N].view(M, N)
    assert y_buf.is_contiguous()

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
            op_id = builder.make_ascendc_grouped_matmul_down_n_tiles(
                q_buf, w, cum_buf, qs_buf, s, act_buf, dep_buf, y_buf, ready_buf,
                dispatch_workers=dispatch_workers, block_n=block_n,
                num_partitions=num_partitions,
            )
            expected_sym = "dtile_ascendc_grouped_matmul_w4a8_n_tiles"
        else:
            op_id = builder.make_ascendc_grouped_matmul_down(
                q_buf, w, cum_buf, qs_buf, s, act_buf, dep_buf, y_buf, ready_buf,
                expert_tile_count=dispatch_workers,
            )
            expected_sym = "dtile_ascendc_grouped_matmul_w4a8"
        builder.compile()

        catalog = builder._decentralized_catalog
        syms = [op.ascendc_symbol for op in catalog.ops]
        assert syms == [expected_sym], f"expected [{expected_sym}], got {syms}"
        meta["symbol"] = syms[0]
        meta["npubin_path"] = str(builder._megakernel_o_path)

        for round_idx, (label, q_r, qs_r, cum_r, act_r) in enumerate(rounds):
            q_buf.copy_(q_r)
            qs_buf.view(torch.uint8).copy_(qs_r.view(torch.uint8))
            cum_buf.copy_(cum_r.to(device))
            act_buf.copy_(act_r.to(device))
            if round_idx == 0:
                arena.fill_(sentinel_val)
            builder.run(device_id=device_id, synchronize=True)
            torch.npu.synchronize()
            if round_idx == 0:
                session = builder._runtime_session
                assert len(session._tasks) == dispatch_workers
                meta["logical_tasks"] = len(session._tasks)

            if guard_elems > 0:
                prefix = arena[:guard_elems].cpu()
                suffix = arena[guard_elems + M * N :].cpu()
                expected_canary = torch.full_like(prefix, sentinel_val)
                torch.testing.assert_close(prefix, expected_canary, atol=0, rtol=0)
                torch.testing.assert_close(suffix, torch.full_like(suffix, sentinel_val), atol=0, rtol=0)

            active_cnt = int(act_r[0].item())
            active_rows = int(cum_r[-1].item()) if active_cnt > 0 else 0
            outputs[label] = {
                "y": y_buf.cpu().clone(),
                "active_rows": active_rows,
            }
    finally:
        builder.finalize()
    return outputs, meta


def run_moe_down_n_tiles_npu(device_id: int) -> None:
    torch.npu.set_device(device_id)
    ensure_mega_backend_registered()
    device = torch.device(f"npu:{device_id}")
    hw = HardwareProfile.pinned("950")
    workers = hw.aic_count

    # 1. Real Decode T=1 model shapes: TP2 (K=1024, N=6144) and TP1 (K=2048, N=6144), E=256
    for shape_tag, E, M, K, N in (
        ("TP2_K1024_N6144", 256, 8, 1024, 6144),
        ("TP1_K2048_N6144", 256, 8, 2048, 6144),
    ):
        w, codes, w_deq_cpu = _quant_w4_nz_chunked(
            E, N, K, seed=(101 if K == 1024 else 202), device=device, return_deq=True,
        )
        s = e8m0_view(codes.reshape(E, N, -1, 2)).contiguous()

        # Standard topk=8 unique experts across bands + duplicate-route & empty boundary cases + cross-round replay
        cases = [
            _routing_case("std_unique_band_0_7", E, M, [0, 1, 2, 3, 4, 5, 6, 7], [1] * 8),
            _routing_case("boundary_dup_act1_4empty_workers", E, M, [19], [8]),
            _routing_case("std_unique_band_248_255", E, M, [248, 249, 250, 251, 252, 253, 254, 255], [1] * 8),
            _routing_case("boundary_dup_act2", E, M, [7, 251], [4, 4]),
            _routing_case("boundary_empty_act0_drain", E, M, [], []),
            _routing_case("std_unique_strided_8", E, M, [3, 37, 71, 105, 139, 173, 207, 241], [1] * 8),
            _routing_case("replay_back_to_0_7", E, M, [0, 1, 2, 3, 4, 5, 6, 7], [1] * 8),
        ]

        rounds = []
        refs = {}
        for idx, (label, cum, act) in enumerate(cases):
            q_r, qs_r, x_deq = _make_inputs(M, K, seed=1000 + idx, device=device)
            rounds.append((label, q_r, qs_r, cum, act))
            refs[label] = (_cpu_down_ref(x_deq, w_deq_cpu, cum, act, M, N), cum, act)

        out_whole, meta_whole = _run_down_rounds(
            device_id=device_id, use_n_tiles=False, dispatch_workers=workers, block_n=256,
            E=E, M=M, N=N, K=K, w=w, s=s, rounds=rounds,
        )
        out_ntiles, meta_ntiles = _run_down_rounds(
            device_id=device_id, use_n_tiles=True, dispatch_workers=workers, block_n=256,
            E=E, M=M, N=N, K=K, w=w, s=s, rounds=rounds,
        )
        assert meta_whole["symbol"] == "dtile_ascendc_grouped_matmul_w4a8"
        assert meta_ntiles["symbol"] == "dtile_ascendc_grouped_matmul_w4a8_n_tiles"
        assert meta_whole["logical_tasks"] == workers and meta_ntiles["logical_tasks"] == workers
        assert meta_whole["npubin_path"] != meta_ntiles["npubin_path"]

        for label, _, _, _, _ in rounds:
            y_w = out_whole[label]["y"]
            y_n = out_ntiles[label]["y"]
            torch.testing.assert_close(
                y_n, y_w, atol=0, rtol=0,
                msg=f"{shape_tag}[{label}] bit-exact mismatch vs whole_expert",
            )
            active_rows = out_ntiles[label]["active_rows"]
            if active_rows > 0:
                ref_y = refs[label][0][:active_rows]
                torch.testing.assert_close(
                    y_n[:active_rows].float(), ref_y.float(), rtol=1 / 32, atol=1 / 32,
                    msg=f"{shape_tag}[{label}] ref mismatch",
                )
        print(f"[PASS] {shape_tag}: {len(rounds)} rounds bit-exact (0.0) & ref-checked")
        del w, codes, s, w_deq_cpu, out_whole, out_ntiles
        torch.npu.empty_cache()

    # 2. Tail-block + sentinel output canary cases (N not a multiple of block_n=256)
    for tail_tag, N_tail in (("tail_640_rem128", 640), ("tail_272_rem16", 272)):
        E, M, K = 32, 8, 1024
        w_t, codes_t, _ = _quant_w4_nz_chunked(
            E, N_tail, K, seed=(303 + N_tail), device=device, return_deq=False,
        )
        s_t = e8m0_view(codes_t.reshape(E, N_tail, -1, 2)).contiguous()
        q_t, qs_t, _ = _make_inputs(M, K, seed=404 + N_tail, device=device)
        _, cum_t, act_t = _routing_case(tail_tag, E, M, [0, 3, 7, 11, 15, 19, 23, 31], [1] * 8)
        rounds_t = [(tail_tag, q_t, qs_t, cum_t, act_t)]

        out_w_t, _ = _run_down_rounds(
            device_id=device_id, use_n_tiles=False, dispatch_workers=workers, block_n=256,
            E=E, M=M, N=N_tail, K=K, w=w_t, s=s_t, rounds=rounds_t, guard_elems=4096,
        )
        out_n_t, _ = _run_down_rounds(
            device_id=device_id, use_n_tiles=True, dispatch_workers=workers, block_n=256,
            E=E, M=M, N=N_tail, K=K, w=w_t, s=s_t, rounds=rounds_t, guard_elems=4096,
        )
        torch.testing.assert_close(
            out_n_t[tail_tag]["y"], out_w_t[tail_tag]["y"], atol=0, rtol=0,
            msg=f"{tail_tag} bit-exact mismatch",
        )
        print(f"[PASS] {tail_tag}: tail mask + canary clean, bit-exact 0.0")

    # Compact [E, K/64, N/16, 16, 32] descriptor must also encode K=1024 on NPU.
    E_c, M_c, K_c, N_c = 256, 8, 1024, 6144
    w_exp, codes_c, w_deq_c = _quant_w4_nz_chunked(
        E_c, N_c, K_c, seed=707, device=device, return_deq=True,
    )
    w_compact = w_exp.view(-1)[: E_c * (K_c // 64) * (N_c // 16) * 16 * 32].view(
        E_c, K_c // 64, N_c // 16, 16, 32
    ).contiguous()
    s_c = e8m0_view(codes_c.reshape(E_c, N_c, -1, 2)).contiguous()
    q_c, qs_c, x_deq_c = _make_inputs(M_c, K_c, seed=808, device=device)
    _, cum_c, act_c = _routing_case("compact_fp4", E_c, M_c, [0, 3, 7, 11, 15, 19, 23, 31], [1] * 8)
    ref_c = _cpu_down_ref(x_deq_c, w_deq_c, cum_c, act_c, M_c, N_c)
    out_w_c, _ = _run_down_rounds(
        device_id=device_id, use_n_tiles=False, dispatch_workers=workers, block_n=256,
        E=E_c, M=M_c, N=N_c, K=K_c, w=w_exp, s=s_c,
        rounds=[("compact_fp4", q_c, qs_c, cum_c, act_c)],
    )
    out_n_c, _ = _run_down_rounds(
        device_id=device_id, use_n_tiles=True, dispatch_workers=workers, block_n=256,
        E=E_c, M=M_c, N=N_c, K=K_c, w=w_compact, s=s_c,
        rounds=[("compact_fp4", q_c, qs_c, cum_c, act_c)],
    )
    torch.testing.assert_close(
        out_n_c["compact_fp4"]["y"], out_w_c["compact_fp4"]["y"], atol=0, rtol=0,
        msg="compact_fp4 bit-exact mismatch vs expanded whole_expert",
    )
    active_c = out_n_c["compact_fp4"]["active_rows"]
    torch.testing.assert_close(
        out_n_c["compact_fp4"]["y"][:active_c].float(), ref_c[:active_c].float(),
        rtol=1 / 32, atol=1 / 32, msg="compact_fp4 ref mismatch",
    )
    print("[PASS] compact_fp4: [E,K/64,N/16,16,32] bit-exact 0.0 & ref-checked")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device-id", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    args = parser.parse_args()
    run_moe_down_n_tiles_npu(args.device_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
