# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""On-device NPU bit-exact parity tests for MoE T=120 3D n_tiles + hot-expert skew."""
from __future__ import annotations

import argparse
import os

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.models_blade.compiler import ensure_mega_backend_registered
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile
from triton_dist.mega_kernel_ascend.test.ops.test_ascendc_cube_mix import e8m0_view
from triton_dist.mega_kernel_ascend.test.ops.test_moe_down_n_tiles_npu import (
    _make_inputs,
    _quant_w4_nz_chunked,
    _routing_case,
    _run_down_rounds,
)
from triton_dist.mega_kernel_ascend.test.ops.test_moe_gateup_n_tiles_npu import (
    _run_gateup_rounds,
)


def _t120_cases(E: int) -> list[tuple[str, int, torch.Tensor, torch.Tensor]]:
    # 1) Uniform T=120 (M=960 across 32 experts, 30 rows each)
    uni32_ids = [i * (E // 32) for i in range(32)]
    # 2) Uniform T=120 (M=960 across 96 experts, 10 rows each)
    uni96_ids = [int(round(i * (E - 1) / 95)) for i in range(96)]
    # 3) Hot-expert skew at T=120 (m_e=120 on expert 7 + 840 rows across 28 experts -> M=960)
    skew_ids = sorted([7] + [16 + i * 7 for i in range(28)])
    skew_counts = [120 if eid == 7 else 30 for eid in skew_ids]
    assert sum(skew_counts) == 960

    cases = []
    for label, M, ids, cnts in (
        ("t120_uniform_32e", 960, uni32_ids, [30] * 32),
        ("t120_uniform_96e", 960, uni96_ids, [10] * 96),
        ("t120_hot120_skew", 960, skew_ids, skew_counts),
        ("decode_t1_unique8", 8, [0, 31, 63, 95, 127, 159, 191, 255], [1] * 8),
        ("decode_t1_hot8", 8, [19], [8]),
        ("decode_t1_empty", 8, [], []),
    ):
        _, cum, act = _routing_case(label, E, M, ids, cnts)
        cases.append((label, M, cum, act))
    return cases


def _verify_gateup_t120(device_id: int, device: torch.device, workers: int) -> None:
    E, N_gu, K = 256, 2048, 6144
    w, codes, _ = _quant_w4_nz_chunked(
        E, N_gu, K, seed=4101, device=device, return_deq=False, chunk=8
    )
    s = e8m0_view(codes.reshape(E, N_gu, -1, 2)).contiguous()

    # Split M=960 rounds and M=8 rounds cleanly so static graph shapes match
    all_cases = _t120_cases(E)
    for M_group in (960, 8):
        sub_cases = [c for c in all_cases if c[1] == M_group]
        rounds = []
        for idx, (label, M, cum, act) in enumerate(sub_cases):
            q_r, qs_r, _ = _make_inputs(M, K, seed=5000 + M + idx, device=device)
            rounds.append((label, q_r, qs_r, cum, act))

        out_whole, meta_whole = _run_gateup_rounds(
            device_id=device_id,
            use_n_tiles=False,
            dispatch_workers=workers,
            block_n=256,
            E=E,
            M=M_group,
            N_gu=N_gu,
            K=K,
            w=w,
            s=s,
            rounds=rounds,
            guard_elems=1024,
        )
        assert meta_whole["symbol"] == "dtile_ascendc_grouped_matmul_w4a8_swiglu"

        configs = [(1, 256), (1, 512), (4, 256), (7, 256), (7, 512)]
        for num_part, block_n in configs:
            out_nt, meta_nt = _run_gateup_rounds(
                device_id=device_id,
                use_n_tiles=True,
                dispatch_workers=workers,
                block_n=block_n,
                num_partitions=num_part,
                E=E,
                M=M_group,
                N_gu=N_gu,
                K=K,
                w=w,
                s=s,
                rounds=rounds,
                guard_elems=1024,
            )
            assert meta_nt["symbol"] == "dtile_ascendc_grouped_matmul_w4a8_swiglu_n_tiles"
            for label, _, _, _ in sub_cases:
                ref = out_whole[label]
                got = out_nt[label]
                act_rows = ref["active_rows"]
                assert got["active_rows"] == act_rows
                if act_rows > 0:
                    torch.testing.assert_close(
                        got["y"][:act_rows], ref["y"][:act_rows], atol=0, rtol=0
                    )
                    torch.testing.assert_close(
                        got["y_scale"][:act_rows], ref["y_scale"][:act_rows], atol=0, rtol=0
                    )
                    torch.testing.assert_close(
                        got["gate_up"][:act_rows], ref["gate_up"][:act_rows], atol=0, rtol=0
                    )
                    torch.testing.assert_close(
                        got["y_origin"][:act_rows], ref["y_origin"][:act_rows], atol=0, rtol=0
                    )
        del out_whole, rounds
        torch.npu.empty_cache()

    del w, codes, s
    torch.npu.empty_cache()


def _verify_gateup_aligned_tail_and_unaligned_rejection(
    device_id: int, device: torch.device, workers: int
) -> None:
    """Verify host admission rejects half_n=320 & UB-overflow 16384 and verifies tails 768 & 128."""
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import ShapeTensor
    from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._ext_loader import (
        load_op_tiling_ext,
        make_ctx,
    )

    E, K = 32, 2048
    uni_ids = list(range(32))
    skew_ids = list(range(29))
    skew_cnts = [120 if i == 7 else 30 for i in range(29)]
    sub_cases = []
    for label, M, ids, cnts in (
        ("tail_uniform_32e", 960, uni_ids, [30] * 32),
        ("tail_hot120_skew", 960, skew_ids, skew_cnts),
    ):
        _, cum, act = _routing_case(label, E, M, ids, cnts)
        sub_cases.append((label, M, cum, act))

    rounds = []
    for idx, (label, M, cum, act) in enumerate(sub_cases):
        q_r, qs_r, _ = _make_inputs(M, K, seed=5200 + idx, device=device)
        rounds.append((label, q_r, qs_r, cum, act))

    w_bad, codes_bad, _ = _quant_w4_nz_chunked(
        E, 640, K, seed=4201, device=device, return_deq=False, chunk=8
    )
    s_bad = e8m0_view(codes_bad.reshape(E, 640, -1, 2)).contiguous()
    for bad_bn in (128, 256, 512):
        rejected = False
        try:
            _run_gateup_rounds(
                device_id=device_id,
                use_n_tiles=True,
                dispatch_workers=workers,
                block_n=bad_bn,
                num_partitions=1,
                E=E,
                M=960,
                N_gu=640,
                K=K,
                w=w_bad,
                s=s_bad,
                rounds=rounds[:1],
                guard_elems=1024,
            )
        except ValueError:
            rejected = True
        assert rejected, f"Expected host admission to reject half_n=320 with block_n={bad_bn}"
    whole_rejected = False
    try:
        _run_gateup_rounds(
            device_id=device_id,
            use_n_tiles=False,
            dispatch_workers=workers,
            block_n=256,
            E=E,
            M=960,
            N_gu=640,
            K=K,
            w=w_bad,
            s=s_bad,
            rounds=rounds[:1],
            guard_elems=1024,
        )
    except ValueError:
        whole_rejected = True
    assert whole_rejected, "Expected whole_expert fallback to fail closed on half_n=320"
    del w_bad, codes_bad, s_bad

    # Verify half_n=block_n=16384 is rejected by both native tiling and Python builder admission.
    ext = load_op_tiling_ext("tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles")
    ctx_16k = make_ctx(
        "tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles",
        [
            ShapeTensor((8, K), torch.float8_e4m3fn),
            ShapeTensor((E, K // 32, 2048, 16, 32), torch.uint8),
            ShapeTensor((E,), torch.int64),
            ShapeTensor((8, K // 64, 2), torch.uint8),
            ShapeTensor((E, 32768, K // 64, 2), torch.uint8),
            ShapeTensor((E + 1,), torch.int32),
            ShapeTensor((E,), torch.int64),
        ],
        [
            ShapeTensor((8, 32768), torch.bfloat16),
            ShapeTensor((8, 16384), torch.float8_e4m3fn),
            ShapeTensor((8, 16384 // 64, 2), torch.uint8),
            ShapeTensor((8, 16384), torch.bfloat16),
            ShapeTensor((E,), torch.int64),
        ],
        attrs={"dispatch_workers": workers, "block_n": 16384, "num_partitions": 1},
    )
    ub_rejected = False
    try:
        ext.tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles_tiling(ctx_16k)
    except ValueError:
        ub_rejected = True
    assert ub_rejected, "Expected native n_tiles tiling to reject half_n=block_n=16384"

    N_gu = 1536
    w, codes, _ = _quant_w4_nz_chunked(
        E, N_gu, K, seed=4203, device=device, return_deq=False, chunk=8
    )
    s = e8m0_view(codes.reshape(E, N_gu, -1, 2)).contiguous()

    out_whole, meta_whole = _run_gateup_rounds(
        device_id=device_id,
        use_n_tiles=False,
        dispatch_workers=workers,
        block_n=256,
        E=E,
        M=960,
        N_gu=N_gu,
        K=K,
        w=w,
        s=s,
        rounds=rounds,
        guard_elems=1024,
    )
    assert meta_whole["symbol"] == "dtile_ascendc_grouped_matmul_w4a8_swiglu"

    out_nt, meta_nt = _run_gateup_rounds(
        device_id=device_id,
        use_n_tiles=True,
        dispatch_workers=workers,
        block_n=512,
        num_partitions=1,
        E=E,
        M=960,
        N_gu=N_gu,
        K=K,
        w=w,
        s=s,
        rounds=rounds,
        guard_elems=1024,
    )
    assert meta_nt["symbol"] == "dtile_ascendc_grouped_matmul_w4a8_swiglu_n_tiles"
    for label, _, _, _ in sub_cases:
        ref = out_whole[label]
        got = out_nt[label]
        act_rows = ref["active_rows"]
        assert got["active_rows"] == act_rows and act_rows > 0
        torch.testing.assert_close(got["y"][:act_rows], ref["y"][:act_rows], atol=0, rtol=0)
        torch.testing.assert_close(got["y_scale"][:act_rows], ref["y_scale"][:act_rows], atol=0, rtol=0)
        torch.testing.assert_close(
            got["gate_up"][:act_rows].view(torch.uint16),
            ref["gate_up"][:act_rows].view(torch.uint16),
            atol=0, rtol=0,
        )
        torch.testing.assert_close(
            got["y_origin"][:act_rows].view(torch.uint16),
            ref["y_origin"][:act_rows].view(torch.uint16),
            atol=0, rtol=0,
        )

    del out_whole, out_nt, rounds, w, codes, s

    # Verify half_n=128 whole_expert (with even rowFactor) vs n_tiles(block_n=128, P=1).
    E128, N_gu128, M128 = 4, 256, 32
    w128, codes128, _ = _quant_w4_nz_chunked(
        E128, N_gu128, K, seed=4204, device=device, return_deq=False, chunk=8
    )
    s128 = e8m0_view(codes128.reshape(E128, N_gu128, -1, 2)).contiguous()
    _, cum128, act128 = _routing_case("h128_even_rf", E128, M128, [0, 1, 2, 3], [8, 8, 8, 8])
    q128, qs128, _ = _make_inputs(M128, K, seed=5204, device=device)
    rounds128 = [("h128_even_rf", q128, qs128, cum128, act128)]
    ref128, _ = _run_gateup_rounds(
        device_id=device_id,
        use_n_tiles=False,
        dispatch_workers=workers,
        block_n=256,
        E=E128,
        M=M128,
        N_gu=N_gu128,
        K=K,
        w=w128,
        s=s128,
        rounds=rounds128,
        guard_elems=1024,
    )
    got128, _ = _run_gateup_rounds(
        device_id=device_id,
        use_n_tiles=True,
        dispatch_workers=workers,
        block_n=128,
        num_partitions=1,
        E=E128,
        M=M128,
        N_gu=N_gu128,
        K=K,
        w=w128,
        s=s128,
        rounds=rounds128,
        guard_elems=1024,
    )
    act_rows128 = ref128["h128_even_rf"]["active_rows"]
    assert got128["h128_even_rf"]["active_rows"] == act_rows128 and act_rows128 == 32
    torch.testing.assert_close(got128["h128_even_rf"]["y"][:act_rows128], ref128["h128_even_rf"]["y"][:act_rows128], atol=0, rtol=0)
    torch.testing.assert_close(got128["h128_even_rf"]["y_scale"][:act_rows128], ref128["h128_even_rf"]["y_scale"][:act_rows128], atol=0, rtol=0)
    torch.testing.assert_close(
        got128["h128_even_rf"]["gate_up"][:act_rows128].view(torch.uint16),
        ref128["h128_even_rf"]["gate_up"][:act_rows128].view(torch.uint16),
        atol=0, rtol=0,
    )
    torch.testing.assert_close(
        got128["h128_even_rf"]["y_origin"][:act_rows128].view(torch.uint16),
        ref128["h128_even_rf"]["y_origin"][:act_rows128].view(torch.uint16),
        atol=0, rtol=0,
    )

    del ref128, got128, rounds128, w128, codes128, s128
    torch.npu.empty_cache()


def _verify_down_t120(device_id: int, device: torch.device, workers: int) -> None:
    E, N, K = 256, 6144, 1024
    w, codes, _ = _quant_w4_nz_chunked(
        E, N, K, seed=4202, device=device, return_deq=False, chunk=8
    )
    s = e8m0_view(codes.reshape(E, N, -1, 2)).contiguous()

    all_cases = _t120_cases(E)
    for M_group in (960, 8):
        sub_cases = [c for c in all_cases if c[1] == M_group]
        rounds = []
        for idx, (label, M, cum, act) in enumerate(sub_cases):
            q_r, qs_r, _ = _make_inputs(M, K, seed=6000 + M + idx, device=device)
            rounds.append((label, q_r, qs_r, cum, act))

        out_whole, meta_whole = _run_down_rounds(
            device_id=device_id,
            use_n_tiles=False,
            dispatch_workers=workers,
            block_n=256,
            E=E,
            M=M_group,
            N=N,
            K=K,
            w=w,
            s=s,
            rounds=rounds,
            guard_elems=1024,
        )
        assert meta_whole["symbol"] == "dtile_ascendc_grouped_matmul_w4a8"

        configs = [(1, 512), (1, 1024), (4, 512), (7, 512), (7, 1024)]
        for num_part, block_n in configs:
            out_nt, meta_nt = _run_down_rounds(
                device_id=device_id,
                use_n_tiles=True,
                dispatch_workers=workers,
                block_n=block_n,
                num_partitions=num_part,
                E=E,
                M=M_group,
                N=N,
                K=K,
                w=w,
                s=s,
                rounds=rounds,
                guard_elems=1024,
            )
            assert meta_nt["symbol"] == "dtile_ascendc_grouped_matmul_w4a8_n_tiles"
            for label, _, _, _ in sub_cases:
                ref = out_whole[label]
                got = out_nt[label]
                act_rows = ref["active_rows"]
                assert got["active_rows"] == act_rows
                if act_rows > 0:
                    torch.testing.assert_close(
                        got["y"][:act_rows], ref["y"][:act_rows], atol=0, rtol=0
                    )
        del out_whole, rounds
        torch.npu.empty_cache()

    del w, codes, s
    torch.npu.empty_cache()


def run_moe_t120_n_tiles_npu(device_id: int) -> None:
    torch.npu.set_device(device_id)
    ensure_mega_backend_registered()
    device = torch.device(f"npu:{device_id}")
    hw = HardwareProfile.pinned("950")
    workers = hw.aic_count

    prev_max_m = os.environ.get("MK_MOE_N_TILES_MAX_M")
    os.environ["MK_MOE_N_TILES_MAX_M"] = "4096"
    try:
        _verify_gateup_t120(device_id, device, workers)
        _verify_gateup_aligned_tail_and_unaligned_rejection(device_id, device, workers)
        _verify_down_t120(device_id, device, workers)
    finally:
        if prev_max_m is None:
            os.environ.pop("MK_MOE_N_TILES_MAX_M", None)
        else:
            os.environ["MK_MOE_N_TILES_MAX_M"] = prev_max_m


def _env_device_id() -> int:
    return int(
        os.environ.get(
            "DEVICE_ID",
            os.environ.get("NPU_ID", os.environ.get("MEGAKERNEL_NPU_DEVICE_ID", "0")),
        )
    )


def test_moe_t120_n_tiles_npu() -> None:
    run_moe_t120_n_tiles_npu(_env_device_id())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device-id", type=int, default=_env_device_id())
    args = parser.parse_args()
    run_moe_t120_n_tiles_npu(args.device_id)
    print(f"[PASS] test_moe_t120_n_tiles_npu device={args.device_id}")


if __name__ == "__main__":
    main()
