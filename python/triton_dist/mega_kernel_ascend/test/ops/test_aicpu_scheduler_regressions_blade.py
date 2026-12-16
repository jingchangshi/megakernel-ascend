# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Device regressions for AICPU scheduler: MIX isolation, tracker >256 tiles, MoE skip-inactive, PureAiv, and ring backlog."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import torch
import triton
import triton.language as tl

from triton_dist.mega_kernel_ascend.core.registry import OpIOPolicy, registry
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingOptions, TilingRequest
from triton_dist.mega_kernel_ascend.test.ops.test_grouped_matmul_w4a8_swiglu_quant_blade import pack_weight


SIDE = 32


@triton.jit
def sched_mix_probe(ios, args, tileid, tilecnt, SIDE: tl.constexpr, ROUNDS: tl.constexpr):
    io = ios.to(tl.pointer_type(tl.uint64))
    a = tl.load(io).to(tl.pointer_type(tl.float16))
    b = tl.load(io + 1).to(tl.pointer_type(tl.float16))
    out = tl.load(io + 2).to(tl.pointer_type(tl.float32))
    r = tl.arange(0, SIDE)
    offsets = tileid * SIDE * SIDE + r[:, None] * SIDE + r[None, :]
    lhs = tl.load(a + offsets)
    rhs = tl.load(b + offsets)
    acc = tl.dot(lhs, rhs)
    val = tl.abs(acc) + 1.0
    for _ in range(ROUNDS):
        val = val + 0.0
    tl.store(out + offsets, val)


@triton.jit
def sched_vec_probe(ios, args, tileid, tilecnt, WIDTH: tl.constexpr, ROUNDS: tl.constexpr):
    io = ios.to(tl.pointer_type(tl.uint64))
    x = tl.load(io).to(tl.pointer_type(tl.float32))
    y = tl.load(io + 1).to(tl.pointer_type(tl.float32))
    out = tl.load(io + 2).to(tl.pointer_type(tl.float32))
    offsets = tileid * WIDTH + tl.arange(0, WIDTH)
    val = tl.load(x + offsets)
    delta = tl.load(y + offsets)
    for _ in range(ROUNDS):
        val = tl.abs(val - delta)
    tl.store(out + offsets, val)


def _mix_codegen(task):
    return (f"sched_mix_probe(ios, args, tileid, tilecnt, "
            f"SIDE={task.extra_params['side']}, ROUNDS={task.extra_params.get('rounds', 0)})")


def _vec_codegen(task):
    return (f"sched_vec_probe(ios, args, tileid, tilecnt, "
            f"WIDTH={task.io_tensors[1][0].shape[1]}, ROUNDS={task.extra_params['rounds']})")


def _ensure_registered():
    for name, fn, cg, core in (
        ("sched_mix_probe", sched_mix_probe, _mix_codegen, "mix"),
        ("sched_vec_probe", sched_vec_probe, _vec_codegen, "aiv"),
    ):
        if name not in registry.supported_ops():
            registry.register_op(
                op_type=name, compute=fn, codegen_func=cg,
                tiling_spec_key="add.rows", io_policy=OpIOPolicy(external=True),
                compiler_options={"num_stages": 1}, device_core=core,
            )


def _compile_and_run_custom(builder: ModelBuilder, tmpdir: Path, block_dim: int, device_id: int, repeats: int = 1,
                            post_reset=None):
    builder.compile_ops(tmpdir / "ops", options={"sched_mix_probe": {"disable_auto_inject_block_sync": False}})
    builder.compile()
    for _ in range(repeats):
        if post_reset is not None:
            post_reset()
        torch.npu.synchronize()
        builder.run(device_id=device_id, block_dim=block_dim, aicpu_block_dim=1, synchronize=True)


def run_pure_aiv_grid_and_transitions(device_id: int) -> dict:
    """PureAiv grids 1/28/48/56 + MIX<->PureAiv transitions."""
    results = {}
    with tempfile.TemporaryDirectory(prefix="sched_pure_aiv_") as td:
        root = Path(td)
        for grid in (1, 28, 48, 56):
            rows, cols = max(grid, 56) * 16, 256
            x = torch.randn(rows, cols, dtype=torch.bfloat16, device="npu")
            y = torch.randn(rows, cols, dtype=torch.bfloat16, device="npu")
            out = torch.empty_like(x)
            b = ModelBuilder(intended_block_dim=grid)
            b.make_add(x, y, out, TILE_ROWS=16)
            b.compile_ops(root / f"add_g{grid}")
            b.compile()
            try:
                assert b._blade_kernel_type == 1, f"Expected PureAiv kernel_type=1, got {b._blade_kernel_type}"
                out.zero_()
                b.run(device_id=device_id, block_dim=grid, aicpu_block_dim=1, synchronize=True)
                torch.testing.assert_close(out, x + y, atol=0, rtol=0)
                results[f"pure_aiv_grid_{grid}"] = "PASS"
            finally:
                b.finalize()

        # Alternating PureAiv -> MIX -> PureAiv transitions on same device
        a = torch.eye(SIDE, dtype=torch.float16).repeat(28, 1, 1).reshape(28, SIDE * SIDE).npu()
        bm = torch.eye(SIDE, dtype=torch.float16).repeat(28, 1, 1).reshape(28, SIDE * SIDE).npu()
        cm = torch.empty((28, SIDE * SIDE), dtype=torch.float32, device="npu")
        x = torch.randn(56 * 16, 256, dtype=torch.bfloat16, device="npu")
        y = torch.randn_like(x)
        z = torch.empty_like(x)

        b_aiv = ModelBuilder(intended_block_dim=56)
        b_aiv.make_add(x, y, z, TILE_ROWS=16)
        b_aiv.compile_ops(root / "trans_aiv")
        b_aiv.compile()

        b_mix = ModelBuilder(intended_block_dim=28)
        b_mix.make_op("sched_mix_probe", [a, bm], [cm],
                      tiling=TilingRequest(tile_geometry={"TILE_ROWS": 1}),
                      attrs={"side": SIDE, "rounds": 0})
        b_mix.compile_ops(root / "trans_mix", options={"sched_mix_probe": {"disable_auto_inject_block_sync": False}})
        b_mix.compile()
        try:
            for _ in range(4):
                z.zero_()
                b_aiv.run(device_id=device_id, block_dim=56, aicpu_block_dim=1, synchronize=True)
                torch.testing.assert_close(z, x + y, atol=0, rtol=0)
                cm.zero_()
                b_mix.run(device_id=device_id, block_dim=28, aicpu_block_dim=1, synchronize=True)
                torch.testing.assert_close(cm.cpu(), a.cpu().float().abs() + 1.0, atol=0, rtol=0)
            results["pure_aiv_mix_transitions"] = "PASS"
        finally:
            b_aiv.finalize()
            b_mix.finalize()
    print(f"[PASS] PureAiv grids and transitions: {results}", flush=True)
    return results


def run_mix_core_group_isolation(device_id: int) -> dict:
    """Consecutive MIX + interleaved VEC/MIX + asymmetric delay at block_dim 1/24/28."""
    results = {}
    with tempfile.TemporaryDirectory(prefix="sched_mix_iso_") as td:
        root = Path(td)
        for grid in (1, 24, 28):
            tiles = 64
            w = 2048
            vx = (torch.arange(tiles * w).reshape(tiles, w) % 29).float().npu()
            vy = torch.full_like(vx, 7.0)
            vout = torch.empty_like(vx)
            ref_vec = torch.arange(29).float()
            for _ in range(256):
                ref_vec = (ref_vec - 7.0).abs()
            exp_vec = ref_vec[(torch.arange(tiles * w).reshape(tiles, w) % 29)]

            ma = ((torch.arange(tiles * SIDE * SIDE).reshape(tiles, SIDE * SIDE) % 17) - 8).half().npu()
            mb = torch.eye(SIDE).half().repeat(tiles, 1, 1).reshape(tiles, SIDE * SIDE).npu()
            mout1 = torch.empty((tiles, SIDE * SIDE), dtype=torch.float32, device="npu")
            mout2 = torch.empty((tiles, SIDE * SIDE), dtype=torch.float32, device="npu")
            exp_mix = ma.cpu().float().abs() + 1.0

            b = ModelBuilder(intended_block_dim=grid)
            b.make_op("sched_vec_probe", [vx, vy], [vout],
                      tiling=TilingRequest(tile_geometry={"TILE_ROWS": 1}), attrs={"rounds": 256})
            b.make_op("sched_mix_probe", [ma, mb], [mout1],
                      tiling=TilingRequest(tile_geometry={"TILE_ROWS": 1}), attrs={"side": SIDE, "rounds": 0})
            b.make_op("sched_mix_probe", [ma, mb], [mout2],
                      tiling=TilingRequest(tile_geometry={"TILE_ROWS": 1}), attrs={"side": SIDE, "rounds": 8})
            try:
                _compile_and_run_custom(
                    b, root / f"g{grid}", grid, device_id, repeats=3,
                    post_reset=lambda: (vout.zero_(), mout1.zero_(), mout2.zero_()),
                )
                torch.testing.assert_close(vout.cpu(), exp_vec, atol=0, rtol=0)
                torch.testing.assert_close(mout1.cpu(), exp_mix, atol=0, rtol=0)
                torch.testing.assert_close(mout2.cpu(), exp_mix, atol=0, rtol=0)
                results[f"mix_vec_consecutive_g{grid}"] = "PASS"
            finally:
                b.finalize()
    print(f"[PASS] MIX core-group isolation: {results}", flush=True)
    return results


def run_mix_high_tile_id_replay(device_id: int) -> dict:
    """Two distinct MIX ops with 300 tiles each (covers tile_id 255/256/257/299) + 5x replay."""
    tiles = 300
    a0 = ((torch.arange(tiles * SIDE * SIDE).reshape(tiles, SIDE * SIDE) % 13) - 6).half().npu()
    a1 = ((torch.arange(tiles * SIDE * SIDE).reshape(tiles, SIDE * SIDE) % 11) - 5).half().npu()
    eye = torch.eye(SIDE).half().repeat(tiles, 1, 1).reshape(tiles, SIDE * SIDE).npu()
    o0 = torch.empty((tiles, SIDE * SIDE), dtype=torch.float32, device="npu")
    o1 = torch.empty((tiles, SIDE * SIDE), dtype=torch.float32, device="npu")
    exp0 = a0.cpu().float().abs() + 1.0
    exp1 = a1.cpu().float().abs() + 1.0

    with tempfile.TemporaryDirectory(prefix="sched_mix_t256_") as td:
        b = ModelBuilder(intended_block_dim=28)
        b.make_op("sched_mix_probe", [a0, eye], [o0],
                  tiling=TilingRequest(tile_geometry={"TILE_ROWS": 1}), attrs={"side": SIDE, "rounds": 0})
        b.make_op("sched_mix_probe", [a1, eye], [o1],
                  tiling=TilingRequest(tile_geometry={"TILE_ROWS": 1}), attrs={"side": SIDE, "rounds": 0})
        try:
            _compile_and_run_custom(
                b, Path(td), 28, device_id, repeats=5,
                post_reset=lambda: (o0.zero_(), o1.zero_()),
            )
            torch.testing.assert_close(o0.cpu(), exp0, atol=0, rtol=0)
            torch.testing.assert_close(o1.cpu(), exp1, atol=0, rtol=0)
        finally:
            b.finalize()
    res = {"two_mix_ops_300_tiles_5x_replay": "PASS", "max_tile_id": 299}
    print(f"[PASS] MIX high tile_id replay: {res}", flush=True)
    return res


def run_ring_backlog_replay(device_id: int) -> dict:
    """Slow consumer across 15/16/17/32/64 backlogged tiles + 20x replay."""
    results = {}
    with tempfile.TemporaryDirectory(prefix="sched_backlog_") as td:
        root = Path(td)
        w = 1024
        ref = torch.arange(29).float()
        for _ in range(64):
            ref = (ref - 7.0).abs()
        for tiles in (15, 16, 17, 32, 64):
            vx = (torch.arange(tiles * w).reshape(tiles, w) % 29).float().npu()
            vy = torch.full_like(vx, 7.0)
            vout = torch.empty_like(vx)
            exp = ref[(torch.arange(tiles * w).reshape(tiles, w) % 29)]
            b = ModelBuilder(intended_block_dim=1)
            b.make_op("sched_vec_probe", [vx, vy], [vout],
                      tiling=TilingRequest(tile_geometry={"TILE_ROWS": 1}), attrs={"rounds": 64})
            try:
                _compile_and_run_custom(
                    b, root / f"t{tiles}", 1, device_id,
                    repeats=20 if tiles == 64 else 3,
                    post_reset=lambda: vout.zero_(),
                )
                torch.testing.assert_close(vout.cpu(), exp, atol=0, rtol=0)
                results[f"backlog_{tiles}_tiles"] = "PASS"
            finally:
                b.finalize()
    print(f"[PASS] Ring backlog + 20x replay: {results}", flush=True)
    return results


def run_moe_skip_inactive_subgraph(device_id: int) -> dict:
    """Real GLM5.2 MoE provider subgraph with libskip_inactive_callback.so."""
    # Native TD moe_init_routing_v3 requires K=8 and H divisible by 1024.
    E, H, M_E, T, K = 256, 1024, 128, 8, 8
    total_rows = T * K
    aligned = (total_rows + 7) // 8 * 8
    torch.manual_seed(7)

    x = (torch.randn(T, H) * 0.25).bfloat16().npu()
    expert_idx = torch.zeros((T, K), dtype=torch.int32, device="npu")
    order = torch.empty((2 * aligned + 512,), dtype=torch.int32, device="npu")
    inverse = torch.empty((total_rows,), dtype=torch.int32, device="npu")
    cumulative = torch.empty((E,), dtype=torch.int64, device="npu")
    active = torch.empty((E + 1,), dtype=torch.int32, device="npu")
    expanded = torch.empty((total_rows, H), dtype=torch.float8_e4m3fn, device="npu")
    scale = torch.empty((total_rows, H // 64, 2), dtype=torch.uint8, device="npu")

    up_w = torch.zeros((E, H // 32, (2 * M_E) // 16, 16, 32), dtype=torch.uint8)
    up_w[..., :16] = pack_weight(torch.randint(1, 5, (E, 2 * M_E, H), dtype=torch.uint8))
    up_w = up_w.npu()
    up_s = torch.full((E, 2 * M_E, H // 64, 2), 127, dtype=torch.uint8, device="npu")
    down_w = torch.zeros((E, M_E // 32, H // 16, 16, 32), dtype=torch.uint8)
    down_w[..., :16] = pack_weight(torch.randint(1, 5, (E, H, M_E), dtype=torch.uint8))
    down_w = down_w.npu()
    down_s = torch.full((E, H, M_E // 64, 2), 127, dtype=torch.uint8, device="npu")
    expert_depend = torch.zeros((E,), dtype=torch.int64, device="npu")
    gate_up = torch.empty((total_rows, 2 * M_E), dtype=torch.bfloat16, device="npu")
    q = torch.empty((total_rows, M_E), dtype=torch.float8_e4m3fn, device="npu")
    qs = torch.empty((total_rows, (M_E + 63) // 64, 2), dtype=torch.uint8, device="npu")
    y_origin = torch.empty((total_rows, M_E), dtype=torch.bfloat16, device="npu")
    ready = torch.zeros((E,), dtype=torch.int64, device="npu")
    down_out = torch.empty((total_rows, H), dtype=torch.bfloat16, device="npu")
    expert_down = torch.zeros((E,), dtype=torch.int64, device="npu")
    residual = torch.ones((total_rows, H), dtype=torch.bfloat16, device="npu")
    final_out = torch.empty((total_rows, H), dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder(tiling_options=TilingOptions(prune=False))
    builder.make_moe_sort_expertidx_and_token_count(expert_idx, order, inverse, cumulative, active)
    init_op = builder.make_moe_init_routing_v3(x, expert_idx, inverse, order, expanded, scale)
    up_op = builder.make_ascendc_grouped_matmul_gateup_swiglu_quant(
        expanded, up_w, cumulative, scale, up_s, active, expert_depend,
        gate_up, q, qs, y_origin, ready)
    down_op = builder.make_ascendc_grouped_matmul_down(
        q, down_w, cumulative, qs, down_s, active, ready, down_out, expert_down)
    builder.register_inactive_expert_group(init_op, up_op, down_op)
    # Consumer AFTER MoE chain verifying inactive lanes release downstream barriers cleanly!
    builder.make_add(down_out, residual, final_out)
    cb_meta = builder.configure_inactive_expert_dispatch(True)
    run_cb_kwargs = dict(
        callback_path="libskip_inactive_callback.so",
        device_id=device_id,
        aicpu_block_dim=1,
        synchronize=True,
        num_experts=cb_meta["num_experts"],
        skip_steps=cb_meta["skip_steps"],
        moe_experts_per_tile=cb_meta["moe_experts_per_tile"],
        inactive_expert_groups=cb_meta["inactive_expert_groups"],
    )

    with tempfile.TemporaryDirectory(prefix="sched_moe_skip_") as td:
        builder.compile_ops(Path(td) / "ops")
        builder.compile()
        observed = {}
        try:
            for active_target in (1, 4, 8, 1, 8, 4):
                # Assign experts evenly across [0..active_target-1]
                ids = torch.arange(total_rows, dtype=torch.int32) % active_target
                expert_idx.copy_(ids.view(T, K).npu())
                down_out.zero_()
                final_out.zero_()
                torch.npu.synchronize()
                builder.run(**run_cb_kwargs)
                got_active = int(active[0].item())
                assert got_active == active_target, f"Expected active={active_target}, got {got_active}"
                torch.testing.assert_close(final_out.cpu(), down_out.cpu() + residual.cpu(), atol=0, rtol=0)
                observed[f"active_{active_target}"] = "PASS"
            # Additional 10x repeated replay alternating active=1/4/8
            for step in range(10):
                k_act = (1, 4, 8)[step % 3]
                expert_idx.copy_(((torch.arange(total_rows, dtype=torch.int32) + step) % k_act).view(T, K).npu())
                final_out.zero_()
                builder.run(**run_cb_kwargs)
                assert int(active[0].item()) == k_act
                torch.testing.assert_close(final_out.cpu(), down_out.cpu() + residual.cpu(), atol=0, rtol=0)
            observed["replay_10x"] = "PASS"
            observed["active_0_note"] = (
                "Real vendor moe_sort_expertidx_and_token_count operates on valid [0..E) router IDs "
                "(CPU-sim test_skip_inactive_callback covers activeCount==0 explicitly)"
            )
        finally:
            builder.finalize()
    print(f"[PASS] Real-provider MoE skip-inactive subgraph: {observed}", flush=True)
    return observed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    args = parser.parse_args()
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(args.device)
    _ensure_registered()

    summary = {
        "pure_aiv_grid_and_transitions": run_pure_aiv_grid_and_transitions(args.device),
        "mix_core_group_isolation": run_mix_core_group_isolation(args.device),
        "mix_high_tile_id_replay": run_mix_high_tile_id_replay(args.device),
        "ring_backlog_replay": run_ring_backlog_replay(args.device),
        "moe_skip_inactive_subgraph": run_moe_skip_inactive_subgraph(args.device),
    }
    summary_env = os.environ.get("AICPU_REGRESSION_SUMMARY_PATH", "").strip()
    if summary_env:
        summary_path = Path(summary_env)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[PASS] test_aicpu_scheduler_regressions_blade: all AICPU scheduler device regressions passed", flush=True)


if __name__ == "__main__":
    main()
