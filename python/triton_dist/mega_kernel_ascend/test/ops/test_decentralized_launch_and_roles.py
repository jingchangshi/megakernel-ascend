# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""On-device verification of Scheme U launch, role mapping, residency, and real TA+AscendC ops."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

import torch
import torch_npu  # noqa: F401
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from triton_dist.language.extra.ascend.device_export import DeviceFunction
from triton_dist.mega_kernel_ascend.kernels.elementwise import add_compute
from triton_dist.mega_kernel_ascend.kernels.matmul import matmul_compute
from triton_dist.mega_kernel_ascend.kernels.matmul_rope import matmul_rope_compute
from triton_dist.mega_kernel_ascend.models_blade.compiler import MEGA_BACKEND, ensure_mega_backend_registered
from triton_dist.mega_kernel_ascend.models_blade.decentralized_runner import (
    OpSpec,
    TaskSpec,
    build_static_schedule,
    compile_decentralized_kernel,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingProblem,
    TilingRequest,
    get_tiling_spec,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import resolve_request


ARTIFACT_DIR = Path(
    os.environ.get("DECENTRALIZED_ARTIFACT_DIR")
    or (Path(tempfile.gettempdir()) / "triton_dist_decentralized_artifacts")
)


@triton.jit
def _ta_matmul_kernel(ios, args, tileid, tilecnt):
    matmul_compute(ios, args, tileid, tilecnt, BLOCK_SIZE_M=64, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64)


@triton.jit
def _ta_add_kernel(ios, args, tileid, tilecnt):
    add_compute(ios, args, tileid, tilecnt, BLOCK_M=32, BLOCK_N=256)


def _compile_ta_fn(
    fn, *, core: str, npu_target: GPUTarget, tmpdir: Path, symbol: str, constants: dict | None = None
) -> DeviceFunction:
    sig = {"ios": "u64", "args": "u64", "tileid": "i32", "tilecnt": "i32"}
    source_type = getattr(type(fn), "ASTSource", None)
    if source_type is not None and constants is not None:
        src = source_type(fn, {**sig, **dict.fromkeys(constants, "constexpr")}, constants)
    else:
        src = ASTSource(fn, sig)
    lib = triton.compile(
        src,
        target=npu_target,
        options={
            "disable_auto_inject_block_sync": True,
            "emit": "obj",
            "output_file": str(tmpdir / f"{symbol}.o"),
            "export_symbol": symbol,
        },
    )
    return DeviceFunction(lib, core, npu_target.arch)


def _resolve_op(spec_key: str, inputs, outputs, request_dict=None):
    hw = HardwareProfile.pinned("950")
    spec = get_tiling_spec(spec_key)
    op_type = spec_key.split(".")[0]
    problem = TilingProblem(
        op_type=op_type,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        hardware=hw,
        intended_block_dim=28,
    )
    req = TilingRequest(**(request_dict or {}))
    return resolve_request(spec, problem, req)


def _matmul_rope_reference(x: torch.Tensor, w: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    bs, h = x.shape[0], w.shape[0]
    qc, qn = w.shape[1], w.shape[2]
    qr = sin.shape[1]
    seg = x.view(bs, h, qc + qr)
    ref = torch.empty((bs, h, qn + qr), dtype=torch.float32, device=x.device)
    x_qc = seg[:, :, :qc].to(torch.bfloat16).float()
    ref[:, :, :qn] = torch.einsum("bhk,hkn->bhn", x_qc, w.float())
    half = qr // 2
    x_qr = seg[:, :, qc:].to(torch.bfloat16).float()
    even = x_qr[:, :, 0::2]
    odd = x_qr[:, :, 1::2]
    lo = even * cos[:, :half].float().unsqueeze(1) - odd * sin[:, :half].float().unsqueeze(1)
    hi = odd * cos[:, half:].float().unsqueeze(1) + even * sin[:, half:].float().unsqueeze(1)
    rope_out = torch.empty((bs, h, qr), dtype=torch.float32, device=x.device)
    rope_out[:, :, 0::2] = lo
    rope_out[:, :, 1::2] = hi
    ref[:, :, qn:] = rope_out
    return ref.to(torch.bfloat16)


def _expected_role_from_worker(launch_mode: str, num_core_groups: int, worker_id: int) -> tuple[str, int]:
    if launch_mode == "pure_aiv":
        return "pure_aiv", worker_id
    if worker_id < num_core_groups:
        return "aic", worker_id
    rem = worker_id - num_core_groups
    return ("aiv0" if rem % 2 == 0 else "aiv1"), rem // 2


def _verify_trace(schedule, expected_slots: dict[int, tuple[int, str, int, int, int, int]]) -> list[dict]:
    """Validate every expected trace slot was executed once with matching metadata."""
    assert schedule.trace_buf is not None
    trace = schedule.trace_buf.cpu().view(-1, 10)
    mapping_records = []
    for slot_idx in range(trace.shape[0]):
        row = trace[slot_idx].tolist()
        if slot_idx not in expected_slots:
            assert all(v == -1 for v in row), f"Unexpected trace write in slot {slot_idx}: {row}"
            continue
        exp_cg, exp_role, exp_tid, exp_op, exp_tile, exp_cnt = expected_slots[slot_idx]
        wid, pid, sub_id, phys_id, cg, tid, op_id, tile_id, tile_cnt, exec_cnt = row
        role, derived_cg = _expected_role_from_worker(schedule.launch_mode, schedule.num_core_groups, wid)
        assert exec_cnt == 1, f"slot {slot_idx} task {tid} exec_cnt={exec_cnt} (row={row})"
        assert role == exp_role and derived_cg == exp_cg, f"worker mismatch: {row} vs {expected_slots[slot_idx]}"
        assert cg == exp_cg and tid == exp_tid and op_id == exp_op, f"meta mismatch: {row}"
        assert tile_id == exp_tile and tile_cnt == exp_cnt, f"tile mismatch: {row}"
        if schedule.launch_mode == "mix":
            assert pid == exp_cg, f"expected program_id(0)=={exp_cg}, got {pid}"
            if role == "aic":
                assert sub_id == -1, f"aic sub_vec_id={sub_id}"
            elif role == "aiv0":
                assert sub_id == 0, f"aiv0 sub_vec_id={sub_id}"
            elif role == "aiv1":
                assert sub_id == 1, f"aiv1 sub_vec_id={sub_id}"
        mapping_records.append({
            "slot": slot_idx,
            "worker_id": wid,
            "program_id": pid,
            "sub_vec_id": sub_id,
            "physical_core_id": phys_id,
            "core_group": cg,
            "role": role,
            "task_id": tid,
            "op_id": op_id,
        })
    return mapping_records


def run_mix_grid_connected_suite(compiled_mix, device: torch.device) -> dict:
    grid_summaries = {}
    for grid in (1, 2, 24, 28):
        # 1. Pure AIC (TA matmul_compute) -> 2. Pure AIC (AscendC dtile_ascendc_matmulA5)
        # -> 3. MIX (TA matmul_rope) -> 4/5. Asymmetric AIV0 (2 TA add_compute) & AIV1 (0 or 1 AscendC add)
        # -> 6. Consecutive MIX (TA matmul_rope then AscendC dtile_ascendc_matmul_rope)
        m, n, k = 64, 128, 64
        ta_a = torch.randn((m, k), dtype=torch.bfloat16, device=device)
        ta_b = torch.randn((k, n), dtype=torch.bfloat16, device=device)
        ta_c = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        res_ta_mm = _resolve_op("matmul.mn.kn", [ta_a, ta_b], [ta_c], {"tile_geometry": {"TILE_M": 64, "TILE_N": 128}})
        assert res_ta_mm.tilecnt == 1

        ac_a = torch.randn((m, k), dtype=torch.bfloat16, device=device)
        ac_b = torch.randn((k, n), dtype=torch.bfloat16, device=device)
        ac_c = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        res_ac_mm = _resolve_op("ascendc_matmulA5.rows", [ac_a, ac_b], [ac_c])
        assert res_ac_mm.tilecnt == 1

        bs, h, qc, qn, qr = 4, 2, 192, 512, 64
        rx = (torch.rand((bs, h * (qc + qr)), dtype=torch.float32, device=device) * 2 - 1)
        rw = (torch.rand((h, qc, qn), dtype=torch.float32, device=device) * 2 - 1).to(torch.bfloat16)
        rsin = (torch.rand((bs, qr), dtype=torch.float32, device=device) * 2 - 1).to(torch.bfloat16)
        rcos = (torch.rand((bs, qr), dtype=torch.float32, device=device) * 2 - 1).to(torch.bfloat16)
        rws = torch.empty((bs, h * qc), dtype=torch.bfloat16, device=device)
        rout = torch.empty((bs, h, qn + qr), dtype=torch.bfloat16, device=device)
        res_ta_rope = _resolve_op(
            "matmul_rope.token_heads", [rx, rw, rsin, rcos, rws], [rout],
            {"tile_geometry": {"TILE_M": 4, "TILE_HEADS": 2}},
        )
        assert res_ta_rope.tilecnt == 1

        add_x1 = torch.randn((32, 256), dtype=torch.bfloat16, device=device)
        add_x2 = torch.randn((32, 256), dtype=torch.bfloat16, device=device)
        add_mid = torch.empty_like(add_x1)
        add_out = torch.empty_like(add_x1)
        res_ta_add = _resolve_op("add.rows", [add_x1, add_x2], [add_mid], {"tile_geometry": {"TILE_ROWS": 32}})
        assert res_ta_add.tilecnt == 1

        # AscendC matmul_rope (ios: [x, w, sin, cos, y, workspace])
        ac_rx = (torch.rand((1, 4 * (qc + qr)), dtype=torch.float32, device=device) * 2 - 1)
        ac_rw = (torch.rand((4, qc, qn), dtype=torch.float32, device=device) * 2 - 1).to(torch.bfloat16)
        ac_rsin = (torch.rand((1, qr), dtype=torch.float32, device=device) * 2 - 1).to(torch.bfloat16)
        ac_rcos = (torch.rand((1, qr), dtype=torch.float32, device=device) * 2 - 1).to(torch.bfloat16)
        ac_ry = torch.empty((1, 4, qn + qr), dtype=torch.bfloat16, device=device)
        ac_rws = torch.empty((1, 4 * qc), dtype=torch.bfloat16, device=device)
        res_ac_rope = _resolve_op("ascendc_matmul_rope.rows", [ac_rx, ac_rw, ac_rsin, ac_rcos], [ac_ry, ac_rws])

        tasks = [
            TaskSpec(
                task_id=0, op_name="ta_matmul", core_group=0, role="aic",
                ios_ptrs=(ta_a.data_ptr(), ta_b.data_ptr(), ta_c.data_ptr()),
                args_bytes=res_ta_mm.packed_args, tile_id=0, tile_count=res_ta_mm.tilecnt, trace_slot=0,
            ),
            TaskSpec(
                task_id=1, op_name="ascendc_matmul", core_group=0, role="aic", deps=(0,),
                ios_ptrs=(ac_a.data_ptr(), ac_b.data_ptr(), ac_c.data_ptr()),
                args_bytes=res_ac_mm.packed_args, tile_id=0, tile_count=res_ac_mm.tilecnt, trace_slot=1,
            ),
            TaskSpec(
                task_id=2, op_name="ta_mix_rope", core_group=0, role="mix", deps=(1,),
                ios_ptrs=(rx.data_ptr(), rw.data_ptr(), rsin.data_ptr(), rcos.data_ptr(), rws.data_ptr(), rout.data_ptr()),
                args_bytes=res_ta_rope.packed_args, tile_id=0, tile_count=res_ta_rope.tilecnt, trace_slot=2,
            ),
            TaskSpec(
                task_id=3, op_name="ta_add", core_group=0, role="aiv0", deps=(2,),
                ios_ptrs=(add_x1.data_ptr(), add_x2.data_ptr(), add_mid.data_ptr()),
                args_bytes=res_ta_add.packed_args, tile_id=0, tile_count=1, trace_slot=5,
            ),
            TaskSpec(
                task_id=4, op_name="ta_add", core_group=0, role="aiv0", deps=(3,),
                ios_ptrs=(add_mid.data_ptr(), add_x2.data_ptr(), add_out.data_ptr()),
                args_bytes=res_ta_add.packed_args, tile_id=0, tile_count=1, trace_slot=6,
            ),
        ]
        expected_slots = {
            0: (0, "aic", 0, 0, 0, res_ta_mm.tilecnt),
            1: (0, "aic", 1, 3, 0, res_ac_mm.tilecnt),
            2: (0, "aic", 2, 2, 0, res_ta_rope.tilecnt),
            3: (0, "aiv0", 2, 2, 0, res_ta_rope.tilecnt),
            4: (0, "aiv1", 2, 2, 0, res_ta_rope.tilecnt),
            5: (0, "aiv0", 3, 1, 0, 1),
            6: (0, "aiv0", 4, 1, 0, 1),
        }
        next_tid = 5
        next_trace = 7
        last_mix_tid = 4
        # Dispatch all tiles of AscendC MIX matmul_rope consecutively on group 0 (AIV1 had 0 pure tasks before!)
        for tile_i in range(res_ac_rope.tilecnt):
            tasks.append(
                TaskSpec(
                    task_id=next_tid, op_name="ascendc_mix_rope", core_group=0, role="mix", deps=(last_mix_tid,),
                    ios_ptrs=(
                        ac_rx.data_ptr(), ac_rw.data_ptr(), ac_rsin.data_ptr(),
                        ac_rcos.data_ptr(), ac_ry.data_ptr(), ac_rws.data_ptr(),
                    ),
                    args_bytes=res_ac_rope.packed_args, tile_id=tile_i, tile_count=res_ac_rope.tilecnt,
                    trace_slot=next_trace,
                )
            )
            expected_slots[next_trace + 0] = (0, "aic", next_tid, 5, tile_i, res_ac_rope.tilecnt)
            expected_slots[next_trace + 1] = (0, "aiv0", next_tid, 5, tile_i, res_ac_rope.tilecnt)
            expected_slots[next_trace + 2] = (0, "aiv1", next_tid, 5, tile_i, res_ac_rope.tilecnt)
            last_mix_tid = next_tid
            next_tid += 1
            next_trace += 3

        # For multi-group grids, test cross-group dependency & simultaneous residency across ALL groups 0..grid-1
        ac_add_a = torch.randn((32, 256), dtype=torch.bfloat16, device=device)
        ac_add_b = torch.randn((32, 256), dtype=torch.bfloat16, device=device)
        ac_add_out = torch.empty_like(ac_add_a)
        res_ac_add = _resolve_op("ascendc_add.rows", [ac_add_a, ac_add_b], [ac_add_out])
        if grid >= 2:
            # Make every group 1..grid-1 depend on cg=0 (last_mix_tid), and add a final task on cg=0
            # depending on ALL groups 1..grid-1 so cg=0 cannot exit until all other groups have run.
            group_done_tids = []
            # Pick group grid-1 to run full AscendC add (all tiles) chained through groups when possible
            keep_alive = []
            for cg in range(1, grid):
                cg_out = torch.empty((32, 256), dtype=torch.bfloat16, device=device)
                keep_alive.append(cg_out)
                r_cg = _resolve_op("add.rows", [add_x1, add_x2], [cg_out], {"tile_geometry": {"TILE_ROWS": 32}})
                tasks.append(
                    TaskSpec(
                        task_id=next_tid, op_name="ta_add", core_group=cg, role="aiv1", deps=(last_mix_tid,),
                        ios_ptrs=(add_x1.data_ptr(), add_x2.data_ptr(), cg_out.data_ptr()),
                        args_bytes=r_cg.packed_args, tile_id=0, tile_count=1, trace_slot=next_trace,
                    )
                )
                expected_slots[next_trace] = (cg, "aiv1", next_tid, 1, 0, 1)
                group_done_tids.append(next_tid)
                next_tid += 1
                next_trace += 1

            # Group grid-1 also runs all tiles of AscendC add on aiv0 -> cg=0 waits for everything
            ac_add_deps = (last_mix_tid,)
            for t_idx in range(res_ac_add.tilecnt):
                tasks.append(
                    TaskSpec(
                        task_id=next_tid, op_name="ascendc_add", core_group=grid - 1, role="aiv0", deps=ac_add_deps,
                        ios_ptrs=(ac_add_a.data_ptr(), ac_add_b.data_ptr(), ac_add_out.data_ptr()),
                        args_bytes=res_ac_add.packed_args, tile_id=t_idx, tile_count=res_ac_add.tilecnt,
                        trace_slot=next_trace,
                    )
                )
                expected_slots[next_trace] = (grid - 1, "aiv0", next_tid, 4, t_idx, res_ac_add.tilecnt)
                ac_add_deps = (next_tid,)
                group_done_tids.append(next_tid)
                next_tid += 1
                next_trace += 1

            final_out = torch.empty((32, 256), dtype=torch.bfloat16, device=device)
            tasks.append(
                TaskSpec(
                    task_id=next_tid, op_name="ta_add", core_group=0, role="aiv1",
                    deps=tuple(group_done_tids),
                    ios_ptrs=(add_out.data_ptr(), add_x1.data_ptr(), final_out.data_ptr()),
                    args_bytes=res_ta_add.packed_args, tile_id=0, tile_count=1, trace_slot=next_trace,
                )
            )
            expected_slots[next_trace] = (0, "aiv1", next_tid, 1, 0, 1)
            next_tid += 1
            next_trace += 1
        else:
            for t_idx in range(res_ac_add.tilecnt):
                tasks.append(
                    TaskSpec(
                        task_id=next_tid, op_name="ascendc_add", core_group=0, role="aiv1", deps=(last_mix_tid,),
                        ios_ptrs=(ac_add_a.data_ptr(), ac_add_b.data_ptr(), ac_add_out.data_ptr()),
                        args_bytes=res_ac_add.packed_args, tile_id=t_idx, tile_count=res_ac_add.tilecnt,
                        trace_slot=next_trace,
                    )
                )
                expected_slots[next_trace] = (0, "aiv1", next_tid, 4, t_idx, res_ac_add.tilecnt)
                next_tid += 1
                next_trace += 1
            final_out = None

        sched = build_static_schedule(
            tasks, compiled_mix_ops, num_core_groups=grid, launch_mode="mix",
            completion_mode="per_role", slot_stride=16, device=device, include_debug=True,
        )
        compiled_mix.launch(sched, expected_gen=1)
        torch.npu.synchronize()

        traces = _verify_trace(sched, expected_slots)

        # Numerical verification for all 6 real TA + AscendC ops
        torch.testing.assert_close(ta_c.cpu(), (ta_a.cpu().float() @ ta_b.cpu().float()).to(torch.bfloat16), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(ac_c.cpu(), (ac_a.cpu().float() @ ac_b.cpu().float()).to(torch.bfloat16), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(rout.cpu(), _matmul_rope_reference(rx, rw, rsin, rcos).cpu(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(add_out.cpu(), ((add_x1 + add_x2) + add_x2).cpu(), atol=0, rtol=0)
        torch.testing.assert_close(ac_ry.cpu(), _matmul_rope_reference(ac_rx, ac_rw, ac_rsin, ac_rcos).cpu(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(ac_add_out.cpu(), (ac_add_a + ac_add_b).cpu(), atol=0, rtol=0)
        if final_out is not None:
            torch.testing.assert_close(final_out.cpu(), (add_out + add_x1).cpu(), atol=0, rtol=0)

        grid_summaries[f"mix_grid_{grid}"] = {
            "status": "PASS",
            "num_core_groups": grid,
            "num_workers": sched.num_workers,
            "tasks_executed": len(tasks),
            "trace_slots_verified": len(expected_slots),
            "simultaneous_residency_tested": grid >= 2,
            "sample_mappings": traces[:12],
        }
    return grid_summaries


def run_pure_aiv_grid_suite(compiled_aiv, aiv_ops, device: torch.device) -> dict:
    summaries = {}
    for grid in (1, 28, 48, 56):
        x1 = torch.randn((32, 256), dtype=torch.bfloat16, device=device)
        x2 = torch.randn((32, 256), dtype=torch.bfloat16, device=device)
        ta_out = torch.empty_like(x1)
        ac_out = torch.empty_like(x1)
        r_ta = _resolve_op("add.rows", [x1, x2], [ta_out], {"tile_geometry": {"TILE_ROWS": 32}})
        r_ac = _resolve_op("ascendc_add.rows", [x1, x2], [ac_out])

        tasks = []
        expected_slots = {}
        next_tid = 0
        next_trace = 0
        prev_tid = None
        for t_idx in range(r_ac.tilecnt):
            tasks.append(
                TaskSpec(
                    task_id=next_tid, op_name="ascendc_add", core_group=0, role="pure_aiv",
                    deps=(prev_tid,) if prev_tid is not None else (),
                    ios_ptrs=(x1.data_ptr(), x2.data_ptr(), ac_out.data_ptr()),
                    args_bytes=r_ac.packed_args, tile_id=t_idx, tile_count=r_ac.tilecnt, trace_slot=next_trace,
                )
            )
            expected_slots[next_trace] = (0, "pure_aiv", next_tid, 1, t_idx, r_ac.tilecnt)
            prev_tid = next_tid
            next_tid += 1
            next_trace += 1

        if grid >= 2:
            # Cross-worker chain to last worker and back to worker 0
            last_w = grid - 1
            tmp_out = torch.empty_like(x1)
            r_tmp = _resolve_op("add.rows", [ac_out, x2], [tmp_out], {"tile_geometry": {"TILE_ROWS": 32}})
            tasks.append(
                TaskSpec(
                    task_id=next_tid, op_name="ta_add", core_group=last_w, role="pure_aiv", deps=(prev_tid,),
                    ios_ptrs=(ac_out.data_ptr(), x2.data_ptr(), tmp_out.data_ptr()),
                    args_bytes=r_tmp.packed_args, tile_id=0, tile_count=1, trace_slot=next_trace,
                )
            )
            expected_slots[next_trace] = (last_w, "pure_aiv", next_tid, 0, 0, 1)
            prev_tid = next_tid
            next_tid += 1
            next_trace += 1

            tasks.append(
                TaskSpec(
                    task_id=next_tid, op_name="ta_add", core_group=0, role="pure_aiv", deps=(prev_tid,),
                    ios_ptrs=(tmp_out.data_ptr(), x1.data_ptr(), ta_out.data_ptr()),
                    args_bytes=r_ta.packed_args, tile_id=0, tile_count=1, trace_slot=next_trace,
                )
            )
            expected_slots[next_trace] = (0, "pure_aiv", next_tid, 0, 0, 1)
            exp_final = (x1 + x2) + x2 + x1
        else:
            tasks.append(
                TaskSpec(
                    task_id=next_tid, op_name="ta_add", core_group=0, role="pure_aiv", deps=(prev_tid,),
                    ios_ptrs=(ac_out.data_ptr(), x2.data_ptr(), ta_out.data_ptr()),
                    args_bytes=r_ta.packed_args, tile_id=0, tile_count=1, trace_slot=next_trace,
                )
            )
            expected_slots[next_trace] = (0, "pure_aiv", next_tid, 0, 0, 1)
            exp_final = (x1 + x2) + x2

        sched = build_static_schedule(
            tasks, aiv_ops, num_core_groups=grid, launch_mode="pure_aiv",
            completion_mode="per_role", slot_stride=16, device=device, include_debug=True,
        )
        compiled_aiv.launch(sched, expected_gen=1)
        torch.npu.synchronize()

        traces = _verify_trace(sched, expected_slots)
        torch.testing.assert_close(ac_out.cpu(), (x1 + x2).cpu(), atol=0, rtol=0)
        torch.testing.assert_close(ta_out.cpu(), exp_final.cpu(), atol=0, rtol=0)
        summaries[f"pure_aiv_grid_{grid}"] = {
            "status": "PASS",
            "num_workers": grid,
            "trace_slots_verified": len(expected_slots),
            "sample_mappings": traces,
        }
    return summaries


compiled_mix_ops: list[OpSpec] = []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    args = parser.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    torch.manual_seed(2026)

    ensure_mega_backend_registered()
    npu_target = GPUTarget("npu", "Ascend950PR_9579", 0)
    mega_target_obj = GPUTarget(MEGA_BACKEND, "Ascend950PR_9579", 0)

    with tempfile.TemporaryDirectory(prefix="decentralized_launch_") as td:
        tmpdir = Path(td)
        ta_mm = _compile_ta_fn(_ta_matmul_kernel, core="aic", npu_target=npu_target, tmpdir=tmpdir, symbol="launch_ta_matmul")
        ta_add = _compile_ta_fn(_ta_add_kernel, core="aiv", npu_target=npu_target, tmpdir=tmpdir, symbol="launch_ta_add")
        ta_rope = _compile_ta_fn(
            matmul_rope_compute,
            core="mix",
            npu_target=npu_target,
            tmpdir=tmpdir,
            symbol="launch_ta_matmul_rope",
            constants={
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 256,
                "BLOCK_SIZE_K": 64,
                "BLOCK_ROPE": 64,
                "K_VAL": 0,
                "N_VAL": 0,
                "R_VAL": 0,
            },
        )

        global compiled_mix_ops
        compiled_mix_ops = [
            OpSpec(op_id=0, name="ta_matmul", core_mode="aic", device_fn=ta_mm),
            OpSpec(op_id=1, name="ta_add", core_mode="aiv", device_fn=ta_add),
            OpSpec(op_id=2, name="ta_mix_rope", core_mode="mix", device_fn=ta_rope),
            OpSpec(op_id=3, name="ascendc_matmul", core_mode="aic", ascendc_symbol="dtile_ascendc_matmulA5"),
            OpSpec(op_id=4, name="ascendc_add", core_mode="aiv", ascendc_symbol="dtile_ascendc_add"),
            OpSpec(op_id=5, name="ascendc_mix_rope", core_mode="mix", ascendc_symbol="dtile_ascendc_matmul_rope"),
        ]
        compiled_mix = compile_decentralized_kernel(
            compiled_mix_ops,
            launch_mode="mix",
            slot_stride=16,
            use_dcci=True,
            emit_mix_sync=True,
            enable_instrumentation=True,
            target=mega_target_obj,
        )

        aiv_ops = [
            OpSpec(op_id=0, name="ta_add", core_mode="aiv", device_fn=ta_add),
            OpSpec(op_id=1, name="ascendc_add", core_mode="aiv", ascendc_symbol="dtile_ascendc_add"),
        ]
        compiled_aiv = compile_decentralized_kernel(
            aiv_ops,
            launch_mode="pure_aiv",
            slot_stride=16,
            use_dcci=True,
            emit_mix_sync=False,
            enable_instrumentation=True,
            target=mega_target_obj,
        )

        mix_res = run_mix_grid_connected_suite(compiled_mix, device)
        aiv_res = run_pure_aiv_grid_suite(compiled_aiv, aiv_ops, device)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ARTIFACT_DIR / "decentralized_launch_and_roles_results.json"
    summary = {
        "scheme": "U",
        "device_logical": args.device,
        "mix": mix_res,
        "pure_aiv": aiv_res,
        "status": "PASS",
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Decentralized launch, role mapping, residency & TA+AscendC suite -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
