# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host regression suite for audit fixes, real L1-B backend lowering (Stage C), and GLM 5.2 TargetRuntime (Stage D)."""
from __future__ import annotations

import ast
import gc
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch

_HOST_TEST_DIR = str(Path(__file__).resolve().parent)
if _HOST_TEST_DIR not in sys.path:
    sys.path.insert(0, _HOST_TEST_DIR)
from _file_import import load_module_from_path

from triton_dist.mega_kernel_ascend.models_blade.ir import (
    GraphBuilder,
    IRVerificationError,
    verify,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.target_program import (
    Glm52Config,
    Glm52WeightBinder,
    build_glm52_target_program,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.target_runtime import (
    Glm52BucketSpec,
    Glm52TargetRuntime,
)
from triton_dist.mega_kernel_ascend.models_blade.operators import (
    RegionProblem,
    RegionTensor,
    emit_artifact,
    resolve_region,
)
from triton_dist.mega_kernel_ascend.models_blade.planning import (
    CompilationFailure,
    CompileRequest,
    compile_program,
)
from triton_dist.mega_kernel_ascend.models_blade.runtime import (
    AsyncCompletionHandle,
    BufferBinding,
    Completion,
    DeviceBackendExecutor,
    DeviceUnavailableError,
    DispatchNotPreparedError,
    QuarantinedInstanceError,
    RuntimeInstance,
    lower_launch_spec,
    quarantined_owner_count,
)
from triton_dist.mega_kernel_ascend.models_blade.scheduling import (
    ScheduleConflict,
    ScheduleDraft,
    SchedulePolicy,
    TaskView,
    WorkerQueueEntry,
    plan_schedule,
    project_physical_worker_queues,
)
from triton_dist.mega_kernel_ascend.models_blade.serving import (
    Session,
)
from triton_dist.mega_kernel_ascend.models_blade.target import (
    DType,
    MemoryPool,
    TargetSpec,
)

REPO_PYTHON = Path(__file__).resolve().parents[4]


def _make_dummy_buffers_with_derivers(
    plan,
    cfg: Glm52Config,
    *,
    base_addr: int = 0x100000,
) -> tuple[dict[str, tuple[int, int, object]], dict[str, object]]:
    """Build concrete Host buffer bindings + real CPU kv_b_proj tensors for GLM 5.2 weight derivers."""
    io_bufs: dict[str, tuple[int, int, object]] = {}
    w_bufs: dict[str, object] = {}
    cursor = int(base_addr)
    prog = plan.program
    slot_seen: dict[int, tuple[int, int, object]] = {}
    for vid in prog.inputs:
        v = prog.values[vid]
        sid = plan.memory.value_to_slot_id[vid]
        n = v.type.nbytes()
        buf = (cursor, n, f"in:{v.name}")
        io_bufs[v.name] = buf
        slot_seen[sid] = buf
        cursor += ((n + 4095) // 4096) * 4096
    for out_name, vid in prog.outputs.items():
        if out_name not in io_bufs:
            root_vid = prog.root_value_id(vid)
            sid = plan.memory.value_to_slot_id[root_vid]
            if sid in slot_seen:
                io_bufs[out_name] = slot_seen[sid]
            else:
                n = prog.values[root_vid].type.nbytes()
                buf = (cursor, n, f"out:{out_name}")
                io_bufs[out_name] = buf
                slot_seen[sid] = buf
                cursor += ((n + 4095) // 4096) * 4096
    for sname, sp in prog.states.items():
        n = sp.type.nbytes()
        io_bufs[sname] = (cursor, n, f"state:{sname}")
        cursor += ((n + 4095) // 4096) * 4096
    local_heads = cfg.num_attention_heads // cfg.tp_size
    kv_b_rows = local_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim)
    for wname, ws in prog.weights.items():
        if ws.weight_layout in ("mla_kc", "mla_vc"):
            src_key = wname.rsplit(".", 1)[0] + ".kv_b_proj.weight"
            if src_key not in w_bufs:
                w_bufs[src_key] = torch.empty((kv_b_rows, cfg.kv_lora_rank), dtype=torch.bfloat16)
            continue
        n = prog.values[ws.value_id].type.nbytes()
        w_bufs[wname] = (cursor, n, f"w:{wname}")
        cursor += ((n + 4095) // 4096) * 4096
    return io_bufs, w_bufs


def _clean_subprocess_env() -> dict[str, str]:
    """Subprocess env inheriting the active Python/installed triton_dist resolution without worktree shadowing."""
    env = dict(os.environ)
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["ASCEND_RT_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


class TargetS6AuditAndBackendsTests(unittest.TestCase):
    def test_triton_dist_jit_callable_under_both_import_orders_zero_npu_probe(self):
        """Importing triton_dist.jit before triton_dist must never shadow triton_dist.jit callable."""
        env = _clean_subprocess_env()
        for script in (
            "from triton_dist.jit import get_shmem_extern_lib; import sys, triton_dist; "
            "assert callable(triton_dist.jit), type(triton_dist.jit); "
            "assert 'torch_npu' not in sys.modules",
            "import sys, triton_dist; assert callable(triton_dist.jit), type(triton_dist.jit); "
            "assert 'torch_npu' not in sys.modules",
        ):
            proc = subprocess.run(
                [sys.executable, "-B", "-c", script],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"failed script={script!r}: stderr={proc.stderr}")

    def test_partial_read_gm_reuse_cpu_replay_and_zero_consumer_transient_op(self):
        """4-Add partial-read GM reuse must produce bit-identical CPU replay and never overwrite live tiles."""
        g = GraphBuilder(entry="partial_read_reuse")
        x = g.input("x", (16, 16), DType.BF16)
        y = g.input("y", (16, 16), DType.BF16)
        a = g.add(x, y, name="a")
        a_top = g.view(a, shape=(4, 16), byte_offset=0, name="a_top")
        x_top = g.view(x, shape=(4, 16), byte_offset=0, name="x_top")
        b = g.add(a_top, x_top, name="b")
        c = g.add(x, y, name="c")
        d = g.add(a, c, name="d")
        d_top = g.view(d, shape=(4, 16), byte_offset=0, name="d_top")
        out = g.add(b, d_top, name="out")
        g.output("out", out)
        prog = g.finish()

        target = TargetSpec.ascend_950()
        results: dict[bool, list[float]] = {}
        for reuse in (False, True):
            plan = compile_program(
                prog,
                CompileRequest(
                    target=target,
                    execution_backend="decentralized",
                    memory_reuse=reuse,
                    op_constraints={"add": {"TILE_ROWS": 1}},
                ),
            )
            # Replay every scheduled task in exact ordered_task_ids order on CPU memory pools.
            pool_mem: dict[MemoryPool, bytearray] = {
                MemoryPool.RECYCLABLE_GM: bytearray(max(64, plan.launch_spec.pool_bytes.get(MemoryPool.RECYCLABLE_GM, 0))),
                MemoryPool.PERSISTENT_GM: bytearray(max(64, plan.launch_spec.pool_bytes.get(MemoryPool.PERSISTENT_GM, 0))),
            }
            ext_mem: dict[int, bytearray] = {}
            x_sid = plan.memory.value_to_slot_id[x.id]
            y_sid = plan.memory.value_to_slot_id[y.id]
            out_sid = plan.memory.value_to_slot_id[out.id]
            ext_mem[x_sid] = bytearray(torch.full((16, 16), 1.0, dtype=torch.bfloat16).view(torch.uint8).numpy().tobytes())
            ext_mem[y_sid] = bytearray(torch.full((16, 16), 2.0, dtype=torch.bfloat16).view(torch.uint8).numpy().tobytes())
            ext_mem[out_sid] = bytearray(4 * 16 * 2)

            def _read_row(sid: int, row: int, cols: int) -> torch.Tensor:
                if sid in plan.launch_spec.slot_roots:
                    root_sid, root_off = plan.launch_spec.slot_roots[sid]
                else:
                    root_sid, root_off = sid, 0
                pool, off, _ = plan.launch_spec.slot_offsets[root_sid]
                buf = ext_mem[root_sid] if pool is MemoryPool.EXTERNAL else pool_mem[pool]
                base = (0 if pool is MemoryPool.EXTERNAL else off) + root_off + row * cols * 2
                raw = bytes(buf[base : base + cols * 2])
                return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).clone()

            def _write_row(sid: int, row: int, cols: int, val: torch.Tensor) -> None:
                pool, off, _ = plan.launch_spec.slot_offsets[sid]
                buf = ext_mem[sid] if pool is MemoryPool.EXTERNAL else pool_mem[pool]
                base = (0 if pool is MemoryPool.EXTERNAL else off) + row * cols * 2
                buf[base : base + cols * 2] = val.to(torch.bfloat16).view(torch.uint8).numpy().tobytes()

            entries = {e.task_id: e for qs in plan.schedule.worker_queues.values() for e in qs}
            for tid in plan.schedule.ordered_task_ids:
                e = entries[tid]
                m, n, tr = struct.unpack("<3I", e.args_bytes)
                for r in range(e.tile_id * tr, min(m, (e.tile_id + 1) * tr)):
                    lhs = _read_row(e.io_slots[0], r, n)
                    rhs = _read_row(e.io_slots[1], r, n)
                    _write_row(e.io_slots[2], r, n, lhs + rhs)

            out_t = torch.frombuffer(bytearray(ext_mem[out_sid]), dtype=torch.bfloat16).to(torch.float32)
            results[reuse] = out_t[:16].tolist()
        self.assertEqual(results[False], [10.0] * 16)
        self.assertEqual(results[True], results[False])

        # Multi-output op with unused outputs (layer_norm_v4 mean/rstd) must not create self-deps under reuse=True.
        g2 = GraphBuilder(entry="unused_multi_out")
        lx = g2.input("x", (16, 128), DType.BF16)
        lg = g2.weight("g", (128,), DType.FP32)
        lb = g2.weight("b", (128,), DType.FP32)
        ly, _lm, _lr = g2.op(
            "layer_norm_v4",
            (lx, lg, lb),
            (("y", (16, 128), DType.BF16), ("m", (16, 1), DType.FP32), ("r", (16, 1), DType.FP32)),
        )
        g2.output("y", ly)
        plan2 = compile_program(g2.finish(), CompileRequest(target=target, memory_reuse=True))
        self.assertGreater(plan2.cost_report.task_count, 0)

    def test_external_view_root_offset_auto_derivation_and_rebind(self):
        """External view slots auto-derive from root_ptr + byte_offset on bind & rebind; direct bind rejected."""
        g = GraphBuilder(entry="ext_view_rebind")
        s0 = g.state("buf", (16, 16), DType.BF16)
        x = g.input("x", (4, 16), DType.BF16)
        s_slice = g.view(s0, shape=(4, 16), byte_offset=4 * 16 * 2, name="s_slice")
        y = g.add(s_slice, x, name="y")
        g.output("y", y)
        prog = g.finish()

        plan = compile_program(prog, CompileRequest(target=TargetSpec.ascend_950()))
        s_sid = plan.memory.value_to_slot_id[s0.id]
        sv_sid = plan.memory.value_to_slot_id[s_slice.id]
        x_sid = plan.memory.value_to_slot_id[x.id]
        y_sid = plan.memory.value_to_slot_id[y.id]
        self.assertEqual(plan.launch_spec.slot_roots[sv_sid], (s_sid, 4 * 16 * 2))

        inst = RuntimeInstance(
            plan.launch_spec,
            {
                s_sid: BufferBinding(s_sid, 0x100000, 16 * 16 * 2, "s1"),
                x_sid: BufferBinding(x_sid, 0x200000, 4 * 16 * 2, "x1"),
                y_sid: BufferBinding(y_sid, 0x300000, 4 * 16 * 2, "y1"),
            },
        )
        self.assertEqual(inst.bindings[sv_sid].data_ptr, 0x100000 + 4 * 16 * 2)

        # Direct binding of derived view slot must be rejected.
        with self.assertRaises(ValueError):
            inst.rebind({sv_sid: BufferBinding(sv_sid, 0x900000, 4 * 16 * 2, "illegal")})

        # Rebinding root automatically updates derived view slot to new_root + byte_offset.
        inst.rebind({s_sid: BufferBinding(s_sid, 0x400000, 16 * 16 * 2, "s2")})
        self.assertEqual(inst.bindings[sv_sid].data_ptr, 0x400000 + 4 * 16 * 2)

    def test_cross_graph_value_rejection_and_strided_slice_preservation(self):
        """Cross-graph Value mixing and stride-dropping / OOB slices must fail loudly."""
        g1 = GraphBuilder(entry="g1")
        g2 = GraphBuilder(entry="g2")
        v1 = g1.input("a", (8, 8), DType.BF16)
        v2 = g2.input("b", (8, 8), DType.BF16)
        with self.assertRaises(ValueError):
            g2.add(v1, v2)

        # Non-contiguous column slice preserves parent row stride (16, 1) and verifies cleanly.
        g3 = GraphBuilder(entry="strided_view")
        mat = g3.input("mat", (8, 16), DType.BF16)
        col_slice = g3.view(mat, shape=(8, 4), strides=(16, 1), byte_offset=4 * 2, name="col_slice")
        g3.output("col", col_slice)
        p3 = g3.finish()
        self.assertEqual(p3.values[col_slice.id].type.strides, (16, 1))
        verify(p3)

        # Out-of-bounds strided slice must fail verify().
        g4 = GraphBuilder(entry="oob_strided_view")
        mat4 = g4.input("mat", (8, 16), DType.BF16)
        bad = g4.view(mat4, shape=(8, 8), strides=(16, 1), byte_offset=12 * 2, name="bad")
        g4.output("bad", bad)
        with self.assertRaises(IRVerificationError):
            g4.finish()

    def test_session_weight_swap_backend_switch_plan_key_and_async_quarantine(self):
        """Weight swap W1->W2, backend switch, plan_key weight rename, and async owner retention / quarantine."""
        target = TargetSpec.ascend_950()

        def _make_prog(wname: str):
            g = GraphBuilder(entry="mm")
            x = g.input("x", (16, 64), DType.BF16)
            w = g.weight(wname, (64, 64), DType.BF16)
            y = g.matmul(x, w, name="y")
            g.output("y", y)
            return g.finish()

        p_a = _make_prog("w_a")
        p_b = _make_prog("w_b")
        self.assertNotEqual(
            compile_program(p_a, CompileRequest(target=target)).plan_key,
            compile_program(p_b, CompileRequest(target=target)).plan_key,
        )

        # Weight swap W1 -> W2 and backend switch aicpu -> decentralized -> aicpu.
        seen_runs: list[tuple[str, int]] = []

        def _exec(spec, bindings, stream_id, compiled_image=None):
            w_sid = spec.weight_slots[0]
            seen_runs.append((spec.backend, bindings[w_sid].data_ptr))
            return None

        sess = Session(executor=_exec)
        sess.register_program(p_a)
        io_b = {"x": (0x100000, 16 * 64 * 2, "x"), "y": (0x200000, 16 * 64 * 2, "y")}
        sess.prepare("mm", CompileRequest(target=target, execution_backend="aicpu"), io_b, weight_buffers={"w_a": (0x300000, 64 * 64 * 2, "W1")})
        sess.run("mm")
        sess.prepare("mm", CompileRequest(target=target, execution_backend="aicpu"), io_b, weight_buffers={"w_a": (0x400000, 64 * 64 * 2, "W2")})
        sess.run("mm")
        sess.prepare("mm", CompileRequest(target=target, execution_backend="decentralized"), io_b, weight_buffers={"w_a": (0x400000, 64 * 64 * 2, "W2")})
        sess.run("mm")
        sess.prepare("mm", CompileRequest(target=target, execution_backend="aicpu"), io_b, weight_buffers={"w_a": (0x400000, 64 * 64 * 2, "W2")})
        sess.run("mm")
        self.assertEqual(
            seen_runs,
            [("aicpu", 0x300000), ("aicpu", 0x400000), ("decentralized", 0x400000), ("aicpu", 0x400000)],
        )
        sess.close()

        # Async completion retains owners across rebind() until mark_complete(), and quarantine outlives close()+gc.
        plan = compile_program(p_a, CompileRequest(target=target, execution_backend="decentralized"))
        x_sid = plan.memory.value_to_slot_id[p_a.inputs[0]]
        y_sid = plan.memory.value_to_slot_id[p_a.outputs["y"]]
        w_sid = plan.memory.value_to_slot_id[p_a.weights["w_a"].value_id]
        handle = AsyncCompletionHandle()

        def _async_exec(spec, bindings, stream_id, compiled_image=None):
            return handle

        owner_old = ["old_owner_payload"]
        inst = RuntimeInstance(
            plan.launch_spec,
            {
                x_sid: BufferBinding(x_sid, 0x100000, 16 * 64 * 2, owner_old),
                y_sid: BufferBinding(y_sid, 0x200000, 16 * 64 * 2, "y"),
                w_sid: BufferBinding(w_sid, 0x300000, 64 * 64 * 2, "w"),
            },
            executor=_async_exec,
        )
        comp = inst.submit(stream_id=0)
        self.assertFalse(comp.is_complete)
        inst.rebind({x_sid: BufferBinding(x_sid, 0x500000, 16 * 64 * 2, "new_owner")})
        # Old owner is still retained in-flight until handle completes!
        self.assertTrue(any(owner_old in gen_owners for gen_owners in inst._in_flight_owners.values()))
        handle.mark_complete()
        comp.wait()
        self.assertTrue(comp.is_complete)
        inst.rebind({x_sid: BufferBinding(x_sid, 0x600000, 16 * 64 * 2, "newer_owner")})
        self.assertEqual(len(inst._in_flight_owners), 0)

        # Uncertain submit failure quarantines owners at process scope, surviving close() and gc.collect().
        q_before = quarantined_owner_count()

        def _bad_async_exec(spec, bindings, stream_id, compiled_image=None):
            raise RuntimeError("stream sync lost after device launch")

        inst2 = RuntimeInstance(
            plan.launch_spec,
            {
                x_sid: BufferBinding(x_sid, 0x100000, 16 * 64 * 2, ("quarantined_x",)),
                y_sid: BufferBinding(y_sid, 0x200000, 16 * 64 * 2, ("quarantined_y",)),
                w_sid: BufferBinding(w_sid, 0x300000, 64 * 64 * 2, ("quarantined_w",)),
            },
            executor=_bad_async_exec,
        )
        with self.assertRaises(RuntimeError):
            inst2.submit(stream_id=0)
        self.assertTrue(inst2.is_quarantined)
        with self.assertRaises(QuarantinedInstanceError):
            inst2.submit(stream_id=0)
        inst2.close()
        del inst2
        gc.collect()
        self.assertGreater(quarantined_owner_count(), q_before)

    def test_l1a_unpinned_add_parity_and_ascendc_provider_probing(self):
        """Unpinned add matches AddRowsSpec (M=64->3, 120->5, 256->10); ascendc/auto probe real plugins."""
        target = TargetSpec.ascend_950()
        rt = lambda name, shape, dt=DType.BF16: RegionTensor(name, shape, dt)

        for m, expected_tr in ((64, 3), (120, 5), (256, 10)):
            sol = resolve_region(RegionProblem("a", "add", (rt("x", (m, 6144)), rt("y", (m, 6144))), (rt("z", (m, 6144)),), target))
            self.assertEqual(sol.tile_geometry["TILE_ROWS"], expected_tr)

        # kv_quant_sparse_flash_attention rejects 3D non-BSND rank with rank_abi and wrong D/pitch with shape_abi.
        bad_fa_rank = resolve_region(
            RegionProblem(
                "fa_bad_rank", "kv_quant_sparse_flash_attention",
                (rt("k", (16, 128, 1, 656), DType.FP8_E4M3), rt("sp", (8, 1, 128), DType.INT32),
                 rt("q", (8, 16, 576)), rt("akv", (1,), DType.INT32), rt("bt", (1, 16), DType.INT32)),
                (rt("o", (8, 16, 512)),), target, attrs={"softmax_scale": 0.1, "sparse_mode": 3},
            )
        )
        self.assertEqual(getattr(bad_fa_rank, "failed_predicate", None), "rank_abi")
        bad_fa = resolve_region(
            RegionProblem(
                "fa_bad", "kv_quant_sparse_flash_attention",
                (rt("k", (16, 128, 1, 256), DType.FP8_E4M3), rt("sp", (1, 8, 1, 128), DType.INT32),
                 rt("q", (1, 8, 16, 128)), rt("akv", (1,), DType.INT32), rt("bt", (1, 16), DType.INT32)),
                (rt("o", (1, 8, 16, 64)),), target, attrs={"softmax_scale": 0.1, "sparse_mode": 3},
            )
        )
        self.assertEqual(getattr(bad_fa, "failed_predicate", None), "shape_abi")

        # Isolated missing-ext negative test: provider='ascendc' fails honestly; provider='auto' resolves TD.
        prob_asc = RegionProblem(
            "add_asc", "add", (rt("x", (64, 128)), rt("y", (64, 128))), (rt("z", (64, 128)),),
            target, constraints={"provider": "ascendc"},
        )
        prob_auto = RegionProblem(
            "add_auto", "add", (rt("x", (64, 128)), rt("y", (64, 128))), (rt("z", (64, 128)),),
            target, constraints={"provider": "auto"},
        )
        with mock.patch(
            "triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._ext_loader._load_module",
            side_effect=RuntimeError("no prebuilt ascendc tiling ext in isolated negative test"),
        ):
            rej = resolve_region(prob_asc)
            self.assertEqual(getattr(rej, "failed_predicate", None), "ascendc_native_tiler_unavailable")
            sol_auto = resolve_region(prob_auto)
            self.assertEqual(sol_auto.ref.provider, "td")

        # If a real prebuilt AscendC tiling .so is loadable in this environment, run the real positive path.
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._ext_loader import _load_module
        try:
            _load_module()
            has_real_ext = True
        except Exception:
            has_real_ext = False
        if has_real_ext:
            sol_asc = resolve_region(prob_asc)
            self.assertFalse(hasattr(sol_asc, "failed_predicate"), f"real ascendc failed: {sol_asc}")
            self.assertEqual(sol_asc.ref.provider, "ascendc")
            art_asc = emit_artifact(sol_asc.ref, target_name=target.name)
            self.assertEqual(art_asc.source_kind, "ascendc_extern")

    def test_intra_collective_wait_rejection_and_physical_mix_projection(self):
        """Both backends reject intra-collective waits; physical 3-role MIX projection catches cross-role deadlock."""
        target = TargetSpec.ascend_950()
        coll_tasks = (
            TaskView(0, 0, 0, 2, "td.ar", "aiv", 1, 1, is_collective=True, co_resident_group="g0"),
            TaskView(1, 0, 1, 2, "td.ar", "aiv", 1, 1, predecessors=(0,), is_collective=True, co_resident_group="g0"),
        )
        for backend in ("aicpu", "decentralized"):
            res = plan_schedule(coll_tasks, SchedulePolicy(backend=backend, target=target))
            self.assertIsInstance(res, ScheduleConflict)
            self.assertEqual(res.code, "CYCLE_DETECTED")

        # Verify physical 3-role projection for per_role vs mix_leader.
        mix_tasks = (
            TaskView(0, 0, 0, 1, "v_mix", "mix", 6, 4),
            TaskView(1, 1, 0, 1, "v_aiv", "aiv", 1, 1, predecessors=(0,)),
        )
        d_per = plan_schedule(mix_tasks, SchedulePolicy(backend="decentralized", target=target, completion_mode="per_role"))
        p_per = project_physical_worker_queues(d_per)
        self.assertEqual(p_per.num_workers, 3 * target.aic_count)
        self.assertEqual(len(p_per.task_slots[0]), 3)
        self.assertEqual(sum(len(q) for q in p_per.worker_queues), 4)

        d_lead = plan_schedule(mix_tasks, SchedulePolicy(backend="decentralized", target=target, completion_mode="mix_leader"))
        p_lead = project_physical_worker_queues(d_lead)
        self.assertEqual(len(p_lead.task_slots[0]), 1)

        # Synthetic cross-role MIX rendezvous deadlock: AIC has [T0(mix), T1(mix)] while wait forces T1 -> T0.
        bad_draft = ScheduleDraft(
            backend="decentralized",
            ordered_task_ids=(0, 1),
            worker_queues={
                (0, "mix"): (
                    WorkerQueueEntry(0, 0, 0, 1, "v", 0, "mix", wait_tasks=(1,)),
                    WorkerQueueEntry(1, 1, 0, 1, "v", 0, "mix"),
                )
            },
            worker_loads={0: 2},
            critical_path_heights={0: 1, 1: 1},
            control_metadata={"launch_mode": "mix", "completion_mode": "per_role", "num_core_groups": 1},
        )
        with self.assertRaises(ValueError):
            project_physical_worker_queues(bad_draft)

    def test_stage_c_backend_lowering_decentralized_and_aicpu_on_glm52(self):
        """Real Stage C lowering emits hardware-ABI tables + AST-valid worker kernels on both backends."""
        cfg = Glm52Config(num_hidden_layers=2, first_k_dense_replace=1)
        prog = build_glm52_target_program(cfg, tokens=8, num_blocks=16, block_size=128)
        target = TargetSpec.ascend_950()

        for backend in ("decentralized", "aicpu"):
            plan = compile_program(prog, CompileRequest(target=target, execution_backend=backend))
            io_b, w_b = _make_dummy_buffers_with_derivers(plan, cfg)
            ex = DeviceBackendExecutor()
            resolved_w = Glm52WeightBinder().resolve(w_b, prog.weights)
            sess = Session(executor=ex)
            sess.register_program(prog)
            sess.prepare(prog.entry, CompileRequest(target=target, execution_backend=backend), io_b, weight_buffers=resolved_w)
            with self.assertRaises(DeviceUnavailableError):
                sess.run(prog.entry)
            img = ex.last_prepared_image
            self.assertIsNotNone(img)
            self.assertEqual(img.backend, backend)
            ast.parse(img.worker_source)
            self.assertNotIn("import *", img.worker_source)
            if backend == "decentralized":
                dt = img.decentralized_tables
                self.assertIsNotNone(dt)
                self.assertEqual(dt.num_workers, 3 * target.aic_count)
                self.assertGreater(len(dt.task_table_rows), plan.cost_report.task_count)
                self.assertIn("def decentralized_worker_kernel(", img.worker_source)
                self.assertIn("_mix_entry_sync()", img.worker_source)
                self.assertIn("_mix_exit_sync()", img.worker_source)
            else:
                at = img.aicpu_tables
                self.assertIsNotNone(at)
                self.assertEqual(at.num_tasks, plan.cost_report.task_count)
                self.assertEqual(len(at.dispatch_types), at.num_ops)
                self.assertEqual(len(at.op_kernel_types), at.num_ops)
                self.assertIn("def kernel(ctxData):", img.worker_source)
                self.assertIn("ring.get_dispatch_type()", img.worker_source)
            sess.close()

    def test_stage_d_glm52_target_runtime_buckets_unfused_moe_and_all_mtp_forms(self):
        """Production L4 Glm52TargetRuntime prepares/freezes/runs decode, prefill, unfused MoE, and all 3 MTP forms."""
        cfg = Glm52Config(
            hidden_size=1024,
            vocab_size=2048,
            num_hidden_layers=2,
            first_k_dense_replace=1,
            intermediate_size=1024,
            moe_intermediate_size=512,
            num_attention_heads=16,
            q_lora_rank=256,
            kv_lora_rank=512,
            qk_nope_head_dim=192,
            qk_rope_head_dim=64,
            v_head_dim=256,
            index_n_heads=32,
            index_head_dim=128,
            index_topk=128,
            index_topk_freq=2,
            index_skip_topk_offset=1,
            n_routed_experts=256,
            n_shared_experts=1,
            num_experts_per_tok=8,
            num_nextn_predict_layers=1,
        )
        launched: list[tuple[str, str, int]] = []

        def _host_hook(prepared_img, stream_id: int):
            launched.append((prepared_img.backend, prepared_img.image_identity, stream_id))
            return None

        rt = Glm52TargetRuntime(cfg, target=TargetSpec.ascend_950(), execution_backend="decentralized", launch_hook=_host_hook)
        b_dec = Glm52BucketSpec(tokens=1, num_blocks=16, max_blocks=8, index_rope_table_len=2048)
        b_prefill_emb = Glm52BucketSpec(tokens=4, num_blocks=16, max_blocks=8, index_rope_table_len=2048, use_inputs_embeds=True)
        b_unfused = Glm52BucketSpec(tokens=2, num_blocks=16, index_rope_table_len=2048, start_layer=1, end_layer=2, use_fused_moe_ub=False)

        # Build once to get shapes, then prepare all 3 buckets sharing one mutable weight dict
        # (bucket 1 releases kv_b_proj.weight; buckets 2 & 3 reuse L4 Glm52WeightBinder's per-source cache!).
        p_dec = build_glm52_target_program(cfg, tokens=1, num_blocks=16, max_blocks=8, index_rope_table_len=2048, entry=b_dec.entry_name)
        io_dec, shared_w = _make_dummy_buffers_with_derivers(
            compile_program(p_dec, CompileRequest(target=rt.target)), cfg
        )
        p_emb = build_glm52_target_program(cfg, tokens=4, num_blocks=16, max_blocks=8, index_rope_table_len=2048, use_inputs_embeds=True, entry=b_prefill_emb.entry_name)
        io_emb, _ = _make_dummy_buffers_with_derivers(
            compile_program(p_emb, CompileRequest(target=rt.target)), cfg
        )
        p_unf = build_glm52_target_program(cfg, tokens=2, num_blocks=16, index_rope_table_len=2048, start_layer=1, end_layer=2, use_fused_moe_ub=False, entry=b_unfused.entry_name)
        io_unf, _ = _make_dummy_buffers_with_derivers(
            compile_program(p_unf, CompileRequest(target=rt.target)), cfg
        )
        self.assertIn("grouped_matmul_w4a8", [op.op for op in p_unf.ops])
        self.assertIn("moe_finalize_routing_v2", [op.op for op in p_unf.ops])

        rt.prepare_bucket(b_dec, io_dec, weight_buffers=shared_w)
        # Caller shared_w is never mutated in place; buckets 2 & 3 reuse L4 Glm52WeightBinder's same-source cache,
        # and a second runtime can bind the exact same weight dict cleanly.
        self.assertTrue(any(k.endswith(".kv_b_proj.weight") for k in shared_w))
        rt.prepare_bucket(b_prefill_emb, io_emb, weight_buffers=shared_w)
        rt.prepare_bucket(b_unfused, io_unf, weight_buffers=shared_w, execution_backend="aicpu")
        rt_second = Glm52TargetRuntime(cfg, target=TargetSpec.ascend_950(), execution_backend="decentralized", launch_hook=_host_hook)
        rt_second.prepare_bucket(b_dec, io_dec, weight_buffers=shared_w)
        rt_second.close()

        # Also prepare all 3 MTP forms on the same Glm52TargetRuntime.
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.mtp_program import (
            build_glm52_mtp_fused_extend_program,
            build_glm52_mtp_hidden_only_program,
            build_glm52_mtp_recurrent_program,
        )
        mtp_entries: dict[str, str] = {}
        for form, prog_m, kw in (
            ("hidden_only", build_glm52_mtp_hidden_only_program(cfg, tokens=4, num_blocks=16, max_blocks=8, index_rope_table_len=2048), {"tokens": 4, "num_blocks": 16, "max_blocks": 8, "index_rope_table_len": 2048}),
            ("recurrent", build_glm52_mtp_recurrent_program(cfg, batch_size=2, num_spec_steps=2, num_blocks=16, max_blocks=8, index_rope_table_len=2048), {"batch_size": 2, "num_spec_steps": 2, "num_blocks": 16, "max_blocks": 8, "index_rope_table_len": 2048}),
            ("fused_extend", build_glm52_mtp_fused_extend_program(cfg, num_spec_steps=2, num_blocks=16, max_blocks=8, index_rope_table_len=2048), {"num_spec_steps": 2, "num_blocks": 16, "max_blocks": 8, "index_rope_table_len": 2048}),
        ):
            io_m, w_m = _make_dummy_buffers_with_derivers(
                compile_program(prog_m, CompileRequest(target=rt.target)), cfg
            )
            prep_m = rt.prepare_mtp(form, io_buffers=io_m, weight_buffers=w_m, **kw)
            mtp_entries[form] = prep_m.entry

        rt.freeze()
        with self.assertRaises(DispatchNotPreparedError):
            rt.forward("unprepared_bucket")

        res_dec = rt.forward(b_dec.entry_name, stream_id=3)
        res_unf = rt.forward(b_unfused.entry_name, stream_id=5)
        res_mtp = rt.forward(mtp_entries["hidden_only"], stream_id=7)
        self.assertEqual(res_dec.completion.stream_id, 3)
        self.assertEqual(res_unf.completion.stream_id, 5)
        self.assertEqual(res_mtp.completion.stream_id, 7)
        self.assertEqual([b for b, _, _ in launched], ["decentralized", "aicpu", "decentralized"])
        rt.close()

        # Fresh subprocess import isolation for Glm52TargetRuntime (zero legacy modules loaded).
        env = _clean_subprocess_env()
        proc = subprocess.run(
            [
                sys.executable, "-B", "-c",
                "import sys; "
                "import triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.target_runtime as m; "
                "bad = [k for k in sys.modules if any(x in k for x in ('model_builder', 'op_builders', 'providers', 'models_blade.engine', 'decentralized_runner', 'torch_npu'))]; "
                "assert not bad, bad",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"target_runtime import leaked legacy modules: {proc.stderr}")

    def test_q4_finding1_cross_page_index_rope_table_and_mtp_pos_zero_mask(self):
        """Q4 #1: Decode T=1 preserves full index_cos_sin_cache capacity P=4096; MTP hidden_only masks position==0."""
        target = TargetSpec.ascend_950()
        cfg = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=2, first_k_dense_replace=1,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, max_position_embeddings=4096,
        )
        prog_dec = build_glm52_target_program(cfg, tokens=1, num_blocks=16, block_size=128)
        plan_dec = compile_program(prog_dec, CompileRequest(target=target))
        idx_cs_vid = [vid for vid in prog_dec.inputs if prog_dec.values[vid].name == "index_cos_sin_cache"][0]
        self.assertEqual(prog_dec.values[idx_cs_vid].type.concrete_shape(), (4096, 64))
        rope_ops = [op for op in prog_dec.ops if op.op == "indexer_rope"]
        self.assertGreater(len(rope_ops), 0)
        for rop in rope_ops:
            words = struct.unpack("<10I", plan_dec.variants[rop.id].packed_args)
            # packed_args[8] is P (table capacity), must be 4096 so position=128 < P!
            self.assertEqual(words[8], 4096)

        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.mtp_program import (
            build_glm52_mtp_hidden_only_program,
        )
        prog_mtp = build_glm52_mtp_hidden_only_program(cfg, tokens=4, num_blocks=16)
        ops_list = [op.op for op in prog_mtp.ops]
        self.assertIn("equal_scalar_1d", ops_list)
        self.assertIn("zeros_like", ops_list)
        self.assertIn("select_v2", ops_list)
        eq_op = next(op for op in prog_mtp.ops if op.op == "equal_scalar_1d")
        self.assertEqual(eq_op.attrs["scalar_value"], 0)
        plan_mtp = compile_program(prog_mtp, CompileRequest(target=target))
        self.assertGreater(plan_mtp.cost_report.task_count, 0)

    def test_q4_finding2_mtp_batch_identity_and_distinct_bucket_registration(self):
        """Q4 #2: BS=2 MTP recurrent encodes B=2, S1=1 on QLI & sparse FA; BS1/BS2/logits buckets stay distinct."""
        target = TargetSpec.ascend_950()
        cfg = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=2, first_k_dense_replace=1,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, max_position_embeddings=2048,
        )
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.mtp_program import (
            build_glm52_mtp_recurrent_program,
        )
        launched: list[str] = []
        rt = Glm52TargetRuntime(cfg, target=target, launch_hook=lambda img, sid: launched.append(img.image_identity) or None)

        specs = [
            {"batch_size": 1, "num_spec_steps": 2, "num_blocks": 16, "max_blocks": 8, "return_step_logits": False},
            {"batch_size": 2, "num_spec_steps": 2, "num_blocks": 16, "max_blocks": 8, "return_step_logits": False},
            {"batch_size": 2, "num_spec_steps": 2, "num_blocks": 16, "max_blocks": 8, "return_step_logits": True},
        ]
        preps = []
        for kw in specs:
            prog = build_glm52_mtp_recurrent_program(cfg, **kw)
            io_b, w_b = _make_dummy_buffers_with_derivers(compile_program(prog, CompileRequest(target=target)), cfg)
            preps.append(rt.prepare_mtp("recurrent", io_buffers=io_b, weight_buffers=w_b, **kw))

        # All 3 buckets have distinct entry names and plan keys.
        self.assertEqual(len({p.entry for p in preps}), 3)
        self.assertEqual(len({p.plan.plan_key for p in preps}), 3)

        # Verify BS=2 plan encodes B=2, S1=1 on both quant_lightning_indexer and kv_quant_sparse_flash_attention,
        # and declares block_tables of shape (2, 8).
        plan_bs2 = preps[1].plan
        bt_vid = [vid for vid in plan_bs2.program.inputs if plan_bs2.program.values[vid].name == "step.0.block_tables"][0]
        self.assertEqual(plan_bs2.program.values[bt_vid].type.concrete_shape(), (2, 8))
        qli_ops = [op for op in plan_bs2.program.ops if op.op == "quant_lightning_indexer"]
        fa_ops = [op for op in plan_bs2.program.ops if op.op == "kv_quant_sparse_flash_attention"]
        self.assertGreater(len(qli_ops), 0)
        self.assertGreater(len(fa_ops), 0)
        for op in qli_ops:
            words = struct.unpack("<11I", plan_bs2.variants[op.id].packed_args)
            self.assertEqual((words[0], words[1]), (2, 1))
        for op in fa_ops:
            words = struct.unpack("<10I", plan_bs2.variants[op.id].packed_args)
            self.assertEqual((words[0], words[1]), (2, 1))

        rt.freeze()
        for p in preps:
            rt.forward(p.entry)
        self.assertEqual(len(launched), 3)
        rt.close()

    def test_q4_finding3_glm_ep8_rank3_abi_shared_shmem_and_device_symbols(self):
        """Q4 #3: EP8 rank 3 passes rankSize=8/globalExpertNum=256, 3/8/4 IO slots, shared SHMEM, valid CORE_TYPE."""
        from triton_dist.mega_kernel_ascend.kernels.ascendc import device as ascendc_device
        from triton_dist.mega_kernel_ascend.models_blade.operators.catalog import _ASCENDC_DEVICE_SYMBOLS
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            generate_aicpu_dispatch_source,
            generate_decentralized_worker_source,
        )

        # Every AscendC extern symbol in catalog MUST exist in kernels/ascendc/device.py::CORE_TYPE.
        for op_name, dev_sym in _ASCENDC_DEVICE_SYMBOLS.items():
            self.assertIn(dev_sym, ascendc_device.CORE_TYPE, f"{op_name} -> {dev_sym} missing from CORE_TYPE")

        target = TargetSpec.ascend_950()
        cfg = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=2, first_k_dense_replace=1,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, n_routed_experts=256,
            ep_size=8, ep_rank=3, max_position_embeddings=2048,
        )
        prog_ep = build_glm52_target_program(cfg, tokens=8, num_blocks=16, block_size=128)
        ep_ops = {op.op: op for op in prog_ep.ops if op.op in ("moe_metadata_exchange", "moe_dispatch", "moe_combine")}
        self.assertEqual(set(ep_ops), {"moe_metadata_exchange", "moe_dispatch", "moe_combine"})
        # Exact GraphIR semantic IO arity (+ 1 shared SHMEM workspace added by L1-A => 3 / 8 / 4 total IO slots).
        self.assertEqual(len(ep_ops["moe_metadata_exchange"].inputs) + len(ep_ops["moe_metadata_exchange"].outputs), 2)
        self.assertEqual(len(ep_ops["moe_dispatch"].inputs) + len(ep_ops["moe_dispatch"].outputs), 7)
        self.assertEqual(len(ep_ops["moe_combine"].inputs) + len(ep_ops["moe_combine"].outputs), 3)
        for ep_name, ep_node in ep_ops.items():
            self.assertEqual(ep_node.attrs.get("rank"), 3, ep_name)
            self.assertEqual(ep_node.attrs.get("rank_size"), 8, ep_name)
            self.assertEqual(ep_node.attrs.get("global_expert_num"), 256, ep_name)

        # Invalid EP rank/size rejected by L1-A collective_protocol before native loader invocation.
        rt = lambda name, shape, dt=DType.BF16: RegionTensor(name, shape, dt)
        bad_ep = resolve_region(
            RegionProblem(
                "ep_bad", "moe_dispatch", (rt("x", (8, 512)),), (rt("y", (8, 512)),),
                target, attrs={"rank": 8, "rank_size": 8, "global_expert_num": 256},
            )
        )
        self.assertEqual(getattr(bad_ep, "failed_predicate", None), "collective_protocol")

        # Isolated missing-ext negative test verifies honest ascendc_native_tiler_unavailable without fake stubs.
        with mock.patch(
            "triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._ext_loader._load_module",
            side_effect=RuntimeError("no prebuilt ascendc tiling ext in isolated negative test"),
        ):
            with self.assertRaises(CompilationFailure) as ep_ctx:
                compile_program(prog_ep, CompileRequest(target=target, execution_backend="decentralized"))
            self.assertEqual(ep_ctx.exception.detail.failed_predicate, "ascendc_native_tiler_unavailable")

        # Verify real emit_artifact device symbols for all 3 EP ops match CORE_TYPE.
        from triton_dist.mega_kernel_ascend.models_blade.operators.contracts import VariantRef
        for ep_op, expected_sym in (
            ("moe_metadata_exchange", "dtile_ascendc_moe_metadata_exchange"),
            ("moe_dispatch", "dtile_ascendc_moe_dispatch"),
            ("moe_combine", "dtile_ascendc_moe_combine"),
        ):
            art = emit_artifact(
                VariantRef(op=ep_op, provider="ascendc", variant_id=f"ascendc.{ep_op}.v1", core_mode="aiv"),
                target_name=target.name,
            )
            self.assertEqual(art.symbol, expected_sym)
            self.assertEqual(art.source_kind, "ascendc_extern")
            self.assertIn(art.symbol, ascendc_device.CORE_TYPE)

    def test_q4_finding4_l4_weight_binder_no_l3_callback_and_no_cross_set_mixing(self):
        """Q4 #4: L4 Glm52WeightBinder prevents L3->L4 callbacks and never mixes weights across distinct weight sets."""
        target = TargetSpec.ascend_950()
        cfg = Glm52Config(
            hidden_size=512, vocab_size=2048, num_hidden_layers=1, first_k_dense_replace=1,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, max_position_embeddings=2048,
        )
        rt = Glm52TargetRuntime(cfg, target=target)
        # L3 Session holds ZERO model deriver callback hooks (attribute removed completely!).
        self.assertFalse(hasattr(rt.session, "_weight_derivers"))

        b1 = Glm52BucketSpec(tokens=1, num_blocks=16, index_rope_table_len=2048)
        b2 = Glm52BucketSpec(tokens=2, num_blocks=16, index_rope_table_len=2048)
        p1 = build_glm52_target_program(cfg, tokens=1, num_blocks=16, index_rope_table_len=2048, entry=b1.entry_name)
        p2 = build_glm52_target_program(cfg, tokens=2, num_blocks=16, index_rope_table_len=2048, entry=b2.entry_name)
        io1, w_a = _make_dummy_buffers_with_derivers(compile_program(p1, CompileRequest(target=target)), cfg)
        io2, w_b = _make_dummy_buffers_with_derivers(compile_program(p2, CompileRequest(target=target)), cfg)

        # Fill weight set A with 1.0 and weight set B with 2.0.
        kv_key = "model.layers.0.self_attn.kv_b_proj.weight"
        w_a[kv_key] = torch.full_like(w_a[kv_key], 1.0)
        w_b[kv_key] = torch.full_like(w_b[kv_key], 2.0)

        prep_a1 = rt.prepare_bucket(b1, io1, weight_buffers=w_a)
        self.assertIn(kv_key, w_a)
        # Same weight set A reuses cached derived w_kc/w_vc across buckets.
        prep_a2 = rt.prepare_bucket(b2, io2, weight_buffers=w_a)
        wkc_sid_1 = prep_a1.plan.memory.value_to_slot_id[prep_a1.plan.program.weights["model.layers.0.self_attn.w_kc"].value_id]
        wkc_sid_2 = prep_a2.plan.memory.value_to_slot_id[prep_a2.plan.program.weights["model.layers.0.self_attn.w_kc"].value_id]
        self.assertEqual(prep_a1.instance.bindings[wkc_sid_1].data_ptr, prep_a2.instance.bindings[wkc_sid_2].data_ptr)

        # Distinct weight set B derives its own distinct MLA weights (values == 2.0, different ptr).
        prep_b = rt.prepare_bucket(b1, io1, weight_buffers=w_b)
        self.assertNotEqual(prep_b.instance.bindings[wkc_sid_1].data_ptr, prep_a2.instance.bindings[wkc_sid_2].data_ptr)
        self.assertTrue(torch.all(prep_b.instance.bindings[wkc_sid_1].owner == 2.0))

        # Distinct weight set C missing kv_b_proj.weight MUST raise KeyError (never silently mix A or B!).
        w_c = {k: v for k, v in w_b.items() if k != kv_key}
        with self.assertRaises(KeyError):
            rt.prepare_bucket(b1, io1, weight_buffers=w_c)
        rt.close()

    def test_q4_finding5_three_stage_segmented_glm_gm_handoff_chain(self):
        """Q4 #5: 3-stage segmented GLM [0,3)->[3,5)->[5,6) passes hidden/residual/topk GM roots with zero alias clash."""
        target = TargetSpec.ascend_950()
        # Default DSA reuse pattern: index_topk_freq=4, index_skip_topk_offset=3
        # skips_indexer: L0=False, L1=False, L2=False, L3=True, L4=True, L5=True!
        cfg = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=6, first_k_dense_replace=2,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=4, index_skip_topk_offset=3, max_position_embeddings=2048,
        )
        self.assertTrue(cfg.skips_indexer(3))
        self.assertTrue(cfg.skips_indexer(5))

        rt = Glm52TargetRuntime(cfg, target=target)
        s0 = Glm52BucketSpec(tokens=4, num_blocks=16, index_rope_table_len=2048, start_layer=0, end_layer=3)
        s1 = Glm52BucketSpec(tokens=4, num_blocks=16, index_rope_table_len=2048, start_layer=3, end_layer=5)
        s2 = Glm52BucketSpec(tokens=4, num_blocks=16, index_rope_table_len=2048, start_layer=5, end_layer=6)

        p0 = build_glm52_target_program(cfg, tokens=4, num_blocks=16, index_rope_table_len=2048, start_layer=0, end_layer=3, entry=s0.entry_name)
        p1 = build_glm52_target_program(cfg, tokens=4, num_blocks=16, index_rope_table_len=2048, start_layer=3, end_layer=5, entry=s1.entry_name)
        p2 = build_glm52_target_program(cfg, tokens=4, num_blocks=16, index_rope_table_len=2048, start_layer=5, end_layer=6, entry=s2.entry_name)

        self.assertEqual(set(p0.outputs), {"out_hidden_states", "out_residual", "out_topk_indices"})
        self.assertEqual(set(p1.outputs), {"out_hidden_states", "out_residual", "out_topk_indices"})
        self.assertEqual(set(p2.outputs), {"final_hidden", "logits"})

        io0, w0 = _make_dummy_buffers_with_derivers(compile_program(p0, CompileRequest(target=target)), cfg, base_addr=0x1000000)
        io1, w1 = _make_dummy_buffers_with_derivers(compile_program(p1, CompileRequest(target=target)), cfg, base_addr=0x20000000)
        io2, w2 = _make_dummy_buffers_with_derivers(compile_program(p2, CompileRequest(target=target)), cfg, base_addr=0x40000000)

        # Wire Stage 0 outputs directly as Stage 1 inputs (distinct from Stage 1's own out_* buffers!),
        # and Stage 1 outputs directly as Stage 2 inputs!
        io1["in_hidden_states"] = io0["out_hidden_states"]
        io1["in_residual"] = io0["out_residual"]
        io1["in_topk_indices"] = io0["out_topk_indices"]
        # When Stage 1 [3,5) skips all indexers, out_topk_indices is a direct pass-through of in_topk_indices.
        if p1.outputs["out_topk_indices"] == next(v for v in p1.inputs if p1.values[v].name == "in_topk_indices"):
            io1["out_topk_indices"] = io1["in_topk_indices"]
        io2["in_hidden_states"] = io1["out_hidden_states"]
        io2["in_residual"] = io1["out_residual"]
        io2["in_topk_indices"] = io1["out_topk_indices"]

        prep0 = rt.prepare_bucket(s0, io0, weight_buffers=w0)
        prep1 = rt.prepare_bucket(s1, io1, weight_buffers=w1)
        prep2 = rt.prepare_bucket(s2, io2, weight_buffers=w2)

        # Verify middle segment [3,5) has strictly distinct external pointers for in_* vs out_*.
        in_h_sid = prep1.plan.memory.value_to_slot_id[next(v for v in p1.inputs if p1.values[v].name == "in_hidden_states")]
        out_h_sid = prep1.plan.memory.value_to_slot_id[p1.outputs["out_hidden_states"]]
        self.assertNotEqual(prep1.instance.bindings[in_h_sid].data_ptr, prep1.instance.bindings[out_h_sid].data_ptr)
        # And Stage 0's out_topk_indices ptr == Stage 1's in_topk_indices ptr!
        s0_out_tk = prep0.plan.memory.value_to_slot_id[p0.outputs["out_topk_indices"]]
        s1_in_tk = prep1.plan.memory.value_to_slot_id[next(v for v in p1.inputs if p1.values[v].name == "in_topk_indices")]
        self.assertEqual(prep0.instance.bindings[s0_out_tk].data_ptr, prep1.instance.bindings[s1_in_tk].data_ptr)
        self.assertIsNotNone(prep2)
        rt.close()

    def test_q5_p0_1_moe_short_sort_and_w4a8_authoritative_abi(self):
        """Q5 P0 #1: moe_sort SHORT_N/LOG_N never pad to 64; matmul_w4a8 & swiglu_quant use authoritative plugins."""
        target = TargetSpec.ascend_950()
        rt = lambda name, shape, dt=DType.BF16, w=False: RegionTensor(name, shape, dt, is_weight=w)

        expected_sort = {
            1: (64, 256, 8, 3),
            2: (64, 256, 16, 4),
            4: (64, 256, 32, 5),
            8: (64, 256, 0, 0),
            200: (2048, 256, 0, 0),
        }
        for tokens, (want_bs, want_be, want_sn, want_ln) in expected_sort.items():
            n_routes = tokens * 8
            ws_len = ((n_routes + 7) // 8) * 8 * 2 + 257
            sol = resolve_region(
                RegionProblem(
                    f"ms_{tokens}",
                    "moe_sort_expertidx_and_token_count",
                    (rt("idx", (tokens, 8), DType.INT32),),
                    (
                        rt("ord", (ws_len,), DType.INT32),
                        rt("inv", (n_routes,), DType.INT32),
                        rt("cnt", (256,), DType.INT64),
                        rt("act", (257,), DType.INT32),
                    ),
                    target,
                )
            )
            self.assertFalse(hasattr(sol, "failed_predicate"), f"T={tokens} failed: {sol}")
            ib = sol.ref.inner_block
            self.assertEqual((ib["BLOCK_SORT"], ib["BLOCK_E"], ib["SHORT_N"], ib["LOG_N"]), (want_bs, want_be, want_sn, want_ln))
            if tokens == 1:
                # T=1 N=8 short path writes 8 elements into inverse[8] and writes total count at 2*8 + 256 == 272.
                self.assertEqual(2 * ib["SHORT_N"] + ib["BLOCK_E"], 272)

        # matmul_w4a8 routes through authoritative batchmatmul.a8w4_mx (11 u32 fields = 44 bytes, mix core).
        sol_bm = resolve_region(
            RegionProblem(
                "bm",
                "matmul_w4a8",
                (
                    rt("a", (2, 16, 128), DType.FP8_E4M3),
                    rt("b", (2 * 128 * 128 // 2,), DType.UINT8, w=True),
                    rt("sa", (2, 16, 4), DType.UINT8),
                    rt("sb", (2, 128, 4), DType.UINT8, w=True),
                ),
                (rt("out", (2, 16, 128), DType.BF16),),
                target,
            )
        )
        self.assertFalse(hasattr(sol_bm, "failed_predicate"), f"matmul_w4a8 failed: {sol_bm}")
        self.assertEqual(sol_bm.ref.core_mode, "mix")
        self.assertEqual(len(sol_bm.packed_args), 44)
        self.assertEqual(
            (sol_bm.ref.inner_block["BLOCK_SIZE_M"], sol_bm.ref.inner_block["BLOCK_SIZE_N"], sol_bm.ref.inner_block["BLOCK_SIZE_K"]),
            (16, 32, 64),
        )
        # Invalid 2D matmul_w4a8 input is rejected rather than packing 4 fake u32 words.
        bad_bm = resolve_region(
            RegionProblem(
                "bm_bad",
                "matmul_w4a8",
                (rt("a", (16, 128), DType.FP8_E4M3), rt("b", (128, 128), DType.UINT8, w=True)),
                (rt("out", (16, 128), DType.BF16),),
                target,
            )
        )
        self.assertTrue(hasattr(bad_bm, "failed_predicate"))

    def test_q5_p0_2_weight_swap_and_all_reduce_shmem_lowered_pointers(self):
        """Q5 P0 #2: weight swap updates lowered io_pointers/ios_words; single all_reduce lowers cleanly in SHMEM."""
        target = TargetSpec.ascend_950()

        # 1. Weight swap 0x300000 -> 0x400000 verified directly on lowered device tables (both backends).
        g_mm = GraphBuilder(entry="wswap_lower")
        x = g_mm.input("x", (16, 64), DType.BF16)
        w = g_mm.weight("w", (64, 64), DType.BF16)
        g_mm.output("y", g_mm.matmul(x, w, name="y"))
        p_mm = g_mm.finish()
        io_mm = {"x": (0x100000, 16 * 64 * 2, "x"), "y": (0x200000, 16 * 64 * 2, "y")}

        for backend in ("decentralized", "aicpu"):
            captured_imgs = []
            ex = DeviceBackendExecutor(launch_hook=lambda img, sid: captured_imgs.append(img) or None)
            sess = Session(executor=ex)
            sess.register_program(p_mm)
            req = CompileRequest(target=target, execution_backend=backend)
            sess.prepare("wswap_lower", req, io_mm, weight_buffers={"w": (0x300000, 64 * 64 * 2, "W1")})
            sess.run("wswap_lower")
            sess.prepare("wswap_lower", req, io_mm, weight_buffers={"w": (0x400000, 64 * 64 * 2, "W2")})
            sess.run("wswap_lower")
            self.assertEqual(len(captured_imgs), 2)
            if backend == "decentralized":
                self.assertIn(0x300000, captured_imgs[0].decentralized_tables.ios_words)
                self.assertNotIn(0x400000, captured_imgs[0].decentralized_tables.ios_words)
                self.assertIn(0x400000, captured_imgs[1].decentralized_tables.ios_words)
                self.assertNotIn(0x300000, captured_imgs[1].decentralized_tables.ios_words)
            else:
                self.assertIn(0x300000, captured_imgs[0].aicpu_tables.io_pointers)
                self.assertIn(0x300000, captured_imgs[0].aicpu_tables.op_io_pointers[0])
                self.assertIn(0x400000, captured_imgs[1].aicpu_tables.io_pointers)
                self.assertIn(0x400000, captured_imgs[1].aicpu_tables.op_io_pointers[0])
            sess.close()

        # 2. Single all_reduce([16, 1024], BF16, world_size=8) lowers through default Host arena on both backends.
        from triton_dist.mega_kernel_ascend.models_blade.planning.memory import SHMEM_PREFIX_BYTES

        g_ar = GraphBuilder(entry="single_ar")
        ax = g_ar.input("x", (16, 1024), DType.BF16)
        (ay,) = g_ar.op("all_reduce", (ax,), (("y", (16, 1024), DType.BF16),), attrs={"world_size": 8})
        g_ar.output("y", ay)
        p_ar = g_ar.finish()
        io_ar = {"x": (0x100000, 16 * 1024 * 2, "x"), "y": (0x200000, 16 * 1024 * 2, "y")}

        for backend in ("decentralized", "aicpu"):
            captured_ar = []
            ex = DeviceBackendExecutor(launch_hook=lambda img, sid: captured_ar.append(img) or None)
            sess = Session(executor=ex)
            sess.register_program(p_ar)
            sess.prepare("single_ar", CompileRequest(target=target, execution_backend=backend), io_ar)
            sess.run("single_ar")
            img = captured_ar[0]
            pers_base = img.arena_layout.pool_bases[MemoryPool.SHMEM_PERSISTENT]
            recy_base = img.arena_layout.pool_bases[MemoryPool.SHMEM_RECYCLABLE]
            self.assertEqual(pers_base, recy_base)
            # Every SHMEM_RECYCLABLE slot pointer lies >= shmem_base + SHMEM_PREFIX_BYTES and within arena capacity.
            for sid, (pool, off, nbytes) in sess._prepared[next(iter(sess._prepared))].plan.launch_spec.slot_offsets.items():
                if pool is MemoryPool.SHMEM_RECYCLABLE:
                    self.assertGreaterEqual(img.slot_pointers[sid], recy_base + SHMEM_PREFIX_BYTES)
                    self.assertLessEqual(off + nbytes, img.arena_layout.pool_sizes[MemoryPool.SHMEM_RECYCLABLE])
            sess.close()

    def test_q5_p0_3_aicpu_per_op_driver_abi_and_ctxdata_kernel_protocol(self):
        """Q5 P0 #3: Matmul->Add->Add lowers to per-Op driver.cpp dispatch_types (3 ops, 2 variants) + kernel(ctxData)."""
        import triton_dist.mega_kernel_ascend.models_blade.runtime as rt_pkg

        self.assertFalse(hasattr(rt_pkg, "generate_dispatch_source"))
        target = TargetSpec.ascend_950()
        g = GraphBuilder(entry="mm_add_add")
        x = g.input("x", (16, 64), DType.BF16)
        w = g.weight("w", (64, 64), DType.BF16)
        r1 = g.input("r1", (16, 64), DType.BF16)
        r2 = g.input("r2", (16, 64), DType.BF16)
        h = g.matmul(x, w, name="h")
        y1 = g.add(h, r1, name="y1")
        y2 = g.add(y1, r2, name="y2")
        g.output("y2", y2)
        prog = g.finish()

        plan = compile_program(prog, CompileRequest(target=target, execution_backend="aicpu"))
        self.assertEqual(len(plan.launch_spec.linked_artifacts), 2)
        io_n = 16 * 64 * 2
        binds = {
            plan.memory.value_to_slot_id[x.id]: BufferBinding(plan.memory.value_to_slot_id[x.id], 0x100000, io_n, "x"),
            plan.memory.value_to_slot_id[w.id]: BufferBinding(plan.memory.value_to_slot_id[w.id], 0x200000, 64 * 64 * 2, "w"),
            plan.memory.value_to_slot_id[r1.id]: BufferBinding(plan.memory.value_to_slot_id[r1.id], 0x300000, io_n, "r1"),
            plan.memory.value_to_slot_id[r2.id]: BufferBinding(plan.memory.value_to_slot_id[r2.id], 0x400000, io_n, "r2"),
            plan.memory.value_to_slot_id[y2.id]: BufferBinding(plan.memory.value_to_slot_id[y2.id], 0x500000, io_n, "y2"),
        }
        img = lower_launch_spec(plan.launch_spec, binds)
        at = img.aicpu_tables
        self.assertIsNotNone(at)
        self.assertEqual(at.num_ops, 3)
        self.assertEqual(len(at.dispatch_types), 3)
        self.assertEqual(at.dispatch_types[1], at.dispatch_types[2])
        self.assertNotEqual(at.dispatch_types[0], at.dispatch_types[1])
        self.assertEqual(set(at.dispatch_types), {0, 1})
        self.assertEqual(at.op_kernel_types, (0, 1, 1))  # AIC=0, AIV=1, AIV=1
        self.assertEqual(len(at.op_tiling_payloads), 3)
        self.assertEqual(len(at.op_io_pointers), 3)
        self.assertIn(0x200000, at.op_io_pointers[0])
        # Real AICPU ctxData worker protocol importing real task_context_blade and using notify_cond.
        tree = ast.parse(img.worker_source)
        fn_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        self.assertIn("kernel", fn_names)
        self.assertNotIn("core.context", img.worker_source)
        for token in (
            "from triton_dist.mega_kernel_ascend.kernels.task_context_blade import (",
            "def kernel(ctxData):",
            "Context(ctxData)",
            "STAGE_START",
            "lctx.wait()",
            "wait_ts_ready()",
            "lctx.fetch_task(idx)",
            "QUIT_OPCODE",
            "dispatch_type = ring.get_dispatch_type()",
            "dl.ascend.dcci(lctx.v_ref, 1, 0)",
            "lctx.notify_cond(COND_STEP_COMPLETION_ONLY, cond_addr)",
            "lctx.quit()",
        ):
            self.assertIn(token, img.worker_source)

        # Native launch payload construction and CPU boundary enforcement without hook.
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            AicpuDriverLaunchPayload,
            DeviceUnavailableError,
            build_native_launch_payload,
        )
        payload = build_native_launch_payload(img, plan.launch_spec)
        self.assertIsInstance(payload, AicpuDriverLaunchPayload)
        self.assertEqual(payload.dispatch_types, at.dispatch_types)
        self.assertEqual(payload.op_kernel_types, (0, 1, 1))
        ex = DeviceBackendExecutor()
        with self.assertRaises(DeviceUnavailableError):
            ex(plan.launch_spec, binds, 0)
        self.assertIsInstance(ex.last_native_payload, AicpuDriverLaunchPayload)

        # Exported-symbol codegen uses mk_dispatch_arm_call(_export_...) and propagates exported_libraries.
        from dataclasses import replace as _dc_replace
        exp_art = _dc_replace(
            plan.launch_spec.linked_artifacts[0],
            source_kind="exported_symbol",
            symbol="td_exported_add",
            library_path="/tmp/libadd.o",
        )
        exp_spec = _dc_replace(
            plan.launch_spec,
            linked_artifacts=(exp_art, plan.launch_spec.linked_artifacts[1]),
        )
        exp_img = lower_launch_spec(exp_spec, binds)
        self.assertIn("dl.ascend.mk_dispatch_arm_call(_export_td_exported_add,", exp_img.worker_source)
        self.assertEqual(exp_img.aicpu_tables.exported_libraries, ("/tmp/libadd.o",))

    def test_q5_p0_4_no_l3_callback_and_public_glm52_target_runtime_cache(self):
        """Q5 P0 #4: L3 has zero WeightDeriverRegistry; public glm5_2 package exports Glm52TargetRuntime with cache."""
        import triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 as glm_pub
        import triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.target_program as tp_mod
        import triton_dist.mega_kernel_ascend.models_blade.serving as serving_mod

        self.assertFalse(hasattr(serving_mod, "WeightDeriverRegistry"))
        self.assertFalse(hasattr(tp_mod, "register_glm52_weight_derivers"))
        self.assertIs(glm_pub.Glm52TargetRuntime, Glm52TargetRuntime)

        target = TargetSpec.ascend_950()
        cfg = Glm52Config(
            hidden_size=512, vocab_size=2048, num_hidden_layers=1, first_k_dense_replace=1,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, max_position_embeddings=2048,
        )
        compiled_seen = []
        hook_imgs = []
        with tempfile.TemporaryDirectory() as tmp:
            rt = glm_pub.Glm52TargetRuntime(
                cfg,
                target=target,
                cache_dir=tmp,
                image_compiler=lambda spec, src: compiled_seen.append(spec.image_identity) or ("compiled_bin", len(src)),
                launch_hook=lambda img, sid: hook_imgs.append(img) or None,
            )
            b = glm_pub.Glm52BucketSpec(tokens=1, num_blocks=16, index_rope_table_len=2048)
            p = build_glm52_target_program(cfg, tokens=1, num_blocks=16, index_rope_table_len=2048, entry=b.entry_name)
            io_b, w_b = _make_dummy_buffers_with_derivers(compile_program(p, CompileRequest(target=target)), cfg)
            rt.prepare_bucket(b, io_b, weight_buffers=w_b)
            rt.freeze()
            rt.forward(b.entry_name, stream_id=3)
            self.assertEqual(len(compiled_seen), 1)
            self.assertEqual(len(hook_imgs), 1)
            self.assertEqual(hook_imgs[0].compiled_image[0], "compiled_bin")
            rt.close()

    def test_q5_p0_5_concurrent_multi_stream_async_owners_and_no_double_submit(self):
        """Q5 P0 #5: two unfinished streams on same binding stay independently retained; TypeError never double-submits."""
        from triton_dist.mega_kernel_ascend.models_blade.runtime.binding import Completion

        target = TargetSpec.ascend_950()
        g = GraphBuilder(entry="async_two_streams")
        x = g.input("x", (16, 64), DType.BF16)
        w = g.weight("w", (64, 64), DType.BF16)
        g.output("y", g.matmul(x, w, name="y"))
        plan = compile_program(g.finish(), CompileRequest(target=target, execution_backend="decentralized"))

        x_sid = plan.memory.value_to_slot_id[x.id]
        y_sid = plan.memory.value_to_slot_id[plan.program.outputs["y"]]
        w_sid = plan.memory.value_to_slot_id[w.id]

        h1 = AsyncCompletionHandle()
        h2 = AsyncCompletionHandle()
        handles = [h1, h2]
        pool_marker = object()

        def _hook(prepared, stream_id):
            h = handles.pop(0)
            if stream_id == 0:
                return Completion(
                    generation=0,
                    stream_id=stream_id,
                    backend=prepared.backend,
                    submitted_tasks=1,
                    image_identity=prepared.image_identity,
                    _handle=h,
                    _retained_owners=(pool_marker,),
                )
            return h

        ex = DeviceBackendExecutor(launch_hook=_hook)
        shared_x_owner = ["shared_x_owner_two_streams"]
        inst = RuntimeInstance(
            plan.launch_spec,
            {
                x_sid: BufferBinding(x_sid, 0x100000, 16 * 64 * 2, shared_x_owner),
                y_sid: BufferBinding(y_sid, 0x200000, 16 * 64 * 2, "y"),
                w_sid: BufferBinding(w_sid, 0x300000, 64 * 64 * 2, "w"),
            },
            executor=ex,
        )
        c1 = inst.submit(stream_id=0)
        c2 = inst.submit(stream_id=1)
        self.assertEqual(c1.generation, c2.generation)
        self.assertFalse(c1.is_complete)
        self.assertFalse(c2.is_complete)
        self.assertEqual(len(inst._in_flight_owners), 2)

        # Completing stream 0 MUST NOT drop stream 1's retained owners!
        h1.mark_complete()
        self.assertTrue(c1.is_complete)
        self.assertFalse(c2.is_complete)
        self.assertEqual(len(inst._in_flight_owners), 1)
        inst.rebind({x_sid: BufferBinding(x_sid, 0x500000, 16 * 64 * 2, "new_x")})
        self.assertTrue(any(shared_x_owner in owners for owners in inst._in_flight_owners.values()))

        # Closing while stream 1 is still unfinished quarantines stream 1's owners at process scope!
        q_before = quarantined_owner_count()
        inst.close()
        self.assertTrue(inst.is_quarantined)
        self.assertGreater(quarantined_owner_count(), q_before)
        h2.mark_complete()

        # TypeError inside executor hook MUST invoke executor ONCE (never retry / double-submit!).
        calls = 0

        def _typeerror_after_submit(_spec, _binds, _sid, _img):
            nonlocal calls
            calls += 1
            raise TypeError("internal helper missing 1 required positional argument: 'tag'")

        inst_te = RuntimeInstance(
            plan.launch_spec,
            {
                x_sid: BufferBinding(x_sid, 0x100000, 16 * 64 * 2, "x_te"),
                y_sid: BufferBinding(y_sid, 0x200000, 16 * 64 * 2, "y_te"),
                w_sid: BufferBinding(w_sid, 0x300000, 64 * 64 * 2, "w_te"),
            },
            executor=_typeerror_after_submit,
        )
        with self.assertRaises(TypeError):
            inst_te.submit(stream_id=0)
        self.assertEqual(calls, 1)
        self.assertTrue(inst_te.is_quarantined)
        inst_te.close()

    def test_public_entry_zero_legacy_import_closure_and_compile_graph_tool(self):
        """Clean subprocess proves public GLM5.2 target API & compile_graph tool load zero legacy Builder/Runtime."""
        repo_root = Path(__file__).resolve().parents[5]
        probe = r"""
import sys, tempfile
from pathlib import Path
import torch
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import (
    Glm52BucketSpec, Glm52Config, Glm52TargetRuntime, build_glm52_target_program,
)
from triton_dist.mega_kernel_ascend.models_blade.target import TargetSpec

# Exercise migrated tools/ascend_exports/examples/compile_graph.py directly on Host.
sys.path.insert(0, str(Path(sys.argv[1]) / "tools/ascend_exports/examples"))
import compile_graph
x = torch.zeros((33, 256), dtype=torch.bfloat16)
y = torch.zeros((33, 256), dtype=torch.bfloat16)
out = torch.zeros((33, 256), dtype=torch.bfloat16)
with tempfile.TemporaryDirectory() as tmp:
    sess, ex, prep = compile_graph.prepare_add_chain_session(
        x, y, out, target=TargetSpec.ascend_950(), cache_dir=tmp
    )
    img = ex.lower(prep.plan.launch_spec, prep.instance.bindings, prep.instance.compiled_image)
    assert img.decentralized_tables is not None
    sess.close()

forbidden = (
    "model_builder", "op_builders", "providers", "engine",
    "models_blade.models.glm5_2.runtime",
    "models_blade.models.glm5_2.context",
    "models_blade.models.glm5_2.graph_builder",
)
leaked = sorted(m for m in sys.modules if any(tok in m for tok in forbidden))
assert not leaked, f"legacy modules leaked into target import closure: {leaked}"
print("CLEAN_CLOSURE_OK")
"""
        env = os.environ.copy()
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        env["ASCEND_RT_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-B", "-c", probe, str(repo_root)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("CLEAN_CLOSURE_OK", proc.stdout)

    def test_glm52_target_runtime_from_checkpoint_and_forward_batch(self):
        """Real safetensors checkpoint -> Glm52TargetRuntime.from_checkpoint -> forward_batch lowering (zero legacy)."""
        import json
        from safetensors.torch import save_file
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import (
            ForwardBatchInfo,
            Glm52TargetRuntime,
        )
        from triton_dist.mega_kernel_ascend.models_blade.runtime import DecentralizedLaunchPayload

        target = TargetSpec.ascend_950()
        cfg_dict = {
            "num_hidden_layers": 1,
            "first_k_dense_replace": 1,
            "hidden_size": 512,
            "intermediate_size": 1024,
            "moe_intermediate_size": 512,
            "vocab_size": 2048,
            "num_attention_heads": 16,
            "q_lora_rank": 256,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 128,
            "index_topk_freq": 2,
            "index_skip_topk_offset": 1,
            "max_position_embeddings": 2048,
        }
        cfg = Glm52Config.from_checkpoint_dict(cfg_dict)
        prog = build_glm52_target_program(cfg, tokens=2, num_blocks=16, index_rope_table_len=2048)
        dt_map = {
            DType.BF16: torch.bfloat16,
            DType.FP16: torch.float16,
            DType.FP32: torch.float32,
            DType.INT32: torch.int32,
            DType.INT64: torch.int64,
            DType.INT8: torch.int8,
            DType.UINT8: torch.uint8,
            DType.FP8_E4M3: torch.float8_e4m3fn,
            DType.FP8_E8M0: torch.uint8,
        }
        # Save real logical checkpoint tensors (including raw packed kv_b_proj.weight; L4 derives w_kc/w_vc).
        tensors_to_save = {}
        for wname, wspec in prog.weights.items():
            if wspec.weight_layout in ("mla_kc", "mla_vc"):
                base = wname.rsplit(".", 1)[0] + ".kv_b_proj.weight"
                if base not in tensors_to_save:
                    tensors_to_save[base] = torch.zeros(
                        (cfg.local_num_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank),
                        dtype=torch.bfloat16,
                    )
                continue
            tensors_to_save[wname] = torch.zeros(wspec.type.concrete_shape(), dtype=dt_map[wspec.type.dtype])

        seen_imgs = []
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt"
            ckpt.mkdir()
            (ckpt / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
            save_file(tensors_to_save, str(ckpt / "model.safetensors"))

            rope = {
                "sin": torch.zeros((2, 64), dtype=torch.bfloat16),
                "cos": torch.zeros((2, 64), dtype=torch.bfloat16),
                "index_rope": torch.zeros((2048, 64), dtype=torch.bfloat16),
            }
            rt = Glm52TargetRuntime.from_checkpoint(
                ckpt,
                target=target,
                layers=1,
                device="cpu",
                execution_backend="decentralized",
                rope_tables=rope,
                launch_hook=lambda img, sid: seen_imgs.append(img) or None,
            )
            info = ForwardBatchInfo(
                batch_size=1,
                num_blocks=16,
                q_seq_len=torch.tensor([2], dtype=torch.int32),
                kv_seq_len=torch.tensor([2], dtype=torch.int32),
                block_tables=torch.zeros((1, 16), dtype=torch.int32),
                slot_mapping=torch.tensor([0, 1], dtype=torch.int64),
                k_cache=[torch.zeros((16, 128, 1, 656), dtype=torch.float8_e4m3fn)],
                index_k_buffer=[torch.zeros((16 * 128, 128), dtype=torch.float8_e4m3fn)],
                index_k_scale_buffer=[torch.zeros((16 * 128, 1), dtype=torch.float32)],
            )
            ids = torch.tensor([1, 2], dtype=torch.int32)
            pos = torch.tensor([0, 1], dtype=torch.int64)
            logits = rt.forward_batch(ids, pos, info=info)
            self.assertEqual(tuple(logits.shape), (2, 2048))
            self.assertEqual(len(seen_imgs), 1)
            self.assertIsInstance(rt.last_native_payload, DecentralizedLaunchPayload)
            self.assertIn("backend", rt.runtime_report())
            # Also exercise prepare_forward_graph + clear_target_graph_cache + freeze_dispatch.
            prep_report = rt.prepare_forward_graph(ids, pos, info=info)
            self.assertIn("image_identity", prep_report)
            self.assertIsNotNone(rt.last_prepared_image)
            rt.freeze()
            logits2 = rt.forward_batch(ids, pos, info=info)
            self.assertEqual(tuple(logits2.shape), (2, 2048))
            self.assertEqual(len(seen_imgs), 2)
            rt.clear_target_graph_cache()
            rt.close()

    def test_glm52_target_runtime_mtp_golden_methods(self):
        """Glm52TargetRuntime MTP phase/sequence/fused_extend methods lower and launch cleanly via GraphIR."""
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import (
            ForwardBatchInfo,
            Glm52TargetRuntime,
            build_glm52_mtp_fused_extend_program,
        )

        target = TargetSpec.ascend_950()
        cfg = Glm52Config(
            num_hidden_layers=1,
            first_k_dense_replace=2,  # MTP layer 1 is dense for fast host test
            hidden_size=1024,
            intermediate_size=1024,
            moe_intermediate_size=512,
            vocab_size=2048,
            num_attention_heads=16,
            q_lora_rank=256,
            kv_lora_rank=512,
            qk_nope_head_dim=192,
            qk_rope_head_dim=64,
            v_head_dim=256,
            index_n_heads=32,
            index_head_dim=128,
            index_topk=128,
            index_topk_freq=2,
            index_skip_topk_offset=1,
            max_position_embeddings=2048,
            num_nextn_predict_layers=1,
        )
        dt_map = {
            DType.BF16: torch.bfloat16,
            DType.FP16: torch.float16,
            DType.FP32: torch.float32,
            DType.INT32: torch.int32,
            DType.INT64: torch.int64,
            DType.INT8: torch.int8,
            DType.UINT8: torch.uint8,
            DType.FP8_E4M3: torch.float8_e4m3fn,
            DType.FP8_E8M0: torch.uint8,
        }
        prog = build_glm52_mtp_fused_extend_program(cfg, num_spec_steps=2, num_blocks=16, index_rope_table_len=2048)
        mtp_weights = {}
        for wname, wspec in prog.weights.items():
            if wspec.weight_layout in ("mla_kc", "mla_vc"):
                base = wname.rsplit(".", 1)[0] + ".kv_b_proj.weight"
                mtp_weights.setdefault(
                    base,
                    torch.zeros(
                        (cfg.local_num_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank),
                        dtype=torch.bfloat16,
                    ),
                )
            else:
                mtp_weights[wname] = torch.zeros(wspec.type.concrete_shape(), dtype=dt_map[wspec.type.dtype])

        seen = []
        rt = Glm52TargetRuntime(
            cfg,
            target=target,
            execution_backend="decentralized",
            launch_hook=lambda img, sid: seen.append(img.image_identity) or None,
        )
        rt.mtp_load_weights(mtp_weights)

        def _mk_info(tok: int) -> ForwardBatchInfo:
            return ForwardBatchInfo(
                batch_size=1,
                num_blocks=16,
                q_seq_len=torch.tensor([tok], dtype=torch.int32),
                kv_seq_len=torch.tensor([tok], dtype=torch.int32),
                block_tables=torch.zeros((1, 16), dtype=torch.int32),
                slot_mapping=torch.arange(tok, dtype=torch.int64),
                k_cache=[None, torch.zeros((16, 128, 1, 656), dtype=torch.float8_e4m3fn)],
                index_k_buffer=[None, torch.zeros((16 * 128, 128), dtype=torch.float8_e4m3fn)],
                index_k_scale_buffer=[None, torch.zeros((16 * 128, 1), dtype=torch.float32)],
                mla_sin_cache=torch.zeros((tok, 64), dtype=torch.bfloat16),
                mla_cos_cache=torch.zeros((tok, 64), dtype=torch.bfloat16),
                index_cos_sin_cache=torch.zeros((2048, 64), dtype=torch.bfloat16),
            )

        phase = rt.forward_mtp_phase(
            "mtp_prefill",
            _mk_info(2),
            torch.tensor([1, 2], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int64),
            torch.zeros((2, 1024), dtype=torch.bfloat16),
        )
        self.assertEqual(tuple(phase.hidden_states.shape), (2, 1024))

        draft_seq = rt.forward_mtp_sequence(
            "mtp_decode",
            _mk_info(1),
            torch.tensor([3], dtype=torch.int32),
            torch.tensor([2], dtype=torch.int64),
            torch.zeros((1, 1024), dtype=torch.bfloat16),
            2,
            next_batch_infos=(_mk_info(1),),
        )
        self.assertEqual(tuple(draft_seq.token_ids.shape), (1, 2))
        self.assertEqual(tuple(draft_seq.final_hidden_states.shape), (1, 1024))

        prep = rt.forward_mtp_fused_extend(
            first_batch_info=_mk_info(3),
            input_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
            positions=torch.tensor([0, 1, 2], dtype=torch.int64),
            target_hidden_states=torch.zeros((3, 1024), dtype=torch.bfloat16),
            token_indices_to_sample=torch.tensor([2], dtype=torch.int64),
            num_spec_steps=2,
            next_batch_infos=(_mk_info(1),),
            prepare_only=True,
        )
        self.assertIn("image_identity", prep)
        draft_fe = rt.forward_mtp_fused_extend(
            first_batch_info=_mk_info(3),
            input_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
            positions=torch.tensor([0, 1, 2], dtype=torch.int64),
            target_hidden_states=torch.zeros((3, 1024), dtype=torch.bfloat16),
            token_indices_to_sample=torch.tensor([2], dtype=torch.int64),
            num_spec_steps=2,
            next_batch_infos=(_mk_info(1),),
            return_step_logits=True,
        )
        self.assertEqual(tuple(draft_fe.token_ids.shape), (1, 2))
        self.assertEqual(len(draft_fe.step_logits), 2)
        self.assertEqual(len(seen), 3)
        rt.clear_mtp_graph_cache()
        rt.close()

    def test_q5r2_p0_1_golden_default_cache_dir_compile_freeze_run_and_compile_graph_no_tuple(self):
        """Q5R2 P0-1: Golden default cache_dir (no custom image_compiler) & compile_graph run with real CompiledImage + torch arena."""
        import importlib.util
        import json
        from safetensors.torch import save_file
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import (
            ForwardBatchInfo,
            Glm52TargetRuntime,
        )
        from triton_dist.mega_kernel_ascend.models_blade.runtime import CompiledImage

        target = TargetSpec.ascend_950()
        cfg_dict = {
            "num_hidden_layers": 1,
            "first_k_dense_replace": 1,
            "hidden_size": 1024,
            "intermediate_size": 1024,
            "moe_intermediate_size": 512,
            "vocab_size": 2048,
            "num_attention_heads": 16,
            "q_lora_rank": 256,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 128,
            "index_topk_freq": 2,
            "index_skip_topk_offset": 1,
            "max_position_embeddings": 2048,
        }
        cfg = Glm52Config.from_checkpoint_dict(cfg_dict)
        prog = build_glm52_target_program(cfg, tokens=2, num_blocks=16, index_rope_table_len=2048)
        dt_map = {
            DType.BF16: torch.bfloat16, DType.FP16: torch.float16, DType.FP32: torch.float32,
            DType.INT32: torch.int32, DType.INT64: torch.int64, DType.INT8: torch.int8,
            DType.UINT8: torch.uint8, DType.FP8_E4M3: torch.float8_e4m3fn, DType.FP8_E8M0: torch.uint8,
        }
        tensors = {}
        for wname, wspec in prog.weights.items():
            if wspec.weight_layout in ("mla_kc", "mla_vc"):
                base = wname.rsplit(".", 1)[0] + ".kv_b_proj.weight"
                tensors.setdefault(
                    base,
                    torch.zeros((cfg.local_num_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank), dtype=torch.bfloat16),
                )
            else:
                tensors[wname] = torch.zeros(wspec.type.concrete_shape(), dtype=dt_map[wspec.type.dtype])

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt"
            ckpt.mkdir()
            (ckpt / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
            save_file(tensors, str(ckpt / "model.safetensors"))
            cache_dir = Path(tmp) / "exports"

            rope = {
                "sin": torch.zeros((2, 64), dtype=torch.bfloat16),
                "cos": torch.zeros((2, 64), dtype=torch.bfloat16),
                "index_rope": torch.zeros((2048, 64), dtype=torch.bfloat16),
            }
            info = ForwardBatchInfo(
                batch_size=1, num_blocks=16,
                q_seq_len=torch.tensor([2], dtype=torch.int32),
                kv_seq_len=torch.tensor([2], dtype=torch.int32),
                block_tables=torch.zeros((1, 16), dtype=torch.int32),
                slot_mapping=torch.tensor([0, 1], dtype=torch.int64),
                k_cache=[torch.zeros((16, 128, 1, 656), dtype=torch.float8_e4m3fn)],
                index_k_buffer=[torch.zeros((16 * 128, 128), dtype=torch.float8_e4m3fn)],
                index_k_scale_buffer=[torch.zeros((16 * 128, 1), dtype=torch.float32)],
            )
            ids = torch.tensor([1, 2], dtype=torch.int32)
            pos = torch.tensor([0, 1], dtype=torch.int64)

            # 1a. Golden precompile path: cache_dir set, NO custom image_compiler, NO custom arena_allocator.
            seen_pre = []
            rt = Glm52TargetRuntime.from_checkpoint(
                ckpt, target=target, layers=1, device="cpu",
                execution_backend="decentralized", rope_tables=rope,
                cache_dir=str(cache_dir),
                launch_hook=lambda img, sid: seen_pre.append(img) or None,
            )
            rt.prepare_forward_graph(ids, pos, info=info)
            self.assertIsInstance(rt.last_prepared_image, RuntimeInstance)
            self.assertIsInstance(rt.last_prepared_image.compiled_image, CompiledImage)
            self.assertTrue(rt.last_prepared_image.compiled_image.is_executable)
            self.assertTrue(Path(rt.last_prepared_image.compiled_image.artifact_path).is_file())
            rep = rt.last_prepared_image.runtime_report()
            self.assertIn("graph_id", rep)
            self.assertIn("aic_context", rep)
            self.assertIsNone(rep["aic_context"])
            rt.freeze()
            logits = rt.forward_batch(ids, pos, info=info)
            self.assertEqual(tuple(logits.shape), (2, 2048))
            self.assertEqual(len(seen_pre), 1)
            # Real torch.Tensor arena owners (NOT string fake host addresses).
            for pool, owner in seen_pre[0].arena_layout.pool_owners.items():
                if pool is MemoryPool.EXTERNAL:
                    self.assertTrue(all(isinstance(t, torch.Tensor) for t in owner))
                else:
                    self.assertIsInstance(owner, torch.Tensor)
            rt.close()

            # 1b. Non-precompile path: cache_dir set, direct forward_batch without prepare_forward_graph.
            seen_direct = []
            rt2 = Glm52TargetRuntime.from_checkpoint(
                ckpt, target=target, layers=1, device="cpu",
                execution_backend="decentralized", rope_tables=rope,
                cache_dir=str(cache_dir),
                launch_hook=lambda img, sid: seen_direct.append(img) or None,
            )
            logits2 = rt2.forward_batch(ids, pos, info=info)
            self.assertEqual(tuple(logits2.shape), (2, 2048))
            self.assertEqual(len(seen_direct), 1)
            self.assertIsInstance(seen_direct[0].compiled_image, CompiledImage)
            rt2.close()

            # 2. compile_graph.py: real CompiledImage (not tuple) + full prepare -> freeze -> run.
            cg_path = REPO_PYTHON.parent / "tools" / "ascend_exports" / "examples" / "compile_graph.py"
            spec = importlib.util.spec_from_file_location("compile_graph_p01", str(cg_path))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            cg_seen = []
            x = torch.zeros((33, 256), dtype=torch.bfloat16)
            y = torch.zeros((33, 256), dtype=torch.bfloat16)
            out = torch.empty((33, 256), dtype=torch.bfloat16)
            sess, _exec, prep = mod.prepare_add_chain_session(
                x, y, out, target=target, cache_dir=Path(tmp) / "cg_cache",
                launch_hook=lambda img, sid: cg_seen.append(img) or None,
            )
            self.assertIsInstance(prep.instance.compiled_image, CompiledImage)
            sess.freeze()
            sess.run("add_chain", stream_id=0)
            self.assertEqual(len(cg_seen), 1)
            for pool, owner in cg_seen[0].arena_layout.pool_owners.items():
                if pool is MemoryPool.EXTERNAL:
                    self.assertTrue(all(isinstance(t, torch.Tensor) for t in owner))
                else:
                    self.assertIsInstance(owner, torch.Tensor)
            sess.close()

    def test_q5r2_p0_2_tp8_checkpoint_no_double_shard_disable_comm_providers_and_logical_layers(self):
        """Q5R2 P0-2: Indexed TP8 checkpoint has zero double-sharding; disable_comm drops collectives; providers & logical_layers work."""
        import json
        from safetensors.torch import save_file
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import (
            ForwardBatchInfo,
            Glm52TargetRuntime,
        )

        target = TargetSpec.ascend_950()
        cfg_dict = {
            "num_hidden_layers": 2,
            "first_k_dense_replace": 4,
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "moe_intermediate_size": 512,
            "vocab_size": 2048,
            "num_attention_heads": 16,
            "q_lora_rank": 256,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 128,
            "index_topk_freq": 2,
            "index_skip_topk_offset": 1,
            "max_position_embeddings": 2048,
        }
        full_cfg = Glm52Config.from_checkpoint_dict(cfg_dict, tp_size=1, tp_rank=0)
        full_prog = build_glm52_target_program(full_cfg, tokens=2, num_blocks=16, index_rope_table_len=2048)
        dt_map = {
            DType.BF16: torch.bfloat16, DType.FP16: torch.float16, DType.FP32: torch.float32,
            DType.INT32: torch.int32, DType.INT64: torch.int64, DType.INT8: torch.int8,
            DType.UINT8: torch.uint8, DType.FP8_E4M3: torch.float8_e4m3fn, DType.FP8_E8M0: torch.uint8,
        }
        full_tensors = {}
        for wname, wspec in full_prog.weights.items():
            if wspec.weight_layout in ("mla_kc", "mla_vc"):
                base = wname.rsplit(".", 1)[0] + ".kv_b_proj.weight"
                full_tensors.setdefault(
                    base,
                    torch.zeros((full_cfg.num_attention_heads * (full_cfg.qk_nope_head_dim + full_cfg.v_head_dim), full_cfg.kv_lora_rank), dtype=torch.bfloat16),
                )
            elif wname == "lm_head.weight":
                # Tag each of the 8 TP shards with its shard index so we prove exact per-rank slicing.
                lm = torch.zeros((2048, 1024), dtype=torch.bfloat16)
                for r in range(8):
                    lm[r * 256 : (r + 1) * 256, :] = float(r + 1)
                full_tensors[wname] = lm
            else:
                full_tensors[wname] = torch.zeros(wspec.type.concrete_shape(), dtype=dt_map[wspec.type.dtype])

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt_tp8"
            ckpt.mkdir()
            (ckpt / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
            shard_name = "model-00001-of-00001.safetensors"
            save_file(full_tensors, str(ckpt / shard_name))
            weight_map = {k: shard_name for k in full_tensors}
            (ckpt / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
            )
            rope = {
                "sin": torch.zeros((2, 64), dtype=torch.bfloat16),
                "cos": torch.zeros((2, 64), dtype=torch.bfloat16),
                "index_rope": torch.zeros((2048, 64), dtype=torch.bfloat16),
            }
            info = ForwardBatchInfo(
                batch_size=1, num_blocks=16,
                q_seq_len=torch.tensor([2], dtype=torch.int32),
                kv_seq_len=torch.tensor([2], dtype=torch.int32),
                block_tables=torch.zeros((1, 16), dtype=torch.int32),
                slot_mapping=torch.tensor([0, 1], dtype=torch.int64),
                k_cache=[torch.zeros((16, 128, 1, 656), dtype=torch.float8_e4m3fn) for _ in range(4)],
                index_k_buffer=[torch.zeros((16 * 128, 128), dtype=torch.float8_e4m3fn) for _ in range(4)],
                index_k_scale_buffer=[torch.zeros((16 * 128, 1), dtype=torch.float32) for _ in range(4)],
            )
            ids = torch.tensor([1, 2], dtype=torch.int32)
            pos = torch.tensor([0, 1], dtype=torch.int64)

            # 1. TP8 rank 0 & rank 3: NO double sharding -> lm_head.weight is (256, 1024), NOT (32, 1024)!
            for rank in (0, 3):
                rt = Glm52TargetRuntime.from_checkpoint(
                    ckpt, target=target, layers=2, tp_size=8, tp_rank=rank, device="cpu",
                    rope_tables=rope, launch_hook=lambda img, sid: None,
                )
                lm_w = rt.loaded_weights["lm_head.weight"]
                self.assertEqual(tuple(lm_w.shape), (256, 1024))
                self.assertEqual(float(lm_w[0, 0].item()), float(rank + 1))
                self.assertEqual(float(lm_w[-1, -1].item()), float(rank + 1))
                prep_rep = rt.prepare_forward_graph(ids, pos, info=info)
                self.assertIn("image_identity", prep_rep)
                rt.close()

            # 2. Logical TP8 with disable_communication=True + logical layer expansion (2 -> 4 layers):
            #    ZERO all_reduce / all_gather ops and local (2, 256) logits!
            rt_nocomm = Glm52TargetRuntime.from_checkpoint(
                ckpt, target=target, layers=4, tp_size=8, tp_rank=0, device="cpu",
                rope_tables=rope, disable_communication=True, op_providers={"*": "td"},
                launch_hook=lambda img, sid: None,
            )
            rt_nocomm.prepare_forward_graph(ids, pos, info=info)
            prog_nocomm = next(iter(rt_nocomm._programs.values()))
            op_names = [op.op for op in prog_nocomm.ops]
            self.assertNotIn("all_reduce", op_names)
            self.assertNotIn("all_gather", op_names)
            logits_nc = rt_nocomm.forward_batch(ids, pos, info=info)
            self.assertEqual(tuple(logits_nc.shape), (2, 256))
            rt_nocomm.close()

            # 3. op_providers routes explicit provider override through CompileRequest -> L1-A.
            g_add = GraphBuilder(entry="prov_route")
            ax = g_add.input("x", (16, 256), DType.BF16)
            ay = g_add.input("y", (16, 256), DType.BF16)
            ao = g_add.add(ax, ay, name="o")
            g_add.output("o", ao)
            plan_asc = compile_program(
                g_add.finish(),
                CompileRequest(target=target, op_providers={"add": "ascendc"}),
            )
            self.assertEqual(next(iter(plan_asc.variants.values())).ref.provider, "ascendc")

    def test_q5r2_p0_3_mtp_frozen_replay_positions_pointer_nextn_layer78_and_independent_cache_clear(self):
        """Q5R2 P0-3: 78->16 NextN layer numbering, frozen MTP replay, intact positions ptr, independent cache eviction."""
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import (
            ForwardBatchInfo,
            Glm52TargetRuntime,
            ModelArgsGLM5,
            build_glm52_mtp_fused_extend_program,
        )

        target = TargetSpec.ascend_950()
        # Simulate a 78-layer checkpoint truncated to 1 target layer, with NextN weights at model.layers.78.*!
        cfg = Glm52Config(
            num_hidden_layers=1,
            first_k_dense_replace=79,
            hidden_size=1024,
            intermediate_size=1024,
            moe_intermediate_size=512,
            vocab_size=2048,
            num_attention_heads=16,
            q_lora_rank=256,
            kv_lora_rank=512,
            qk_nope_head_dim=192,
            qk_rope_head_dim=64,
            v_head_dim=256,
            index_n_heads=32,
            index_head_dim=128,
            index_topk=128,
            index_topk_freq=2,
            index_skip_topk_offset=1,
            max_position_embeddings=2048,
            num_nextn_predict_layers=1,
            mtp_layer_start=78,
        )
        dt_map = {
            DType.BF16: torch.bfloat16, DType.FP16: torch.float16, DType.FP32: torch.float32,
            DType.INT32: torch.int32, DType.INT64: torch.int64, DType.INT8: torch.int8,
            DType.UINT8: torch.uint8, DType.FP8_E4M3: torch.float8_e4m3fn, DType.FP8_E8M0: torch.uint8,
        }
        t_prog = build_glm52_target_program(cfg, tokens=2, num_blocks=16, index_rope_table_len=2048)
        m_prog = build_glm52_mtp_fused_extend_program(cfg, num_spec_steps=2, num_blocks=16, index_rope_table_len=2048)
        self.assertTrue(any(k.startswith("model.layers.78.") for k in m_prog.weights))
        self.assertFalse(any(k.startswith("model.layers.1.") for k in m_prog.weights))

        def _alloc_weights(prog):
            out = {}
            for wname, wspec in prog.weights.items():
                if wspec.weight_layout in ("mla_kc", "mla_vc"):
                    base = wname.rsplit(".", 1)[0] + ".kv_b_proj.weight"
                    out.setdefault(
                        base,
                        torch.zeros((cfg.local_num_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank), dtype=torch.bfloat16),
                    )
                else:
                    out[wname] = torch.zeros(wspec.type.concrete_shape(), dtype=dt_map[wspec.type.dtype])
            return out

        seen_ptrs = []

        def _hook(prepared_img, sid):
            seen_ptrs.append((prepared_img.image_identity, dict(prepared_img.slot_pointers)))
            return None

        rt = Glm52TargetRuntime(cfg, target=target, launch_hook=_hook)
        rt._weights = _alloc_weights(t_prog)
        mtp_margs = ModelArgsGLM5(num_hidden_layers=78, num_nextn_predict_layers=1, hidden_size=1024)
        rt.mtp_load_weights(_alloc_weights(m_prog), model_args=mtp_margs)

        def _mk_info(tok: int, *, mtp: bool) -> ForwardBatchInfo:
            kv = torch.zeros((16, 128, 1, 656), dtype=torch.float8_e4m3fn)
            ik = torch.zeros((16 * 128, 128), dtype=torch.float8_e4m3fn)
            isc = torch.zeros((16 * 128, 1), dtype=torch.float32)
            k_list = ([None] * 78 + [kv]) if mtp else [kv]
            ik_list = ([None] * 78 + [ik]) if mtp else [ik]
            is_list = ([None] * 78 + [isc]) if mtp else [isc]
            return ForwardBatchInfo(
                batch_size=1, num_blocks=16,
                q_seq_len=torch.tensor([tok], dtype=torch.int32),
                kv_seq_len=torch.tensor([tok], dtype=torch.int32),
                block_tables=torch.zeros((1, 16), dtype=torch.int32),
                slot_mapping=torch.arange(tok, dtype=torch.int64),
                k_cache=k_list, index_k_buffer=ik_list, index_k_scale_buffer=is_list,
                mla_sin_cache=torch.zeros((tok, 64), dtype=torch.bfloat16),
                mla_cos_cache=torch.zeros((tok, 64), dtype=torch.bfloat16),
                index_cos_sin_cache=torch.zeros((2048, 64), dtype=torch.bfloat16),
            )

        t_ids = torch.tensor([1, 2], dtype=torch.int32)
        t_pos = torch.tensor([0, 1], dtype=torch.int64)
        t_info = _mk_info(2, mtp=False)
        m_info2 = _mk_info(2, mtp=True)
        m_info1_s0 = _mk_info(1, mtp=True)
        m_info1_s1 = _mk_info(1, mtp=True)
        m_info3 = _mk_info(3, mtp=True)
        p_pos = torch.tensor([5, 6], dtype=torch.int64)
        p_ids = torch.tensor([10, 11], dtype=torch.int32)
        p_hid = torch.zeros((2, 1024), dtype=torch.bfloat16)

        # Precompile target + all 3 MTP forms, then freeze!
        rt.prepare_forward_graph(t_ids, t_pos, info=t_info)
        rt.forward_mtp_phase("mtp_prefill", m_info2, p_ids, p_pos, p_hid, prepare_only=True)
        rt.prepare_mtp_sequence(m_info1_s0, torch.tensor([3], dtype=torch.int32), torch.tensor([7], dtype=torch.int64),
                                torch.zeros((1, 1024), dtype=torch.bfloat16), torch.tensor([0], dtype=torch.int64),
                                2, next_batch_infos=(m_info1_s1,))
        rt.forward_mtp_fused_extend(
            first_batch_info=m_info3, input_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
            positions=torch.tensor([4, 5, 6], dtype=torch.int64),
            target_hidden_states=torch.zeros((3, 1024), dtype=torch.bfloat16),
            token_indices_to_sample=torch.tensor([2], dtype=torch.int64),
            num_spec_steps=2, next_batch_infos=(m_info1_s1,), prepare_only=True,
        )
        rt.freeze()
        sess_id_before = id(rt.session)

        # Interleaved frozen replay: ZERO DispatchNotPreparedError and ZERO new compiles!
        rt.forward_batch(t_ids, t_pos, info=t_info)
        rt.forward_mtp_phase("mtp_prefill", m_info2, p_ids, p_pos, p_hid)
        # Verify positions root slot pointer equals p_pos.data_ptr() (NOT overwritten by an empty final_positions)!
        phase_ptrs = seen_ptrs[-1][1]
        self.assertIn(int(p_pos.data_ptr()), phase_ptrs.values())
        rt.forward_mtp_sequence("mtp_decode", m_info1_s0, torch.tensor([3], dtype=torch.int32),
                                torch.tensor([7], dtype=torch.int64),
                                torch.zeros((1, 1024), dtype=torch.bfloat16), 2, next_batch_infos=(m_info1_s1,))
        rt.forward_mtp_fused_extend(
            first_batch_info=m_info3, input_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
            positions=torch.tensor([4, 5, 6], dtype=torch.int64),
            target_hidden_states=torch.zeros((3, 1024), dtype=torch.bfloat16),
            token_indices_to_sample=torch.tensor([2], dtype=torch.int64),
            num_spec_steps=2, next_batch_infos=(m_info1_s1,),
        )
        self.assertEqual(len(seen_ptrs), 4)

        # clear_mtp_graph_cache() evicts ONLY MTP entries and preserves target entry & Session identity!
        rt.clear_mtp_graph_cache()
        self.assertEqual(id(rt.session), sess_id_before)
        remaining = list(rt.session.prepared_keys)
        self.assertEqual(len(remaining), 1)
        self.assertFalse(remaining[0][0].startswith("glm52_mtp_"))
        rt.close()

    def test_q5r2_p0_4_authoritative_plugin_abi_parity_rms_norm_swiglu_and_moe_ops(self):
        """Q5R2 P0-4: rms_norm (48B), swiglu, moe_gating_topk (T=120), moe_init_routing_v3 (H=6144), moe_finalize_routing_v2 (key 20033) match authoritative plugins byte-for-byte."""
        from triton_dist.mega_kernel_ascend.models_blade.operators.tiling_core import _target_to_hardware_profile
        from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import get_tiling_spec
        from triton_dist.mega_kernel_ascend.models_blade.tiling.types import (
            TilingProblem,
            TilingRequest,
            resolve_selection,
        )

        target = TargetSpec.ascend_950()
        hw = _target_to_hardware_profile(target)

        # 1. rms_norm at H=6144 -> exact 48 bytes matching rms_norm.rows
        p_rms = RegionProblem(
            "rms", "rms_norm",
            (RegionTensor("x", (8, 6144), DType.BF16), RegionTensor("g", (6144,), DType.BF16)),
            (RegionTensor("y", (8, 6144), DType.BF16),),
            target, attrs={"rms_eps": 1e-5},
        )
        sol_rms = resolve_region(p_rms)
        self.assertEqual(len(sol_rms.packed_args), 48)
        spec_rms = get_tiling_spec("rms_norm.rows")
        tp_rms = TilingProblem(
            "rms_norm",
            (torch.empty((8, 6144), dtype=torch.bfloat16), torch.empty((6144,), dtype=torch.bfloat16)),
            (torch.empty((8, 6144), dtype=torch.bfloat16),),
            hw, hw.aiv_count,
            {"epsilon": 1e-5, "write_rstd": False, "stride": None, "offset": 0, "head_dim": None, "num_heads": None},
        )
        ref_rms = resolve_selection(spec_rms, tp_rms, spec_rms.baseline(tp_rms, TilingRequest()))
        self.assertEqual(sol_rms.packed_args, ref_rms.packed_args)
        self.assertEqual(sol_rms.tile_count, ref_rms.tilecnt)

        # 1b. swiglu at (8, 2048) -> byte-for-byte parity with swiglu.rows
        p_swi = RegionProblem(
            "swi", "swiglu",
            (RegionTensor("x", (8, 2048), DType.BF16),),
            (RegionTensor("y", (8, 1024), DType.BF16),),
            target,
        )
        sol_swi = resolve_region(p_swi)
        spec_swi = get_tiling_spec("swiglu.rows")
        tp_swi = TilingProblem(
            "swiglu",
            (torch.empty((8, 2048), dtype=torch.bfloat16),),
            (torch.empty((8, 1024), dtype=torch.bfloat16),),
            hw, hw.aiv_count, {},
        )
        ref_swi = resolve_selection(spec_swi, tp_swi, spec_swi.baseline(tp_swi, TilingRequest()))
        self.assertEqual(sol_swi.packed_args, ref_swi.packed_args)
        self.assertEqual(sol_swi.tile_count, ref_swi.tilecnt)

        # 2. moe_gating_topk at T=120 -> byte-for-byte parity with moe_gating_topk.rows
        p_gate = RegionProblem(
            "gate", "moe_gating_topk",
            (RegionTensor("x", (120, 256), DType.FP32), RegionTensor("b", (256,), DType.FP32)),
            (
                RegionTensor("y", (120, 8), DType.FP32),
                RegionTensor("idx", (120, 8), DType.INT32),
                RegionTensor("out", (120, 256), DType.FP32),
            ),
            target, attrs={"topk": 8},
        )
        sol_gate = resolve_region(p_gate)
        spec_gate = get_tiling_spec("moe_gating_topk.rows")
        tp_gate = TilingProblem(
            "moe_gating_topk",
            (torch.empty((120, 256), dtype=torch.float32), torch.empty((256,), dtype=torch.float32)),
            (
                torch.empty((120, 8), dtype=torch.float32),
                torch.empty((120, 8), dtype=torch.int32),
                torch.empty((120, 256), dtype=torch.float32),
                torch.empty((120, 1, 256), dtype=torch.float32),
                torch.empty((120, 1, 256), dtype=torch.float32),
            ),
            hw, hw.aiv_count,
            {
                "k": 8, "k_group": 1, "group_count": 1, "group_select_mode": 0,
                "renorm": 0, "norm_type": 1, "routed_scaling_factor": 1.0, "eps": 1e-20,
                "has_bias": True, "out_mode": 1, "group_stride": 256, "round_bf16_io": True,
            },
        )
        ref_gate = resolve_selection(spec_gate, tp_gate, spec_gate.baseline(tp_gate, TilingRequest()))
        self.assertEqual(sol_gate.packed_args, ref_gate.packed_args)
        self.assertEqual(sol_gate.tile_count, ref_gate.tilecnt)
        nr = sol_gate.ref.inner_block["NATIVE_ROWS"]
        self.assertEqual(sol_gate.ref.inner_block["ROW_BATCH"], min(16, 1 << (nr - 1).bit_length()))
        self.assertEqual(len(sol_gate.packed_args), 8)

        # 3. moe_init_routing_v3 at H=6144 -> byte-for-byte parity with moe_init_routing_v3.rows
        T, H, K = 8, 6144, 8
        p_init = RegionProblem(
            "init", "moe_init_routing_v3",
            (
                RegionTensor("x", (T, H), DType.BF16),
                RegionTensor("ids", (T, K), DType.INT32),
                RegionTensor("inv", (T * K,), DType.INT32),
                RegionTensor("order", (2 * ((T * K + 7) // 8) * 8 + 257,), DType.INT32),
            ),
            (
                RegionTensor("y", (T * K, H), DType.FP8_E4M3),
                RegionTensor("sc", (T * K, H // 64, 2), DType.UINT8),
            ),
            target, attrs={"topk": K},
        )
        sol_init = resolve_region(p_init)
        spec_init = get_tiling_spec("moe_init_routing_v3.rows")
        tp_init = TilingProblem(
            "moe_init_routing_v3",
            (
                torch.empty((T, H), dtype=torch.bfloat16),
                torch.empty((T, K), dtype=torch.int32),
                torch.empty((T * K,), dtype=torch.int32),
                torch.empty((2 * ((T * K + 7) // 8) * 8 + 257,), dtype=torch.int32),
            ),
            (
                torch.empty((T * K, H), dtype=torch.float8_e4m3fn),
                torch.empty((T * K, H // 64, 2), dtype=torch.uint8),
            ),
            hw, hw.aiv_count, {"num_experts": 256},
        )
        ref_init = resolve_selection(spec_init, tp_init, spec_init.baseline(tp_init, TilingRequest()))
        self.assertEqual(sol_init.packed_args, ref_init.packed_args)
        self.assertEqual(sol_init.tile_count, ref_init.tilecnt)
        self.assertGreaterEqual(sol_init.ref.inner_block["BLOCK_H"], 512)
        self.assertEqual(len(sol_init.packed_args), 12)

        # 4. moe_finalize_routing_v2 at H=6144 -> K=8, tilingKey=20033, roundRoutedBeforeSkip=1, 232B
        p_fin = RegionProblem(
            "fin", "moe_finalize_routing_v2",
            (
                RegionTensor("exp", (T * K, H), DType.BF16),
                RegionTensor("ridx", (T * K,), DType.INT32),
                RegionTensor("skip1", (T, H), DType.BF16),
                RegionTensor("scales", (T, K), DType.FP32),
                RegionTensor("eidx", (T, K), DType.INT32),
            ),
            (RegionTensor("y", (T, H), DType.BF16),),
            target, attrs={"topk": K, "routed_scaling_factor": 2.5},
        )
        sol_fin = resolve_region(p_fin)
        self.assertEqual(len(sol_fin.packed_args), 29 * 8)
        spec_fin = get_tiling_spec("moe_finalize_routing_v2.rows")
        tp_fin = TilingProblem(
            "moe_finalize_routing_v2",
            (
                torch.empty((T * K, H), dtype=torch.bfloat16), torch.empty((T * K,), dtype=torch.int32),
                torch.empty((T, H), dtype=torch.bfloat16), torch.empty((1,), dtype=torch.bfloat16),
                torch.empty((1,), dtype=torch.bfloat16), torch.empty((T, K), dtype=torch.float32),
                torch.empty((T, K), dtype=torch.int32),
            ),
            (torch.empty((T, H), dtype=torch.bfloat16),),
            hw, hw.aiv_count,
            {
                "skip1_null": False, "skip2_null": True, "bias_null": True, "scales_null": False,
                "round_routed_before_skip": True, "drop_pad_mode": 0, "moe_scale": 2.5,
            },
        )
        ref_fin = resolve_selection(spec_fin, tp_fin, spec_fin.baseline(tp_fin, TilingRequest()))
        self.assertEqual(sol_fin.packed_args, ref_fin.packed_args)
        self.assertEqual(sol_fin.tile_count, ref_fin.tilecnt)

    def test_q5r2_p0_5_aicpu_block_dim_28_exported_libs_end_to_end_and_native_async_ownership(self):
        """Q5R2 P0-5: AICPU default block_dim==28, exported_libraries through planner, unified native/hook async ownership."""
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            AicpuDriverLaunchPayload,
            AsyncCompletionHandle,
            CompiledImage,
            Completion,
            DecentralizedLaunchPayload,
            DeviceBackendExecutor,
            build_native_launch_payload,
            compile_launch_spec_image,
            generate_backend_kernel_source,
        )

        target = TargetSpec.ascend_950()
        g = GraphBuilder(entry="p05_add")
        x = g.input("x", (16, 256), DType.BF16)
        y = g.input("y", (16, 256), DType.BF16)
        o = g.add(x, y, name="o")
        g.output("o", o)
        prog = g.finish()

        # 1. Default AICPU block_dim == 28 (NOT 1!), explicit budget=4 -> block_dim == 4.
        plan_28 = compile_program(prog, CompileRequest(target=target, execution_backend="aicpu"))
        ex = DeviceBackendExecutor()
        bufs = {
            plan_28.memory.value_to_slot_id[x.id]: BufferBinding(plan_28.memory.value_to_slot_id[x.id], 0x1000, 16 * 256 * 2, None),
            plan_28.memory.value_to_slot_id[y.id]: BufferBinding(plan_28.memory.value_to_slot_id[y.id], 0x5000, 16 * 256 * 2, None),
            plan_28.memory.value_to_slot_id[o.id]: BufferBinding(plan_28.memory.value_to_slot_id[o.id], 0x9000, 16 * 256 * 2, None),
        }
        prep_28 = ex.lower(plan_28.launch_spec, bufs)
        pay_28 = build_native_launch_payload(prep_28, plan_28.launch_spec)
        self.assertIsInstance(pay_28, AicpuDriverLaunchPayload)
        self.assertEqual(pay_28.block_dim, 28)

        plan_4 = compile_program(prog, CompileRequest(target=target, execution_backend="aicpu", core_group_budget=4))
        prep_4 = ex.lower(plan_4.launch_spec, bufs)
        pay_4 = build_native_launch_payload(prep_4, plan_4.launch_spec)
        self.assertEqual(pay_4.block_dim, 4)

        # 2. exported_libraries flows end-to-end through JointPlanner -> compile_launch_spec_image -> payload!
        plan_exp = compile_program(
            prog,
            CompileRequest(
                target=target,
                execution_backend="decentralized",
                exported_libraries={"add": "/opt/ascend_exports/libadd_bf16.o"},
            ),
        )
        src_exp = generate_backend_kernel_source(plan_exp.launch_spec)
        img_exp = compile_launch_spec_image(plan_exp.launch_spec, src_exp)
        self.assertIsInstance(img_exp, CompiledImage)
        self.assertEqual(img_exp.exported_libraries, ("/opt/ascend_exports/libadd_bf16.o",))
        self.assertIn("dl.ascend.mk_dispatch_arm_call(_export_add_compute", src_exp)
        prep_exp = ex.lower(plan_exp.launch_spec, bufs, compiled_image=img_exp)
        pay_exp = build_native_launch_payload(prep_exp, plan_exp.launch_spec)
        self.assertIsInstance(pay_exp, DecentralizedLaunchPayload)
        self.assertEqual(pay_exp.exported_libraries, ("/opt/ascend_exports/libadd_bf16.o",))

        # 3. Unified _finalize_submission: both bare AsyncCompletionHandle & Completion retain arena pool_owners!
        h1 = AsyncCompletionHandle()
        comp_from_handle = DeviceBackendExecutor._finalize_submission(
            h1, prepared=prep_exp, launch_spec=plan_exp.launch_spec, stream_id=3
        )
        self.assertIsInstance(comp_from_handle, Completion)
        self.assertFalse(comp_from_handle.is_complete)
        h1.mark_complete()
        self.assertTrue(comp_from_handle.is_complete)
        raw_comp = Completion(
            generation=1, stream_id=4, backend="decentralized",
            submitted_tasks=1, image_identity=plan_exp.launch_spec.image_identity,
            _retained_owners=("caller_owner",),
        )
        merged_comp = DeviceBackendExecutor._finalize_submission(
            raw_comp, prepared=prep_exp, launch_spec=plan_exp.launch_spec, stream_id=4
        )
        self.assertIn("caller_owner", merged_comp._retained_owners)
        for po in prep_exp.arena_layout.pool_owners.values():
            self.assertIn(po, merged_comp._retained_owners)

    def test_q5r3_1_default_executable_compiled_image_and_exported_symbol_binding(self):
        """Q5R3-1: Default compile_launch_spec_image returns executable NativeAscendLauncher; exported _export_<sym> binds DeviceFunction."""
        from triton_dist.language.extra.ascend.device_export import DeviceFunction
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            CompiledImage,
            NativeAscendLauncher,
            build_native_launch_payload,
            compile_launch_spec_image,
            generate_backend_kernel_source,
        )

        target = TargetSpec.ascend_950()
        g = GraphBuilder(entry="r3_exec_img")
        x = g.input("x", (16, 256), DType.BF16)
        y = g.input("y", (16, 256), DType.BF16)
        o = g.add(x, y, name="o")
        g.output("o", o)
        prog = g.finish()

        # 1. Even with cache_dir=None, compile_launch_spec_image produces an executable CompiledImage.
        # Write a real minimal Ascend relocatable ELF64 object (ET_REL, EM_ASCEND=0x1029) so
        # NativeAscendLauncher.bind_exported_symbols() exercises real describe_object -> DeviceFunction -> cache_import!
        with tempfile.TemporaryDirectory() as tmp_elf:
            elf_path = Path(tmp_elf) / "libadd_bf16.o"
            elf_hdr = bytearray(64)
            elf_hdr[0:6] = b"\x7fELF\x02\x01"
            elf_hdr[16:20] = b"\x01\x00\x29\x10"
            elf_path.write_bytes(bytes(elf_hdr))
            for backend in ("decentralized", "aicpu"):
                plan = compile_program(
                    prog,
                    CompileRequest(
                        target=target,
                        execution_backend=backend,
                        exported_libraries={"add": str(elf_path)},
                    ),
                )
                src = generate_backend_kernel_source(plan.launch_spec)
                img = compile_launch_spec_image(plan.launch_spec, src)
                self.assertIsInstance(img, CompiledImage)
                self.assertTrue(img.is_executable)
                self.assertIsInstance(img.callable_handle, NativeAscendLauncher)
                # Exported symbol binds real DeviceFunction into the worker module namespace on Host!
                bound = img.callable_handle.bind_exported_symbols(arch="Ascend950DT")
                self.assertIn("_export_add_compute", bound)
                self.assertIsInstance(bound["_export_add_compute"], DeviceFunction)
                self.assertEqual(bound["_export_add_compute"].symbol, "add_compute")
                self.assertEqual(bound["_export_add_compute"].arch, "Ascend950DT")
                if backend == "aicpu":
                    ex = DeviceBackendExecutor()
                    bufs = {
                        plan.memory.value_to_slot_id[x.id]: BufferBinding(plan.memory.value_to_slot_id[x.id], 0x1000, 16 * 256 * 2, None),
                        plan.memory.value_to_slot_id[y.id]: BufferBinding(plan.memory.value_to_slot_id[y.id], 0x5000, 16 * 256 * 2, None),
                        plan.memory.value_to_slot_id[o.id]: BufferBinding(plan.memory.value_to_slot_id[o.id], 0x9000, 16 * 256 * 2, None),
                    }
                    prep = ex.lower(plan.launch_spec, bufs, compiled_image=img)
                    pay = build_native_launch_payload(prep, plan.launch_spec)
                    kw = img.callable_handle.build_aicpu_driver_kwargs(pay, 0, object_path="/tmp/a.o", graph_path="/tmp/a.json")
                    self.assertEqual(kw["block_dim"], 28)
                    self.assertEqual(kw["inactive_expert_groups"], ())
                    self.assertEqual(kw["object_path"], "/tmp/a.o")

        # 2. Glm52TargetRuntime with cache_dir=None still prepares an executable CompiledImage.
        cfg = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=1, first_k_dense_replace=1,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, max_position_embeddings=2048,
        )
        rt = Glm52TargetRuntime(cfg, target=target, cache_dir=None)
        b = Glm52BucketSpec(tokens=1, num_blocks=16, index_rope_table_len=2048)
        p = build_glm52_target_program(cfg, tokens=1, num_blocks=16, index_rope_table_len=2048, entry=b.entry_name)
        io_b, w_b = _make_dummy_buffers_with_derivers(compile_program(p, CompileRequest(target=target)), cfg)
        entry = rt.prepare_bucket(b, io_b, weight_buffers=w_b)
        self.assertIsInstance(entry.instance.compiled_image, CompiledImage)
        self.assertTrue(entry.instance.compiled_image.is_executable)
        rt.close()

    def test_q5r3_2_shmem_forbids_npu_torch_empty_and_ep_comm_remote_release_ordering(self):
        """Q5R3-2: NPU SHMEM forbids ordinary torch.empty; SymmetricShmemArena isolates persistent/recyclable; 2-layer EP has cross-layer moe_ep_comm ordering."""
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            SymmetricShmemArena,
            make_torch_arena_allocator,
        )

        target = TargetSpec.ascend_950()
        # 1. AllReduce program uses both SHMEM_PERSISTENT and SHMEM_RECYCLABLE.
        g_ar = GraphBuilder(entry="ar_shmem")
        ax = g_ar.input("x", (16, 1024), DType.BF16)
        (ay,) = g_ar.op("all_reduce", (ax,), (("y", (16, 1024), DType.BF16),), attrs={"world_size": 8, "rank": 0})
        g_ar.output("y", ay)
        plan_ar = compile_program(g_ar.finish(), CompileRequest(target=target))
        self.assertGreater(plan_ar.launch_spec.pool_bytes.get(MemoryPool.SHMEM_PERSISTENT, 0), 0)
        self.assertGreater(plan_ar.launch_spec.pool_bytes.get(MemoryPool.SHMEM_RECYCLABLE, 0), 0)

        # Without shmem_heap on NPU (or CPU with allow_host_shmem_staging=False), allocator MUST fail loudly!
        alloc_npu = make_torch_arena_allocator("npu:0")
        with self.assertRaisesRegex(RuntimeError, "Ordinary torch.empty is forbidden for SHMEM"):
            alloc_npu(plan_ar.launch_spec)
        alloc_cpu_strict = make_torch_arena_allocator("cpu", allow_host_shmem_staging=False)
        with self.assertRaisesRegex(RuntimeError, "Ordinary torch.empty is forbidden for SHMEM"):
            alloc_cpu_strict(plan_ar.launch_spec)

        # SymmetricShmemArena requires initialize() before bind_for(), enforces capacity and protocol compatibility,
        # and separates SHMEM_PERSISTENT & SHMEM_RECYCLABLE into non-overlapping sub-regions.
        small_arena = SymmetricShmemArena(torch.empty((16 * 1024 * 1024,), dtype=torch.uint8), rank=0, world_size=8, initialized=True)
        with self.assertRaisesRegex(ValueError, "SHMEM arena capacity"):
            make_torch_arena_allocator("cpu", shmem_heap=small_arena)(plan_ar.launch_spec)
        raw_heap = torch.empty((32 * 1024 * 1024,), dtype=torch.uint8)
        arena = SymmetricShmemArena(raw_heap, rank=0, world_size=8, initialized=False)
        with self.assertRaisesRegex(RuntimeError, "initialized collectively"):
            arena.bind_for(1024)
        synced = []
        arena.initialize(synchronize=lambda d: synced.append("sync"), barrier=lambda: synced.append("barrier"))
        self.assertEqual(synced, ["sync", "barrier"])
        arena.verify_protocols(((0, 1024, ("v3", 8)),))
        with self.assertRaisesRegex(ValueError, "incompatible SHMEM flag protocol"):
            arena.verify_protocols(((0, 1024, ("v2", 4)),))
        arena_clean = SymmetricShmemArena(torch.zeros((32 * 1024 * 1024,), dtype=torch.uint8), rank=0, world_size=8, initialized=True)
        alloc_sym = make_torch_arena_allocator("cpu", shmem_heap=arena_clean)
        layout = alloc_sym(plan_ar.launch_spec)
        from triton_dist.mega_kernel_ascend.models_blade.target import SHMEM_PREFIX_BYTES
        p_base = layout.pool_bases[MemoryPool.SHMEM_PERSISTENT]
        p_size = layout.pool_sizes[MemoryPool.SHMEM_PERSISTENT]
        r_base = layout.pool_bases[MemoryPool.SHMEM_RECYCLABLE]
        r_size = layout.pool_sizes[MemoryPool.SHMEM_RECYCLABLE]
        # Single symmetric heap: SHMEM_PERSISTENT lives in [0, SHMEM_PREFIX_BYTES),
        # SHMEM_RECYCLABLE offsets already start at SHMEM_PREFIX_BYTES (zero double-offsetting!).
        self.assertEqual(r_base, p_base)
        self.assertLessEqual(p_size, SHMEM_PREFIX_BYTES)
        self.assertEqual(max(p_size, r_size), r_size)
        for sid, (pool, off, _nb) in plan_ar.launch_spec.slot_offsets.items():
            if pool is MemoryPool.SHMEM_PERSISTENT:
                self.assertLess(off, SHMEM_PREFIX_BYTES)
            elif pool is MemoryPool.SHMEM_RECYCLABLE:
                self.assertGreaterEqual(off, SHMEM_PREFIX_BYTES)
                self.assertGreaterEqual(r_base + off, p_base + p_size)

        # 2. 2-layer MoE EP8 (layers 1 & 2 share moe_ep_comm SHMEM workspace) emits explicit cross-stage & cross-layer ordering!
        cfg_ep2 = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=3, first_k_dense_replace=1,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, n_routed_experts=256,
            ep_size=8, ep_rank=3, max_position_embeddings=2048,
        )
        prog_ep2 = build_glm52_target_program(cfg_ep2, tokens=8, num_blocks=16, block_size=128)
        plan_ep2 = compile_program(prog_ep2, CompileRequest(target=target, execution_backend="decentralized"))
        # Locate all 6 EP ops across the 2 MoE layers (meta0, disp0, comb0, meta1, disp1, comb1).
        ep_op_ids = [op.id for op in prog_ep2.ops if op.op in ("moe_metadata_exchange", "moe_dispatch", "moe_combine")]
        self.assertEqual(len(ep_op_ids), 6)
        ep_tasks_by_op: dict[str, list[int]] = {}
        for t in plan_ep2.tasks:
            if t.op_id in ep_op_ids:
                ep_tasks_by_op.setdefault(t.op_id, []).append(t.task_id)
        order_set = set(plan_ep2.memory.required_order)
        # Every consecutive EP op sharing moe_ep_comm (including layer 1 combine -> layer 2 metadata_exchange!)
        # must have explicit remote-release required_order edges from prior op's tasks to next op's tasks.
        for prev_op, next_op in zip(ep_op_ids, ep_op_ids[1:]):
            has_edge = any(
                (pt, nt) in order_set
                for pt in ep_tasks_by_op[prev_op]
                for nt in ep_tasks_by_op[next_op]
            )
            self.assertTrue(has_edge, f"missing shared SHMEM workspace remote-release edge {prev_op} -> {next_op}")

    def test_q5r3_3_dynamic_expert_skip_triples_single_and_multi_layer_and_ub_excluded(self):
        """Q5R3-3: Unfused MoE emits exact per-layer (producer, up, down) triples matching driver.cpp:1172-1304; UB MoE emits ()."""
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            AicpuDriverLaunchPayload,
            build_native_launch_payload,
        )

        target = TargetSpec.ascend_950()
        # 1. 2-layer unfused MoE (1 dense + 2 MoE layers -> 2 exact (producer, up, down) triples).
        cfg_2m = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=3, first_k_dense_replace=1,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, n_routed_experts=256,
            max_position_embeddings=2048,
        )
        prog_unf = build_glm52_target_program(cfg_2m, tokens=4, num_blocks=16, use_fused_moe_ub=False)
        plan_unf = compile_program(prog_unf, CompileRequest(target=target, execution_backend="aicpu"))
        ls_unf = plan_unf.launch_spec
        self.assertEqual(len(ls_unf.expert_skip_groups), 2)
        self.assertEqual(ls_unf.expert_skip_num_experts, 256)
        self.assertEqual(ls_unf.expert_skip_steps, 2)
        self.assertGreater(ls_unf.expert_skip_experts_per_tile, 0)
        for prod, up, down in ls_unf.expert_skip_groups:
            self.assertEqual(prog_unf.ops[prod].op, "moe_init_routing_v3")
            self.assertEqual(prog_unf.ops[up].op, "grouped_matmul_w4a8")
            self.assertEqual(prog_unf.ops[up + 1].op, "swiglu_group_quant")
            self.assertEqual(prog_unf.ops[down].op, "grouped_matmul_w4a8")
            self.assertEqual(down - up, 2)
        # Verify AicpuDriverLaunchPayload forwards exact triples and metadata without flattening.
        io_u, w_u = _make_dummy_buffers_with_derivers(plan_unf, cfg_2m)
        resolved_u = Glm52WeightBinder().resolve(w_u, prog_unf.weights)
        sess_u = Session(executor=DeviceBackendExecutor())
        sess_u.register_program(prog_unf)
        prep_u = sess_u.prepare(prog_unf.entry, CompileRequest(target=target, execution_backend="aicpu"), io_u, weight_buffers=resolved_u)
        ex_u = DeviceBackendExecutor()
        lowered_u = ex_u.lower(ls_unf, prep_u.instance.bindings)
        pay_u = build_native_launch_payload(lowered_u, ls_unf)
        self.assertIsInstance(pay_u, AicpuDriverLaunchPayload)
        self.assertEqual(pay_u.expert_skip_groups, ls_unf.expert_skip_groups)
        self.assertEqual(pay_u.num_experts, 256)
        self.assertEqual(pay_u.skip_steps, 2)
        self.assertEqual(pay_u.moe_experts_per_tile, ls_unf.expert_skip_experts_per_tile)
        sess_u.close()

        # 2. UB MoE (use_fused_moe_ub=True) MUST emit empty expert_skip_groups=() per inactive_experts.py:16-24!
        prog_ub = build_glm52_target_program(cfg_2m, tokens=4, num_blocks=16, use_fused_moe_ub=True)
        plan_ub = compile_program(prog_ub, CompileRequest(target=target, execution_backend="aicpu"))
        self.assertEqual(plan_ub.launch_spec.expert_skip_groups, ())
        self.assertEqual(plan_ub.launch_spec.expert_skip_num_experts, 0)

    def test_q5r3_4_golden_launch_history_stable_instance_identity_across_prepare_freeze_run(self):
        """Q5R3-4: Golden _LaunchHistory sees identical RuntimeInstance id(graph) & runtime_report across prepare(A)->prepare(B)->freeze->run(A)->run(B)->run(A)."""
        from _file_import import load_module_from_path
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import ForwardBatchInfo

        models_dir = str(Path(__file__).resolve().parents[1] / "models")
        added_path = models_dir not in sys.path
        if added_path:
            sys.path.insert(0, models_dir)
        try:
            golden = load_module_from_path(
                "golden_launch_hist_r3",
                Path(models_dir) / "test_glm5_2_golden_pipeline.py",
            )
        finally:
            if added_path and models_dir in sys.path:
                sys.path.remove(models_dir)
        target = TargetSpec.ascend_950()
        cfg = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=1, first_k_dense_replace=1,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, max_position_embeddings=2048,
        )
        dt_map = {
            DType.BF16: torch.bfloat16, DType.FP16: torch.float16, DType.FP32: torch.float32,
            DType.INT32: torch.int32, DType.INT64: torch.int64, DType.INT8: torch.int8,
            DType.UINT8: torch.uint8, DType.FP8_E4M3: torch.float8_e4m3fn, DType.FP8_E8M0: torch.uint8,
        }
        p_ref = build_glm52_target_program(cfg, tokens=4, num_blocks=16, index_rope_table_len=2048)
        weights = {}
        for wname, wspec in p_ref.weights.items():
            if wspec.weight_layout in ("mla_kc", "mla_vc"):
                base = wname.rsplit(".", 1)[0] + ".kv_b_proj.weight"
                weights.setdefault(
                    base,
                    torch.zeros((cfg.local_num_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank), dtype=torch.bfloat16),
                )
            else:
                weights[wname] = torch.zeros(wspec.type.concrete_shape(), dtype=dt_map[wspec.type.dtype])

        rt = Glm52TargetRuntime(cfg, target=target, launch_hook=lambda img, sid: None)
        rt._weights = weights

        def _mk_info(tok: int):
            return ForwardBatchInfo(
                batch_size=1, num_blocks=16,
                q_seq_len=torch.tensor([tok], dtype=torch.int32),
                kv_seq_len=torch.tensor([tok], dtype=torch.int32),
                block_tables=torch.zeros((1, 16), dtype=torch.int32),
                slot_mapping=torch.arange(tok, dtype=torch.int64),
                k_cache=[torch.zeros((16, 128, 1, 656), dtype=torch.float8_e4m3fn)],
                index_k_buffer=[torch.zeros((16 * 128, 128), dtype=torch.float8_e4m3fn)],
                index_k_scale_buffer=[torch.zeros((16 * 128, 1), dtype=torch.float32)],
                mla_sin_cache=torch.zeros((tok, 64), dtype=torch.bfloat16),
                mla_cos_cache=torch.zeros((tok, 64), dtype=torch.bfloat16),
                index_cos_sin_cache=torch.zeros((2048, 64), dtype=torch.bfloat16),
            )

        info_a, ids_a, pos_a = _mk_info(4), torch.tensor([1, 2, 3, 4], dtype=torch.int32), torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        info_b, ids_b, pos_b = _mk_info(1), torch.tensor([5], dtype=torch.int32), torch.tensor([4], dtype=torch.int64)

        with tempfile.TemporaryDirectory() as tmp:
            hist = golden._LaunchHistory("td", 0, Path(tmp))
            rt.prepare_forward_graph(ids_a, pos_a, info=info_a)
            g_a_prep = rt.last_prepared_image
            self.assertIsInstance(g_a_prep, RuntimeInstance)
            hist.prepared(("target", 4), g_a_prep)

            rt.prepare_forward_graph(ids_b, pos_b, info=info_b)
            g_b_prep = rt.last_prepared_image
            self.assertIsInstance(g_b_prep, RuntimeInstance)
            self.assertNotEqual(id(g_a_prep), id(g_b_prep))
            hist.prepared(("target", 1), g_b_prep)

            rt.freeze()
            rt.forward_batch(ids_a, pos_a, info=info_a)
            g_a_run1 = rt.last_prepared_image
            self.assertIs(g_a_run1, g_a_prep)
            self.assertEqual(g_a_run1.execution_count, 1)
            hist.record(0, "prefill", ("target", 4), g_a_run1)

            rt.forward_batch(ids_b, pos_b, info=info_b)
            g_b_run1 = rt.last_prepared_image
            self.assertIs(g_b_run1, g_b_prep)
            self.assertEqual(g_b_run1.execution_count, 1)
            hist.record(1, "decode", ("target", 1), g_b_run1)

            rt.forward_batch(ids_a, pos_a, info=info_a)
            g_a_run2 = rt.last_prepared_image
            self.assertIs(g_a_run2, g_a_prep)
            self.assertEqual(g_a_run2.execution_count, 2)
            hist.record(2, "prefill", ("target", 4), g_a_run2)

            self.assertTrue(all(ev["cache_reused"] for ev in hist.events))
            self.assertIsNone(hist.events[0]["aic_context"])
            rt.close()

    def test_q5r3_5_pipeline_api_zero_legacy_profile_observer_benchmark_and_mtp_boundaries(self):
        """Q5R3-5: PipelineAPI.operator_backends has zero legacy imports; ProfileObserver+glm52_benchmark consume target labels; MTP boundaries populate."""
        import json
        from _file_import import load_module_from_path
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import ForwardBatchInfo

        # 1. PipelineAPI.operator_backends("td") in fresh subprocess loads ZERO legacy runtime_adapters/model_builder.
        models_dir = Path(__file__).resolve().parents[1] / "models"
        golden_path = models_dir / "test_glm5_2_golden_pipeline.py"
        env = _clean_subprocess_env()
        proc = subprocess.run(
            [
                sys.executable, "-B", "-c",
                f"import importlib.util, sys; "
                f"sys.path.insert(0, {str(models_dir)!r}); "
                f"spec = importlib.util.spec_from_file_location('golden_sub', {str(golden_path)!r}); "
                f"mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
                "b = mod.PipelineAPI.operator_backends('td'); "
                "assert 'add' in b and b['add'] == 'td'; "
                "bad = [k for k in sys.modules if any(x in k for x in ('runtime_adapters', 'model_builder', 'op_builders', 'models_blade.engine', 'torch_npu'))]; "
                "assert not bad, bad",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"PipelineAPI.operator_backends leaked legacy: {proc.stderr}")

        # 2. Target RuntimeInstance.profile_labels -> ProfileObserver.save() -> real glm52_benchmark.launch_summary()!
        observers = load_module_from_path(
            "observers_r3",
            Path(__file__).resolve().parents[1] / "models" / "glm5_2_pipeline_observers.py",
        )
        benchmark = load_module_from_path(
            "glm52_benchmark_r3",
            REPO_PYTHON.parent / "tools" / "glm52_benchmark" / "glm52_benchmark.py",
        )
        target = TargetSpec.ascend_950()
        g = GraphBuilder(entry="prof_add")
        x = g.input("x", (16, 256), DType.BF16)
        y = g.input("y", (16, 256), DType.BF16)
        o = g.add(x, y, name="o")
        g.output("o", o)
        prog = g.finish()
        sess = Session(executor=lambda s, b, st, img=None: None)
        sess.register_program(prog)
        tx = torch.zeros((16, 256), dtype=torch.bfloat16)
        ty = torch.zeros((16, 256), dtype=torch.bfloat16)
        to = torch.empty((16, 256), dtype=torch.bfloat16)
        prep = sess.prepare(
            prog.entry,
            CompileRequest(target=target, execution_backend="aicpu", op_providers={"*": "td"}),
            {
                "x": (int(tx.data_ptr()), tx.numel() * 2, tx),
                "y": (int(ty.data_ptr()), ty.numel() * 2, ty),
                "o": (int(to.data_ptr()), to.numel() * 2, to),
            },
        )
        inst = prep.instance
        ops_count = len(inst.profile_labels)
        self.assertEqual(ops_count, 1)
        context = bytearray(48)
        struct.pack_into("<QIi", context, 8, 4096, 0, 0)
        struct.pack_into("<5H", context, 32, ops_count, 1, 1, 2, 0)
        payload = struct.pack("<hhiqq40x", 0, 0, 0, 100, 250)
        memory = {
            (1, 48): context,
            (4096, 16): struct.pack("<qq", 1, 1),
            (4096 + 64, 64): payload,
            (4096 + observers.METRICS_BYTES, 16): struct.pack("<qq", 0, 1),
            (4096 + 2 * observers.METRICS_BYTES, 16): struct.pack("<qq", 0, 1),
        }
        metadata = dict(
            platform="A5", device_id=0, benchmark_profile=True, kernel_type=2,
            vector_companions=2, ops=[dict(id=0, type="add")],
        )
        rt_rep = dict(aic_context=1, device_id=0, op_len=ops_count, block_dim=1)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(observers.ctypes, "CDLL"):
            mdir = Path(tmp) / "metrics"
            obs = observers.ProfileObserver(mdir, "td", 0, 1000.0, (16, 0, 0))
            obs.builder = inst
            obs.copy = lambda addr, sz: memory[(addr, sz)]
            obs.save(metadata, rt_rep, phase="prefill", step=0, token_count=16)
            doc = json.loads((mdir / "prefill.json").read_text(encoding="utf-8"))
            summary = benchmark.launch_summary(doc, phase="prefill", step=0, workload=(16, 0, 0))
            self.assertGreater(summary["network_span_us"], 0.0)
            self.assertEqual(doc["labels"]["0"]["operator"], "add")
            self.assertEqual(doc["labels"]["0"]["provider"], "td")
            self.assertEqual(doc["labels"]["0"]["requested_provider"], "td")
        sess.close()

        # 3. Fused MTP capture_boundaries=True exposes exact 6 boundaries per step via _mtp_attention_boundaries!
        models_dir_str = str(models_dir)
        added_path = models_dir_str not in sys.path
        if added_path:
            sys.path.insert(0, models_dir_str)
        try:
            golden = load_module_from_path("golden_mtp_bounds_r3", golden_path)
        finally:
            if added_path and models_dir_str in sys.path:
                sys.path.remove(models_dir_str)
        cfg_m = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=1, first_k_dense_replace=2,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, max_position_embeddings=2048,
            num_nextn_predict_layers=1,
        )
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.mtp_program import (
            build_glm52_mtp_fused_extend_program,
        )
        dt_map = {
            DType.BF16: torch.bfloat16, DType.FP16: torch.float16, DType.FP32: torch.float32,
            DType.INT32: torch.int32, DType.INT64: torch.int64, DType.INT8: torch.int8,
            DType.UINT8: torch.uint8, DType.FP8_E4M3: torch.float8_e4m3fn, DType.FP8_E8M0: torch.uint8,
        }
        mp = build_glm52_mtp_fused_extend_program(cfg_m, num_spec_steps=2, num_blocks=16, index_rope_table_len=2048)
        mw = {}
        for wname, wspec in mp.weights.items():
            if wspec.weight_layout in ("mla_kc", "mla_vc"):
                base = wname.rsplit(".", 1)[0] + ".kv_b_proj.weight"
                mw.setdefault(
                    base,
                    torch.zeros((cfg_m.local_num_heads * (cfg_m.qk_nope_head_dim + cfg_m.v_head_dim), cfg_m.kv_lora_rank), dtype=torch.bfloat16),
                )
            else:
                mw[wname] = torch.zeros(wspec.type.concrete_shape(), dtype=dt_map[wspec.type.dtype])

        rt_m = Glm52TargetRuntime(cfg_m, target=target, launch_hook=lambda img, sid: None)
        rt_m.mtp_load_weights(mw)

        def _mk_mtp_info(tok: int):
            return ForwardBatchInfo(
                batch_size=1, num_blocks=16,
                q_seq_len=torch.tensor([tok], dtype=torch.int32),
                kv_seq_len=torch.tensor([tok], dtype=torch.int32),
                block_tables=torch.zeros((1, 16), dtype=torch.int32),
                slot_mapping=torch.arange(tok, dtype=torch.int64),
                k_cache=[None, torch.zeros((16, 128, 1, 656), dtype=torch.float8_e4m3fn)],
                index_k_buffer=[None, torch.zeros((16 * 128, 128), dtype=torch.float8_e4m3fn)],
                index_k_scale_buffer=[None, torch.zeros((16 * 128, 1), dtype=torch.float32)],
                mla_sin_cache=torch.zeros((tok, 64), dtype=torch.bfloat16),
                mla_cos_cache=torch.zeros((tok, 64), dtype=torch.bfloat16),
                index_cos_sin_cache=torch.zeros((2048, 64), dtype=torch.bfloat16),
            )

        rt_m.forward_mtp_phase(
            "mtp_prefill", _mk_mtp_info(2),
            torch.tensor([1, 2], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int64),
            torch.zeros((2, 1024), dtype=torch.bfloat16),
            capture_boundaries=True,
        )
        seed_b = golden._mtp_attention_boundaries("td", rt_m.last_prepared_image)
        self.assertEqual(len(seed_b), len(golden.MTP_ATTENTION_BOUNDARIES))
        self.assertEqual(tuple(seed_b["mtp_attention.step_0.query"].shape), (2, 16, 576))
        self.assertEqual(tuple(seed_b["mtp_attention.step_0.latent"].shape), (2, 16, 512))

        rt_m.forward_mtp_fused_extend(
            first_batch_info=_mk_mtp_info(3),
            input_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
            positions=torch.tensor([0, 1, 2], dtype=torch.int64),
            target_hidden_states=torch.zeros((3, 1024), dtype=torch.bfloat16),
            token_indices_to_sample=torch.tensor([2], dtype=torch.int64),
            num_spec_steps=2,
            next_batch_infos=(_mk_mtp_info(1),),
            return_step_logits=True,
            capture_boundaries=True,
        )
        fe_b = golden._mtp_attention_boundaries("td", rt_m.last_prepared_image)
        self.assertEqual(len(fe_b), 2 * len(golden.MTP_ATTENTION_BOUNDARIES))
        self.assertEqual(tuple(fe_b["mtp_attention.step_0.query"].shape), (3, 16, 576))
        self.assertEqual(tuple(fe_b["mtp_attention.step_1.query"].shape), (1, 16, 576))
        rt_m.close()

    def test_q5r4_1_decentralized_11arg_abi_and_control_buffer_dereference(self):
        """Q5R4-1: Decentralized launcher matches generated 10/11-arg worker ABI and materializes dereferenceable 64B control buffers."""
        import ctypes
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            DecentralizedLaunchPayload,
            build_native_launch_payload,
            compile_launch_spec_image,
            generate_backend_kernel_source,
            make_torch_arena_allocator,
        )

        target = TargetSpec.ascend_950()
        g = GraphBuilder(entry="r4_dec_abi")
        x = g.input("x", (33, 256), DType.BF16)
        y = g.input("y", (33, 256), DType.BF16)
        mid = g.add(x, y, name="mid")
        out = g.add(mid, y, name="out")
        g.output("out", out)
        prog = g.finish()

        from dataclasses import replace as dc_replace

        base_plan = compile_program(
            prog,
            CompileRequest(target=target, execution_backend="decentralized"),
        )
        for enable_preload in (False, True):
            meta = dict(base_plan.launch_spec.schedule.control_metadata)
            meta["enable_task_preload"] = enable_preload
            sched = dc_replace(base_plan.launch_spec.schedule, control_metadata=meta)
            ls = dc_replace(base_plan.launch_spec, schedule=sched)
            plan = dc_replace(base_plan, launch_spec=ls)
            src = generate_backend_kernel_source(plan.launch_spec)
            tree = ast.parse(src)
            fn_def = next(
                n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == "decentralized_worker_kernel"
            )
            param_names = [a.arg for a in fn_def.args.args]
            expected_len = 11 if enable_preload else 10
            self.assertEqual(len(param_names), expected_len)

            img = compile_launch_spec_image(plan.launch_spec, src)
            tx = torch.zeros((33, 256), dtype=torch.bfloat16)
            ty = torch.zeros((33, 256), dtype=torch.bfloat16)
            to = torch.empty((33, 256), dtype=torch.bfloat16)
            bufs = {
                plan.memory.value_to_slot_id[x.id]: BufferBinding(plan.memory.value_to_slot_id[x.id], int(tx.data_ptr()), tx.numel() * 2, tx),
                plan.memory.value_to_slot_id[y.id]: BufferBinding(plan.memory.value_to_slot_id[y.id], int(ty.data_ptr()), ty.numel() * 2, ty),
                plan.memory.value_to_slot_id[out.id]: BufferBinding(plan.memory.value_to_slot_id[out.id], int(to.data_ptr()), to.numel() * 2, to),
            }
            ex = DeviceBackendExecutor(arena_allocator=make_torch_arena_allocator("cpu"))
            prep = ex.lower(plan.launch_spec, bufs, compiled_image=img)
            pay = build_native_launch_payload(prep, plan.launch_spec)
            self.assertIsInstance(pay, DecentralizedLaunchPayload)
            self.assertIsNotNone(pay.control_ios_buf)
            self.assertIsNotNone(pay.control_args_buf)

            # Build real launch args and verify exact 1-to-1 match with generated kernel signature!
            q_off = torch.tensor(pay.worker_queue_offsets, dtype=torch.int32)
            q_cnt = torch.tensor(pay.worker_queue_counts, dtype=torch.int32)
            t_rows = torch.tensor([w for r in pay.task_table_rows for w in r], dtype=torch.int64)
            deps = torch.tensor(pay.dep_slots, dtype=torch.int32)
            comp = torch.zeros((max(1, pay.num_completion_slots) * pay.slot_stride,), dtype=torch.int32)
            launch_args = img.callable_handle.build_decentralized_launch_args(
                pay,
                worker_queue_offsets=q_off,
                worker_queue_counts=q_cnt,
                task_table=t_rows,
                dep_slots=deps,
                completion_buf=comp,
                expected_gen=1,
            )
            self.assertEqual(len(launch_args), len(param_names))
            self.assertEqual(launch_args[5], int(comp.data_ptr()))
            if enable_preload:
                self.assertEqual(launch_args[6], int(t_rows.data_ptr()))
                self.assertEqual(launch_args[7], 1)
                self.assertEqual(launch_args[8], 16)
                self.assertEqual(launch_args[10], True)
            else:
                self.assertEqual(launch_args[6], 1)
                self.assertEqual(launch_args[7], 16)
                self.assertEqual(launch_args[9], False)

            # Dereference EVERY task_table row's ios_ptr and args_ptr directly from control_ios_buf / control_args_buf!
            ios_lo = int(pay.control_ios_buf.data_ptr())
            ios_hi = ios_lo + int(pay.control_ios_buf.numel())
            args_lo = int(pay.control_args_buf.data_ptr())
            args_hi = args_lo + int(pay.control_args_buf.numel())
            checked_rows = 0
            proj = project_physical_worker_queues(plan.launch_spec.schedule)
            flat_entries = [entry for w_list in proj.worker_entries for entry, _pub, _role in w_list]
            self.assertEqual(len(flat_entries), len(pay.task_table_rows))
            for entry, row in zip(flat_entries, pay.task_table_rows, strict=True):
                vidx, ios_i64, args_i64, tid, tcnt, _ds, _de, _pub = row
                self.assertEqual((vidx, tid, tcnt), (entry.variant_idx, entry.tile_id, entry.tile_count))
                ios_u64 = ios_i64 & ((1 << 64) - 1)
                args_u64 = args_i64 & ((1 << 64) - 1)
                if entry.io_slots:
                    self.assertEqual(ios_u64 % 64, 0)
                    self.assertGreaterEqual(ios_u64, ios_lo)
                    self.assertLessEqual(ios_u64 + len(entry.io_slots) * 8, ios_hi)
                    raw_ios = ctypes.string_at(ios_u64, len(entry.io_slots) * 8)
                    actual_ptrs = struct.unpack(f"<{len(entry.io_slots)}Q", raw_ios)
                    expected_ptrs = tuple(prep.slot_pointers[s] for s in entry.io_slots)
                    self.assertEqual(actual_ptrs, expected_ptrs)
                if entry.args_bytes:
                    self.assertEqual(args_u64 % 64, 0)
                    self.assertGreaterEqual(args_u64, args_lo)
                    self.assertLessEqual(args_u64 + len(entry.args_bytes), args_hi)
                    raw_args = ctypes.string_at(args_u64, len(entry.args_bytes))
                    self.assertEqual(raw_args, entry.args_bytes)
                checked_rows += 1
            self.assertGreater(checked_rows, 0)

    def test_q5r4_2_aicpu_binary_opgraph_cpp_header_isolation_rebind_and_freeze_compile(self):
        """Q5R4-2: Real C++ OpGraph.h + TileGraph.h parse non-24-tile & MoE skip graphs; callback_path, cached arena, frozen flag, close cleanup."""
        import shutil
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            AicpuDriverLaunchPayload,
            build_native_launch_payload,
            compile_launch_spec_image,
            generate_backend_kernel_source,
            make_torch_arena_allocator,
        )

        target = TargetSpec.ascend_950()
        # 1. Non-24-tile add->add graph (M=33 -> 17 tiles/op, NOT default 24!)
        g = GraphBuilder(entry="r4_aicpu_og")
        x = g.input("x", (33, 256), DType.BF16)
        y = g.input("y", (33, 256), DType.BF16)
        m = g.add(x, y, name="m")
        o = g.add(m, y, name="o")
        g.output("o", o)
        prog = g.finish()

        plan = compile_program(prog, CompileRequest(target=target, execution_backend="aicpu"))
        src = generate_backend_kernel_source(plan.launch_spec)
        with tempfile.TemporaryDirectory() as tmp:
            img = compile_launch_spec_image(plan.launch_spec, src, cache_root=Path(tmp))
            tx1, ty1, to1 = torch.zeros((33, 256), dtype=torch.bfloat16), torch.zeros((33, 256), dtype=torch.bfloat16), torch.empty((33, 256), dtype=torch.bfloat16)
            tx2, ty2, to2 = torch.zeros((33, 256), dtype=torch.bfloat16), torch.zeros((33, 256), dtype=torch.bfloat16), torch.empty((33, 256), dtype=torch.bfloat16)
            x_sid = plan.memory.value_to_slot_id[x.id]
            y_sid = plan.memory.value_to_slot_id[y.id]
            o_sid = plan.memory.value_to_slot_id[o.id]
            bufs_a = {
                x_sid: BufferBinding(x_sid, int(tx1.data_ptr()), tx1.numel() * 2, tx1),
                y_sid: BufferBinding(y_sid, int(ty1.data_ptr()), ty1.numel() * 2, ty1),
                o_sid: BufferBinding(o_sid, int(to1.data_ptr()), to1.numel() * 2, to1),
            }
            bufs_b = {
                x_sid: BufferBinding(x_sid, int(tx2.data_ptr()), tx2.numel() * 2, tx2),
                y_sid: BufferBinding(y_sid, int(ty2.data_ptr()), ty2.numel() * 2, ty2),
                o_sid: BufferBinding(o_sid, int(to2.data_ptr()), to2.numel() * 2, to2),
            }
            ex = DeviceBackendExecutor(arena_allocator=make_torch_arena_allocator("cpu"))
            prep_a = ex.lower(plan.launch_spec, bufs_a, compiled_image=img)
            pay_a = build_native_launch_payload(prep_a, plan.launch_spec)
            self.assertIsInstance(pay_a, AicpuDriverLaunchPayload)
            self.assertTrue(pay_a.opgraph_bytes.startswith(b"OPGRAPH\x00"))
            self.assertTrue(pay_a.tilegraph_bytes.startswith(b"TILEGRPH"))
            self.assertEqual(pay_a.callback_name, "libdefault_callback.so")

            # 2. Unfused GLM5.2 MoE graph (dynamic expert skip -> libskip_inactive_callback.so + real tensor descriptors & ports!)
            cfg_moe = Glm52Config(
                hidden_size=1024, vocab_size=2048, num_hidden_layers=2, first_k_dense_replace=1,
                intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
                q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
                v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
                index_topk_freq=2, index_skip_topk_offset=1, n_routed_experts=256,
                max_position_embeddings=2048,
            )
            prog_moe = build_glm52_target_program(cfg_moe, tokens=4, num_blocks=16, use_fused_moe_ub=False)
            plan_moe = compile_program(prog_moe, CompileRequest(target=target, execution_backend="aicpu"))
            io_m, w_m = _make_dummy_buffers_with_derivers(plan_moe, cfg_moe)
            resolved_m = Glm52WeightBinder().resolve(w_m, prog_moe.weights)
            sess_m = Session(executor=DeviceBackendExecutor())
            sess_m.register_program(prog_moe)
            prep_m_entry = sess_m.prepare(prog_moe.entry, CompileRequest(target=target, execution_backend="aicpu"), io_m, weight_buffers=resolved_m)
            lowered_m = ex.lower(plan_moe.launch_spec, prep_m_entry.instance.bindings)
            pay_moe = build_native_launch_payload(lowered_m, plan_moe.launch_spec)
            self.assertEqual(pay_moe.callback_name, "libskip_inactive_callback.so")
            self.assertEqual(len(pay_moe.expert_skip_groups), 1)
            prod_id, up_id, down_id = pay_moe.expert_skip_groups[0]
            sess_m.close()

            # 3. Compile & run REAL C++ verifier against include/TritonDistributed/{OpGraph.h,TileGraph.h}
            #    checking exact non-24 tile counts, edges, AND driver.cpp::prepareInactiveExperts() invariants!
            inc_dir = REPO_PYTHON.parent / "include"
            self.assertTrue(shutil.which("g++") is not None, "g++ required for C++ OpGraph/TileGraph wire check")
            og_add = Path(tmp) / "add.opgraph"
            tg_add = Path(tmp) / "add.tilegraph"
            og_moe = Path(tmp) / "moe.opgraph"
            tg_moe = Path(tmp) / "moe.tilegraph"
            og_add.write_bytes(pay_a.opgraph_bytes)
            tg_add.write_bytes(pay_a.tilegraph_bytes)
            og_moe.write_bytes(pay_moe.opgraph_bytes)
            tg_moe.write_bytes(pay_moe.tilegraph_bytes)
            expected_add_nodes = len(plan.launch_spec.schedule.aicpu_tasks)
            self.assertNotEqual(expected_add_nodes, 48)
            cpp_file = Path(tmp) / "check_og_tg.cpp"
            bin_file = Path(tmp) / "check_og_tg"
            cpp_file.write_text(
                '#include <TritonDistributed/OpGraph.h>\n'
                '#include <TritonDistributed/TileGraph.h>\n'
                '#include <iostream>\n'
                'int main(int argc, char** argv) {\n'
                '  std::string err;\n'
                '  triton_dist::OpGraph g1; triton_dist::TileGraph tg1;\n'
                '  if (!triton_dist::load_opgraph_from_file(argv[1], g1, &err)) { std::cerr << err << "\\n"; return 1; }\n'
                '  if (!triton_dist::load_tilegraph_from_file(argv[2], tg1, &err)) { std::cerr << err << "\\n"; return 2; }\n'
                f'  if (g1.ops.size() != 2 || g1.ops[1].dependOpsId.size() != 1 || g1.ops[1].dependOpsId[0] != 0) return 3;\n'
                f'  if (tg1.nodes.size() != {expected_add_nodes}u || tg1.edges.empty()) return 4;\n'
                '  if (g1.ops[0].outputs.size() != 1 || g1.ops[0].inputs.size() != 2) return 5;\n'
                '  triton_dist::OpGraph gm; triton_dist::TileGraph tgm;\n'
                '  if (!triton_dist::load_opgraph_from_file(argv[3], gm, &err)) { std::cerr << err << "\\n"; return 6; }\n'
                '  if (!triton_dist::load_tilegraph_from_file(argv[4], tgm, &err)) { std::cerr << err << "\\n"; return 7; }\n'
                f'  const uint32_t prod={prod_id}, up={up_id}, down={down_id}, numE={pay_moe.num_experts};\n'
                '  const auto& upOp = gm.ops[up]; const auto& downOp = gm.ops[down]; const auto& initOp = gm.ops[prod];\n'
                '  auto in_idx = [](const triton_dist::OpNode& op, int tid) -> int {\n'
                '    for (size_t i = 0; i < op.inputs.size(); ++i) if (op.inputs[i] == tid) return int(i);\n'
                '    return -1;\n'
                '  };\n'
                '  auto desc_of = [&](int tid) -> const triton_dist::TensorDesc& {\n'
                '    for (const auto& t : gm.tensors) if (t.id == tid) return t.desc;\n'
                '    throw std::runtime_error("missing tensor");\n'
                '  };\n'
                '  bool foundSort = false; int cTid = -1, aTid = -1;\n'
                '  for (uint32_t op = 0; op < prod; ++op) {\n'
                '    for (int f : gm.ops[op].outputs) for (int s : gm.ops[op].outputs) {\n'
                '      if (f == s || in_idx(upOp, f) < 0 || in_idx(upOp, s) < 0) continue;\n'
                '      const auto& df = desc_of(f); const auto& ds = desc_of(s);\n'
                '      if (df.dtype == triton_dist::DType::I64 && df.shape.size() == 1 && df.shape[0] == int64_t(numE) &&\n'
                '          ds.dtype == triton_dist::DType::I32 && ds.shape.size() == 1 && ds.shape[0] >= int64_t(numE) + 1) {\n'
                '        foundSort = true; cTid = f; aTid = s;\n'
                '      }\n'
                '    }\n'
                '  }\n'
                '  if (!foundSort || in_idx(downOp, cTid) < 0 || in_idx(downOp, aTid) < 0) return 8;\n'
                '  size_t initFan = 0; for (int o : initOp.outputs) if (in_idx(upOp, o) >= 0) ++initFan;\n'
                '  if (initFan < 2) return 9;\n'
                '  bool hasW = false;\n'
                '  for (int t : upOp.inputs) { const auto& d = desc_of(t); if (d.shape.size() >= 2 && d.shape[0] == int64_t(numE)) hasW = true; }\n'
                '  if (!hasW) return 10;\n'
                '  std::cout << "CPP_OPGRAPH_TILEGRAPH_SKIP_OK nodes=" << tg1.nodes.size() << " moe_nodes=" << tgm.nodes.size() << "\\n";\n'
                '  return 0;\n'
                '}\n',
                encoding="utf-8",
            )
            comp = subprocess.run(
                ["g++", "-std=c++17", f"-I{inc_dir}", str(cpp_file), "-o", str(bin_file)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(comp.returncode, 0, f"g++ failed: {comp.stderr}")
            run = subprocess.run(
                [str(bin_file), str(og_add), str(tg_add), str(og_moe), str(tg_moe)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(run.returncode, 0, f"C++ OpGraph/TileGraph/Skip check failed (rc={run.returncode}): {run.stderr}")
            self.assertIn("CPP_OPGRAPH_TILEGRAPH_SKIP_OK", run.stdout)

            # 4. Shared CompiledImage + per-instance isolation + zero post-freeze compile + in-place update_external_addrs + close cleanup!
            compile_calls = []

            class _FakeCompiledNpubin:
                def __init__(self, path: Path):
                    self.metadata_group = {"kernel.npubin": str(path)}

            def _fake_compile(ast_src, target, opts):
                self.assertEqual(ast_src.signature, {"ctxData": "i64"})
                self.assertEqual(target.backend, "npu-mega-target")
                out_npubin = Path(tmp) / f"compiled_{len(compile_calls)}.npubin"
                out_npubin.write_bytes(b"\x7fELF\x02\x01" + b"\x00" * 58)
                compile_calls.append((ast_src.signature, target.backend, dict(opts), str(out_npubin)))
                return _FakeCompiledNpubin(out_npubin)

            built_sessions = []
            closed_sessions = []
            updated_addrs_calls = []

            class _FakeDriverSession:
                def __init__(self, kw):
                    self.kw = kw
                    self.runs = []

                def run(self, stream_id, profile_metadata=None):
                    self.runs.append(stream_id)
                    if isinstance(profile_metadata, dict):
                        profile_metadata.update({"platform": "A5", "ops": [{"id": 0, "type": "add"}, {"id": 1, "type": "add"}]})

                def update_external_addrs(self, updates, owners):
                    updated_addrs_calls.append((dict(updates), dict(owners)))

                def runtime_report(self):
                    return {"device_id": 0, "aic_context": 0x1234, "aic_stream": 7}

                def close(self):
                    closed_sessions.append(self)

            class _FakeLauncher:
                def build(self, **kw):
                    assert kw["callback_path"] == "libdefault_callback.so"
                    assert kw["object_path"].endswith(".npubin")
                    assert Path(kw["graph_path"]).read_bytes().startswith(b"OPGRAPH\x00")
                    assert Path(kw["tilegraph_path"]).read_bytes().startswith(b"TILEGRPH")
                    s = _FakeDriverSession(kw)
                    built_sessions.append(s)
                    return s

            img.callable_handle.prepare_native_binary(arch="Ascend950DT", compile_fn=_fake_compile)
            self.assertEqual(len(compile_calls), 1)
            state_a = {"instance_id": 101, "generation": 1, "frozen": False}
            state_b = {"instance_id": 202, "generation": 1, "frozen": False}
            prep_b = ex.lower(plan.launch_spec, bufs_b, compiled_image=img)
            pay_b = build_native_launch_payload(prep_b, plan.launch_spec, bindings=bufs_b)
            pay_a_own = build_native_launch_payload(prep_a, plan.launch_spec, bindings=bufs_a)

            img.callable_handle.prepare_instance(pay_a_own, 7, instance_state=state_a, launcher_factory=_FakeLauncher, compile_fn=_fake_compile)
            img.callable_handle.prepare_instance(pay_b, 7, instance_state=state_b, launcher_factory=_FakeLauncher, compile_fn=_fake_compile)
            state_a["frozen"] = True
            state_b["frozen"] = True

            h_a, rec_a = img.callable_handle(pay_a_own, 7, instance_state=state_a, launcher_factory=_FakeLauncher, compile_fn=_fake_compile)
            h_b, rec_b = img.callable_handle(pay_b, 7, instance_state=state_b, launcher_factory=_FakeLauncher, compile_fn=_fake_compile)
            self.assertEqual(len(compile_calls), 1)
            self.assertEqual(len(built_sessions), 2)
            self.assertIsNot(state_a["native_session"], state_b["native_session"])
            self.assertEqual(rec_a["profile_metadata"]["platform"], "A5")
            self.assertFalse(h_a.is_complete)
            h_a.mark_complete()
            h_b.mark_complete()
            # Rebind Instance A (generation 1 -> 2): uses in-place update_external_addrs(), ZERO session rebuild/close!
            graph_path_a1 = state_a["graph_path"]
            tile_path_a1 = state_a["tilegraph_path"]
            state_a["generation"] = 2
            img.callable_handle(pay_b, 7, instance_state=state_a, launcher_factory=_FakeLauncher, compile_fn=_fake_compile)
            self.assertEqual(len(compile_calls), 1)
            self.assertEqual(len(built_sessions), 2)
            self.assertEqual(len(closed_sessions), 0)
            self.assertEqual(len(updated_addrs_calls), 1)
            self.assertEqual(state_a["graph_path"], graph_path_a1)

            # 5. Verify DeviceBackendExecutor caches arena per instance, forwards frozen, and unlinks graph files on RuntimeInstance.close()!
            seen_arenas = []
            ex_life = DeviceBackendExecutor(
                arena_allocator=make_torch_arena_allocator("cpu"),
                launch_hook=lambda p, sid: seen_arenas.append(id(p.arena_layout)) or None,
            )
            inst = RuntimeInstance(plan.launch_spec, bufs_a, executor=ex_life, compiled_image=img)
            inst.freeze()
            inst.submit(stream_id=0)
            inst.submit(stream_id=0)
            self.assertEqual(seen_arenas[0], seen_arenas[1])
            self.assertTrue(ex_life._instance_states[id(inst)]["frozen"])
            ex_life._instance_states[id(inst)]["graph_path"] = graph_path_a1
            ex_life._instance_states[id(inst)]["tilegraph_path"] = tile_path_a1
            self.assertTrue(Path(graph_path_a1).is_file())
            self.assertTrue(Path(tile_path_a1).is_file())
            inst.close()
            self.assertNotIn(id(inst), ex_life._instance_states)
            self.assertFalse(Path(graph_path_a1).exists())
            self.assertFalse(Path(tile_path_a1).exists())

    def test_q5r4_3_shmem_strict_protocol_no_legacy_bridge_and_deployed_aclshmem_api(self):
        """Q5R4-3: Allocator forbids legacy ShmemHeap bridge, enforces verify_protocols() formally, and matches deployed aclshmem InitAttr/MTE/device_id API."""
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            SymmetricShmemArena,
            make_torch_arena_allocator,
        )

        target = TargetSpec.ascend_950()
        g_ar = GraphBuilder(entry="ar_proto")
        ax = g_ar.input("x", (16, 1024), DType.BF16)
        (ay,) = g_ar.op("all_reduce", (ax,), (("y", (16, 1024), DType.BF16),), attrs={"world_size": 8, "rank": 0})
        g_ar.output("y", ay)
        plan_ar = compile_program(g_ar.finish(), CompileRequest(target=target))

        # 1. Duck-typed legacy ShmemHeap bridge is FORBIDDEN (raises TypeError).
        class _LegacyShmemHeapDuck:
            base = 0x1000000
            size = 64 * 1024 * 1024
            _initialized = True

        with self.assertRaisesRegex(TypeError, "legacy ShmemHeap bridges forbidden"):
            make_torch_arena_allocator("cpu", shmem_heap=_LegacyShmemHeapDuck())(plan_ar.launch_spec)

        # 2. Formal allocator bind automatically calls verify_protocols() and rejects conflicting overlapping flag protocol!
        arena = SymmetricShmemArena(torch.zeros((32 * 1024 * 1024,), dtype=torch.uint8), rank=0, world_size=8, initialized=True)
        arena.verify_protocols(((0, 1024, ("conflicting_v2", "aicpu", 1024)),))
        with self.assertRaisesRegex(ValueError, "incompatible SHMEM flag protocol"):
            make_torch_arena_allocator("cpu", shmem_heap=arena)(plan_ar.launch_spec)

        # 3. Deployed aclshmem InitAttr/MTE/device_id binding verification on Host (zero NPU probe).
        calls = {}

        class _FakeOptAttr:
            data_op_engine_type = None

        class _FakeInitAttr:
            def __init__(self):
                self.my_rank = -1
                self.n_ranks = -1
                self.local_mem_size = 0
                self.ip_port = ""
                self.option_attr = _FakeOptAttr()

        class _FakeOpEngineType:
            MTE = "MTE_ENUM"

        class _FakeAsh:
            InitAttr = _FakeInitAttr
            OpEngineType = _FakeOpEngineType

            @staticmethod
            def set_conf_store_tls(enabled, cfg):
                calls["tls"] = (enabled, cfg)
                return 0

            @staticmethod
            def aclshmem_init(attr):
                calls["init"] = (attr.my_rank, attr.n_ranks, attr.local_mem_size, attr.ip_port, attr.option_attr.data_op_engine_type)
                return 0

            @staticmethod
            def aclshmem_create_tensor(shape, *, dtype, device_id):
                calls["create"] = (list(shape), dtype, device_id)
                return torch.empty(shape, dtype=dtype)

            @staticmethod
            def aclshmem_free_tensor(t):
                calls["freed"] = True

            @staticmethod
            def aclshmem_finalize():
                calls["finalized"] = True

        created = SymmetricShmemArena.create_aclshmem(
            rank=2, world_size=8, device="npu:3", heap_bytes=4096, endpoint="tcp://127.0.0.1:29555", ash_module=_FakeAsh
        )
        self.assertTrue(created.is_initialized)
        self.assertEqual(calls["tls"], (False, ""))
        self.assertEqual(calls["init"], (2, 8, 4096, "tcp://127.0.0.1:29555", "MTE_ENUM"))
        self.assertEqual(calls["create"], ([4096], torch.uint8, 3))
        created.close()
        self.assertTrue(calls["freed"])
        self.assertTrue(calls["finalized"])

    def test_q5r4_4_golden_precompile_freeze_mtp_capture_boundaries_replay(self):
        """Q5R4-4: Real Golden _precompile_td_dispatches -> freeze -> frozen MTP capture_boundaries replay succeeds with zero recompiles."""
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import (
            ForwardBatchInfo,
            ModelArgsGLM5,
            build_glm52_mtp_fused_extend_program,
        )

        models_dir = str(Path(__file__).resolve().parents[1] / "models")
        added = models_dir not in sys.path
        if added:
            sys.path.insert(0, models_dir)
        try:
            golden = load_module_from_path("golden_precompile_r4", Path(models_dir) / "test_glm5_2_golden_pipeline.py")
        finally:
            if added and models_dir in sys.path:
                sys.path.remove(models_dir)

        target = TargetSpec.ascend_950()
        cfg = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=1, first_k_dense_replace=2,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, max_position_embeddings=2048,
            num_nextn_predict_layers=1,
        )
        dt_map = {
            DType.BF16: torch.bfloat16, DType.FP16: torch.float16, DType.FP32: torch.float32,
            DType.INT32: torch.int32, DType.INT64: torch.int64, DType.INT8: torch.int8,
            DType.UINT8: torch.uint8, DType.FP8_E4M3: torch.float8_e4m3fn, DType.FP8_E8M0: torch.uint8,
        }

        def _alloc(prog):
            out = {}
            for wname, wspec in prog.weights.items():
                if wspec.weight_layout in ("mla_kc", "mla_vc"):
                    base = wname.rsplit(".", 1)[0] + ".kv_b_proj.weight"
                    out.setdefault(
                        base,
                        torch.zeros((cfg.local_num_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank), dtype=torch.bfloat16),
                    )
                else:
                    out[wname] = torch.zeros(wspec.type.concrete_shape(), dtype=dt_map[wspec.type.dtype])
            return out

        t_prog = build_glm52_target_program(cfg, tokens=5, num_blocks=16, index_rope_table_len=2048)
        m_prog = build_glm52_mtp_fused_extend_program(cfg, num_spec_steps=2, num_blocks=16, index_rope_table_len=2048)
        rt = Glm52TargetRuntime(cfg, target=target, launch_hook=lambda img, sid: None)
        rt._weights = _alloc(t_prog)
        rt.mtp_load_weights(_alloc(m_prog), model_args=ModelArgsGLM5(num_hidden_layers=1, num_nextn_predict_layers=1, hidden_size=1024))

        rope = {
            "sin": torch.zeros((2048, 64), dtype=torch.bfloat16),
            "cos": torch.zeros((2048, 64), dtype=torch.bfloat16),
            "index_rope": torch.zeros((2048, 64), dtype=torch.bfloat16),
        }
        t_info = ForwardBatchInfo(
            batch_size=1, num_blocks=16,
            q_seq_len=torch.tensor([5], dtype=torch.int32),
            kv_seq_len=torch.tensor([5], dtype=torch.int32),
            block_tables=torch.zeros((1, 16), dtype=torch.int32),
            slot_mapping=torch.arange(5, dtype=torch.int64),
            k_cache=[torch.zeros((16, 128, 1, 656), dtype=torch.float8_e4m3fn)],
            v_cache=[],
            index_k_buffer=[torch.zeros((16 * 128, 128), dtype=torch.float8_e4m3fn)],
            index_k_scale_buffer=[torch.zeros((16 * 128, 1), dtype=torch.float32)],
            mla_sin_cache=torch.zeros((5, 64), dtype=torch.bfloat16),
            mla_cos_cache=torch.zeros((5, 64), dtype=torch.bfloat16),
            index_cos_sin_cache=rope["index_rope"],
        )
        m_info = ForwardBatchInfo(
            batch_size=1, num_blocks=16,
            q_seq_len=torch.tensor([5], dtype=torch.int32),
            kv_seq_len=torch.tensor([5], dtype=torch.int32),
            block_tables=torch.zeros((1, 16), dtype=torch.int32),
            slot_mapping=torch.arange(5, dtype=torch.int64),
            k_cache=[None, torch.zeros((16, 128, 1, 656), dtype=torch.float8_e4m3fn)],
            v_cache=[],
            index_k_buffer=[None, torch.zeros((16 * 128, 128), dtype=torch.float8_e4m3fn)],
            index_k_scale_buffer=[None, torch.zeros((16 * 128, 1), dtype=torch.float32)],
            mla_sin_cache=torch.zeros((5, 64), dtype=torch.bfloat16),
            mla_cos_cache=torch.zeros((5, 64), dtype=torch.bfloat16),
            index_cos_sin_cache=rope["index_rope"],
        )
        ids = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32)
        pos = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64)
        conditions = {"tokens": [1, 2, 3, 4, 5], "decode_steps": 0, "mtp_steps": 2, "mtp_fused_extend": True, "scope": "boundaries"}
        with tempfile.TemporaryDirectory() as tmp:
            hist = golden._LaunchHistory("td", 0, Path(tmp))
            replay = golden._ReplayInputs()
            mtp_replay = golden._ReplayInputs()
            golden._precompile_td_dispatches(
                rt, conditions, None, 0, ids, pos, t_info, m_info, rope, "cpu", replay, mtp_replay, hist
            )
            prepared_names = {k[0] for k in rt.session.prepared_keys}
            self.assertTrue(any("_cb1" in n and "hidden_only" in n for n in prepared_names))
            self.assertTrue(any("_cb1" in n and "fused_extend" in n for n in prepared_names))

            # Freeze and replay BOTH prefix and fused_extend with capture_boundaries=True -> ZERO DispatchNotPreparedError!
            rt.freeze()
            req = golden._fused_mtp_request(ids, pos, torch.zeros((5, 1024), dtype=torch.bfloat16), None, 2)
            golden._prepare_fused_mtp_prefix(
                rt, m_info, rope, "cpu", req, mtp_replay, rt.clear_mtp_graph_cache,
                prepare_only=False, capture_boundaries=True,
            )
            seed_b = golden._mtp_attention_boundaries("td", rt.last_prepared_image)
            self.assertEqual(len(seed_b), 6)

            opts = golden._prepare_fused_mtp_inputs(req, m_info, rope, "cpu", 2, mtp_replay, rt.clear_mtp_graph_cache)
            opts["return_step_logits"] = True
            opts["capture_boundaries"] = True
            rt.forward_mtp_fused_extend(**opts)
            fe_b = golden._mtp_attention_boundaries("td", rt.last_prepared_image)
            self.assertEqual(len(fe_b), 12)
            rt.close()

            # Also verify split MTP (mtp_phase + mtp_sequence) precompile -> freeze -> frozen capture replay!
            rt_s = Glm52TargetRuntime(cfg, target=target, launch_hook=lambda img, sid: None)
            rt_s._weights = _alloc(t_prog)
            rt_s.mtp_load_weights(_alloc(m_prog), model_args=ModelArgsGLM5(num_hidden_layers=1, num_nextn_predict_layers=1, hidden_size=1024))
            ref_dir = Path(tmp) / "ref_split" / "rank_0"
            ref_dir.mkdir(parents=True, exist_ok=True)
            split_fixture = {
                "prefill_ids": torch.tensor([1, 2], dtype=torch.int32),
                "prefill_positions": torch.tensor([0, 1], dtype=torch.int32),
                "prefill_hidden": torch.zeros((2, 1024), dtype=torch.bfloat16),
                "input_ids": torch.tensor([3], dtype=torch.int32),
                "positions": torch.tensor([2], dtype=torch.int32),
                "previous_hidden_states": torch.zeros((1, 1024), dtype=torch.bfloat16),
            }
            torch.save(split_fixture, ref_dir / "mtp_request.pt")
            cond_split = {"tokens": [1, 2], "decode_steps": 0, "mtp_steps": 2, "mtp_fused_extend": False, "scope": "boundaries"}
            hist_s = golden._LaunchHistory("td", 0, Path(tmp))
            rep_s = golden._ReplayInputs()
            mtp_rep_s = golden._ReplayInputs()
            ids_s = torch.tensor([1, 2], dtype=torch.int32)
            pos_s = torch.tensor([0, 1], dtype=torch.int64)
            t_info_s = golden._step_info(t_info, rope, pos_s, "cpu")
            golden._precompile_td_dispatches(
                rt_s, cond_split, ref_dir.parent, 0, ids_s, pos_s, t_info_s, m_info, rope, "cpu", rep_s, mtp_rep_s, hist_s
            )
            rt_s.freeze()
            # Replay split phase with capture_boundaries=True (matching _run_mtp_round's phase_forward)!
            p_info_s = golden._step_info(m_info, rope, split_fixture["prefill_positions"], "cpu")
            f_ids, f_pos, f_hid, (f_info,) = mtp_rep_s.prepare_mtp(
                split_fixture["prefill_ids"], split_fixture["prefill_positions"], split_fixture["prefill_hidden"], (p_info_s,), 1,
                invalidate=rt_s.clear_mtp_graph_cache,
            )
            rt_s.forward_mtp_phase("mtp_prefill", f_info, f_ids, f_pos, f_hid, capture_boundaries=True)
            self.assertEqual(len(golden._mtp_attention_boundaries("td", rt_s.last_prepared_image)), 6)
            rt_s.close()

    def test_q5r4_5_target_profile_observer_end_to_end_zero_legacy_and_no_fallback(self):
        """Q5R4-5: Target ProfileObserver.__enter__->prepare_capture->submit(metadata)->_complete->launch_summary has zero legacy closure and no variant-guessing fallback."""
        import json

        observers = load_module_from_path(
            "observers_r4",
            Path(__file__).resolve().parents[1] / "models" / "glm5_2_pipeline_observers.py",
        )
        benchmark = load_module_from_path(
            "glm52_benchmark_r4",
            REPO_PYTHON.parent / "tools" / "glm52_benchmark" / "glm52_benchmark.py",
        )
        # 1. Subprocess verifies PipelineAPI.profile_observer(...) + __enter__() loads ZERO legacy modules.
        models_dir = Path(__file__).resolve().parents[1] / "models"
        golden_path = models_dir / "test_glm5_2_golden_pipeline.py"
        with tempfile.TemporaryDirectory() as tmp:
            env = _clean_subprocess_env()
            mdir = Path(tmp) / "m"
            proc = subprocess.run(
                [
                    sys.executable, "-B", "-c",
                    f"import importlib.util, sys; from unittest.mock import patch; "
                    f"sys.path.insert(0, {str(models_dir)!r}); "
                    f"spec = importlib.util.spec_from_file_location('golden_sub_r4', {str(golden_path)!r}); "
                    f"mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
                    f"obs_mod = mod._observers(); "
                    f"p = patch.object(obs_mod.ctypes, 'CDLL'); p.start(); "
                    f"obs = mod.PipelineAPI.profile_observer({str(mdir)!r}, 'td', 0, 1000.0, workload=(16, 0, 0)); "
                    f"obs.__enter__(); obs.captured.add(('prefill', 0)); obs.__exit__(None, None, None); p.stop(); "
                    "bad = [k for k in sys.modules if any(x in k for x in ('runtime_adapters', 'model_builder', 'op_builders', 'models_blade.engine', 'models_blade.exports', 'torch_npu'))]; "
                    "assert not bad, bad",
                ],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, f"target ProfileObserver loaded legacy modules: {proc.stderr}")

        # 2. Full target lifecycle: submit publishes profile_metadata -> _complete -> save -> launch_summary!
        target = TargetSpec.ascend_950()
        g = GraphBuilder(entry="prof_e2e")
        x = g.input("x", (16, 256), DType.BF16)
        y = g.input("y", (16, 256), DType.BF16)
        o = g.add(x, y, name="o")
        g.output("o", o)
        prog = g.finish()
        native_meta = dict(
            platform="A5", device_id=0, benchmark_profile=True, kernel_type=2,
            vector_companions=2, ops=[dict(id=0, type="add")],
        )

        def _exec_with_meta(spec, bindings, stream_id, compiled_image=None):
            return {
                "device_id": 0,
                "aic_context": 1,
                "aic_stream": int(stream_id),
                "profile_metadata": native_meta,
            }

        sess = Session(executor=_exec_with_meta)
        sess.register_program(prog)
        tx, ty, to = torch.zeros((16, 256), dtype=torch.bfloat16), torch.zeros((16, 256), dtype=torch.bfloat16), torch.empty((16, 256), dtype=torch.bfloat16)
        prep = sess.prepare(
            prog.entry,
            CompileRequest(target=target, execution_backend="aicpu", op_providers={"*": "td"}, core_group_budget=1),
            {
                "x": (int(tx.data_ptr()), tx.numel() * 2, tx),
                "y": (int(ty.data_ptr()), ty.numel() * 2, ty),
                "o": (int(to.data_ptr()), to.numel() * 2, to),
            },
        )
        inst = prep.instance
        context = bytearray(48)
        struct.pack_into("<QIi", context, 8, 4096, 0, 0)
        struct.pack_into("<5H", context, 32, 1, 1, 1, 2, 0)
        payload = struct.pack("<hhiqq40x", 0, 0, 0, 100, 260)
        memory = {
            (1, 48): context,
            (4096, 16): struct.pack("<qq", 1, 1),
            (4096 + 64, 64): payload,
            (4096 + observers.METRICS_BYTES, 16): struct.pack("<qq", 0, 1),
            (4096 + 2 * observers.METRICS_BYTES, 16): struct.pack("<qq", 0, 1),
        }

        class _FakeTorchDist:
            class distributed:
                @staticmethod
                def get_world_size():
                    return 1

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(observers.ctypes, "CDLL"):
            mdir = Path(tmp) / "metrics_e2e"
            obs = observers.ProfileObserver(mdir, "td", 0, 1000.0, (16, 0, 0), target_mode=True)
            obs.copy = lambda addr, sz: memory[(addr, sz)]
            with obs:
                obs.prepare_capture(_FakeTorchDist, phase="prefill", step=0)
                sess.run(prog.entry, stream_id=0)
                obs.target_complete(step=0, rows=16, builder=inst)
            doc = json.loads((mdir / "prefill.json").read_text(encoding="utf-8"))
            summary = benchmark.launch_summary(doc, phase="prefill", step=0, workload=(16, 0, 0))
            self.assertGreater(summary["network_span_us"], 0.0)

            # 3. Missing labels MUST fail loudly (variant-guessing fallback removed!).
            obs2 = observers.ProfileObserver(Path(tmp) / "metrics_nolbl", "td", 0, 1000.0, (16, 0, 0), target_mode=True)
            obs2.copy = lambda addr, sz: memory[(addr, sz)]
            obs2.builder = object()
            with self.assertRaisesRegex(RuntimeError, "missing operator capture labels"):
                obs2.save(native_meta, dict(aic_context=1, device_id=0, op_len=1, block_dim=1), phase="prefill", step=0, token_count=16)
        sess.close()

    def test_q5r4_6_exported_content_digest_concurrent_cache_dedup_and_glm_weight_swap(self):
        """Q5R4-6: Exported library content changes invalidate cache; same-key concurrent compiles deduplicate to 1; GLM bucket supports W1->W2 swap."""
        import threading
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            CompiledImageCache,
            dispatch_image_key,
            generate_backend_kernel_source,
        )

        target = TargetSpec.ascend_950()
        g = GraphBuilder(entry="exp_digest")
        x = g.input("x", (16, 256), DType.BF16)
        y = g.input("y", (16, 256), DType.BF16)
        o = g.add(x, y, name="o")
        g.output("o", o)
        prog = g.finish()

        with tempfile.TemporaryDirectory() as tmp:
            lib_file = Path(tmp) / "libadd.o"
            lib_file.write_bytes(b"\x7fELF\x02\x01" + b"\x00" * 10 + b"\x01\x00\x29\x10" + b"\x11" * 44)
            p1 = compile_program(prog, CompileRequest(target=target, exported_libraries={"add": str(lib_file)}))
            k1 = dispatch_image_key(p1.launch_spec, generate_backend_kernel_source(p1.launch_spec), toolchain_identity="v1")

            # Mutate file contents at the EXACT SAME path -> build_identity AND dispatch_image_key MUST change!
            lib_file.write_bytes(b"\x7fELF\x02\x01" + b"\x00" * 10 + b"\x01\x00\x29\x10" + b"\x22" * 44)
            p2 = compile_program(prog, CompileRequest(target=target, exported_libraries={"add": str(lib_file)}))
            k2 = dispatch_image_key(p2.launch_spec, generate_backend_kernel_source(p2.launch_spec), toolchain_identity="v1")
            self.assertNotEqual(k1, k2)
            self.assertNotEqual(next(iter(p1.artifacts.values())).build_identity, next(iter(p2.artifacts.values())).build_identity)

            # 6 concurrent threads hitting same cold key compile ONCE; second distinct key caches independently!
            cache = CompiledImageCache(Path(tmp) / "cache")
            calls = []
            barrier = threading.Barrier(6)

            def _slow_compile(tag):
                calls.append(tag)
                return f"img_{tag}"

            results = [None] * 6

            def _worker(i):
                barrier.wait()
                results[i], _ = cache.get_or_compile(k1, lambda: _slow_compile("k1"))

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(calls, ["k1"])
            self.assertEqual(results, ["img_k1"] * 6)
            v2, hit2 = cache.get_or_compile(k2, lambda: _slow_compile("k2"))
            self.assertFalse(hit2)
            self.assertEqual(v2, "img_k2")
            v2_hit, hit2_again = cache.get_or_compile(k2, lambda: _slow_compile("never"))
            self.assertTrue(hit2_again)
            self.assertEqual(v2_hit, "img_k2")

        # GLM bucket weight swap (W1 -> W2) updates weight slot pointer without recompiling,
        # and clear_target_graph_cache() evicts ONLY target while preserving MTP!
        cfg = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=1, first_k_dense_replace=2,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, max_position_embeddings=2048,
        )
        seen_w_ptrs = []
        rt = Glm52TargetRuntime(cfg, target=target, launch_hook=lambda img, sid: seen_w_ptrs.append(dict(img.slot_pointers)) or None)
        b = Glm52BucketSpec(tokens=2, num_blocks=16, index_rope_table_len=2048)
        p_t = build_glm52_target_program(cfg, tokens=2, num_blocks=16, index_rope_table_len=2048, entry=b.entry_name)
        plan_t = compile_program(p_t, CompileRequest(target=target))
        io_b, w1 = _make_dummy_buffers_with_derivers(plan_t, cfg, base_addr=0x100000)
        _, w2 = _make_dummy_buffers_with_derivers(plan_t, cfg, base_addr=0x9000000)
        e1 = rt.prepare_bucket(b, io_b, weight_buffers=w1)
        rt.forward(b.entry_name)
        e2 = rt.prepare_bucket(b, io_b, weight_buffers=w2)
        self.assertIs(e1.instance, e2.instance)
        rt.forward(b.entry_name)
        lm_sid = plan_t.memory.value_to_slot_id[p_t.weights["lm_head.weight"].value_id]
        self.assertNotEqual(seen_w_ptrs[0][lm_sid], seen_w_ptrs[1][lm_sid])
        rt.clear_target_graph_cache()
        self.assertEqual(list(rt.session.prepared_keys), [])
        rt.close()

    def test_q5r5_1_native_compile_registration_i64_abi_options_npubin_and_dual_backend_freeze(self):
        """Q5R5-1: Clean-process npu-mega registration, AICPU ctxData i64 byte-offset ABI, merged options, .npubin artifact, and dual-backend prepare/freeze."""
        import subprocess
        import sys
        import tempfile
        import torch
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            AsyncCompletionHandle,
            BufferBinding,
            DeviceBackendExecutor,
            DispatchNotPreparedError,
            build_compile_ast_source,
            build_native_launch_payload,
            collect_compile_options,
            compile_launch_spec_image,
            generate_backend_kernel_source,
            make_torch_arena_allocator,
        )
        from triton_dist.mega_kernel_ascend.models_blade.serving import Session

        # 1. Clean subprocess: registering npu-mega does NOT import legacy models_blade/__init__.py or model_builder!
        env = _clean_subprocess_env()
        probe = (
            "import sys; "
            "from triton_dist.mega_kernel_ascend.models_blade.runtime.native_backend import "
            "ensure_mega_backend_registered, MEGA_BACKEND, mega_target; "
            "reg = ensure_mega_backend_registered(); "
            "t = mega_target(arch='Ascend950DT'); "
            "from triton.backends import backends; "
            "assert t.backend == MEGA_BACKEND; "
            "assert 'triton_dist.mega_kernel_ascend.models_blade.model_builder' not in sys.modules; "
            "print(f'CLEAN_REG={reg} IN_BACKENDS={MEGA_BACKEND in backends} TARGET={t.backend}:{t.arch}')"
        )
        proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"clean registration failed: {proc.stderr}")
        self.assertIn("TARGET=npu-mega-target:Ascend950DT", proc.stdout)
        # Verify disjoint registration even when legacy models_blade.compiler registers 'npu-mega' first!
        probe_order = (
            "from triton.backends import backends; "
            "from triton_dist.mega_kernel_ascend.models_blade.runtime.native_backend import "
            "ensure_mega_backend_registered, MEGA_BACKEND; "
            "backends['npu-mega'] = 'LEGACY_SENTINEL'; "
            "reg = ensure_mega_backend_registered(); "
            "assert MEGA_BACKEND == 'npu-mega-target' and MEGA_BACKEND != 'npu-mega'; "
            "assert backends['npu-mega'] == 'LEGACY_SENTINEL'; "
            "assert (not reg) or backends[MEGA_BACKEND].compiler.__name__ == 'TargetMegaKernelBackend'; "
            "print('DISJOINT_REG_OK')"
        )
        proc2 = subprocess.run([sys.executable, "-c", probe_order], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(proc2.returncode, 0, f"disjoint registration failed: {proc2.stderr}")
        self.assertIn("DISJOINT_REG_OK", proc2.stdout)

        # 2. Build a real 2-op graph with explicit operator compiler_options (e.g. matmul_rope / add) on BOTH backends.
        target = TargetSpec.ascend_950()
        g = GraphBuilder(entry="r5_dual_compile")
        x = g.input("x", (16, 128), DType.BF16)
        w = g.input("w", (16, 128), DType.BF16)
        y = g.add(x, w, name="y")
        g.output("y", y)
        prog = g.finish()

        with tempfile.TemporaryDirectory() as td:
            for backend in ("aicpu", "decentralized"):
                plan = compile_program(prog, CompileRequest(target=target, execution_backend=backend))
                src = generate_backend_kernel_source(plan.launch_spec)
                img = compile_launch_spec_image(plan.launch_spec, src, cache_root=Path(td) / backend)
                ns = img.callable_handle.load_worker_module(arch="Ascend950DT")
                ast_src, opts = build_compile_ast_source(plan.launch_spec, ns[img.entry_symbol])
                if backend == "aicpu":
                    # Exact i64 byte-address ABI (never *i64 which would scale byte offsets by 8x!).
                    self.assertEqual(ast_src.signature, {"ctxData": "i64"})
                    self.assertNotIn("*i64", ast_src.signature.values())
                    # Verify non-zero byte offset arithmetic in generated source: ctxData + offset (1-byte unit).
                    self.assertIn("ios = ctxData + ring.args_offset()", src)
                    self.assertIn("args = (ctxData + ring.tiling_offset()).to(tl.uint64)", src)
                    base_addr = 0x10000000
                    args_off, tiling_off = 13, 29
                    self.assertEqual(base_addr + args_off, 0x1000000D)
                    self.assertEqual(base_addr + tiling_off, 0x1000001D)
                else:
                    self.assertIn("worker_queue_offsets_ptr", ast_src.signature)
                    self.assertEqual(ast_src.signature["completion_addr"], "i64")
                    arg_names = ast_src.fn.arg_names
                    self.assertEqual(ast_src.constants[(arg_names.index("SLOT_STRIDE"),)], 16)
                    self.assertEqual(ast_src.constants[(arg_names.index("ENABLE_TASK_PRELOAD"),)], True)
                self.assertEqual(opts, collect_compile_options(plan.launch_spec))

            # 3. Verify BOTH AICPU and decentralized prepare_native_binary() + freeze() enforce ZERO post-freeze compiles.
            for backend in ("aicpu", "decentralized"):
                compile_records = []
                launch_streams = []

                class _FakeCompiledDec:
                    def launch_async(self, grid, stream_id, *runtime_args):
                        launch_streams.append((grid, stream_id, len(runtime_args)))
                        h = AsyncCompletionHandle()
                        h.mark_complete()
                        return h

                class _FakeCompiledAicpu:
                    def __init__(self, p: Path):
                        self.metadata_group = {"mk_worker.npubin": str(p)}

                def _compile_cb(ast_src, tgt, c_opts, _b=backend):
                    compile_records.append((_b, dict(ast_src.signature), dict(c_opts), tgt.backend))
                    if _b == "aicpu":
                        p = Path(td) / f"{_b}_{len(compile_records)}.npubin"
                        p.write_bytes(b"\x7fELF" + b"\x00" * 60)
                        return _FakeCompiledAicpu(p)
                    return _FakeCompiledDec()

                class _FakeSess:
                    def run(self, sid, meta=None):
                        launch_streams.append((("aicpu",), sid, 0))
                        h = AsyncCompletionHandle()
                        h.mark_complete()
                        return h

                    def runtime_report(self):
                        return {"device_id": 0, "aic_context": 0xBEEF, "aic_stream": 11}

                    def close(self):
                        pass

                class _FakeLauncher:
                    def build(self, **kw):
                        assert kw["object_path"].endswith(".npubin")
                        return _FakeSess()

                ex = DeviceBackendExecutor(
                    arena_allocator=make_torch_arena_allocator("cpu"),
                    launcher_factory=_FakeLauncher if backend == "aicpu" else None,
                    compile_fn=_compile_cb,
                )
                sess = Session(
                    executor=ex,
                    image_compiler=lambda ls, s, _td=td, _b=backend: compile_launch_spec_image(
                        ls, s, cache_root=Path(_td) / f"sess_{_b}"
                    ),
                )
                sess.register_program(prog)
                tx = torch.ones((16, 128), dtype=torch.bfloat16)
                tw = torch.ones((16, 128), dtype=torch.bfloat16)
                ty = torch.empty((16, 128), dtype=torch.bfloat16)
                bufs = {
                    "x": (int(tx.data_ptr()), int(tx.numel() * tx.element_size()), tx),
                    "w": (int(tw.data_ptr()), int(tw.numel() * tw.element_size()), tw),
                    "y": (int(ty.data_ptr()), int(ty.numel() * ty.element_size()), ty),
                }
                sess.prepare(
                    prog.entry,
                    CompileRequest(target=target, execution_backend=backend),
                    bufs,
                )
                # Compiled ONCE during prepare() before freeze()!
                self.assertEqual(len(compile_records), 1)
                self.assertEqual(compile_records[0][3], "npu-mega-target")
                sess.freeze()
                sess.run(prog.entry, stream_id=33)
                sess.run(prog.entry, stream_id=44)
                # ZERO additional native compiles after freeze()!
                self.assertEqual(len(compile_records), 1)
                self.assertEqual(len(launch_streams), 2)
                self.assertEqual([ls[1] for ls in launch_streams], [33, 44])
                sess.close()

            # 4. Negative check: frozen decentralized launcher without prepare_native_binary() raises DispatchNotPreparedError.
            plan_d = compile_program(prog, CompileRequest(target=target, execution_backend="decentralized"))
            src_d = generate_backend_kernel_source(plan_d.launch_spec)
            img_d = compile_launch_spec_image(plan_d.launch_spec, src_d, cache_root=Path(td) / "unprep_d")
            ex_d = DeviceBackendExecutor(arena_allocator=make_torch_arena_allocator("cpu"))
            layout_d = make_torch_arena_allocator("cpu")(plan_d.launch_spec)
            tx = torch.ones((16, 128), dtype=torch.bfloat16)
            tw = torch.ones((16, 128), dtype=torch.bfloat16)
            ty = torch.empty((16, 128), dtype=torch.bfloat16)
            b_d = {
                plan_d.memory.value_to_slot_id[prog.inputs[0]]: BufferBinding(plan_d.memory.value_to_slot_id[prog.inputs[0]], int(tx.data_ptr()), tx.numel() * 2, tx),
                plan_d.memory.value_to_slot_id[prog.inputs[1]]: BufferBinding(plan_d.memory.value_to_slot_id[prog.inputs[1]], int(tw.data_ptr()), tw.numel() * 2, tw),
                plan_d.memory.value_to_slot_id[prog.outputs["y"]]: BufferBinding(plan_d.memory.value_to_slot_id[prog.outputs["y"]], int(ty.data_ptr()), ty.numel() * 2, ty),
            }
            prep_d = ex_d.lower(plan_d.launch_spec, b_d, compiled_image=img_d, arena_layout=layout_d)
            pay_d = build_native_launch_payload(prep_d, plan_d.launch_spec, bindings=b_d)
            with self.assertRaises(DispatchNotPreparedError):
                img_d.callable_handle(pay_d, 0, instance_state={"frozen": True}, compile_fn=lambda *a: None)

    def test_q5r5_2_unfused_moe_passes_real_driver_cpp_build_plan_simulated(self):
        """Q5R5-2: Real compiled driver.cpp::build_plan_simulated() (buildLaunchPlanBase + prepareInactiveExperts) passes on 1- and 2-layer unfused MoE."""
        import tempfile
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            BufferBinding,
            allocate_host_arena_layout,
            build_native_launch_payload,
            load_native_driver_module,
            lower_launch_spec,
        )

        mod = load_native_driver_module(arch="Ascend950DT", pre_dispatch=False)
        target = TargetSpec.ascend_950()
        for n_moe in (1, 2):
            cfg = Glm52Config(
                hidden_size=1024, vocab_size=2048, num_hidden_layers=n_moe, first_k_dense_replace=0,
                intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
                q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
                v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
                index_topk_freq=2, index_skip_topk_offset=1, n_routed_experts=256,
                max_position_embeddings=2048, disable_communication=True,
            )
            prog = build_glm52_target_program(cfg, tokens=8, num_blocks=16, block_size=128, use_fused_moe_ub=False)
            plan = compile_program(prog, CompileRequest(target=target, execution_backend="aicpu", memory_reuse=True))
            ls = plan.launch_spec
            self.assertEqual(len(ls.expert_skip_groups), n_moe)
            # Terminal consumer moe_finalize_routing_v2 MUST be included in dynamic_expert_skip_ops!
            for _prod, up, down in ls.expert_skip_groups:
                self.assertIn(down + 1, ls.dynamic_expert_skip_ops)
            layout = allocate_host_arena_layout(ls)
            bindings = {}
            ptr = 0x50000000
            for sid in sorted(set(ls.rebind_slots) | set(ls.weight_slots)):
                nb = ls.slot_offsets[sid][2]
                bindings[sid] = BufferBinding(slot_id=sid, data_ptr=ptr, nbytes=nb)
                ptr += max(64, ((nb + 63) // 64) * 64)
            prep = lower_launch_spec(ls, bindings, arena_layout=layout)
            payload = build_native_launch_payload(prep, ls, bindings=bindings)
            with tempfile.TemporaryDirectory() as td:
                og = Path(td) / "g.opgraph"
                tg = Path(td) / "g.tilegraph"
                og.write_bytes(payload.opgraph_bytes)
                tg.write_bytes(payload.tilegraph_bytes)
                out = mod.build_plan_simulated(
                    str(og),
                    "",
                    str(tg),
                    2,
                    "libskip_inactive_callback.so",
                    payload.num_experts,
                    payload.skip_steps,
                    payload.moe_experts_per_tile,
                    list(payload.expert_skip_groups),
                    list(payload.dynamic_expert_skip_ops),
                    2,
                )
                self.assertEqual(out["op_count"], len(prog.ops))
                self.assertEqual(out["handle_count"], len(prog.ops))
                self.assertGreater(out["serialized_cbctx_bytes"], 0)
                # Negative proof: omitting moe_finalize_routing_v2 from skip_ops MUST be rejected by real driver.cpp!
                incomplete_skip = [
                    k for (_p, u, d) in payload.expert_skip_groups for k in range(u, d + 1)
                ]
                with self.assertRaisesRegex(RuntimeError, "inactive lane consumer must skip device counter polling"):
                    mod.build_plan_simulated(
                        str(og),
                        "",
                        str(tg),
                        2,
                        "libskip_inactive_callback.so",
                        payload.num_experts,
                        payload.skip_steps,
                        payload.moe_experts_per_tile,
                        list(payload.expert_skip_groups),
                        incomplete_skip,
                        2,
                    )

    def test_q5r5_3_native_async_completion_multi_stream_and_owner_lifetime(self):
        """Q5R5-3: Native AICPU & decentralized launches return real async handles; multi-stream rebind pins old owners until event wait()."""
        import gc
        import tempfile
        import weakref
        import torch
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            AsyncCompletionHandle,
            BufferBinding,
            DeviceBackendExecutor,
            RuntimeInstance,
            compile_launch_spec_image,
            generate_backend_kernel_source,
            make_torch_arena_allocator,
        )

        target = TargetSpec.ascend_950()
        g = GraphBuilder(entry="r5_async")
        x = g.input("x", (16, 128), DType.BF16)
        w = g.input("w", (16, 128), DType.BF16)
        y = g.add(x, w, name="y")
        g.output("y", y)
        prog = g.finish()

        with tempfile.TemporaryDirectory() as td:
            for backend in ("aicpu", "decentralized"):
                plan = compile_program(prog, CompileRequest(target=target, execution_backend=backend))
                src = generate_backend_kernel_source(plan.launch_spec)
                img = compile_launch_spec_image(plan.launch_spec, src, cache_root=Path(td) / backend)
                pending_events: list[tuple[int, dict[str, bool]]] = []

                class _FakeStreamEvent:
                    def __init__(self, stream_id: int):
                        self.stream_id = stream_id
                        self.state = {"done": False}
                        pending_events.append((stream_id, self.state))

                    def query(self) -> bool:
                        return self.state["done"]

                    def synchronize(self) -> None:
                        self.state["done"] = True

                class _FakeCompiledDec:
                    def __init__(self):
                        self.waits = []

                    def wait_previous(self, stream_id, prev_handle):
                        self.waits.append((stream_id, prev_handle))

                    def launch_async(self, grid, stream_id, *runtime_args):
                        return _FakeStreamEvent(stream_id)

                class _FakeCompiledAicpu:
                    def __init__(self, p: Path):
                        self.metadata_group = {"w.npubin": str(p)}

                def _compile_cb(ast_src, tgt, opts, _b=backend):
                    if _b == "aicpu":
                        p = Path(td) / f"async_{_b}.npubin"
                        p.write_bytes(b"\x7fELF" + b"\x00" * 60)
                        return _FakeCompiledAicpu(p)
                    return _FakeCompiledDec()

                class _FakeSess:
                    def run(self, stream_id, meta=None):
                        return _FakeStreamEvent(stream_id)

                    def update_external_addrs(self, updates, owners):
                        pass

                    def runtime_report(self):
                        return {"device_id": 0, "aic_context": 0x5555, "aic_stream": 101}

                    def close(self):
                        pass

                class _FakeLauncher:
                    def build(self, **kw):
                        return _FakeSess()

                ex = DeviceBackendExecutor(
                    arena_allocator=make_torch_arena_allocator("cpu"),
                    launcher_factory=_FakeLauncher if backend == "aicpu" else None,
                    compile_fn=_compile_cb,
                )
                s_x = plan.memory.value_to_slot_id[prog.inputs[0]]
                s_w = plan.memory.value_to_slot_id[prog.inputs[1]]
                s_y = plan.memory.value_to_slot_id[prog.outputs["y"]]

                x1 = torch.ones((16, 128), dtype=torch.bfloat16)
                w1 = torch.ones((16, 128), dtype=torch.bfloat16)
                y1 = torch.empty((16, 128), dtype=torch.bfloat16)
                ref_x1 = weakref.ref(x1)
                b1 = {
                    s_x: BufferBinding(s_x, int(x1.data_ptr()), x1.numel() * 2, x1),
                    s_w: BufferBinding(s_w, int(w1.data_ptr()), w1.numel() * 2, w1),
                    s_y: BufferBinding(s_y, int(y1.data_ptr()), y1.numel() * 2, y1),
                }
                inst = RuntimeInstance(plan.launch_spec, b1, executor=ex, compiled_image=img)
                inst.prepare_native(stream_id=101)
                inst.freeze()

                c1 = inst.submit(stream_id=101)
                self.assertFalse(c1.is_complete)
                # Rebind x -> x2 and drop caller reference to x1 while c1 is still in flight!
                x2 = torch.full((16, 128), 2.0, dtype=torch.bfloat16)
                inst.rebind({s_x: BufferBinding(s_x, int(x2.data_ptr()), x2.numel() * 2, x2)})
                del x1, b1
                gc.collect()
                self.assertIsNotNone(ref_x1(), f"{backend}: old owner x1 collected while stream 101 still in-flight!")

                c2 = inst.submit(stream_id=202)
                self.assertFalse(c1.is_complete)
                self.assertFalse(c2.is_complete)
                self.assertEqual([ev[0] for ev in pending_events], [101, 202])

                # Completing stream 202 must NOT release stream 101's pinned owner x1.
                self.assertTrue(c2.wait())
                self.assertTrue(c2.is_complete)
                self.assertFalse(c1.is_complete)
                gc.collect()
                self.assertIsNotNone(ref_x1(), f"{backend}: completing stream 202 prematurely released stream 101 owner!")

                # Completing stream 101 via wait() transitions c1 to complete and releases x1.
                self.assertTrue(c1.wait())
                self.assertTrue(c1.is_complete)
                self.assertEqual(inst.in_flight_generations, ())
                del c1, c2
                gc.collect()
                self.assertIsNone(ref_x1(), f"{backend}: old owner x1 leaked after stream 101 completion!")
                inst.close()

    def test_q5r5_4_golden_precompile_identity_and_inplace_update_external_addrs(self):
        """Q5R5-4: Golden _LaunchHistory prepare A/B -> freeze -> run A/B/A preserves non-None native identity and uses update_external_addrs()."""
        import tempfile
        import torch
        from _file_import import load_module_from_path
        from triton_dist.mega_kernel_ascend.models_blade.runtime import AsyncCompletionHandle

        golden = load_module_from_path(
            "_golden_r5_identity",
            Path(__file__).resolve().parents[1] / "models" / "test_glm5_2_golden_pipeline.py",
        )
        cfg = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=1, first_k_dense_replace=2,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, max_position_embeddings=2048,
        )
        target = TargetSpec.ascend_950()

        with tempfile.TemporaryDirectory() as td:
            for backend in ("aicpu", "decentralized"):
                build_count = [0]
                update_calls = []

                class _FakeCompiledDec:
                    def launch_async(self, grid, stream_id, *runtime_args):
                        h = AsyncCompletionHandle()
                        h.mark_complete()
                        return h

                class _FakeCompiledAicpu:
                    def __init__(self, p: Path):
                        self.metadata_group = {"glm.npubin": str(p)}

                def _compile_cb(ast_src, tgt, opts, _b=backend):
                    if _b == "aicpu":
                        p = Path(td) / f"id_{_b}_{len(update_calls)}.npubin"
                        p.write_bytes(b"\x7fELF" + b"\x00" * 60)
                        return _FakeCompiledAicpu(p)
                    return _FakeCompiledDec()

                class _FakeSess:
                    def __init__(self, sid):
                        self._ctx = 0xCAFE0000 + sid
                        self._stream = 0

                    def run(self, stream_id, meta=None):
                        h = AsyncCompletionHandle()
                        h.mark_complete()
                        return h

                    def update_external_addrs(self, updates, owners):
                        for tid, addr in updates.items():
                            assert tid in owners and int(owners[tid].data_ptr()) == int(addr)
                        update_calls.append(dict(updates))

                    def runtime_report(self):
                        return {"device_id": 0, "aic_context": self._ctx, "aic_stream": self._stream}

                    def close(self):
                        pass

                class _FakeLauncher:
                    def build(self, **kw):
                        build_count[0] += 1
                        return _FakeSess(build_count[0])

                rt = Glm52TargetRuntime(
                    cfg,
                    target=target,
                    device="cpu",
                    execution_backend=backend,
                    launcher_factory=_FakeLauncher if backend == "aicpu" else None,
                    compile_fn=_compile_cb,
                    cache_dir=str(Path(td) / f"cache_{backend}"),
                )
                # Build dummy weights once from 2-token bucket.
                p_ref = build_glm52_target_program(cfg, tokens=2, num_blocks=16, index_rope_table_len=2048)
                plan_ref = compile_program(p_ref, CompileRequest(target=target, execution_backend=backend))
                _, raw_weights = _make_dummy_buffers_with_derivers(plan_ref, cfg, base_addr=0x200000)
                rt._weights = dict(raw_weights)
                rt._rope_tables = {
                    "sin": torch.zeros((4, cfg.qk_rope_head_dim), dtype=torch.bfloat16),
                    "cos": torch.zeros((4, cfg.qk_rope_head_dim), dtype=torch.bfloat16),
                    "index_rope": torch.zeros((2048, 64), dtype=torch.bfloat16),
                }

                def _make_info(toks):
                    class _Info:
                        batch_size = 1
                        k_cache = [torch.zeros((16, 128, 1, cfg.kv_record_bytes), dtype=torch.uint8)]
                        index_k_buffer = [torch.zeros((16 * 128, cfg.index_head_dim), dtype=torch.uint8)]
                        index_k_scale_buffer = [torch.zeros((16 * 128, 1), dtype=torch.float32)]
                        block_tables = torch.zeros((1, 16), dtype=torch.int32)
                        slot_mapping = torch.arange(toks, dtype=torch.int64)
                        q_seq_len = torch.tensor([toks], dtype=torch.int32)
                        kv_seq_len = torch.tensor([toks], dtype=torch.int32)
                        mla_sin_cache = torch.zeros((toks, cfg.qk_rope_head_dim), dtype=torch.bfloat16)
                        mla_cos_cache = torch.zeros((toks, cfg.qk_rope_head_dim), dtype=torch.bfloat16)
                        index_cos_sin_cache = rt._rope_tables["index_rope"]
                    return _Info()

                ids_a, pos_a, info_a = torch.tensor([1, 2], dtype=torch.int32), torch.tensor([0, 1], dtype=torch.int64), _make_info(2)
                ids_b, pos_b, info_b = torch.tensor([3], dtype=torch.int32), torch.tensor([2], dtype=torch.int64), _make_info(1)

                hist = golden._LaunchHistory("td", 0, Path(td) / f"hist_{backend}")
                rt.prepare_forward_graph(ids_a, pos_a, info=info_a)
                ev_a = hist.prepared(("target", "A"), rt.last_prepared_image)
                rt.prepare_forward_graph(ids_b, pos_b, info=info_b)
                ev_b = hist.prepared(("target", "B"), rt.last_prepared_image)
                if backend == "aicpu":
                    self.assertIsNotNone(ev_a["aic_context"])
                    self.assertIsNotNone(ev_b["aic_context"])
                    self.assertEqual(build_count[0], 2)
                self.assertEqual(ev_a["aic_stream"], 0)
                self.assertEqual(ev_b["aic_stream"], 0)

                rt.freeze()
                # Run A -> B -> A: identity MUST match prepared() with ZERO cached graph/Session changed error!
                rt.forward_batch(ids_a, pos_a, info=info_a)
                hist.record(0, "prefill", ("target", "A"), rt.last_prepared_image)
                rt.forward_batch(ids_b, pos_b, info=info_b)
                hist.record(1, "decode", ("target", "B"), rt.last_prepared_image)
                # Move ids_a to a brand-new address: AICPU uses in-place update_external_addrs(), NEVER rebuilds Session!
                ids_a_moved = ids_a.clone()
                rt.forward_batch(ids_a_moved, pos_a, info=info_a)
                hist.record(2, "decode", ("target", "A"), rt.last_prepared_image)
                if backend == "aicpu":
                    self.assertEqual(build_count[0], 2, "each bucket must build native Session exactly once")
                    self.assertGreaterEqual(len(update_calls), 1, "moved external address must invoke update_external_addrs()")
                rt.close()

    def test_q5r5_5_golden_scope_boundaries_complete_parity_and_aicpu_worker_metrics_predispatch(self):
        """Q5R5-5: Complete Golden --scope boundaries parity against glm5_2_blockrt_runner (Dense+MoE+Indexer+Norm) & AICPU worker pre-dispatch/Metrics."""
        import ast as _ast
        import torch
        from _file_import import load_module_from_path
        from triton_dist.mega_kernel_ascend.models_blade.runtime import generate_aicpu_dispatch_source

        blockrt_runner = load_module_from_path(
            "_blockrt_runner_r5",
            Path(__file__).resolve().parents[1] / "models" / "glm5_2_blockrt_runner.py",
        )
        golden = load_module_from_path(
            "_golden_r5_boundaries",
            Path(__file__).resolve().parents[1] / "models" / "test_glm5_2_golden_pipeline.py",
        )
        cfg = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=2, first_k_dense_replace=1,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, n_routed_experts=256,
            max_position_embeddings=2048, disable_communication=True,
        )
        target = TargetSpec.ascend_950()

        # 1. Ordinary mode keeps zero diagnostic output overhead.
        prog_plain = build_glm52_target_program(cfg, tokens=2, num_blocks=16, index_rope_table_len=2048, capture_boundaries=False)
        self.assertEqual(set(prog_plain.outputs), {"final_hidden", "logits"})

        # 2. Capture mode exports EVERY BlockRT semantic boundary + normalization.* + indexer.* via GraphIR & target binding!
        rt = Glm52TargetRuntime(cfg, target=target, device="cpu", execution_backend="decentralized", launch_hook=lambda img, sid: None)
        prog_cap = build_glm52_target_program(cfg, tokens=2, num_blocks=16, index_rope_table_len=2048, capture_boundaries=True)
        plan_cap = compile_program(prog_cap, CompileRequest(target=target, execution_backend="decentralized"))
        _, raw_w = _make_dummy_buffers_with_derivers(plan_cap, cfg, base_addr=0x300000)
        rt._weights = dict(raw_w)
        rt._rope_tables = {
            "sin": torch.zeros((2, cfg.qk_rope_head_dim), dtype=torch.bfloat16),
            "cos": torch.zeros((2, cfg.qk_rope_head_dim), dtype=torch.bfloat16),
            "index_rope": torch.zeros((2048, 64), dtype=torch.bfloat16),
        }

        class _Info2:
            batch_size = 1
            k_cache = [torch.zeros((16, 128, 1, cfg.kv_record_bytes), dtype=torch.uint8) for _ in range(2)]
            index_k_buffer = [torch.zeros((16 * 128, cfg.index_head_dim), dtype=torch.uint8) for _ in range(2)]
            index_k_scale_buffer = [torch.zeros((16 * 128, 1), dtype=torch.float32) for _ in range(2)]
            block_tables = torch.zeros((1, 16), dtype=torch.int32)
            slot_mapping = torch.arange(2, dtype=torch.int64)
            q_seq_len = torch.tensor([2], dtype=torch.int32)
            kv_seq_len = torch.tensor([2], dtype=torch.int32)
            mla_sin_cache = rt._rope_tables["sin"]
            mla_cos_cache = rt._rope_tables["cos"]
            index_cos_sin_cache = rt._rope_tables["index_rope"]

        ids = torch.tensor([1, 2], dtype=torch.int32)
        pos = torch.tensor([0, 1], dtype=torch.int64)
        info = _Info2()
        rt.prepare_forward_graph(ids, pos, info=info, capture_boundaries=True)
        rt.freeze()
        rt.forward_batch(ids, pos, info=info, capture_boundaries=True)

        outs = rt.last_outputs
        self.assertIn("embedding", outs)
        self.assertEqual(tuple(outs["embedding"].shape), (2, cfg.hidden_size))
        for layer_idx in range(2):
            expected_suffixes = set(blockrt_runner.LAYER_BOUNDARIES)
            expected_suffixes |= set(blockrt_runner.DENSE_BOUNDARIES if layer_idx < cfg.first_k_dense_replace else blockrt_runner.MOE_BOUNDARIES)
            if not cfg.skips_indexer(layer_idx):
                expected_suffixes |= {"self_attn.indexer.rope_q", "self_attn.indexer.rope_k"}
            for suffix in sorted(expected_suffixes):
                key = f"model.layers.{layer_idx}.{suffix}"
                self.assertIn(key, outs, f"missing Golden semantic boundary {key}")
                self.assertIsNotNone(outs[key], f"boundary {key} has None owner")
        # Check exact reshaped shapes matching glm5_2_blockrt_runner.py:210-220!
        self.assertEqual(tuple(outs["model.layers.0.self_attn.value_projection"].shape), (2, cfg.local_num_heads * cfg.v_head_dim))
        self.assertEqual(tuple(outs["model.layers.0.self_attn.topk"].shape), (2, cfg.index_topk))
        self.assertEqual(tuple(outs["model.layers.0.self_attn.indexer.rope_q"].shape), (2, cfg.index_n_heads, cfg.index_head_dim))
        self.assertEqual(tuple(outs["model.layers.0.self_attn.indexer.rope_k"].shape), (2, 1, cfg.index_head_dim))

        # Check Golden's _normalization_boundaries and _indexer_boundaries using logical-shape-restored model outputs
        # (never overwriting reshaped views like 4D indexer.0.key with raw 2D root owners!).
        inst = rt.last_prepared_image
        self.assertFalse(hasattr(inst, "_graph"))
        norms = golden._normalization_boundaries("td", rt)
        idxs = golden._indexer_boundaries("td", rt)
        self.assertGreater(len(norms), 0)
        self.assertIn("normalization.0.input_0", norms)
        self.assertIn("normalization.0.output_0", norms)
        self.assertEqual(
            set(idxs),
            {f"indexer.0.{lbl}" for lbl in ("query", "key", "weights", "query_scale", "key_scale", "query_lengths", "kv_lengths", "page_table")},
        )
        # Exact 4D logical shapes preserved (NOT overwritten by unreshaped root cache shapes!).
        self.assertEqual(tuple(idxs["indexer.0.key"].shape), (16, 128, 1, cfg.index_head_dim))
        self.assertEqual(tuple(idxs["indexer.0.query"].shape), (1, 2, cfg.index_n_heads, cfg.index_head_dim))
        self.assertEqual(tuple(idxs["indexer.0.key_scale"].shape), (16, 128, 1))
        rt.close()

        # Check Golden's _mtp_boundaries on split hidden-only MTP: requires every boundary key when capture_boundaries=True
        # and fails loudly (never silently skips) when capture_boundaries=False!
        mtp_cfg = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=2, first_k_dense_replace=1,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, n_routed_experts=256,
            max_position_embeddings=2048, disable_communication=True,
            mtp_layer_start=2, num_nextn_predict_layers=1,
        )
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.mtp_program import (
            build_glm52_mtp_hidden_only_program,
        )
        p_mtp_cap = build_glm52_mtp_hidden_only_program(
            mtp_cfg, tokens=2, num_blocks=16, index_rope_table_len=2048, capture_boundaries=True
        )
        plan_mtp_cap = compile_program(p_mtp_cap, CompileRequest(target=target, execution_backend="decentralized"))
        _, mtp_w = _make_dummy_buffers_with_derivers(plan_mtp_cap, mtp_cfg, base_addr=0x400000)
        rt_m = Glm52TargetRuntime(mtp_cfg, target=target, device="cpu", execution_backend="decentralized", launch_hook=lambda img, sid: None)
        rt_m._mtp_weights = dict(mtp_w)
        rt_m._rope_tables = {
            "sin": torch.zeros((2, mtp_cfg.qk_rope_head_dim), dtype=torch.bfloat16),
            "cos": torch.zeros((2, mtp_cfg.qk_rope_head_dim), dtype=torch.bfloat16),
            "index_rope": torch.zeros((2048, 64), dtype=torch.bfloat16),
        }

        class _MtpInfo:
            batch_size = 1
            k_cache = [torch.zeros((16, 128, 1, mtp_cfg.kv_record_bytes), dtype=torch.uint8) for _ in range(3)]
            index_k_buffer = [torch.zeros((16 * 128, mtp_cfg.index_head_dim), dtype=torch.uint8) for _ in range(3)]
            index_k_scale_buffer = [torch.zeros((16 * 128, 1), dtype=torch.float32) for _ in range(3)]
            block_tables = torch.zeros((1, 16), dtype=torch.int32)
            slot_mapping = torch.arange(2, dtype=torch.int64)
            q_seq_len = torch.tensor([2], dtype=torch.int32)
            kv_seq_len = torch.tensor([2], dtype=torch.int32)
            mla_sin_cache = rt_m._rope_tables["sin"]
            mla_cos_cache = rt_m._rope_tables["cos"]
            index_cos_sin_cache = rt_m._rope_tables["index_rope"]

        class _MtpArgs:
            num_hidden_layers = 2
            num_nextn_predict_layers = 1

        rt_m.forward_mtp_phase(
            "prefill_mtp", _MtpInfo(), ids, pos, torch.zeros((2, mtp_cfg.hidden_size), dtype=torch.bfloat16),
            capture_boundaries=True,
        )
        mtp_b = golden._mtp_boundaries("td", rt_m, blockrt_runner, _MtpArgs(), 2)
        self.assertIn("model.layers.2.input_norm", mtp_b)
        self.assertIn("model.layers.2.mlp.gate.logits", mtp_b)
        self.assertEqual(tuple(mtp_b["model.layers.2.self_attn.value_projection"].shape), (2, mtp_cfg.local_num_heads * mtp_cfg.v_head_dim))
        self.assertGreater(len(golden._normalization_boundaries("td", rt_m)), 0)
        # Negative check: without capture_boundaries, _mtp_boundaries raises KeyError (never silently skips!).
        rt_m.forward_mtp_phase(
            "prefill_mtp", _MtpInfo(), ids, pos, torch.zeros((2, mtp_cfg.hidden_size), dtype=torch.bfloat16),
            capture_boundaries=False,
        )
        with self.assertRaises(KeyError):
            golden._mtp_boundaries("td", rt_m, blockrt_runner, _MtpArgs(), 2)
        rt_m.close()

        # 3. Verify AICPU worker source generation for pre_dispatch + profile_aicore + aligned_profile.
        g = GraphBuilder(entry="r5_worker_prof")
        a = g.input("a", (16, 128), DType.BF16)
        b = g.input("b", (16, 128), DType.BF16)
        g.output("c", g.add(a, b, name="c"))
        plan_ac = compile_program(g.finish(), CompileRequest(target=target, execution_backend="aicpu"))

        src_pre_prof = generate_aicpu_dispatch_source(
            plan_ac.launch_spec, pre_dispatch=True, profile_aicore=True, aligned_profile=False
        )
        _ast.parse(src_pre_prof)
        for tok in (
            "counters = ctx.counters_base()",
            "mk_sync_wait(counters, depend_info, sync_meta)",
            "COND_STEP_PRE_NOTIFY_AND_COMPLETION",
            "notify_downstream(depend_info, dep_count, counters)",
            "profile_metrics = ctx.profile_metrics_ref(block_idx)",
            "profile_begin(profile_metrics, profile_count, op_id, tileid)",
            "profile_end(profile_metrics, profile_count)",
            "profile_finish(profile_metrics, profile_count)",
        ):
            self.assertIn(tok, src_pre_prof)

        src_aligned = generate_aicpu_dispatch_source(
            plan_ac.launch_spec, pre_dispatch=True, profile_aicore=True, aligned_profile=True
        )
        _ast.parse(src_aligned)
        for tok in (
            "profile_capture = ctx.profile_capture_enabled()",
            "profile_start = profile_clock()",
            "profile_stop = profile_clock()",
            "profile_record(profile_metrics, profile_count, op_id, tileid, profile_start, profile_stop)",
            "if profile_capture:",
        ):
            self.assertIn(tok, src_aligned)

    def test_q5r6_1_aicpu_update_external_addrs_filters_unused_views_and_aligns_offset_owners(self):
        """Q5R6-1: AICPU update_external_addrs() updates ONLY Op-used logical tensor IDs and slices offset view owners to match data_ptr."""
        import torch
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.mtp_program import (
            build_glm52_mtp_fused_extend_program,
        )
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            BufferBinding,
            allocate_host_arena_layout,
            build_native_launch_payload,
            lower_launch_spec,
        )

        # 1. Real fused_extend MTP: first_topk_indices is an output-only view not referenced by any Op IO.
        mtp_cfg = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=2, first_k_dense_replace=1,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, n_routed_experts=256,
            max_position_embeddings=2048, disable_communication=True,
            mtp_layer_start=2, num_nextn_predict_layers=1,
        )
        target = TargetSpec.ascend_950()
        prog_fm = build_glm52_mtp_fused_extend_program(mtp_cfg, num_spec_steps=2, num_blocks=16, index_rope_table_len=2048)
        plan_fm = compile_program(prog_fm, CompileRequest(target=target, execution_backend="aicpu"))
        ls_fm = plan_fm.launch_spec
        used_ltids = {int(lt) for ins, outs, wss in ls_fm.op_io_roles for lt in (*ins, *outs, *wss)}
        # Confirm unused view logical tensors DO exist in logical_tensors (e.g. first_topk_indices view).
        unused_ltids = set(range(len(ls_fm.logical_tensors))) - used_ltids
        self.assertGreater(len(unused_ltids), 0)

        bindings = {}
        for sid in sorted(set(ls_fm.rebind_slots) | set(ls_fm.weight_slots)):
            nb = ls_fm.slot_offsets[sid][2]
            t = torch.empty((max(1, nb),), dtype=torch.uint8)
            bindings[sid] = BufferBinding(sid, int(t.data_ptr()), nb, t)
        prep_fm = lower_launch_spec(ls_fm, bindings, arena_layout=allocate_host_arena_layout(ls_fm))
        pay_fm = build_native_launch_payload(prep_fm, ls_fm, bindings=bindings)
        # EVERY ltid in external_slot_pointers MUST be referenced by at least one OpHandle IO!
        self.assertTrue(set(pay_fm.external_slot_pointers).issubset(used_ltids))
        for ltid, ptr in pay_fm.external_slot_pointers.items():
            self.assertIn(ltid, pay_fm.external_slot_owners)
            self.assertEqual(int(pay_fm.external_slot_owners[ltid].data_ptr()), int(ptr))

        # 2. Non-zero byte_offset view referenced by an Op IO -> owner is sliced so owner.data_ptr() == ptr!
        g = GraphBuilder(entry="r6_offset_view")
        big_x = g.input("big_x", (32, 128), DType.BF16)
        w = g.input("w", (16, 128), DType.BF16)
        # Slice second half at byte_offset = 16 * 128 * 2 = 4096 bytes!
        x_slice = g.view(big_x, shape=(16, 128), byte_offset=16 * 128 * 2, name="x_slice")
        y = g.add(x_slice, w, name="y")
        g.output("y", y)
        prog_ov = g.finish()
        plan_ov = compile_program(prog_ov, CompileRequest(target=target, execution_backend="aicpu"))
        ls_ov = plan_ov.launch_spec
        t_big = torch.ones((32, 128), dtype=torch.bfloat16)
        t_w = torch.ones((16, 128), dtype=torch.bfloat16)
        t_y = torch.empty((16, 128), dtype=torch.bfloat16)
        s_big = plan_ov.memory.value_to_slot_id[prog_ov.inputs[0]]
        s_w = plan_ov.memory.value_to_slot_id[prog_ov.inputs[1]]
        s_y = plan_ov.memory.value_to_slot_id[prog_ov.outputs["y"]]
        s_slice = plan_ov.memory.value_to_slot_id[x_slice.id]
        b_ov = {
            s_big: BufferBinding(s_big, int(t_big.data_ptr()), t_big.numel() * 2, t_big),
            s_w: BufferBinding(s_w, int(t_w.data_ptr()), t_w.numel() * 2, t_w),
            s_y: BufferBinding(s_y, int(t_y.data_ptr()), t_y.numel() * 2, t_y),
            s_slice: BufferBinding(s_slice, int(t_big.data_ptr()) + 4096, 16 * 128 * 2, t_big),
        }
        prep_ov = lower_launch_spec(ls_ov, b_ov, arena_layout=allocate_host_arena_layout(ls_ov))
        pay_ov = build_native_launch_payload(prep_ov, ls_ov, bindings=b_ov)
        slice_ltid = next(i for i, (sid, _s, _d) in enumerate(ls_ov.logical_tensors) if sid == s_slice)
        self.assertIn(slice_ltid, pay_ov.external_slot_pointers)
        self.assertEqual(pay_ov.external_slot_pointers[slice_ltid], int(t_big.data_ptr()) + 4096)
        self.assertEqual(
            int(pay_ov.external_slot_owners[slice_ltid].data_ptr()),
            pay_ov.external_slot_pointers[slice_ltid],
        )

    def test_q5r6_2_decentralized_same_instance_cross_stream_ordering_and_compile_graph_stream(self):
        """Q5R6-2: Same-instance decentralized cross-stream replay orders generation 2 after generation 1; compile_graph.py passes stream_id=0."""
        import tempfile
        import torch
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            BufferBinding,
            DeviceBackendExecutor,
            RuntimeInstance,
            compile_launch_spec_image,
            generate_backend_kernel_source,
            make_torch_arena_allocator,
        )

        # 1. Verify compile_graph.py does NOT pass device_id as stream_id!
        cg_path = Path(__file__).resolve().parents[5] / "tools" / "ascend_exports" / "examples" / "compile_graph.py"
        cg_text = cg_path.read_text(encoding="utf-8")
        self.assertIn('session.run("add_chain", stream_id=0)', cg_text)
        self.assertNotIn("stream_id=device_id", cg_text)

        # 2. Deterministic cross-stream interleave: stream 101 gen=1 unfinished -> stream 202 gen=2 MUST drain/wait gen=1 first!
        target = TargetSpec.ascend_950()
        g = GraphBuilder(entry="r6_dec_order")
        x = g.input("x", (16, 128), DType.BF16)
        w = g.input("w", (16, 128), DType.BF16)
        g.output("y", g.add(x, w, name="y"))
        prog = g.finish()
        plan = compile_program(prog, CompileRequest(target=target, execution_backend="decentralized"))
        src = generate_backend_kernel_source(plan.launch_spec)

        events_order: list[str] = []

        class _Ev:
            def __init__(self, label: str):
                self.label = label
                self.done = False

            def query(self) -> bool:
                return self.done

            def synchronize(self) -> None:
                if not self.done:
                    self.done = True
                    events_order.append(f"sync:{self.label}")

        class _BlockingCompiledDec:
            # No wait_previous -> launcher MUST call prev_handle.wait() BEFORE launching gen 2 on stream 202!
            def launch_async(self, grid, stream_id, *runtime_args):
                gen = int(runtime_args[-1])
                events_order.append(f"launch:s{stream_id}:g{gen}")
                return _Ev(f"s{stream_id}:g{gen}")

        with tempfile.TemporaryDirectory() as td:
            img = compile_launch_spec_image(plan.launch_spec, src, cache_root=Path(td))
            ex = DeviceBackendExecutor(
                arena_allocator=make_torch_arena_allocator("cpu"),
                compile_fn=lambda *a: _BlockingCompiledDec(),
            )
            tx = torch.ones((16, 128), dtype=torch.bfloat16)
            tw = torch.ones((16, 128), dtype=torch.bfloat16)
            ty = torch.empty((16, 128), dtype=torch.bfloat16)
            s_x = plan.memory.value_to_slot_id[prog.inputs[0]]
            s_w = plan.memory.value_to_slot_id[prog.inputs[1]]
            s_y = plan.memory.value_to_slot_id[prog.outputs["y"]]
            inst = RuntimeInstance(
                plan.launch_spec,
                {
                    s_x: BufferBinding(s_x, int(tx.data_ptr()), tx.numel() * 2, tx),
                    s_w: BufferBinding(s_w, int(tw.data_ptr()), tw.numel() * 2, tw),
                    s_y: BufferBinding(s_y, int(ty.data_ptr()), ty.numel() * 2, ty),
                },
                executor=ex,
                compiled_image=img,
            )
            inst.prepare_native(stream_id=101)
            inst.freeze()
            c1 = inst.submit(stream_id=101)
            self.assertFalse(c1.is_complete)
            c2 = inst.submit(stream_id=202)
            # Gen 1 on stream 101 MUST have synchronized BEFORE gen 2 on stream 202 launched!
            self.assertEqual(events_order, ["launch:s101:g1", "sync:s101:g1", "launch:s202:g2"])
            self.assertTrue(c1.is_complete)
            self.assertFalse(c2.is_complete)
            c2.wait()
            inst.close()

    def test_q5r6_3_runtime_instance_auto_reaps_dropped_completion_owners_no_quarantine(self):
        """Q5R6-3: Dropping returned Completions across replays automatically reaps finished owners with zero quarantine on close()."""
        import gc
        import weakref
        import torch
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            AsyncCompletionHandle,
            BufferBinding,
            RuntimeInstance,
            quarantined_owner_count,
        )

        target = TargetSpec.ascend_950()
        g = GraphBuilder(entry="r6_auto_reap")
        x = g.input("x", (16, 128), DType.BF16)
        w = g.input("w", (16, 128), DType.BF16)
        g.output("y", g.add(x, w, name="y"))
        prog = g.finish()
        plan = compile_program(prog, CompileRequest(target=target, execution_backend="decentralized"))
        s_x = plan.memory.value_to_slot_id[prog.inputs[0]]
        s_w = plan.memory.value_to_slot_id[prog.inputs[1]]
        s_y = plan.memory.value_to_slot_id[prog.outputs["y"]]

        hw_flags: list[list[bool]] = []

        def _async_exec(_ls, _b, _sid, _img):
            flag = [False]
            hw_flags.append(flag)
            return AsyncCompletionHandle(query_fn=lambda f=flag: f[0], sync_fn=lambda f=flag: f.__setitem__(0, True))

        w_t = torch.ones((16, 128), dtype=torch.bfloat16)
        y_t = torch.empty((16, 128), dtype=torch.bfloat16)
        x0 = torch.ones((16, 128), dtype=torch.bfloat16)
        inst = RuntimeInstance(
            plan.launch_spec,
            {
                s_x: BufferBinding(s_x, int(x0.data_ptr()), x0.numel() * 2, x0),
                s_w: BufferBinding(s_w, int(w_t.data_ptr()), w_t.numel() * 2, w_t),
                s_y: BufferBinding(s_y, int(y_t.data_ptr()), y_t.numel() * 2, y_t),
            },
            executor=_async_exec,
        )
        q_before = quarantined_owner_count()
        refs = []
        for i in range(4):
            xi = torch.full((16, 128), float(i + 1), dtype=torch.bfloat16)
            refs.append(weakref.ref(xi))
            inst.rebind({s_x: BufferBinding(s_x, int(xi.data_ptr()), xi.numel() * 2, xi)})
            # Caller discards returned Completion (just like Golden / EP)!
            inst.submit(stream_id=0)
            del xi
            # Simulate device finishing previous step before next step.
            if i > 0:
                hw_flags[i - 1][0] = True
        # Mark final step finished on device without ever calling Completion.wait()!
        hw_flags[-1][0] = True
        inst.close()
        gc.collect()
        self.assertEqual(quarantined_owner_count(), q_before, "completed submissions must never quarantine on close()")
        for idx, r in enumerate(refs):
            self.assertIsNone(r(), f"replayed owner #{idx} leaked instead of being auto-reaped!")

    def test_q5r7_1_decentralized_cross_stream_rebind_preserves_gen1_io_table_until_sync(self):
        """Q5R7-1: Cross-stream rebind waits on gen1 BEFORE lower() overwrites shared ios_buf so gen1 sees gen1 addresses at sync."""
        import ctypes
        import tempfile
        import torch
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            BufferBinding,
            DeviceBackendExecutor,
            RuntimeInstance,
            compile_launch_spec_image,
            generate_backend_kernel_source,
            make_torch_arena_allocator,
        )

        target = TargetSpec.ascend_950()
        g = GraphBuilder(entry="r7_xstream_rebind_io")
        x = g.input("x", (16, 128), DType.BF16)
        w = g.input("w", (16, 128), DType.BF16)
        g.output("y", g.add(x, w, name="y"))
        prog = g.finish()
        plan = compile_program(prog, CompileRequest(target=target, execution_backend="decentralized"))
        src = generate_backend_kernel_source(plan.launch_spec)
        s_x = plan.memory.value_to_slot_id[prog.inputs[0]]
        s_w = plan.memory.value_to_slot_id[prog.inputs[1]]
        s_y = plan.memory.value_to_slot_id[prog.outputs["y"]]

        tx1 = torch.ones((16, 128), dtype=torch.bfloat16)
        tx2 = torch.full((16, 128), 2.0, dtype=torch.bfloat16)
        tw = torch.ones((16, 128), dtype=torch.bfloat16)
        ty1 = torch.empty((16, 128), dtype=torch.bfloat16)
        ty2 = torch.empty((16, 128), dtype=torch.bfloat16)

        observed_at_sync: list[tuple[str, int, int]] = []
        observed_at_launch: list[tuple[str, int, int]] = []

        def _read_first_task_io_ptrs(task_table_t):
            # Each task row is 8 int64 words; word[1] is ios_addr pointing to [x_ptr, w_ptr, y_ptr].
            ios_addr = int(task_table_t[1].item())
            words = (ctypes.c_uint64 * 3).from_address(ios_addr)
            return int(words[0]), int(words[2])

        class _Ev:
            def __init__(self, label: str, tt):
                self.label = label
                self.tt = tt
                self.done = False

            def query(self) -> bool:
                return self.done

            def synchronize(self) -> None:
                if not self.done:
                    x_ptr, y_ptr = _read_first_task_io_ptrs(self.tt)
                    observed_at_sync.append((self.label, x_ptr, y_ptr))
                    self.done = True

        class _InspectingDecKernel:
            def launch_async(self, grid, stream_id, *runtime_args):
                del grid
                task_table_t = runtime_args[2]
                gen = int(runtime_args[-1])
                x_ptr, y_ptr = _read_first_task_io_ptrs(task_table_t)
                label = f"s{stream_id}:g{gen}"
                observed_at_launch.append((label, x_ptr, y_ptr))
                return _Ev(label, task_table_t)

        with tempfile.TemporaryDirectory() as td:
            img = compile_launch_spec_image(plan.launch_spec, src, cache_root=Path(td))
            ex = DeviceBackendExecutor(
                arena_allocator=make_torch_arena_allocator("cpu"),
                compile_fn=lambda *a: _InspectingDecKernel(),
            )
            inst = RuntimeInstance(
                plan.launch_spec,
                {
                    s_x: BufferBinding(s_x, int(tx1.data_ptr()), tx1.numel() * 2, tx1),
                    s_w: BufferBinding(s_w, int(tw.data_ptr()), tw.numel() * 2, tw),
                    s_y: BufferBinding(s_y, int(ty1.data_ptr()), ty1.numel() * 2, ty1),
                },
                executor=ex,
                compiled_image=img,
            )
            inst.prepare_native(stream_id=101)
            inst.freeze()
            c1 = inst.submit(stream_id=101)
            self.assertFalse(c1.is_complete)
            # Rebind inputs/outputs BEFORE submitting gen 2 on stream 202 while gen 1 is still async!
            inst.rebind({
                s_x: BufferBinding(s_x, int(tx2.data_ptr()), tx2.numel() * 2, tx2),
                s_y: BufferBinding(s_y, int(ty2.data_ptr()), ty2.numel() * 2, ty2),
            })
            c2 = inst.submit(stream_id=202)
            # At gen 1's sync boundary, shared ios_buf MUST STILL hold gen 1's tx1/ty1 addresses (NOT overwritten by gen 2)!
            self.assertEqual(observed_at_sync, [("s101:g1", int(tx1.data_ptr()), int(ty1.data_ptr()))])
            self.assertEqual(
                observed_at_launch,
                [
                    ("s101:g1", int(tx1.data_ptr()), int(ty1.data_ptr())),
                    ("s202:g2", int(tx2.data_ptr()), int(ty2.data_ptr())),
                ],
            )
            c2.wait()
            inst.close()

    def test_q5r7_2_ascendc_collectives_enforce_complete_vendor_abi_and_workspaces(self):
        """Q5R7-2: AscendC collectives pass world_size->rank_size, declare exact SHMEM/rank_carrier ports, and fail closed on invalid ABI."""
        import struct
        from triton_dist.mega_kernel_ascend.models_blade.operators import (
            RegionProblem,
            RegionTensor,
            UnsupportedRegion,
            resolve_region,
        )

        target = TargetSpec.ascend_950()
        # 1. AscendC all_reduce planned_collective TP8: packed (len, rowSize, rank, rankSize=8), 8 tiles, [x, y, stage_shmem, sync_shmem].
        g_ar = GraphBuilder(entry="asc_ar_tp8")
        ax = g_ar.input("x", (16, 1024), DType.BF16)
        (ay,) = g_ar.op(
            "all_reduce",
            (ax,),
            (("y", (16, 1024), DType.BF16),),
            attrs={"world_size": 8, "rank": 3, "planned_collective": True},
        )
        g_ar.output("y", ay)
        plan_ar = compile_program(
            g_ar.finish(),
            CompileRequest(target=target, op_providers={"all_reduce": "ascendc"}),
        )
        sol_ar = next(iter(plan_ar.variants.values()))
        self.assertEqual(sol_ar.ref.provider, "ascendc")
        self.assertEqual(sol_ar.tile_count, 8)
        self.assertEqual(struct.unpack("<IIII", sol_ar.packed_args[:16]), (16 * 1024, 1024, 3, 8))
        self.assertEqual([w.name for w in sol_ar.workspaces], ["stage_shmem", "sync_shmem"])
        self.assertEqual([w.io_position for w in sol_ar.workspaces], ["after_outputs", "after_outputs"])
        # Verify op_io_roles matches [x, y, stage_shmem, sync_shmem] (1 input, 1 output, 2 after_outputs workspaces).
        in_t, out_t, ws_t = plan_ar.launch_spec.op_io_roles[0]
        self.assertEqual((len(in_t), len(out_t), len(ws_t)), (1, 1, 2))
        self.assertEqual(plan_ar.launch_spec.slot_offsets[plan_ar.launch_spec.logical_tensors[ws_t[0]][0]][0], MemoryPool.SHMEM_RECYCLABLE)
        self.assertEqual(plan_ar.launch_spec.slot_offsets[plan_ar.launch_spec.logical_tensors[ws_t[1]][0]][0], MemoryPool.SHMEM_PERSISTENT)

        # 2. Invalid rank_size > 8 or rows < rank_size non-divisible fails closed with UnsupportedRegion!
        bad_ar = resolve_region(
            RegionProblem(
                region_id="r_bad",
                op="all_reduce",
                inputs=(RegionTensor("x", (16, 1024), DType.BF16),),
                outputs=(RegionTensor("y", (16, 1024), DType.BF16),),
                attrs={"world_size": 16, "rank": 0, "planned_collective": True},
                target=target,
                constraints={"provider": "ascendc"},
            )
        )
        self.assertIsInstance(bad_ar, UnsupportedRegion)
        bad_tail = resolve_region(
            RegionProblem(
                region_id="r_tail",
                op="all_reduce",
                inputs=(RegionTensor("x", (3, 1025), DType.BF16),),
                outputs=(RegionTensor("y", (3, 1025), DType.BF16),),
                attrs={"world_size": 8, "rank": 0, "planned_collective": True},
                target=target,
                constraints={"provider": "ascendc"},
            )
        )
        self.assertIsInstance(bad_tail, UnsupportedRegion)

        # 3. AscendC all_gather & EP collectives reject invalid shapes/world_size and invoke plugin with exact rank_size + workspaces.
        bad_ag = resolve_region(
            RegionProblem(
                region_id="r_ag_bad",
                op="all_gather",
                inputs=(RegionTensor("x", (16, 128), DType.BF16),),
                outputs=(RegionTensor("y", (16, 256), DType.BF16),),
                attrs={"world_size": 8, "rank": 0},
                target=target,
                constraints={"provider": "ascendc"},
            )
        )
        self.assertIsInstance(bad_ag, UnsupportedRegion)
        # Verify real plugin ABI when AscendC host tiling extension is available (or clean UnsupportedRegion if not built).
        ag_res = resolve_region(
            RegionProblem(
                region_id="r_ag_tp8",
                op="all_gather",
                inputs=(RegionTensor("x", (16, 128), DType.BF16),),
                outputs=(RegionTensor("y", (16, 1024), DType.BF16),),
                attrs={"world_size": 8, "rank": 2},
                target=target,
                constraints={"provider": "ascendc"},
            )
        )
        if not isinstance(ag_res, UnsupportedRegion):
            self.assertEqual(ag_res.tile_count, 8)
            self.assertEqual([w.name for w in ag_res.workspaces], ["allgather_ranks", "shmem_buf"])
            self.assertEqual([w.io_position for w in ag_res.workspaces], ["after_inputs", "after_outputs"])
            self.assertEqual(ag_res.workspaces[1].nbytes, 100 * 1024 * 1024)
            # Packed AllGatherTilingData: (len_bytes, rank, rankSize, numTokens)
            _len_b, _rk, _rs, _nt = struct.unpack("<IIII", ag_res.packed_args[:16])
            self.assertEqual((_rk, _rs, _nt), (2, 8, 16))

        ep_meta_res = resolve_region(
            RegionProblem(
                region_id="r_ep_meta",
                op="moe_metadata_exchange",
                inputs=(RegionTensor("local_cs", (16,), DType.INT64),),
                outputs=(RegionTensor("mat", (16, 8), DType.INT64),),
                attrs={"world_size": 8, "rank": 1, "global_expert_num": 16},
                target=target,
                constraints={"provider": "ascendc"},
            )
        )
        if not isinstance(ep_meta_res, UnsupportedRegion):
            self.assertEqual(ep_meta_res.tile_count, 1)
            self.assertEqual([(w.name, w.shared_group, w.io_position) for w in ep_meta_res.workspaces], [("comm_shmem", "moe_ep_comm", "after_outputs")])
            _rk, _rs, _ge = struct.unpack("<III", ep_meta_res.packed_args[:12])
            self.assertEqual((_rk, _rs, _ge), (1, 8, 16))

    def test_q5r7_3_tp8_all_gather_prefill_decode_prefill_disjoint_persistent_partitions(self):
        """Q5R7-3: Same SymmetricShmemArena binds TP8 all_gather 256 -> 1 -> 256 cleanly with disjoint epoch partitions and strict conflict checks."""
        import torch
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            SymmetricShmemArena,
            make_torch_arena_allocator,
        )

        target = TargetSpec.ascend_950()

        def _compile_ag(rows: int):
            g = GraphBuilder(entry=f"tp8_ag_m{rows}")
            x = g.input("x", (rows, 1024), DType.BF16)
            (y,) = g.op("all_gather", (x,), (("y", (rows, 8192), DType.BF16),), attrs={"world_size": 8, "rank": 0})
            g.output("y", y)
            return compile_program(g.finish(), CompileRequest(target=target, execution_backend="decentralized"))

        p256 = _compile_ag(256)
        p1 = _compile_ag(1)
        # Confirm different tile geometries (24 vs 8 -> 2048B vs 1024B persistent sync)!
        t256 = next(iter(p256.variants.values())).tile_count
        t1 = next(iter(p1.variants.values())).tile_count
        self.assertNotEqual(t256, t1)

        arena = SymmetricShmemArena(torch.zeros((64 * 1024 * 1024,), dtype=torch.uint8), rank=0, world_size=8, initialized=True)
        alloc = make_torch_arena_allocator("cpu", shmem_heap=arena)
        lay_256_a = alloc(p256.launch_spec)
        lay_1 = alloc(p1.launch_spec)
        lay_256_b = alloc(p256.launch_spec)

        base_256_a = lay_256_a.pool_bases[MemoryPool.SHMEM_PERSISTENT]
        sz_256 = lay_256_a.pool_sizes[MemoryPool.SHMEM_PERSISTENT]
        base_1 = lay_1.pool_bases[MemoryPool.SHMEM_PERSISTENT]
        sz_1 = lay_1.pool_sizes[MemoryPool.SHMEM_PERSISTENT]
        base_256_b = lay_256_b.pool_bases[MemoryPool.SHMEM_PERSISTENT]

        # 256-row and 1-row MUST receive disjoint persistent intervals (zero per-tile epoch drift!).
        self.assertTrue(
            base_256_a + sz_256 <= base_1 or base_1 + sz_1 <= base_256_a,
            f"overlapping persistent sync partitions: [{base_256_a:#x}, +{sz_256}) vs [{base_1:#x}, +{sz_1})",
        )
        # Repeated 256-row bind MUST reuse its exact original partition!
        self.assertEqual(base_256_b, base_256_a)
        # Strict conflict negative check remains enforced!
        with self.assertRaisesRegex(ValueError, "incompatible SHMEM flag protocol"):
            arena.verify_protocols(((0, sz_256, ("conflicting_proto", "decentralized", (), sz_256)),))

    def test_q5r7_4_recurrent_mtp_multi_nextn_layers_isolate_kv_and_indexer_state(self):
        """Q5R7-4: 2-NextN-layer 3-step recurrent MTP rotates KV & Indexer caches across layer 0 -> 1 -> 0 with independent state versions."""
        import torch
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import (
            Glm52Config,
            Glm52TargetRuntime,
            build_glm52_mtp_recurrent_program,
        )
        from triton_dist.mega_kernel_ascend.models_blade.runtime import lower_launch_spec

        cfg = Glm52Config(
            num_hidden_layers=2,
            first_k_dense_replace=2,
            hidden_size=1024,
            intermediate_size=2048,
            moe_intermediate_size=512,
            num_attention_heads=8,
            q_lora_rank=256,
            kv_lora_rank=512,
            qk_nope_head_dim=192,
            qk_rope_head_dim=64,
            v_head_dim=256,
            index_n_heads=32,
            index_head_dim=128,
            index_topk=16,
            vocab_size=256,
            n_routed_experts=256,
            num_experts_per_tok=8,
            num_nextn_predict_layers=2,
            mtp_layer_start=2,
            index_share_for_mtp_iteration=False,
            disable_communication=True,
        )
        prog = build_glm52_mtp_recurrent_program(cfg, batch_size=1, num_spec_steps=3, num_blocks=4, block_size=128)
        # Layer 2 is written on steps 0 & 2 -> 3 versions (v0, v1, v2); layer 3 is written on step 1 -> 2 versions (v0, v1)!
        self.assertIn("mtp.layer.2.kv_cache", prog.states)
        self.assertIn("mtp.layer.3.kv_cache", prog.states)
        self.assertEqual(len(prog.states["mtp.layer.2.kv_cache"].versions), 3)
        self.assertEqual(len(prog.states["mtp.layer.3.kv_cache"].versions), 2)
        self.assertEqual(len(prog.states["mtp.layer.2.index_k_cache"].versions), 3)
        self.assertEqual(len(prog.states["mtp.layer.3.index_k_cache"].versions), 2)

        # Verify lowered KV cache write addresses follow layer 2 -> layer 3 -> layer 2!
        plan = compile_program(prog, CompileRequest(target=TargetSpec.ascend_950(), execution_backend="decentralized"))
        kv2 = torch.zeros((4, 128, 1, cfg.kv_record_bytes), dtype=torch.uint8)
        kv3 = torch.zeros((4, 128, 1, cfg.kv_record_bytes), dtype=torch.uint8)
        ik2 = torch.zeros((512, cfg.index_head_dim), dtype=torch.uint8)
        ik3 = torch.zeros((512, cfg.index_head_dim), dtype=torch.uint8)
        is2 = torch.zeros((512, 1), dtype=torch.float32)
        is3 = torch.zeros((512, 1), dtype=torch.float32)
        self.assertNotEqual(int(kv2.data_ptr()), int(kv3.data_ptr()))

        s_kv2 = plan.memory.value_to_slot_id[prog.states["mtp.layer.2.kv_cache"].versions[0]]
        s_kv3 = plan.memory.value_to_slot_id[prog.states["mtp.layer.3.kv_cache"].versions[0]]
        kv_update_ops = [op for op in prog.ops if op.op == "rms_norm_rope_scatter"]
        self.assertEqual(len(kv_update_ops), 3)
        kv_target_slots = [plan.memory.value_to_slot_id[op.outputs[0]] for op in kv_update_ops]
        grp_for = {s: frozenset(grp) for grp in plan.launch_spec.alias_groups for s in grp}
        grp_kv2 = grp_for[s_kv2]
        grp_kv3 = grp_for[s_kv3]
        self.assertTrue(grp_kv2.isdisjoint(grp_kv3))
        self.assertEqual([grp_for[s] for s in kv_target_slots], [grp_kv2, grp_kv3, grp_kv2])

        # Verify Glm52TargetRuntime._mtp_cache_buffers binds both layers and refuses missing layer 3 (NO silent fallback!).
        rt = Glm52TargetRuntime(cfg, target=TargetSpec.ascend_950(), device="cpu")
        class _Info:
            def __init__(self, k_cache, ik, isc):
                self.k_cache = k_cache
                self.index_k_buffer = ik
                self.index_k_scale_buffer = isc
        nb, bs, sbufs = rt._mtp_cache_buffers(
            _Info([None, None, kv2, kv3], [None, None, ik2, ik3], [None, None, is2, is3]),
            num_spec_steps=3,
        )
        self.assertEqual((nb, bs), (4, 128))
        self.assertEqual(sbufs["mtp.layer.2.kv_cache"][0], int(kv2.data_ptr()))
        self.assertEqual(sbufs["mtp.layer.3.kv_cache"][0], int(kv3.data_ptr()))
        with self.assertRaisesRegex(ValueError, r"k_cache\[3\]"):
            rt._mtp_cache_buffers(
                _Info([None, None, kv2, None], [None, None, ik2, ik3], [None, None, is2, is3]),
                num_spec_steps=3,
            )

    def test_q5r7_5_golden_mtp_td_replay_reads_fresh_boundaries_every_round(self):
        """Q5R7-5: Golden MTP replay on TD reads fresh runner.last_outputs on round 2 instead of stale cached round-1 Tensors."""
        import torch
        from _file_import import load_module_from_path

        gp = load_module_from_path(
            "test_glm5_2_golden_pipeline_r7",
            Path(__file__).resolve().parents[1] / "models" / "test_glm5_2_golden_pipeline.py",
        )
        # Verify Golden's _mtp_boundaries reads live runner.last_outputs across consecutive replays
        # with distinct backing tensors (not cached by id(graph)), matching the fix in run_mtp_replay.
        class _Bridge:
            LAYER_BOUNDARIES = {"self_attn.q": "q", "self_attn.topk": "topk"}
            MOE_BOUNDARIES = {}

        class _Args:
            num_hidden_layers = 2
            num_nextn_predict_layers = 1

        class _FakeRunner:
            def __init__(self, q_t, topk_t, lat_t):
                self.last_outputs = {
                    "model.layers.2.self_attn.q": q_t,
                    "model.layers.2.self_attn.topk": topk_t,
                    "mtp_attention.step_0.query": q_t,
                    "mtp_attention.step_0.indices": topk_t,
                    "mtp_attention.step_0.block_table": torch.zeros((1, 2), dtype=torch.int32),
                    "mtp_attention.step_0.query_lengths": torch.ones((1,), dtype=torch.int32),
                    "mtp_attention.step_0.kv_lengths": torch.ones((1,), dtype=torch.int32),
                    "mtp_attention.step_0.latent": lat_t,
                }

        q1 = torch.full((1, 4, 16), 1.0, dtype=torch.bfloat16)
        k1 = torch.full((1, 8), 11, dtype=torch.int32)
        l1 = torch.full((1, 4, 8), 3.0, dtype=torch.bfloat16)
        runner = _FakeRunner(q1, k1, l1)
        b1 = gp._mtp_boundaries("td", runner, _Bridge, _Args, 1)
        a1 = gp._mtp_attention_boundaries("td", runner)
        # Round 2 binds brand-new output tensors onto the SAME frozen runner instance!
        q2 = torch.full((1, 4, 16), 7.0, dtype=torch.bfloat16)
        k2 = torch.full((1, 8), 22, dtype=torch.int32)
        l2 = torch.full((1, 4, 8), 9.0, dtype=torch.bfloat16)
        runner.last_outputs["model.layers.2.self_attn.q"] = q2
        runner.last_outputs["model.layers.2.self_attn.topk"] = k2
        runner.last_outputs["mtp_attention.step_0.query"] = q2
        runner.last_outputs["mtp_attention.step_0.indices"] = k2
        runner.last_outputs["mtp_attention.step_0.latent"] = l2
        b2 = gp._mtp_boundaries("td", runner, _Bridge, _Args, 1)
        a2 = gp._mtp_attention_boundaries("td", runner)
        self.assertEqual(int(b1["model.layers.2.self_attn.q"].data_ptr()), int(q1.data_ptr()))
        self.assertEqual(int(b2["model.layers.2.self_attn.q"].data_ptr()), int(q2.data_ptr()))
        self.assertEqual(float(b2["model.layers.2.self_attn.q"][0, 0, 0].item()), 7.0)
        self.assertEqual(int(b2["model.layers.2.self_attn.topk"][0, 0].item()), 22)
        self.assertEqual(float(a2["mtp_attention.step_0.latent"][0, 0, 0].item()), 9.0)
        # Also confirm Golden source bypasses history.boundaries cache for kind == "td"!
        gp_src = (Path(__file__).resolve().parents[1] / "models" / "test_glm5_2_golden_pipeline.py").read_text(encoding="utf-8")
        self.assertIn('if kind == "td":\n            cur_boundaries = _mtp_boundaries(', gp_src)

    def test_q5r8_1_ascendc_matmul_rope_6port_abi_and_workspace(self):
        """Q5R8-1: AscendC matmul_rope resolves with 6-port ABI [x, w, sin, cos, y, workspace] and after_outputs workspace."""
        from triton_dist.mega_kernel_ascend.models_blade.operators import UnsupportedRegion

        target = TargetSpec.ascend_950()
        g = GraphBuilder(entry="ascendc_matmul_rope_abi")
        bs, heads, qk_nope, qk_rope, kv_lora = 4, 16, 192, 64, 512
        x = g.input("x", (bs, heads * (qk_nope + qk_rope)), DType.BF16)
        w = g.weight("w", (heads, qk_nope, kv_lora), DType.BF16)
        sin_t = g.input("sin", (bs, qk_rope), DType.BF16)
        cos_t = g.input("cos", (bs, qk_rope), DType.BF16)
        (y,) = g.op("matmul_rope", (x, w, sin_t, cos_t), (("y", (bs, heads, kv_lora + qk_rope), DType.BF16),))
        g.output("y", y)
        prog = g.finish()

        prob = RegionProblem(
            region_id="r_mr",
            op="matmul_rope",
            inputs=(
                RegionTensor("x", (bs, heads * (qk_nope + qk_rope)), DType.BF16),
                RegionTensor("w", (heads, qk_nope, kv_lora), DType.BF16),
                RegionTensor("sin", (bs, qk_rope), DType.BF16),
                RegionTensor("cos", (bs, qk_rope), DType.BF16),
            ),
            outputs=(RegionTensor("y", (bs, heads, kv_lora + qk_rope), DType.BF16),),
            target=target,
            constraints={"provider": "ascendc"},
        )
        sol = resolve_region(prob)
        self.assertNotIsInstance(sol, UnsupportedRegion, f"AscendC matmul_rope unexpectedly refused: {sol}")
        self.assertEqual(sol.ref.provider, "ascendc")
        self.assertEqual(sol.ref.core_mode, "mix")
        self.assertEqual(len(sol.workspaces), 1)
        ws = sol.workspaces[0]
        self.assertEqual(ws.io_position, "after_outputs")
        self.assertEqual(ws.pool, MemoryPool.RECYCLABLE_GM)
        self.assertEqual(ws.nbytes, max(64, bs * heads * qk_nope * 2))
        # Verify packed args match vendor ascendc_matmul_rope (bs, numHead, matmulN, matmulK, ropeK, tBs, tNumHead, tMatmulN).
        p_bs, p_nh, p_mn, p_mk, p_rk = struct.unpack("<IIIII", sol.packed_args[:20])
        self.assertEqual((p_bs, p_nh, p_mn, p_mk, p_rk), (bs, heads, kv_lora, qk_nope, qk_rope))

        for backend in ("decentralized", "aicpu"):
            plan = compile_program(
                prog,
                CompileRequest(target=target, execution_backend=backend, op_providers={"matmul_rope": "ascendc"}),
            )
            if backend == "decentralized":
                entries = [e for q in plan.launch_spec.schedule.worker_queues.values() for e in q]
            else:
                entries = list(plan.launch_spec.schedule.aicpu_tasks)
            self.assertEqual(len(entries), sol.tile_count)
            t0 = entries[0]
            # 4 inputs + 1 output + 1 after_outputs workspace = 6 exact IO ports.
            self.assertEqual(len(t0.io_slots), 6)
            ws_pool, _ws_off, ws_nbytes = plan.launch_spec.slot_offsets[t0.io_slots[5]]
            self.assertEqual(ws_pool, MemoryPool.RECYCLABLE_GM)
            self.assertGreaterEqual(ws_nbytes, bs * heads * qk_nope * 2)
            self.assertEqual(t0.args_bytes, sol.packed_args)

    def test_q5r8_2_mtp_index_share_and_nextn_from_checkpoint_and_load_weights(self):
        """Q5R8-2: index_share_for_mtp_iteration & num_nextn_predict_layers propagate through checkpoint and mtp_load_weights."""
        raw_cfg = {
            "num_hidden_layers": 2,
            "first_k_dense_replace": 1,
            "hidden_size": 256,
            "intermediate_size": 512,
            "moe_intermediate_size": 128,
            "vocab_size": 512,
            "num_attention_heads": 8,
            "q_lora_rank": 128,
            "kv_lora_rank": 128,
            "qk_nope_head_dim": 32,
            "qk_rope_head_dim": 64,
            "v_head_dim": 64,
            "index_n_heads": 8,
            "index_head_dim": 64,
            "index_topk": 64,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "num_nextn_predict_layers": 2,
            "index_share_for_mtp_iteration": False,
        }
        cfg = Glm52Config.from_checkpoint_dict(raw_cfg)
        self.assertFalse(cfg.index_share_for_mtp_iteration)
        self.assertEqual(cfg.num_nextn_predict_layers, 2)
        self.assertEqual(cfg.effective_mtp_layer_start, 2)
        self.assertFalse(cfg.skips_indexer(2))
        self.assertFalse(cfg.skips_indexer(3))

        # Verify mtp_load_weights propagates index_share_for_mtp_iteration=False from model_args even if base cfg had True.
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import (
            Glm52TargetRuntime,
            ModelArgsGLM5,
            build_glm52_mtp_fused_extend_program,
            build_glm52_mtp_recurrent_program,
        )
        base_cfg_true = Glm52Config.from_checkpoint_dict({**raw_cfg, "index_share_for_mtp_iteration": True})
        rt = Glm52TargetRuntime(base_cfg_true, target=TargetSpec.ascend_950())
        margs = ModelArgsGLM5(
            num_hidden_layers=2,
            num_nextn_predict_layers=2,
            index_share_for_mtp_iteration=False,
        )
        rt.mtp_load_weights({}, model_args=margs)
        eff = rt._effective_mtp_cfg()
        self.assertFalse(eff.index_share_for_mtp_iteration)
        self.assertEqual(eff.num_nextn_predict_layers, 2)
        self.assertEqual(eff.effective_mtp_layer_start, 2)

        # Build 2-NextN-layer 3-step recurrent MTP graph via effective config:
        # step 0 -> layer 2 (v0->v1), step 1 -> layer 3 (v0->v1), step 2 -> layer 2 (v1->v2):
        # so layer 2 has 3 index_k_cache versions (v0,v1,v2) and layer 3 has 2 versions (v0,v1)!
        prog = build_glm52_mtp_recurrent_program(eff, batch_size=1, num_spec_steps=3, num_blocks=2, block_size=64)
        self.assertEqual(len(prog.states["mtp.layer.2.index_k_cache"].versions), 3)
        self.assertEqual(len(prog.states["mtp.layer.3.index_k_cache"].versions), 2)
        idx_ops = [op for op in prog.ops if op.op == "quant_lightning_indexer"]
        self.assertEqual(len(idx_ops), 3)

        # Fused extend with >2 steps requires index_share_for_mtp_iteration=True and fails closed when False.
        with self.assertRaises(ValueError):
            build_glm52_mtp_fused_extend_program(eff, num_spec_steps=3, num_blocks=2, block_size=64)

        # Verify from_checkpoint passes num_nextn_predict_layers into ModelArgsGLM5 so WeightLoader loads both NextN layers.
        import json, tempfile
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt_cfg = {**raw_cfg, "first_k_dense_replace": 2, "n_routed_experts": 2}
            (root / "config.json").write_text(json.dumps(ckpt_cfg), encoding="utf-8")
            tensors = {
                "model.embed_tokens.weight": torch.zeros((512, 256), dtype=torch.bfloat16),
                "model.layers.0.input_layernorm.weight": torch.ones((256,), dtype=torch.bfloat16),
                "model.layers.1.input_layernorm.weight": torch.ones((256,), dtype=torch.bfloat16),
                "model.layers.2.enorm.weight": torch.ones((256,), dtype=torch.bfloat16),
                "model.layers.3.enorm.weight": torch.ones((256,), dtype=torch.bfloat16),
            }
            for mlid in (2, 3):
                for eidx in range(2):
                    pfx = f"model.layers.{mlid}.mlp.experts.{eidx}"
                    tensors[f"{pfx}.gate_proj.weight"] = torch.zeros((128, 128), dtype=torch.int8)
                    tensors[f"{pfx}.gate_proj.weight_scale"] = torch.ones((128, 4), dtype=torch.float32)
                    tensors[f"{pfx}.up_proj.weight"] = torch.zeros((128, 128), dtype=torch.int8)
                    tensors[f"{pfx}.up_proj.weight_scale"] = torch.ones((128, 4), dtype=torch.float32)
                    tensors[f"{pfx}.down_proj.weight"] = torch.zeros((256, 64), dtype=torch.int8)
                    tensors[f"{pfx}.down_proj.weight_scale"] = torch.ones((256, 2), dtype=torch.float32)
            save_file(tensors, str(root / "model.safetensors"))
            rt_ckpt = Glm52TargetRuntime.from_checkpoint(root, target=TargetSpec.ascend_950(), include_mtp=True)
            self.assertFalse(rt_ckpt.cfg.index_share_for_mtp_iteration)
            self.assertEqual(rt_ckpt.cfg.num_nextn_predict_layers, 2)
            self.assertIn("model.layers.2.enorm.weight", rt_ckpt.loaded_weights)
            self.assertIn("model.layers.3.enorm.weight", rt_ckpt.loaded_weights)

    def test_q5r8_3_ep_collectives_single_authoritative_resolver_and_td_refusal(self):
        """Q5R8-3: EP collectives have one authoritative AscendC resolver; explicit td refuses without rewrite."""
        from triton_dist.mega_kernel_ascend.models_blade.operators import UnsupportedRegion

        target = TargetSpec.ascend_950()
        rank_size, global_e, send_rows, hidden = 4, 16, 8, 256
        problems = [
            RegionProblem(
                region_id="ep_meta",
                op="moe_metadata_exchange",
                inputs=(RegionTensor("local_cs", (global_e,), DType.INT64),),
                outputs=(RegionTensor("matrix", (global_e, rank_size), DType.INT64),),
                attrs={"rank": 1, "rank_size": rank_size, "global_expert_num": global_e, "send_rows": send_rows, "hidden": hidden},
                target=target,
            ),
            RegionProblem(
                region_id="ep_disp",
                op="moe_dispatch",
                inputs=(
                    RegionTensor("exp_x", (send_rows, hidden), DType.FP8_E4M3),
                    RegionTensor("exp_s", (send_rows, hidden // 64, 2), DType.UINT8),
                    RegionTensor("matrix", (global_e, rank_size), DType.INT64),
                ),
                outputs=(
                    RegionTensor("out_x", (send_rows * rank_size, hidden), DType.FP8_E4M3),
                    RegionTensor("out_s", (send_rows * rank_size, hidden // 64, 2), DType.UINT8),
                    RegionTensor("local_cs", (global_e // rank_size,), DType.INT64),
                    RegionTensor("active_e", (global_e // rank_size + 1,), DType.INT32),
                ),
                attrs={"rank": 1, "rank_size": rank_size, "global_expert_num": global_e},
                target=target,
            ),
            RegionProblem(
                region_id="ep_comb",
                op="moe_combine",
                inputs=(
                    RegionTensor("local_out", (send_rows * rank_size, hidden), DType.BF16),
                    RegionTensor("matrix", (global_e, rank_size), DType.INT64),
                ),
                outputs=(RegionTensor("ret_out", (send_rows, hidden), DType.BF16),),
                attrs={"rank": 1, "rank_size": rank_size, "global_expert_num": global_e},
                target=target,
            ),
        ]
        for base_prob in problems:
            # 1. Explicit TD MUST fail closed without rewriting to AscendC.
            p_td = RegionProblem(
                region_id=base_prob.region_id, op=base_prob.op, inputs=base_prob.inputs,
                outputs=base_prob.outputs, attrs=base_prob.attrs, target=target,
                constraints={"provider": "td"},
            )
            r_td = resolve_region(p_td)
            self.assertIsInstance(r_td, UnsupportedRegion)
            self.assertEqual(r_td.failed_predicate, "td_ep_unsupported")

            # 2. Default (None), explicit ascendc, and auto MUST yield identical resolution.
            p_asc = RegionProblem(
                region_id=base_prob.region_id, op=base_prob.op, inputs=base_prob.inputs,
                outputs=base_prob.outputs, attrs=base_prob.attrs, target=target,
                constraints={"provider": "ascendc"},
            )
            p_auto = RegionProblem(
                region_id=base_prob.region_id, op=base_prob.op, inputs=base_prob.inputs,
                outputs=base_prob.outputs, attrs=base_prob.attrs, target=target,
                constraints={"provider": "auto"},
            )
            r_def = resolve_region(base_prob)
            r_asc = resolve_region(p_asc)
            r_auto = resolve_region(p_auto)
            self.assertEqual(type(r_def), type(r_asc))
            self.assertEqual(type(r_def), type(r_auto))
            self.assertNotIsInstance(r_def, UnsupportedRegion, f"EP {base_prob.op} unexpectedly refused: {r_def}")
            self.assertEqual(r_def.ref.provider, "ascendc")
            self.assertEqual(r_def.ref.variant_id, r_asc.ref.variant_id)
            self.assertEqual(r_def.ref.variant_id, r_auto.ref.variant_id)
            self.assertEqual(r_def.packed_args, r_asc.packed_args)
            self.assertEqual(r_def.packed_args, r_auto.packed_args)
            self.assertEqual(r_def.workspaces, r_asc.workspaces)
            self.assertEqual(r_def.workspaces, r_auto.workspaces)

            # 3. Invalid rank_size=9 under auto MUST fail once with collective_protocol (no silent retry).
            p_bad = RegionProblem(
                region_id=base_prob.region_id, op=base_prob.op, inputs=base_prob.inputs,
                outputs=base_prob.outputs, attrs={**base_prob.attrs, "rank_size": 9},
                target=target, constraints={"provider": "auto"},
            )
            r_bad = resolve_region(p_bad)
            self.assertIsInstance(r_bad, UnsupportedRegion)
            self.assertEqual(r_bad.failed_predicate, "collective_protocol")

    def test_q5r8_4_fused_moe_dump_intermediates_only_on_capture_boundaries(self):
        """Q5R8-4: Fused MoE UB ops set dump_intermediates=True ONLY when capture_boundaries=True."""
        cfg = Glm52Config(num_hidden_layers=2, first_k_dense_replace=1)
        target = TargetSpec.ascend_950()

        prog_norm = build_glm52_target_program(
            cfg, tokens=4, num_blocks=2, block_size=128, use_fused_moe_ub=True, capture_boundaries=False
        )
        prog_cap = build_glm52_target_program(
            cfg, tokens=4, num_blocks=2, block_size=128, use_fused_moe_ub=True, capture_boundaries=True
        )
        for op_name in ("grouped_matmul_gateup_swiglu_ub", "grouped_matmul_finalize_ub"):
            norm_ops = [op for op in prog_norm.ops if op.op == op_name]
            cap_ops = [op for op in prog_cap.ops if op.op == op_name]
            self.assertEqual(len(norm_ops), 1)
            self.assertEqual(len(cap_ops), 1)
            self.assertFalse(bool(norm_ops[0].attrs.get("dump_intermediates", False)))
            self.assertTrue(bool(cap_ops[0].attrs.get("dump_intermediates", False)))

        plan_norm = compile_program(prog_norm, CompileRequest(target=target, execution_backend="decentralized"))
        plan_cap = compile_program(prog_cap, CompileRequest(target=target, execution_backend="decentralized"))
        # Verify dumpIntermediates (i64 field #7, bytes 56..64) is 0 on ordinary graph and 1 on capture graph.
        norm_entries = [e for q in plan_norm.launch_spec.schedule.worker_queues.values() for e in q]
        cap_entries = [e for q in plan_cap.launch_spec.schedule.worker_queues.values() for e in q]
        for op_name in ("grouped_matmul_gateup_swiglu_ub", "grouped_matmul_finalize_ub"):
            t_norm = next(e for e in norm_entries if op_name in e.variant_id)
            t_cap = next(e for e in cap_entries if op_name in e.variant_id)
            self.assertNotEqual(t_norm.args_bytes, t_cap.args_bytes)
            (dump_norm,) = struct.unpack("<q", t_norm.args_bytes[56:64])
            (dump_cap,) = struct.unpack("<q", t_cap.args_bytes[56:64])
            self.assertEqual(dump_norm, 0)
            self.assertEqual(dump_cap, 1)

    def test_q5r8_5_logical_10_to_78_expansion_matches_blockrt_donors_and_indexer_set(self):
        """Q5R8-5: 10->78 logical expansion matches BlockRT's 3..9 donor rotation and keeps target periodic indexer set."""
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import Glm52TargetRuntime

        raw_10 = {
            "num_hidden_layers": 10,
            "first_k_dense_replace": 3,
            "index_topk_freq": 4,
            "index_skip_topk_offset": 3,
            "index_share_for_mtp_iteration": True,
        }
        cfg_78 = Glm52Config.from_checkpoint_dict(raw_10, layers=78, tp_size=8, disable_communication=True)
        self.assertEqual(cfg_78.num_hidden_layers, 78)
        self.assertEqual(cfg_78.effective_mtp_layer_start, 78)

        # Verify periodic indexer execution set across all 78 layers matches BlockRT's target rule (not clamped at 10!).
        expected_idx_layers = [lid for lid in range(78) if max(lid - 3 + 1, 0) % 4 == 0]
        actual_idx_layers = [lid for lid in range(78) if not cfg_78.skips_indexer(lid)]
        self.assertEqual(actual_idx_layers, expected_idx_layers)
        self.assertIn(10, actual_idx_layers)
        self.assertIn(14, actual_idx_layers)
        self.assertIn(74, actual_idx_layers)

        # Verify layer-by-layer donor mapping matches BlockRT's exact `layer if layer < 3 else 3 + (layer - 3) % 7`!
        base_weights = {
            f"model.layers.{lid}.marker": torch.tensor([lid], dtype=torch.int32)
            for lid in range(10)
        }
        expanded = Glm52TargetRuntime._expand_logical_layer_weights(base_weights, 10, 78, cfg=cfg_78)
        for lid in range(78):
            expected_donor = lid if lid < 3 else 3 + (lid - 3) % 7
            self.assertEqual(int(expanded[f"model.layers.{lid}.marker"].item()), expected_donor)

    def test_q5r9_1_weight_binder_converts_nd_mxfp8_fp32_norm_and_mxscale(self):
        """Q5R9-1: Glm52WeightBinder performs physical NZ packing, FP32->BF16 norm cast, E8M0 mxscale pad-127, and guards ND W4 on CPU."""
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import Glm52WeightBinder
        from triton_dist.mega_kernel_ascend.models_blade.weights.layouts import pack_mxfp8_nz

        cfg = Glm52Config(
            num_hidden_layers=2,
            first_k_dense_replace=1,
            hidden_size=256,
            intermediate_size=512,
            moe_intermediate_size=128,
            vocab_size=512,
            num_attention_heads=8,
            q_lora_rank=128,
            kv_lora_rank=128,
            qk_nope_head_dim=32,
            qk_rope_head_dim=64,
            v_head_dim=64,
            index_n_heads=8,
            index_head_dim=64,
            index_topk=64,
            n_routed_experts=4,
            num_experts_per_tok=2,
            disable_communication=True,
        )
        prog = build_glm52_target_program(cfg, tokens=4, num_blocks=2, block_size=64)
        binder = Glm52WeightBinder()

        # 1. FP32 norm -> BF16 cast
        norm_key = "model.layers.0.input_layernorm.weight"
        norm_raw = torch.linspace(0.5, 1.5, cfg.hidden_size, dtype=torch.float32)
        # 2. Non-uniform ND FP8 [N, K] -> NZ [N/32, K/16, 16, 32] matching pack_mxfp8_nz bit-for-bit
        mxfp8_key = "model.layers.0.self_attn.q_a_proj.weight"
        fp8_nd = torch.arange(cfg.q_lora_rank * cfg.hidden_size, dtype=torch.int32).remainder(17).sub(8).to(torch.float8_e4m3fn).reshape(cfg.q_lora_rank, cfg.hidden_size)
        # 3. Logical mxscale via _inv spelling with width-1 (needs pad 127 at trailing column, NO float cast)
        sc_key = "model.layers.0.self_attn.q_a_proj.weight_scale"
        sc_spec = prog.weights[sc_key]
        sc_shape = sc_spec.type.concrete_shape()
        sc_width = sc_shape[-2] * sc_shape[-1]
        sc_raw = torch.arange(cfg.q_lora_rank * (sc_width - 1), dtype=torch.int32).remainder(200).to(torch.uint8).reshape(cfg.q_lora_rank, sc_width - 1)

        subset_specs = {k: prog.weights[k] for k in (norm_key, mxfp8_key, sc_key)}
        raw_map = {
            norm_key: norm_raw,
            mxfp8_key: fp8_nd,
            sc_key + "_inv": sc_raw,
        }
        bound = binder.resolve(raw_map, subset_specs)

        # Norm converted FP32 -> BF16 with exact byte length (2*H, not 4*H)
        norm_t = bound[norm_key][2]
        self.assertEqual(norm_t.dtype, torch.bfloat16)
        self.assertEqual(bound[norm_key][1], cfg.hidden_size * 2)
        self.assertTrue(torch.equal(norm_t, norm_raw.to(torch.bfloat16)))

        # MXFP8 ND -> NZ byte-identical to independent pack_mxfp8_nz
        mxfp8_t = bound[mxfp8_key][2]
        expected_nz = pack_mxfp8_nz(fp8_nd)
        self.assertEqual(tuple(mxfp8_t.shape), tuple(expected_nz.shape))
        self.assertEqual(mxfp8_t.dtype, torch.float8_e4m3fn)
        self.assertTrue(torch.equal(mxfp8_t.view(torch.uint8), expected_nz.view(torch.uint8)))
        # Verify ND bytes actually differ from NZ bytes (proving conversion was non-trivial!)
        self.assertFalse(torch.equal(mxfp8_t.view(torch.uint8).reshape(-1), fp8_nd.view(torch.uint8).reshape(-1)))

        # MXSCALE preserves encoded E8M0 uint8 bytes and pads trailing column with 127
        sc_t = bound[sc_key][2]
        self.assertEqual(sc_t.dtype, torch.uint8)
        self.assertEqual(tuple(sc_t.shape), sc_shape)
        sc_flat = sc_t.reshape(cfg.q_lora_rank, sc_width)
        self.assertTrue(torch.equal(sc_flat[:, :-1], sc_raw))
        self.assertTrue(torch.equal(sc_flat[:, -1], torch.full((cfg.q_lora_rank,), 127, dtype=torch.uint8)))

        # 4. ND FP4 [E, N, K/2] on CPU MUST NOT silently bind to 5D NZ slot (must raise NotImplementedError)
        w4_key, w4_spec = next((k, v) for k, v in prog.weights.items() if v.weight_layout == "reference_w4")
        g_e, kb, nb, ni, ki = w4_spec.type.concrete_shape()
        nd_w4 = torch.zeros((g_e, nb * ni, kb * ki), dtype=torch.uint8)
        with self.assertRaises(NotImplementedError):
            binder.resolve({w4_key: nd_w4}, {w4_key: w4_spec})

    def test_q5r9_2_moe_swiglu_capture_taps_record_bf16_origin(self):
        """Q5R9-2: All MoE shared/routed .swiglu semantic boundaries record BF16 origin port (matching BlockRT strict_dtype)."""
        for label, extra in (
            ("ub_fused", dict(use_fused_moe_ub=True, ep_size=1)),
            ("unfused", dict(use_fused_moe_ub=False, ep_size=1)),
            ("ep8", dict(use_fused_moe_ub=False, ep_size=8)),
        ):
            cfg = Glm52Config(
                num_hidden_layers=2,
                first_k_dense_replace=1,
                ep_size=extra["ep_size"],
                ep_rank=0,
                disable_communication=(extra["ep_size"] == 1),
            )
            prog = build_glm52_target_program(
                cfg,
                tokens=4,
                num_blocks=2,
                block_size=128,
                use_fused_moe_ub=extra["use_fused_moe_ub"],
                capture_boundaries=True,
            )
            producer_of = {vid: (op, idx) for op in prog.ops for idx, vid in enumerate(op.outputs)}
            for bname in ("model.layers.1.mlp.shared_experts.swiglu", "model.layers.1.mlp.experts.swiglu"):
                self.assertIn(bname, prog.outputs, f"{label} missing {bname}")
                vid = prog.outputs[bname]
                val = prog.values[vid]
                self.assertEqual(val.type.dtype, DType.BF16, f"{label} {bname} must be BF16 origin, got {val.type.dtype}")
                prod_op, out_idx = producer_of[vid]
                if prod_op.op == "swiglu_group_quant":
                    # outputs: (q_fp8, scale_u8, origin_bf16[, ready_i64]) -> origin is index 2
                    self.assertEqual(out_idx, 2, f"{label} {bname} must bind swiglu_group_quant origin output[2]")
                else:
                    self.assertEqual(prod_op.op, "grouped_matmul_gateup_swiglu_ub")
                    # outputs: (gate_up, q_fp8, scale_u8, origin_bf16, ready_i64) -> origin is index 3
                    self.assertEqual(out_idx, 3, f"{label} {bname} must bind UB gateup origin output[3]")

    def test_q5r9_3_mxfp8_matmul_no_private_fallback_when_native_tiler_missing(self):
        """Q5R9-3: resolve_mxfp8_matmul has no private fallback clearing ascendc_native_tiler_unavailable."""
        from unittest import mock
        from triton_dist.mega_kernel_ascend.models_blade.operators import UnsupportedRegion

        matmul_src = (Path(__file__).resolve().parents[2] / "models_blade" / "operators" / "matmul.py").read_text(encoding="utf-8")
        self.assertNotIn("spec._inner_block(", matmul_src)
        self.assertNotIn("spec._geometry_for_inner(", matmul_src)
        self.assertNotIn("_recorded_selection", matmul_src)

        target = TargetSpec.ascend_950()
        prob = RegionProblem(
            region_id="r_mxfp8_no_fb",
            op="matmul_mxfp8_colmajor",
            inputs=(
                RegionTensor("a", (8, 6144), DType.FP8_E4M3),
                RegionTensor("b", (2048, 6144), DType.FP8_E4M3),
                RegionTensor("sa", (8, 96, 2), DType.UINT8),
                RegionTensor("sb", (2048, 96, 2), DType.UINT8),
            ),
            outputs=(RegionTensor("y", (8, 2048), DType.BF16),),
            target=target,
        )
        with mock.patch(
            "triton_dist.mega_kernel_ascend.models_blade.operators.tiling_core.resolve_with_plugin",
            return_value=(None, UnsupportedRegion("r_mxfp8_no_fb", "matmul_mxfp8_colmajor", "native tiler missing", "ascendc_native_tiler_unavailable")),
        ):
            sol = resolve_region(prob)
        self.assertIsInstance(sol, UnsupportedRegion)
        self.assertEqual(sol.failed_predicate, "ascendc_native_tiler_unavailable")

    def test_q5r9_4_fused_extend_mtp_rejects_multi_nextn_upfront(self):
        """Q5R9-4: build_glm52_mtp_fused_extend_program rejects num_nextn_predict_layers != 1 upfront (matching baseline)."""
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import build_glm52_mtp_fused_extend_program

        cfg_2nextn = Glm52Config(
            num_hidden_layers=2,
            first_k_dense_replace=1,
            num_nextn_predict_layers=2,
            index_share_for_mtp_iteration=True,
            disable_communication=True,
        )
        with self.assertRaisesRegex(ValueError, "num_nextn_predict_layers == 1"):
            build_glm52_mtp_fused_extend_program(cfg_2nextn, num_spec_steps=3, num_blocks=2, block_size=128)

        cfg_1nextn = Glm52Config(
            num_hidden_layers=2,
            first_k_dense_replace=1,
            num_nextn_predict_layers=1,
            index_share_for_mtp_iteration=True,
            disable_communication=True,
        )
        prog_ok = build_glm52_mtp_fused_extend_program(cfg_1nextn, num_spec_steps=3, num_blocks=2, block_size=128)
        self.assertIn("first_hidden_states", prog_ok.outputs)
        self.assertIn("recurrent_topk_indices", prog_ok.outputs)

    def test_q5r10_1_weight_binder_gc_id_reuse_safe(self):
        """Q5R10-1: Glm52WeightBinder never serves stale MLA weights when a new dict reuses a GC'd dict's id()."""
        import gc
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import Glm52WeightBinder

        cfg = Glm52Config(
            num_hidden_layers=1, first_k_dense_replace=1, hidden_size=256, intermediate_size=512,
            moe_intermediate_size=128, vocab_size=512, num_attention_heads=8, q_lora_rank=128,
            kv_lora_rank=128, qk_nope_head_dim=32, qk_rope_head_dim=64, v_head_dim=64,
            index_n_heads=8, index_head_dim=64, index_topk=64, n_routed_experts=4,
            num_experts_per_tok=2, disable_communication=True,
        )
        prog = build_glm52_target_program(cfg, tokens=4, num_blocks=2, block_size=64)
        kc_key = "model.layers.0.self_attn.w_kc"
        vc_key = "model.layers.0.self_attn.w_vc"
        kv_key = "model.layers.0.self_attn.kv_b_proj.weight"
        norm_key = "model.layers.0.input_layernorm.weight"
        specs = {k: prog.weights[k] for k in (norm_key, kc_key, vc_key)}

        binder = Glm52WeightBinder()
        kv_shape = (cfg.local_num_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank)
        d1 = {
            norm_key: torch.ones((cfg.hidden_size,), dtype=torch.bfloat16),
            kv_key: torch.full(kv_shape, 1.0, dtype=torch.bfloat16),
        }
        b1 = binder.resolve(d1, specs)
        self.assertEqual(float(b1[kc_key][2].reshape(-1)[0].item()), 1.0)
        id1 = id(d1)
        # Re-bind on the SAME dict after kv_b_proj.weight was released -> still succeeds via anchor match.
        b1_again = binder.resolve(d1, specs)
        self.assertEqual(int(b1_again[kc_key][0]), int(b1[kc_key][0]))

        # Simulate GC + id() reuse by populating a brand-new checkpoint dict with distinct values.
        del d1
        gc.collect()
        d2 = {
            norm_key: torch.full((cfg.hidden_size,), 2.0, dtype=torch.bfloat16),
            kv_key: torch.full(kv_shape, 3.0, dtype=torch.bfloat16),
        }
        # Force the exact id collision slot in cache to test anchor invalidation deterministically!
        binder._derived_by_source[id(d2)] = binder._derived_by_source[id1]
        b2 = binder.resolve(d2, specs)
        self.assertEqual(float(b2[kc_key][2].reshape(-1)[0].item()), 3.0)
        self.assertEqual(float(b2[vc_key][2].reshape(-1)[0].item()), 3.0)

        # Also if a brand-new dict reuses id() WITHOUT kv_b_proj.weight, anchor mismatch MUST raise KeyError!
        d3 = {norm_key: torch.full((cfg.hidden_size,), 4.0, dtype=torch.bfloat16)}
        binder._derived_by_source[id(d3)] = binder._derived_by_source[id(d2)]
        with self.assertRaises(KeyError):
            binder.resolve(d3, specs)

    def test_q5r10_2_retired_compiler_driver_blocked_by_dsm(self):
        """Q5R10-2: Legacy compiler.py and driver.py are listed in RETIRED_LEGACY_MODULES and blocked by DSM."""
        from triton_dist.mega_kernel_ascend.models_blade.target.dsm_policy import RETIRED_LEGACY_MODULES

        self.assertIn("compiler", RETIRED_LEGACY_MODULES)
        self.assertIn("driver", RETIRED_LEGACY_MODULES)

    def test_q5r10_3_strict_config_and_dtype_no_silent_defaults(self):
        """Q5R10-3: target_runtime refuses missing num_hidden_layers and unknown DType instead of silent fallback."""
        import json, tempfile
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import Glm52TargetRuntime

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "config.json").write_text(json.dumps({"hidden_size": 256}), encoding="utf-8")
            with self.assertRaises(KeyError):
                Glm52TargetRuntime.from_checkpoint(root, target=TargetSpec.ascend_950())
        with self.assertRaises(KeyError):
            Glm52Config.from_checkpoint_dict({"hidden_size": 256})
        self.assertEqual(Glm52Config().max_position_embeddings, 202752)
        with self.assertRaises(KeyError):
            Glm52TargetRuntime._torch_dtype_for_ir("not_a_dtype")  # type: ignore[arg-type]
        self.assertIs(Glm52TargetRuntime._torch_dtype_for_ir(DType.FP8_E4M3), torch.float8_e4m3fn)
        tr_src = (
            Path(__file__).resolve().parents[2]
            / "models_blade"
            / "models"
            / "glm5_2"
            / "target_runtime.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("getattr(torch", tr_src)

    def test_q6a_1_linker_tempfile_import_and_cache_dir_none_export(self):
        """Q6A C-1: linker.py imports tempfile and resolves export_dir cleanly when artifact_path/cache_dir is None."""
        import tempfile as _tf
        from triton_dist.mega_kernel_ascend.models_blade.runtime import linker as _linker
        from triton_dist.mega_kernel_ascend.models_blade.serving import make_image_compiler

        self.assertIs(_linker.tempfile, _tf)
        g = GraphBuilder("c1_add")
        x = g.input("x", (8, 512), DType.BF16)
        y = g.input("y", (8, 512), DType.BF16)
        z = g.add(x, y, name="z")
        g.output("z", z)
        plan = compile_program(g.finish(), CompileRequest(target=TargetSpec.ascend_950()))
        src = _linker.generate_backend_kernel_source(plan.launch_spec)
        img = make_image_compiler(cache_dir=None)(plan.launch_spec, src)
        self.assertIsNone(img.artifact_path)
        expected_dir = Path(_tf.gettempdir()) / f"mk_tla_exports_{plan.launch_spec.image_identity[:16]}"
        self.assertEqual(_linker._tla_export_dir(img.artifact_path, plan.launch_spec.image_identity), expected_dir)

    def test_q6a_3_4_weight_binder_cache_eviction_and_non_mutating_resolve(self):
        """Q6A C-3 & C-4: clear_*_graph_cache evicts binder cache (bounded across MTP buckets) and resolve never mutates caller dict."""
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import Glm52TargetRuntime

        cfg = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=1, first_k_dense_replace=2,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, max_position_embeddings=2048,
            num_nextn_predict_layers=1, disable_communication=True,
        )
        target = TargetSpec.ascend_950()
        rt1 = Glm52TargetRuntime(cfg, target=target, launch_hook=lambda _img, _sid: None)
        rt2 = Glm52TargetRuntime(cfg, target=target, launch_hook=lambda _img, _sid: None)
        b_tgt = Glm52BucketSpec(tokens=2, num_blocks=4, max_blocks=4, index_rope_table_len=256)
        p_tgt = build_glm52_target_program(cfg, tokens=2, num_blocks=4, max_blocks=4, index_rope_table_len=256, entry=b_tgt.entry_name)
        io_tgt, w_shared = _make_dummy_buffers_with_derivers(compile_program(p_tgt, CompileRequest(target=target)), cfg)
        keys_before = set(w_shared.keys())
        rt1.prepare_bucket(b_tgt, io_tgt, weight_buffers=w_shared)
        self.assertEqual(set(w_shared.keys()), keys_before)
        # Sequential second runtime on the exact same weight dict succeeds without KeyError.
        rt2.prepare_bucket(b_tgt, io_tgt, weight_buffers=w_shared)
        self.assertEqual(set(w_shared.keys()), keys_before)
        rt2.close()
        self.assertEqual(len(rt2._weight_binder._derived_by_source), 0)

        # Prepare multiple MTP buckets using merged internal weights -> bounded at <= 2 source entries (target + 1 merged MTP).
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.mtp_program import build_glm52_mtp_hidden_only_program
        rt1._weights = dict(w_shared)
        p_m1 = build_glm52_mtp_hidden_only_program(cfg, tokens=2, num_blocks=4, max_blocks=4, index_rope_table_len=256)
        io_m1, w_m = _make_dummy_buffers_with_derivers(compile_program(p_m1, CompileRequest(target=target)), cfg)
        rt1.mtp_load_weights(w_m)
        for tok in (2, 3, 4):
            pm = build_glm52_mtp_hidden_only_program(cfg, tokens=tok, num_blocks=4, max_blocks=4, index_rope_table_len=256)
            iom, _ = _make_dummy_buffers_with_derivers(compile_program(pm, CompileRequest(target=target)), cfg)
            rt1.prepare_mtp("hidden_only", io_buffers=iom, weight_buffers=rt1._mtp_weight_map(), tokens=tok, num_blocks=4, max_blocks=4, index_rope_table_len=256)
        self.assertLessEqual(len(rt1._weight_binder._derived_by_source), 2)
        rt1.clear_mtp_graph_cache()
        self.assertEqual(len(rt1._weight_binder._derived_by_source), 1)
        rt1.clear_graph_cache()
        self.assertEqual(len(rt1._weight_binder._derived_by_source), 0)
        rt1.close()

    def test_q6a_5_from_checkpoint_rejects_include_mtp_on_layer_mismatch(self):
        """Q6A C-5: from_checkpoint rejects include_mtp=True when requested layers != checkpoint num_hidden_layers (10->78 or 78->16)."""
        import json, tempfile
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import Glm52TargetRuntime

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "config.json").write_text(
                json.dumps({"num_hidden_layers": 10, "first_k_dense_replace": 3, "num_nextn_predict_layers": 1}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "include_mtp=True requires requested layers"):
                Glm52TargetRuntime.from_checkpoint(root, target=TargetSpec.ascend_950(), layers=78, include_mtp=True)
            with self.assertRaisesRegex(ValueError, "include_mtp=True requires requested layers"):
                Glm52TargetRuntime.from_checkpoint(root, target=TargetSpec.ascend_950(), layers=4, include_mtp=True)

    def test_q6b_1_moe_router_f32_compiler_options_mxfp8_bk_and_per_op_isolation(self):
        """Q6B-1: matmul_f32_bf16 uses F32_COMPILER_OPTIONS (unit_flag=True, disable_hivm_auto_inject_sync=False),
        matmul_mxfp8 passes BK=L1_BLOCK_SIZE_K, and collect_compile_options isolates per-op inline_triton options."""
        from triton_dist.mega_kernel_ascend.kernels.matmul_f32_bf16 import F32_COMPILER_OPTIONS
        from triton_dist.mega_kernel_ascend.models_blade.operators.catalog import (
            _TD_COMPILER_OPTIONS,
            resolve_region,
        )
        from triton_dist.mega_kernel_ascend.models_blade.operators.contracts import RegionProblem, RegionTensor
        from triton_dist.mega_kernel_ascend.models_blade.runtime.linker import collect_compile_options

        # 1. matmul_f32_bf16 compiler_options must match kernel's F32_COMPILER_OPTIONS (compiler-owned Cube sync).
        self.assertEqual(dict(_TD_COMPILER_OPTIONS["matmul_f32_bf16"]), dict(F32_COMPILER_OPTIONS))
        self.assertTrue(_TD_COMPILER_OPTIONS["matmul_f32_bf16"]["unit_flag"])
        self.assertFalse(_TD_COMPILER_OPTIONS["matmul_f32_bf16"]["disable_hivm_auto_inject_sync"])

        target = TargetSpec.ascend_950()
        # 2. matmul_mxfp8_colmajor BK must equal L1_BLOCK_SIZE_K (not BLOCK_SIZE_K=256).
        prob_mx = RegionProblem(
            region_id="r_mx",
            op="matmul_mxfp8_colmajor",
            inputs=(
                RegionTensor("a", (8, 6144), DType.FP8_E4M3, strides=(6144, 1)),
                RegionTensor("b", (2048, 6144), DType.FP8_E4M3, strides=(6144, 1)),
                RegionTensor("xs", (8, 192), DType.UINT8, strides=(192, 1)),
                RegionTensor("ws", (2048, 192), DType.UINT8, strides=(192, 1)),
            ),
            outputs=(RegionTensor("out", (8, 2048), DType.BF16, strides=(2048, 1)),),
            attrs={},
            constraints={},
            target=target,
        )
        sol_mx = resolve_region(prob_mx)
        self.assertFalse(hasattr(sol_mx, "failed_predicate"), f"matmul_mxfp8_colmajor rejected: {sol_mx}")
        self.assertGreater(int(sol_mx.ref.inner_block["BK"]), 256)

        # 3. Graph mixing matmul_colmajor (unit_flag=False) and matmul_f32_bf16 (unit_flag=True) must plan &
        # collect outer worker options cleanly because each inline_triton op compiles as an isolated DeviceObject.
        g = GraphBuilder("mix_colmajor_f32")
        x = g.input("x", (8, 512), DType.BF16)
        w1 = g.weight("w1", (256, 512), DType.BF16)
        w2 = g.weight("w2", (64, 512), DType.BF16)
        y1 = g.op("matmul_colmajor", (x, w1), (("y1", (8, 256), DType.BF16),))[0]
        y2 = g.op("matmul_f32_bf16", (x, w2), (("y2", (8, 64), DType.FP32),))[0]
        g.output("y1", y1)
        g.output("y2", y2)
        plan = compile_program(g.finish(), CompileRequest(target=target))
        opts = collect_compile_options(plan.launch_spec)
        self.assertTrue(opts["disable_auto_inject_block_sync"])
        self.assertNotIn("unit_flag", opts)
        by_sym = {a.symbol: a for a in plan.launch_spec.linked_artifacts}
        self.assertEqual(dict(by_sym["matmul_colmajor_compute"].compiler_options), {"unit_flag": False, "disable_hivm_auto_inject_sync": True})
        self.assertEqual(dict(by_sym["matmul_f32_bf16_compute"].compiler_options), {"unit_flag": True, "disable_hivm_auto_inject_sync": False})

        # 4. AICPU kernel_type matches compiled/artifact core mode (AIV-only -> 1, AIC-only -> 0, mixed -> 2).
        from triton_dist.mega_kernel_ascend.models_blade.runtime.linker import (
            compile_launch_spec_image,
            generate_backend_kernel_source,
        )
        g_aiv = GraphBuilder("aiv_only_aicpu")
        ax = g_aiv.input("x", (8, 256), DType.BF16)
        ay = g_aiv.input("y", (8, 256), DType.BF16)
        g_aiv.output("z", g_aiv.add(ax, ay, name="z"))
        p_aiv = compile_program(g_aiv.finish(), CompileRequest(target=target, execution_backend="aicpu"))
        img_aiv = compile_launch_spec_image(p_aiv.launch_spec, generate_backend_kernel_source(p_aiv.launch_spec), cache_root=None)
        self.assertEqual(img_aiv.callable_handle._resolve_aicpu_kernel_type(), 1)
        p_aic = compile_program(g.finish(), CompileRequest(target=target, execution_backend="aicpu"))
        img_aic = compile_launch_spec_image(p_aic.launch_spec, generate_backend_kernel_source(p_aic.launch_spec), cache_root=None)
        self.assertEqual(img_aic.callable_handle._resolve_aicpu_kernel_type(), 0)

    def test_q6b_2_weight_binder_release_sources_and_shmem_endpoint_resolution(self):
        """Q6B-2: Glm52WeightBinder.resolve defaults to non-destructive (release_sources=False) and only
        evicts converted source tensors when release_sources=True; SymmetricShmemArena.create_aclshmem
        resolves non-IPv4 MASTER_ADDR (e.g. localhost) and exchanges endpoint via c10d default store."""
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import Glm52WeightBinder
        from triton_dist.mega_kernel_ascend.models_blade.runtime import SymmetricShmemArena

        cfg = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=1, first_k_dense_replace=2,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, max_position_embeddings=2048,
        )
        p = build_glm52_target_program(cfg, tokens=4, num_blocks=4, max_blocks=4, index_rope_table_len=256)
        plan = compile_program(p, CompileRequest(target=TargetSpec.ascend_950()))
        _, w_raw = _make_dummy_buffers_with_derivers(plan, cfg)
        # Ensure kv_b_proj source key exists and triggers derived view materialization
        self.assertIn("model.layers.0.self_attn.kv_b_proj.weight", w_raw)

        w_specs = plan.program.weights
        # Default release_sources=False preserves all caller keys untouched
        w_keep = dict(w_raw)
        binder_keep = Glm52WeightBinder()
        binder_keep.resolve(w_keep, w_specs)
        self.assertIn("model.layers.0.self_attn.kv_b_proj.weight", w_keep)

        # Explicit release_sources=True (used only on runtime-owned checkpoint dicts) releases replaced source keys
        w_owned = dict(w_raw)
        binder_rel = Glm52WeightBinder()
        binder_rel.resolve(w_owned, w_specs, release_sources=True)
        self.assertNotIn("model.layers.0.self_attn.kv_b_proj.weight", w_owned)

        # SymmetricShmemArena.create_aclshmem resolves localhost -> IPv4 literal
        captured = {}

        class _Opt:
            data_op_engine_type = None

        class _Attr:
            def __init__(self):
                self.my_rank = -1
                self.n_ranks = -1
                self.local_mem_size = 0
                self.ip_port = ""
                self.option_attr = _Opt()

        class _Eng:
            MTE = "MTE"

        class _Ash:
            InitAttr = _Attr
            OpEngineType = _Eng
            set_conf_store_tls = staticmethod(lambda e, c: 0)
            aclshmem_init = staticmethod(lambda a: (captured.setdefault("ip_port", a.ip_port), 0)[1])
            aclshmem_create_tensor = staticmethod(lambda s, *, dtype, device_id: torch.empty(s, dtype=dtype))
            aclshmem_free_tensor = staticmethod(lambda t: None)
            aclshmem_finalize = staticmethod(lambda: None)

        prev_addr = os.environ.get("ASH_MASTER_ADDR")
        prev_port = os.environ.get("ASH_MASTER_PORT")
        try:
            os.environ["ASH_MASTER_ADDR"] = "localhost"
            os.environ["ASH_MASTER_PORT"] = "29876"
            arena = SymmetricShmemArena.create_aclshmem(
                rank=0, world_size=1, device="npu:0", heap_bytes=4096, endpoint=None, ash_module=_Ash
            )
            arena.close()
        finally:
            if prev_addr is None:
                os.environ.pop("ASH_MASTER_ADDR", None)
            else:
                os.environ["ASH_MASTER_ADDR"] = prev_addr
            if prev_port is None:
                os.environ.pop("ASH_MASTER_PORT", None)
            else:
                os.environ["ASH_MASTER_PORT"] = prev_port
        self.assertEqual(captured["ip_port"], "tcp://127.0.0.1:29876")

    def test_q6r2_mtp_reload_invalidates_only_mtp_and_exported_symbol_options_isolated(self):
        """Q6R2 (P1 #2 + P1 #3):
        1. mtp_load_weights(B) invalidates prepared MTP entries (preserving target entry identity),
           re-resolves same-bucket MTP weight slots to B, and rejects reload while Session is frozen.
        2. Mixed matmul_colmajor + matmul_f32_bf16 with explicit exported_libraries objects compiles
           outer worker options cleanly on both aicpu and decentralized with both objects linked.
        """
        import tempfile
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import (
            Glm52BucketSpec,
            Glm52TargetRuntime,
            build_glm52_mtp_hidden_only_program,
        )
        from triton_dist.mega_kernel_ascend.models_blade.runtime.linker import collect_compile_options

        target = TargetSpec.ascend_950()
        cfg = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=1, first_k_dense_replace=2,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, max_position_embeddings=2048,
            num_nextn_predict_layers=1, disable_communication=True,
        )

        # --- Part 1: P1 #2 mtp_load_weights invalidates prepared MTP entries, preserves target ---
        b_tgt = Glm52BucketSpec(tokens=4, num_blocks=4, max_blocks=4, index_rope_table_len=256)
        p_tgt = build_glm52_target_program(cfg, tokens=4, num_blocks=4, max_blocks=4, index_rope_table_len=256, entry=b_tgt.entry_name)
        io_tgt, w_tgt = _make_dummy_buffers_with_derivers(compile_program(p_tgt, CompileRequest(target=target)), cfg)
        p_mtp = build_glm52_mtp_hidden_only_program(cfg, tokens=2, num_blocks=4, max_blocks=4, index_rope_table_len=256)
        io_mtp, w_mtp_a = _make_dummy_buffers_with_derivers(compile_program(p_mtp, CompileRequest(target=target)), cfg)
        _, w_mtp_b = _make_dummy_buffers_with_derivers(compile_program(p_mtp, CompileRequest(target=target)), cfg)

        # Pick a direct MTP weight key with two real distinct tensors A vs B
        probe_key = next(k for k in w_mtp_a if k.startswith("model.layers.1.") and k.endswith("enorm.weight"))
        t_a = torch.ones((cfg.hidden_size,), dtype=torch.bfloat16)
        t_b = torch.full((cfg.hidden_size,), 2.0, dtype=torch.bfloat16)
        w_mtp_a[probe_key] = t_a
        w_mtp_b[probe_key] = t_b
        ptr_a = int(t_a.data_ptr())
        ptr_b = int(t_b.data_ptr())
        self.assertNotEqual(ptr_a, ptr_b)

        rt = Glm52TargetRuntime(cfg, target=target, device="cpu", launch_hook=lambda *a, **k: None)
        rt._weights = dict(w_tgt)
        tgt_prepared_before = rt.prepare_bucket(b_tgt, io_tgt, weight_buffers=rt._weights)
        tgt_entry = b_tgt.entry_name
        self.assertIs(rt._session.get_prepared_entry(tgt_entry), tgt_prepared_before)

        rt.mtp_load_weights(w_mtp_a)
        mtp_prepared_a = rt.prepare_mtp("hidden_only", io_buffers=io_mtp, weight_buffers=rt._mtp_weight_map(), tokens=2, num_blocks=4, max_blocks=4, index_rope_table_len=256)
        mtp_entry = mtp_prepared_a.entry
        probe_vid = mtp_prepared_a.plan.program.weights[probe_key].value_id
        probe_sid = mtp_prepared_a.plan.memory.value_to_slot_id[probe_vid]
        self.assertEqual(mtp_prepared_a.instance.bindings[probe_sid].data_ptr, ptr_a)

        # Reload with weights B: must evict stale MTP entry while keeping target entry identical
        rt.mtp_load_weights(w_mtp_b)
        self.assertIs(rt._session.get_prepared_entry(tgt_entry), tgt_prepared_before)
        self.assertIsNone(rt._session.get_prepared_entry(mtp_entry))

        # Re-preparing the same MTP bucket must now bind lowered weight slot directly to B
        mtp_prepared_b = rt.prepare_mtp("hidden_only", io_buffers=io_mtp, weight_buffers=rt._mtp_weight_map(), tokens=2, num_blocks=4, max_blocks=4, index_rope_table_len=256)
        self.assertEqual(mtp_prepared_b.entry, mtp_entry)
        self.assertEqual(mtp_prepared_b.instance.bindings[probe_sid].data_ptr, ptr_b)
        self.assertIs(rt._session.get_prepared_entry(tgt_entry), tgt_prepared_before)

        # Frozen session must reject mtp_load_weights atomically without dropping existing weights
        rt.freeze()
        with self.assertRaisesRegex(RuntimeError, "frozen"):
            rt.mtp_load_weights(w_mtp_a)
        cur_ptr = rt._mtp_weights[probe_key][0] if isinstance(rt._mtp_weights[probe_key], tuple) else int(rt._mtp_weights[probe_key].data_ptr())
        self.assertEqual(cur_ptr, ptr_b)
        rt.close()

        # --- Part 2: P1 #3 explicit exported_symbol objects must not propagate op compile options ---
        g = GraphBuilder("mix_exported_colmajor_f32")
        x = g.input("x", (8, 512), DType.BF16)
        w1 = g.weight("w1", (256, 512), DType.BF16)
        w2 = g.weight("w2", (64, 512), DType.BF16)
        y1 = g.op("matmul_colmajor", (x, w1), (("y1", (8, 256), DType.BF16),))[0]
        y2 = g.op("matmul_f32_bf16", (x, w2), (("y2", (8, 64), DType.FP32),))[0]
        g.output("y1", y1)
        g.output("y2", y2)
        prog = g.finish()

        with tempfile.TemporaryDirectory() as td:
            obj_cm = Path(td) / "matmul_colmajor.o"
            obj_f32 = Path(td) / "matmul_f32_bf16.o"
            obj_cm.write_bytes(b"\x7fELF_FAKE_COLMAJOR_OBJ")
            obj_f32.write_bytes(b"\x7fELF_FAKE_F32_OBJ")
            exported = {
                "matmul_colmajor": str(obj_cm),
                "matmul_f32_bf16": str(obj_f32),
            }
            for backend in ("aicpu", "decentralized"):
                plan = compile_program(
                    prog,
                    CompileRequest(target=target, execution_backend=backend, exported_libraries=exported),
                )
                opts = collect_compile_options(plan.launch_spec)
                self.assertTrue(opts["disable_auto_inject_block_sync"])
                self.assertNotIn("unit_flag", opts)
                self.assertNotIn("disable_hivm_auto_inject_sync", opts)
                self.assertEqual(set(opts["extern_device_objects"]), {str(obj_cm), str(obj_f32)})
                for art in plan.launch_spec.linked_artifacts:
                    self.assertEqual(art.source_kind, "exported_symbol")
                    self.assertEqual(dict(art.compiler_options), {})

        # --- Part 3: capture_boundaries exposes q_a_scale with 2D shape and torch.float8_e8m0fnu ---
        b_cap = Glm52BucketSpec(tokens=4, num_blocks=4, max_blocks=4, index_rope_table_len=256, capture_boundaries=True)
        rt_cap = Glm52TargetRuntime(cfg, target=target, device="cpu", launch_hook=lambda *a, **k: None)
        rt_cap.prepare_bucket(b_cap, io_tgt, weight_buffers=w_tgt)
        rt_cap.forward(b_cap.entry_name, named_buffers=io_tgt)
        q_sc = rt_cap.last_outputs["model.layers.0.self_attn.q_a_scale"]
        self.assertEqual(q_sc.dtype, torch.float8_e8m0fnu)
        self.assertEqual(tuple(q_sc.shape), (4, ((cfg.q_lora_rank + 63) // 64) * 2))
        rt_cap.close()

    def test_q6r3_mtp_cfg_reset_replay_skip_and_multirank_barrier(self):
        """Q6 R3 regressions: MTP _mtp_cfg reset on 78->base reload, zero static regen on frozen replay, and multi-rank caller barrier."""
        import dataclasses
        import importlib.util
        import tempfile
        import unittest.mock as mock
        import torch

        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import (
            Glm52BucketSpec,
            Glm52TargetRuntime,
            build_glm52_mtp_hidden_only_program,
            build_glm52_target_program,
        )
        from triton_dist.mega_kernel_ascend.models_blade.runtime import (
            AsyncCompletionHandle,
            DeviceBackendExecutor,
        )
        from triton_dist.mega_kernel_ascend.models_blade.serving import make_image_compiler
        import triton_dist.mega_kernel_ascend.models_blade.runtime.executor as executor_mod

        target = TargetSpec.ascend_950()

        # --- Part 1: R2 #2 mtp_load_weights resets _mtp_cfg on 78 -> base reload ---
        cfg_base = Glm52Config(
            hidden_size=1024, vocab_size=2048, num_hidden_layers=2, first_k_dense_replace=2,
            intermediate_size=1024, moe_intermediate_size=512, num_attention_heads=16,
            q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
            v_head_dim=256, index_n_heads=32, index_head_dim=128, index_topk=128,
            index_topk_freq=2, index_skip_topk_offset=1, max_position_embeddings=2048,
            num_nextn_predict_layers=1, index_share_for_mtp_iteration=False,
            disable_communication=True,
        )
        cfg_78 = dataclasses.replace(
            cfg_base,
            mtp_layer_start=78,
            num_nextn_predict_layers=2,
            index_share_for_mtp_iteration=True,
        )

        b_tgt = Glm52BucketSpec(tokens=4, num_blocks=4, max_blocks=4, index_rope_table_len=256)
        p_tgt = build_glm52_target_program(
            cfg_base, tokens=4, num_blocks=4, max_blocks=4, index_rope_table_len=256, entry=b_tgt.entry_name
        )
        io_tgt, w_tgt = _make_dummy_buffers_with_derivers(compile_program(p_tgt, CompileRequest(target=target)), cfg_base)

        p_mtp_78 = build_glm52_mtp_hidden_only_program(
            cfg_78, tokens=2, num_blocks=4, max_blocks=4, index_rope_table_len=256
        )
        io_mtp_78, w_mtp_78 = _make_dummy_buffers_with_derivers(
            compile_program(p_mtp_78, CompileRequest(target=target)), cfg_78
        )
        p_mtp_base = build_glm52_mtp_hidden_only_program(
            cfg_base, tokens=2, num_blocks=4, max_blocks=4, index_rope_table_len=256
        )
        io_mtp_base, w_mtp_base = _make_dummy_buffers_with_derivers(
            compile_program(p_mtp_base, CompileRequest(target=target)), cfg_base
        )
        probe_b = torch.full((cfg_base.hidden_size,), 3.0, dtype=torch.bfloat16)
        w_mtp_base["model.layers.2.enorm.weight"] = probe_b
        ptr_b = int(probe_b.data_ptr())

        @dataclasses.dataclass
        class _OverrideMtpArgs:
            num_hidden_layers: int = 78
            num_nextn_predict_layers: int = 2
            index_share_for_mtp_iteration: bool = True

        rt = Glm52TargetRuntime(cfg_base, target=target, device="cpu", launch_hook=lambda *a, **k: None)
        rt._weights = dict(w_tgt)
        tgt_before = rt.prepare_bucket(b_tgt, io_tgt, weight_buffers=rt._weights)

        rt.mtp_load_weights(w_mtp_78, model_args=_OverrideMtpArgs())
        self.assertEqual(rt._effective_mtp_cfg().effective_mtp_layer_start, 78)
        self.assertEqual(rt._effective_mtp_cfg().num_nextn_predict_layers, 2)
        self.assertTrue(rt._effective_mtp_cfg().index_share_for_mtp_iteration)
        prep_78 = rt.prepare_mtp(
            "hidden_only", io_buffers=io_mtp_78, weight_buffers=rt._mtp_weight_map(),
            tokens=2, num_blocks=4, max_blocks=4, index_rope_table_len=256,
        )
        self.assertIn("mtp.layer.78.kv_cache", prep_78.plan.program.states)

        # Reload with layer-2 weights and model_args=None: must reset _mtp_cfg completely back to cfg_base
        rt.mtp_load_weights(w_mtp_base)
        self.assertEqual(rt._effective_mtp_cfg().effective_mtp_layer_start, 2)
        self.assertEqual(rt._effective_mtp_cfg().num_nextn_predict_layers, 1)
        self.assertFalse(rt._effective_mtp_cfg().index_share_for_mtp_iteration)
        self.assertIs(rt._session.get_prepared_entry(b_tgt.entry_name), tgt_before)

        prep_base = rt.prepare_mtp(
            "hidden_only", io_buffers=io_mtp_base, weight_buffers=rt._mtp_weight_map(),
            tokens=2, num_blocks=4, max_blocks=4, index_rope_table_len=256,
        )
        self.assertIn("mtp.layer.2.kv_cache", prep_base.plan.program.states)
        self.assertNotIn("mtp.layer.78.kv_cache", prep_base.plan.program.states)
        self.assertIn("model.layers.2.enorm.weight", prep_base.plan.program.weights)
        vid_b = prep_base.plan.program.weights["model.layers.2.enorm.weight"].value_id
        sid_b = prep_base.plan.memory.value_to_slot_id[vid_b]
        self.assertEqual(prep_base.instance.bindings[sid_b].data_ptr, ptr_b)
        self.assertIs(rt._session.get_prepared_entry(b_tgt.entry_name), tgt_before)
        rt.close()

        # --- Part 2: R2 #5b frozen replay skips worker_source regen & AICPU static graph serialization ---
        g = GraphBuilder("frozen_replay_skip")
        gx = g.input("x", (4, 16), DType.BF16)
        gy = g.input("y", (4, 16), DType.BF16)
        gz = g.op("add", (gx, gy), (("z", (4, 16), DType.BF16),))[0]
        g.output("z", gz)
        prog = g.finish()

        class _FakeAicpuSession:
            def __init__(self):
                self.addr_updates = []
                self.run_count = 0

            def update_external_addrs(self, updates, owners=None):
                self.addr_updates.append(dict(updates))

            def run(self, stream_addr, meta_out):
                self.run_count += 1
                return AsyncCompletionHandle(query_fn=lambda: True, sync_fn=lambda: None)

            def runtime_report(self):
                return {"device_id": 0, "aic_context": 1, "aic_stream": 0}

            def close(self):
                pass

        class _FakeAicpuLauncher:
            def __init__(self, sess_box):
                self._sess_box = sess_box

            def build(self, **kwargs):
                s = _FakeAicpuSession()
                self._sess_box.append(s)
                return s

        class _FakeDecKernel:
            def __init__(self):
                self.launch_count = 0

            def launch_async(self, grid, stream_id, *args):
                self.launch_count += 1
                return AsyncCompletionHandle(query_fn=lambda: True, sync_fn=lambda: None)

        orig_gen = executor_mod.generate_backend_kernel_source
        orig_og = executor_mod.serialize_launch_spec_opgraph
        orig_tg = executor_mod.serialize_launch_spec_tilegraph

        for backend in ("aicpu", "decentralized"):
            counts = {"gen": 0, "og": 0, "tg": 0}
            sess_box: list[_FakeAicpuSession] = []
            dec_kernel = _FakeDecKernel()

            def _count_gen(spec):
                counts["gen"] += 1
                return orig_gen(spec)

            def _count_og(spec, ptrs):
                counts["og"] += 1
                return orig_og(spec, ptrs)

            def _count_tg(spec):
                counts["tg"] += 1
                return orig_tg(spec)

            def _fake_compile(ast_src, triton_target, opts, _backend=backend, _dec=dec_kernel):
                return "/tmp/fake_q6r3.npubin" if _backend == "aicpu" else _dec

            with (
                tempfile.TemporaryDirectory() as td,
                mock.patch.object(executor_mod, "generate_backend_kernel_source", side_effect=_count_gen),
                mock.patch.object(executor_mod, "serialize_launch_spec_opgraph", side_effect=_count_og),
                mock.patch.object(executor_mod, "serialize_launch_spec_tilegraph", side_effect=_count_tg),
            ):
                exe = DeviceBackendExecutor(
                    launcher_factory=(lambda: _FakeAicpuLauncher(sess_box)) if backend == "aicpu" else None,
                    compile_fn=_fake_compile,
                )
                sess = Session(executor=exe, image_compiler=make_image_compiler(cache_dir=td))
                sess.register_program(prog)
                tx1 = torch.ones((4, 16), dtype=torch.bfloat16)
                ty1 = torch.full((4, 16), 2.0, dtype=torch.bfloat16)
                tz1 = torch.zeros((4, 16), dtype=torch.bfloat16)
                bufs1 = {
                    "x": (int(tx1.data_ptr()), tx1.numel() * tx1.element_size(), tx1),
                    "y": (int(ty1.data_ptr()), ty1.numel() * ty1.element_size(), ty1),
                    "z": (int(tz1.data_ptr()), tz1.numel() * tz1.element_size(), tz1),
                }
                sess.prepare(
                    "frozen_replay_skip",
                    CompileRequest(target=target, execution_backend=backend),
                    bufs1,
                )
                self.assertEqual(counts["gen"], 1)
                if backend == "aicpu":
                    self.assertEqual(counts["og"], 1)
                    self.assertEqual(counts["tg"], 1)
                sess.freeze()
                counts["gen"] = counts["og"] = counts["tg"] = 0

                # Replay 1: identical addresses -> 0 regen, 0 graph serialization
                sess.run("frozen_replay_skip", named_buffers=bufs1)
                self.assertEqual(counts, {"gen": 0, "og": 0, "tg": 0})

                # Replay 2: changed address -> still 0 worker_source regen & 0 static graph serialization,
                # while new address reaches native session / lowered slot pointers!
                tx2 = torch.full((4, 16), 5.0, dtype=torch.bfloat16)
                bufs2 = dict(bufs1, x=(int(tx2.data_ptr()), tx2.numel() * tx2.element_size(), tx2))
                self.assertNotEqual(int(tx2.data_ptr()), int(tx1.data_ptr()))
                sess.run("frozen_replay_skip", named_buffers=bufs2)
                self.assertEqual(counts, {"gen": 0, "og": 0, "tg": 0})
                if backend == "aicpu":
                    self.assertEqual(sess_box[0].run_count, 2)
                    self.assertEqual(len(sess_box[0].addr_updates), 1)
                    self.assertIn(int(tx2.data_ptr()), sess_box[0].addr_updates[0].values())
                else:
                    self.assertEqual(dec_kernel.launch_count, 2)
                    self.assertIn(int(tx2.data_ptr()), exe.last_prepared_image.slot_pointers.values())
                sess.close()

        # --- Part 3: R2 #1 multi-rank caller barrier fires strictly after synchronize() ---
        gp_path = Path(__file__).resolve().parents[1] / "models" / "test_glm5_2_golden_pipeline.py"
        spec = importlib.util.spec_from_file_location("_q6r3_golden_pipeline_mod", gp_path)
        assert spec is not None and spec.loader is not None
        gp_mod = importlib.util.module_from_spec(spec)
        gp_dir = str(gp_path.parent)
        added_gp_dir = gp_dir not in sys.path
        if added_gp_dir:
            sys.path.insert(0, gp_dir)
        try:
            spec.loader.exec_module(gp_mod)
        finally:
            if added_gp_dir:
                try:
                    sys.path.remove(gp_dir)
                except ValueError:
                    pass

        events: list[str] = []

        class _FakeNpuMod:
            @staticmethod
            def synchronize():
                events.append("sync")

        class _FakeTorchMod:
            npu = _FakeNpuMod()

        with (
            mock.patch.object(torch.distributed, "is_available", return_value=True),
            mock.patch.object(torch.distributed, "is_initialized", return_value=True),
            mock.patch.object(torch.distributed, "barrier", side_effect=lambda: events.append("barrier")),
        ):
            gp_mod._device_timed_call(_FakeTorchMod(), lambda: events.append("call"), enabled=False, collective_barrier=False)
            self.assertEqual(events, ["call", "sync"])
            events.clear()
            gp_mod._device_timed_call(_FakeTorchMod(), lambda: events.append("call"), enabled=False, collective_barrier=True)
            self.assertEqual(events, ["call", "sync", "barrier"])


if __name__ == "__main__":
    unittest.main()
