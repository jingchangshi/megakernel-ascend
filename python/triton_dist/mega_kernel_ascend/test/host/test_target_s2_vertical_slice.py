# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host vertical-slice tests for S2 (Matmul -> Add end-to-end, footprint parity, conflict feedback)."""
from __future__ import annotations

import unittest

from triton_dist.mega_kernel_ascend.models_blade.ir import GraphBuilder, SymDim
from triton_dist.mega_kernel_ascend.models_blade.operators import UnsupportedRegion
from triton_dist.mega_kernel_ascend.models_blade.planning import (
    CompilationFailure,
    CompileRequest,
    compile_program,
)
from triton_dist.mega_kernel_ascend.models_blade.scheduling import ScheduleConflict
from triton_dist.mega_kernel_ascend.models_blade.target import DType, MemoryPool, TargetSpec


def _build_matmul_add_program(m: int | SymDim = 256, k: int = 512, n: int = 512):
    g = GraphBuilder(entry="matmul_add_slice")
    x = g.input("x", (m, k), DType.BF16)
    w = g.weight("proj.weight", (k, n), DType.BF16)
    r = g.input("residual", (m, n), DType.BF16)
    y = g.matmul(x, w, name="y")
    z = g.add(y, r, name="z")
    g.output("result", z)
    return g.finish()


class TargetS2VerticalSliceTests(unittest.TestCase):
    def test_matmul_add_end_to_end_both_backends_without_legacy_builder(self):
        T = SymDim("T", min_val=1, max_val=4096)
        prog = _build_matmul_add_program(m=T, k=512, n=512)
        target = TargetSpec.ascend_950()

        for backend in ("decentralized", "aicpu"):
            req = CompileRequest(
                target=target,
                dim_bindings={"T": 256},
                execution_backend=backend,
                op_constraints={
                    "matmul": {"TILE_M": 128, "TILE_N": 128},
                    "add": {"TILE_ROWS": 10},
                },
            )
            plan = compile_program(prog, req)
            self.assertEqual(plan.entry, "matmul_add_slice")
            self.assertEqual(plan.cost_report.status, "NotEstimated")
            self.assertEqual(plan.cost_report.op_count, 2)
            # 8 matmul tiles + 26 add tiles = 34 tasks
            self.assertEqual(plan.cost_report.task_count, 34)
            self.assertEqual(plan.cost_report.raw_dependency_edges, 108)
            self.assertEqual(plan.cost_report.max_task_predecessors, 8)
            self.assertEqual(plan.launch_spec.backend, backend)
            self.assertEqual(len(plan.schedule.ordered_task_ids), 34)
            if backend == "decentralized":
                self.assertEqual(plan.schedule.control_metadata["launch_mode"], "mix")
                # AIC tasks load += 2 (8 * 2 = 16); AIV tasks load += 1 (26 * 1 = 26); total load = 42.
                self.assertEqual(sum(plan.schedule.worker_loads.values()), 8 * 2 + 26 * 1)
                # Critical path height: matmul(2) + add(1) = 3 for matmul tiles, 1 for add tiles.
                self.assertEqual(plan.cost_report.max_critical_path_height, 3)

    def test_outer_tile_footprint_regression_128x128_and_64x256(self):
        """Verify exact raw dependency intersections (108, 8) and (58, 4) for 256x512x512 BF16."""
        prog = _build_matmul_add_program(m=256, k=512, n=512)
        target = TargetSpec.ascend_950()

        plan_128 = compile_program(
            prog,
            CompileRequest(
                target=target,
                execution_backend="decentralized",
                op_constraints={
                    "matmul": {"TILE_M": 128, "TILE_N": 128},
                    "add": {"TILE_ROWS": 10},
                },
            ),
        )
        self.assertEqual(plan_128.cost_report.raw_dependency_edges, 108)
        self.assertEqual(plan_128.cost_report.max_task_predecessors, 8)

        plan_64 = compile_program(
            prog,
            CompileRequest(
                target=target,
                execution_backend="decentralized",
                op_constraints={
                    "matmul": {"TILE_M": 64, "TILE_N": 256},
                    "add": {"TILE_ROWS": 10},
                },
            ),
        )
        self.assertEqual(plan_64.cost_report.raw_dependency_edges, 58)
        self.assertEqual(plan_64.cost_report.max_task_predecessors, 4)
        self.assertNotEqual(plan_128.plan_key, plan_64.plan_key)

    def test_tiling_packed_args_parity_with_baseline_tiling_plugins(self):
        """Read-only Oracle check against baseline tiling plugins (no legacy production dependency)."""
        import torch
        from triton_dist.mega_kernel_ascend.models_blade.tiling import (
            HardwareProfile,
            TilingProblem,
            TilingRequest,
            get_tiling_spec,
        )
        from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import resolve_request
        from triton_dist.mega_kernel_ascend.models_blade.tensor_meta import ShapeTensor

        prog = _build_matmul_add_program(m=256, k=512, n=512)
        plan = compile_program(
            prog,
            CompileRequest(
                target=TargetSpec.ascend_950(),
                op_constraints={
                    "matmul": {"TILE_M": 128, "TILE_N": 128},
                    "add": {"TILE_ROWS": 10},
                },
            ),
        )
        # Baseline matmul & add tiling plugins on identical shapes.
        hw = HardwareProfile.pinned("950")
        x = ShapeTensor((256, 512), torch.bfloat16)
        w = ShapeTensor((512, 512), torch.bfloat16)
        y = ShapeTensor((256, 512), torch.bfloat16)
        r = ShapeTensor((256, 512), torch.bfloat16)
        z = ShapeTensor((256, 512), torch.bfloat16)

        mm_base = resolve_request(
            get_tiling_spec("matmul.mn.kn"),
            TilingProblem(op_type="matmul", inputs=(x, w), outputs=(y,), hardware=hw, intended_block_dim=28),
            TilingRequest(tile_geometry={"TILE_M": 128, "TILE_N": 128}),
        )
        add_base = resolve_request(
            get_tiling_spec("add.rows"),
            TilingProblem(op_type="add", inputs=(y, r), outputs=(z,), hardware=hw, intended_block_dim=28),
            TilingRequest(tile_geometry={"TILE_ROWS": 10}),
        )

        mm_new = plan.variants[prog.ops[0].id]
        add_new = plan.variants[prog.ops[1].id]
        self.assertEqual(mm_new.tile_count, mm_base.runtime.tilecnt)
        self.assertEqual(mm_new.packed_args, mm_base.packed_args)
        self.assertEqual(add_new.tile_count, add_base.runtime.tilecnt)
        self.assertEqual(add_new.packed_args, add_base.packed_args)

    def test_conflict_feedback_without_callback_or_input_mutation(self):
        """Two independent queries (over-constrained vs legal budget) never mutate Program/Request."""
        g = GraphBuilder(entry="matmul_allreduce_add")
        x = g.input("x", (256, 512), DType.BF16)
        w = g.weight("w", (512, 512), DType.BF16)
        r = g.input("r", (256, 512), DType.BF16)
        y = g.matmul(x, w, name="y")
        (ar,) = g.op("all_reduce", (y,), (("ar", (256, 512), DType.BF16),), attrs={"world_size": 8})
        z = g.add(ar, r, name="z")
        g.output("result", z)
        prog = g.finish()
        prog_repr = repr(prog)

        target = TargetSpec.ascend_950()
        # Tight budget: 2 core groups -> 4 AIVs < 8 required concurrent collective tiles.
        bad_req = CompileRequest(
            target=target,
            execution_backend="decentralized",
            core_group_budget=2,
            op_constraints={"all_reduce": {"tile_count": 8}},
        )
        bad_req_repr = repr(bad_req)
        with self.assertRaises(CompilationFailure) as ctx:
            compile_program(prog, bad_req)
        self.assertEqual(ctx.exception.stage, "scheduling")
        self.assertIsInstance(ctx.exception.detail, ScheduleConflict)
        conflict: ScheduleConflict = ctx.exception.detail
        self.assertEqual(conflict.code, "CO_RESIDENCY_EXCEEDED")
        self.assertEqual(conflict.required_workers, 8)
        self.assertEqual(conflict.available_workers, 4)
        # Source program and request untouched.
        self.assertEqual(repr(prog), prog_repr)
        self.assertEqual(repr(bad_req), bad_req_repr)

        # Legal budget: 4 core groups -> 8 AIVs == 8 concurrent collective tiles.
        ok_req = CompileRequest(
            target=target,
            execution_backend="decentralized",
            core_group_budget=4,
            op_constraints={"all_reduce": {"tile_count": 8}},
        )
        plan = compile_program(prog, ok_req)
        self.assertEqual(repr(prog), prog_repr)
        ar_group = plan.schedule.collective_groups[prog.ops[1].id]
        self.assertEqual(len(ar_group), 8)

    def test_memory_reuse_emits_required_order_edges_verified_by_scheduler(self):
        g = GraphBuilder(entry="three_stage_reuse")
        x = g.input("x", (128, 256), DType.BF16)
        w1 = g.weight("w1", (256, 256), DType.BF16)
        w2 = g.weight("w2", (256, 256), DType.BF16)
        r = g.input("r", (128, 256), DType.BF16)
        a = g.matmul(x, w1, name="a")       # recyclable slot 0
        b = g.add(a, r, name="b")           # consumes a -> releases slot 0; allocates slot 1
        c = g.matmul(b, w2, name="c")       # can reuse slot 0 with required_order (b -> c)!
        out = g.add(c, r, name="out")       # external output
        g.output("out", out)
        prog = g.finish()

        target = TargetSpec.ascend_950()
        plan_reuse = compile_program(prog, CompileRequest(target=target, memory_reuse=True))
        plan_no_reuse = compile_program(prog, CompileRequest(target=target, memory_reuse=False))

        self.assertIn(c.id, plan_reuse.memory.reused_values)
        self.assertEqual(plan_reuse.memory.slot_offsets[a.id][1], plan_reuse.memory.slot_offsets[c.id][1])
        self.assertGreater(len(plan_reuse.memory.required_order), 0)
        self.assertLess(
            plan_reuse.memory.pool_bytes[MemoryPool.RECYCLABLE_GM],
            plan_no_reuse.memory.pool_bytes[MemoryPool.RECYCLABLE_GM],
        )
        self.assertEqual(plan_no_reuse.memory.reused_values, ())
        self.assertNotEqual(plan_reuse.plan_key, plan_no_reuse.plan_key)

    def test_unsupported_operator_returns_structured_rejection(self):
        g = GraphBuilder(entry="unsupported_op")
        x = g.input("x", (37, 8, 64), DType.BF16)
        (y,) = g.op("token_mix", (x,), (("y", (37, 8, 64), DType.BF16),), attrs={"heads": 4})
        g.output("y", y)
        prog = g.finish()

        with self.assertRaises(CompilationFailure) as ctx:
            compile_program(prog, CompileRequest(target=TargetSpec.ascend_950()))
        self.assertEqual(ctx.exception.stage, "operators")
        self.assertIsInstance(ctx.exception.detail, UnsupportedRegion)
        self.assertEqual(ctx.exception.detail.op, "token_mix")

    def test_sliced_view_coordinate_frame_preserves_exact_producer_tiles(self):
        """Q2 #1: add(view(matmul(256x512), byte_offset=128*512*2)) depends on tiles {4,5,6,7}."""
        g = GraphBuilder(entry="sliced_view_dep")
        x = g.input("x", (256, 512), DType.BF16)
        w = g.weight("w", (512, 512), DType.BF16)
        r1 = g.input("r1", (128, 512), DType.BF16)
        y = g.matmul(x, w, name="y")
        y1 = g.view(y, shape=(128, 512), byte_offset=128 * 512 * 2, name="y_lower_half")
        z = g.add(y1, r1, name="z")
        g.output("z", z)
        prog = g.finish()

        plan = compile_program(
            prog,
            CompileRequest(
                target=TargetSpec.ascend_950(),
                op_constraints={
                    "matmul": {"TILE_M": 128, "TILE_N": 128},
                    "add": {"TILE_ROWS": 128},
                },
            ),
        )
        add_tasks = [t for t in plan.tasks if t.op_id == prog.ops[1].id]
        self.assertEqual(len(add_tasks), 1)
        self.assertEqual(add_tasks[0].predecessors, (4, 5, 6, 7))

        # Non-scalar live object in OpNode.attrs must be rejected; GraphBuilder.const is deleted.
        g_bad = GraphBuilder(entry="bad_attr")
        a = g_bad.input("a", (4, 8), DType.BF16)
        with self.assertRaises(TypeError):
            g_bad.op("add", (a, a), (("o", (4, 8), DType.BF16),), attrs={"live_obj": object()})
        self.assertFalse(hasattr(GraphBuilder, "const"))

    def test_plan_key_distinguishes_concrete_shapes_and_op_attrs(self):
        """Q2 #2: changing M or world_size with identical entry & geometry produces distinct plan_key."""
        target = TargetSpec.ascend_950()
        p256 = _build_matmul_add_program(m=256, k=512, n=512)
        p512 = _build_matmul_add_program(m=512, k=512, n=512)
        req = CompileRequest(
            target=target,
            op_constraints={"matmul": {"TILE_M": 128, "TILE_N": 128}, "add": {"TILE_ROWS": 16}},
        )
        self.assertNotEqual(compile_program(p256, req).plan_key, compile_program(p512, req).plan_key)

        def _ar_prog(ws: int):
            g = GraphBuilder(entry="ar_only")
            x = g.input("x", (16, 64), DType.BF16)
            (y,) = g.op("all_reduce", (x,), (("y", (16, 64), DType.BF16),), attrs={"world_size": ws})
            g.output("y", y)
            return g.finish()

        req_ar = CompileRequest(target=target)
        self.assertNotEqual(
            compile_program(_ar_prog(2), req_ar).plan_key,
            compile_program(_ar_prog(4), req_ar).plan_key,
        )

    def test_unpinned_default_tiling_and_td_artifact_options_match_baseline(self):
        """Q2 #3 & #4: unpinned default matmul/add match baseline; ascendc rejected without native tiler."""
        import torch
        from triton_dist.mega_kernel_ascend.models_blade.tiling import (
            HardwareProfile,
            TilingProblem,
            TilingRequest,
            get_tiling_spec,
        )
        from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import resolve_request
        from triton_dist.mega_kernel_ascend.models_blade.tensor_meta import ShapeTensor

        prog = _build_matmul_add_program(m=256, k=512, n=512)
        plan = compile_program(prog, CompileRequest(target=TargetSpec.ascend_950()))
        mm_new = plan.variants[prog.ops[0].id]
        add_new = plan.variants[prog.ops[1].id]

        hw = HardwareProfile.pinned("950")
        x = ShapeTensor((256, 512), torch.bfloat16)
        w = ShapeTensor((512, 512), torch.bfloat16)
        y = ShapeTensor((256, 512), torch.bfloat16)
        mm_base = resolve_request(
            get_tiling_spec("matmul.mn.kn"),
            TilingProblem(op_type="matmul", inputs=(x, w), outputs=(y,), hardware=hw, intended_block_dim=28),
            TilingRequest(),
        )
        self.assertEqual(dict(mm_new.ref.inner_block), dict(mm_base.selection.inner_block))
        self.assertEqual(dict(mm_new.tile_geometry), dict(mm_base.selection.tile_geometry))
        self.assertEqual(mm_new.tile_count, mm_base.runtime.tilecnt)
        self.assertEqual(mm_new.packed_args, mm_base.packed_args)

        # TD artifact compiler_options & constexprs match tasks/{elementwise,linear}.py.
        add_art = plan.artifacts[add_new.ref.variant_id]
        self.assertEqual(dict(add_art.compiler_options), {"num_stages": 1})

        g_col = GraphBuilder(entry="colmajor")
        xc = g_col.input("x", (64, 512), DType.BF16)
        wc = g_col.weight("w", (256, 512), DType.BF16)
        yc = g_col.matmul(xc, wc, colmajor_b=True, name="yc")
        g_col.output("yc", yc)
        plan_col = compile_program(g_col.finish(), CompileRequest(target=TargetSpec.ascend_950()))
        col_var = next(iter(plan_col.variants.values()))
        col_art = plan_col.artifacts[col_var.ref.variant_id]
        self.assertEqual(col_art.constexprs["K"], 512)
        self.assertEqual(
            dict(col_art.compiler_options),
            {"unit_flag": False, "disable_hivm_auto_inject_sync": True},
        )

        # AscendC provider must NOT fabricate TD packed_args when native tiler is absent
        # (isolate native-lib-missing case explicitly so this test stays valid on both CPU host and built NPU).
        from unittest import mock

        with mock.patch(
            "triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._ext_loader._load_module",
            side_effect=FileNotFoundError("no ascendc tiling ext found in _prebuilt/"),
        ):
            with self.assertRaises(CompilationFailure) as ctx:
                compile_program(
                    prog,
                    CompileRequest(
                        target=TargetSpec.ascend_950(),
                        op_constraints={"add": {"provider": "ascendc"}},
                    ),
                )
            self.assertEqual(ctx.exception.detail.failed_predicate, "ascendc_native_tiler_unavailable")

    def test_static_queue_mix_cross_role_wait_and_affinity_modes(self):
        """Q2 #5: preserve same-core-group AIV->MIX waits, per_role vs mix_leader, moe_affinity."""
        from triton_dist.mega_kernel_ascend.models_blade.operators import task_cost_for_core_mode
        from triton_dist.mega_kernel_ascend.models_blade.scheduling import (
            SchedulePolicy,
            TaskView,
            plan_static_queue,
        )

        # Use 1 core group (1 AIC + 2 AIV) to force AIV task 0 and MIX task 1 onto the SAME core group 0!
        target = TargetSpec.ascend_950(aic_count=1, aiv_count=2)
        aiv_c = task_cost_for_core_mode("aiv")
        aic_c = task_cost_for_core_mode("aic")
        mix_on = task_cost_for_core_mode("mix", moe_affinity=True)
        mix_off = task_cost_for_core_mode("mix", moe_affinity=False)

        # Task 0 (AIV on cg0 aiv0) -> Task 1 (MIX on cg0) -> Task 2 (AIC)
        def _make_tasks(mix_cost):
            return (
                TaskView(0, 0, 0, 1, "aiv0", "aiv", aiv_c.path_weight, aiv_c.worker_increment),
                TaskView(1, 1, 0, 1, "mix0", "mix", mix_cost.path_weight, mix_cost.worker_increment, predecessors=(0,)),
                TaskView(2, 2, 0, 1, "aic0", "aic", aic_c.path_weight, aic_c.worker_increment, predecessors=(1,)),
            )

        draft_pr = plan_static_queue(
            _make_tasks(mix_on),
            SchedulePolicy(backend="decentralized", target=target, moe_affinity=True, completion_mode="per_role"),
        )
        # MIX task 1 placed on cg 0, AIV task 0 placed on cg 0 aiv0 -> task 1 MUST retain wait on task 0!
        mix_entry_pr = draft_pr.worker_queues[(0, "mix")][0]
        self.assertEqual(mix_entry_pr.task_id, 1)
        self.assertIn(0, mix_entry_pr.wait_tasks)
        # per_role publishes on 3 physical workers (cg0 AIC + aiv0 + aiv1); MIX adds +4 load to all 3 roles.
        self.assertEqual(len(mix_entry_pr.publish_workers), 3)
        self.assertEqual(draft_pr.worker_loads[0], 4 + 2)    # cg0 AIC: MIX(+4) + AIC(+2)
        self.assertEqual(draft_pr.worker_loads[1], 1 + 4)    # cg0 aiv0: AIV(+1) + MIX(+4)
        self.assertEqual(draft_pr.worker_loads[2], 4)        # cg0 aiv1: MIX(+4)
        # Critical path height: 1 + 6 + 2 = 9.
        self.assertEqual(draft_pr.critical_path_heights[0], 9)
        self.assertEqual(draft_pr.critical_path_heights[1], 8)
        self.assertEqual(draft_pr.critical_path_heights[2], 2)

        # mix_leader publishes only on AIC leader (1 worker); moe_affinity=False gives MIX height 4 -> 1+4+2=7.
        draft_ml = plan_static_queue(
            _make_tasks(mix_off),
            SchedulePolicy(backend="decentralized", target=target, moe_affinity=False, completion_mode="mix_leader"),
        )
        mix_entry_ml = draft_ml.worker_queues[(0, "mix")][0]
        self.assertEqual(len(mix_entry_ml.publish_workers), 1)
        self.assertIn(0, mix_entry_ml.wait_tasks)
        self.assertEqual(draft_ml.critical_path_heights[0], 7)
        self.assertEqual(draft_ml.critical_path_heights[1], 6)


if __name__ == "__main__":
    unittest.main()
