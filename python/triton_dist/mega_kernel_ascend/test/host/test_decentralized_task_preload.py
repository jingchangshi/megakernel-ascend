# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host IR/codegen checks for decentralized static-queue task descriptor preload and DCCI guards."""
import ast
import inspect
import unittest

import torch

from triton_dist.mega_kernel_ascend.models_blade import compiler as blade_compiler
from triton_dist.mega_kernel_ascend.models_blade.decentralized_graph import (
    _collective_stage_flag_tids,
    _is_planned_collective,
)
from triton_dist.mega_kernel_ascend.models_blade.decentralized_runner import (
    CompiledDecentralizedKernel,
    OpSpec,
    StaticSchedule,
    compile_decentralized_kernel,
    generate_decentralized_kernel_src,
)


def _sample_ops(include_mix: bool = True) -> list[OpSpec]:
    ops = [
        OpSpec(op_id=0, name="vec_add", core_mode="aiv", ascendc_symbol="dtile_ascendc_add"),
        OpSpec(op_id=1, name="cube_mm", core_mode="aic", ascendc_symbol="dtile_ascendc_matmulA5"),
    ]
    if include_mix:
        ops.append(
            OpSpec(op_id=2, name="mix_rope", core_mode="mix", ascendc_symbol="dtile_ascendc_matmul_rope")
        )
    return ops


class DecentralizedTaskPreloadTest(unittest.TestCase):
    def test_default_task_preload_emits_guarded_dc_preload_before_dispatch(self):
        self.assertTrue(inspect.signature(generate_decentralized_kernel_src).parameters["enable_task_preload"].default)
        self.assertTrue(inspect.signature(compile_decentralized_kernel).parameters["enable_task_preload"].default)

        for launch_mode, include_mix in (("mix", True), ("pure_aiv", False)):
            ops = _sample_ops(include_mix=include_mix) if launch_mode == "mix" else [_sample_ops(include_mix=False)[0]]
            for inst in (False, True):
                for prof in (False, True):
                    src = generate_decentralized_kernel_src(
                        ops,
                        launch_mode=launch_mode,
                        emit_mix_sync=(launch_mode == "mix"),
                        enable_instrumentation=inst,
                        enable_device_profile=prof,
                    )
                    tree = ast.parse(src)
                    fn = next(
                        node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "decentralized_worker_kernel"
                    )
                    arg_names = [a.arg for a in fn.args.args]
                    self.assertIn("task_table_addr", arg_names)
                    self.assertIn("ENABLE_TASK_PRELOAD", arg_names)
                    self.assertEqual(arg_names.index("task_table_addr"), arg_names.index("completion_addr") + 1)

                    wait_guard = src.index("if dep_start < dep_end:")
                    preload_guard_const = src.index("if ENABLE_TASK_PRELOAD:")
                    preload_guard_idx = src.index("if i + 1 < q_count:")
                    preload_call = src.index("dl.ascend.dc_preload(_next_entry_addr, 0)")
                    dispatch = src.index("if op_id == 0:")
                    pub_guard = src.index("if pub_slot >= 0:")

                    self.assertLess(wait_guard, preload_guard_const)
                    self.assertLess(preload_guard_const, preload_guard_idx)
                    self.assertLess(preload_guard_idx, preload_call)
                    self.assertLess(preload_call, dispatch)
                    self.assertLess(dispatch, pub_guard)
                    self.assertIn("* 64", src[preload_guard_idx:preload_call])

    def test_disabled_task_preload_omits_dc_preload_and_param(self):
        src = generate_decentralized_kernel_src(
            _sample_ops(include_mix=True),
            launch_mode="mix",
            emit_mix_sync=True,
            enable_task_preload=False,
        )
        tree = ast.parse(src)
        fn = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "decentralized_worker_kernel"
        )
        arg_names = [a.arg for a in fn.args.args]
        self.assertNotIn("task_table_addr", arg_names)
        self.assertIn("ENABLE_TASK_PRELOAD", arg_names)
        self.assertNotIn("dc_preload", src)

    def test_dcci_wait_and_publish_guards_preserve_profile_and_per_role_barriers(self):
        src = generate_decentralized_kernel_src(
            _sample_ops(include_mix=True),
            launch_mode="mix",
            emit_mix_sync=True,
            enable_device_profile=True,
            enable_task_preload=True,
        )
        ast.parse(src)
        # Wait-side DCCI guarded by dep_start < dep_end, with profile_end after guard.
        wait_block_end = src.index("ascendc_device.profile_end(profile_metrics, _prof_wait_idx)")
        wait_guard_idx = src.index("if dep_start < dep_end:")
        self.assertLess(wait_guard_idx, wait_block_end)
        wait_prof_line = next(
            line for line in src.splitlines() if "_prof_wait_idx)" in line and "profile_end" in line
        )
        self.assertEqual(len(wait_prof_line) - len(wait_prof_line.lstrip()), 8)

        # Publish-side DCCI guarded by pub_slot >= 0 while preserving BAR.ALL -> DCCI -> BAR.ALL -> ST_DEV.
        pub_guard_idx = src.index("if pub_slot >= 0:")
        st_dev_idx = src.index('ascendc_device.call("dtile_st_dev_u32", [pub_addr, expected_gen])')
        exec_prof_line = next(
            line for line in src.splitlines() if "_prof_exec_idx)" in line and "profile_end" in line
        )
        self.assertLess(pub_guard_idx, st_dev_idx)
        pub_slice = src[pub_guard_idx:st_dev_idx]
        self.assertIn("al.dcci(completion_ptr, 1, 0)", pub_slice)
        self.assertEqual(pub_slice.count("tl.debug_barrier()"), 2)
        self.assertEqual(len(exec_prof_line) - len(exec_prof_line.lstrip()), 8)

        # MIX entry/exit sync helpers remain intact.
        self.assertIn("_mix_entry_sync()", src)
        self.assertIn("_mix_exit_sync()", src)

    def test_launch_passes_task_table_addr_only_when_preload_enabled(self):
        captured: list[tuple[tuple[object, ...], tuple[object, ...]]] = []

        class _FakeKernel:
            def __getitem__(self, grid):
                def _call(*args):
                    captured.append((grid, args))

                return _call

        sched = StaticSchedule(
            launch_mode="pure_aiv",
            completion_mode="per_role",
            num_core_groups=2,
            num_workers=2,
            slot_stride=16,
            num_completion_slots=1,
            task_slots={0: (0,)},
            worker_queues=((0,), ()),
            worker_queue_offsets=torch.zeros(2, dtype=torch.int32),
            worker_queue_counts=torch.tensor([1, 0], dtype=torch.int32),
            task_table=torch.zeros((1, 8), dtype=torch.int64),
            dep_slots=torch.zeros(1, dtype=torch.int32),
            completion_buf=torch.zeros(16, dtype=torch.int32),
            ios_blob=torch.zeros(1, dtype=torch.int64),
            args_blob=torch.zeros(1, dtype=torch.uint8),
        )

        k_on = CompiledDecentralizedKernel(
            source="",
            compiled_kernel=_FakeKernel(),
            launch_mode="pure_aiv",
            slot_stride=16,
            use_dcci=True,
            enable_instrumentation=False,
            dispatch_cache_hit=False,
            npubin_path=None,
            enable_task_preload=True,
        )
        k_on.launch(sched, expected_gen=3)
        self.assertEqual(
            captured[-1][1],
            (
                sched.worker_queue_offsets,
                sched.worker_queue_counts,
                sched.task_table,
                sched.dep_slots,
                sched.completion_buf,
                int(sched.completion_buf.data_ptr()),
                int(sched.task_table.data_ptr()),
                3,
            ),
        )

        k_off = CompiledDecentralizedKernel(
            source="",
            compiled_kernel=_FakeKernel(),
            launch_mode="pure_aiv",
            slot_stride=16,
            use_dcci=True,
            enable_instrumentation=False,
            dispatch_cache_hit=False,
            npubin_path=None,
            enable_task_preload=False,
        )
        k_off.launch(sched, expected_gen=4)
        self.assertEqual(
            captured[-1][1],
            (
                sched.worker_queue_offsets,
                sched.worker_queue_counts,
                sched.task_table,
                sched.dep_slots,
                sched.completion_buf,
                int(sched.completion_buf.data_ptr()),
                4,
            ),
        )

    def test_ensure_mega_backend_registered_is_idempotent(self):
        from triton.backends import backends

        blade_compiler.ensure_mega_backend_registered()
        first = backends[blade_compiler.MEGA_BACKEND]
        blade_compiler.ensure_mega_backend_registered()
        self.assertIs(backends[blade_compiler.MEGA_BACKEND], first)

    def test_collective_stage_flag_tids_matches_triton_and_ascendc_port_layouts(self):
        from types import SimpleNamespace as NS

        class _Node:
            def __init__(self, input_ids, output_ids):
                self.input_ids = input_ids
                self.output_ids = output_ids

        program = NS(
            _graph=NS(
                _nodes=[
                    _Node([10, 11, 12], [13]),          # Triton allreduce: [[in, stage, sync], [out]]
                    _Node([20, 21, 22], [23]),          # Triton all_gather: [[local, stage, sync], [out]]
                    _Node([30], [31, 32, 33]),          # AscendC all_reduce: [[x], [y, stage, sync]]
                    _Node([40, 41], [42, 43]),          # AscendC all_gather: [[x, ranks], [y, shmem]]
                ]
            )
        )
        opgraph = NS(ops=[])

        self.assertTrue(_is_planned_collective("allreduce"))
        self.assertTrue(_is_planned_collective("all_gather"))
        self.assertTrue(_is_planned_collective("ascendc_all_reduce", NS(extra_params={"planned_collective": True})))
        self.assertFalse(_is_planned_collective("ascendc_all_gather", NS(extra_params={})))

        self.assertEqual(_collective_stage_flag_tids(program, opgraph, 0, "allreduce"), (11, 12))
        self.assertEqual(_collective_stage_flag_tids(program, opgraph, 1, "all_gather"), (21, 22))
        self.assertEqual(_collective_stage_flag_tids(program, opgraph, 2, "ascendc_all_reduce"), (32, 33))
        self.assertEqual(_collective_stage_flag_tids(program, opgraph, 3, "ascendc_all_gather"), (43, None))


if __name__ == "__main__":
    unittest.main()
