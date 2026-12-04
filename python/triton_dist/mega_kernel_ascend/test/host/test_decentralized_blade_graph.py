# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host unit tests for Blade TileGraph to static decentralized queue lowering."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace as NS
import unittest

import torch

from triton_dist.language.extra.ascend.device_export import DeviceFunction
from triton_dist.mega_kernel_ascend.models_blade.decentralized_graph import (
    collect_decentralized_ops,
    lower_tilegraph_to_tasks,
)
from triton_dist.mega_kernel_ascend.models_blade.decentralized_runner import (
    OpSpec,
    TaskSpec,
    build_static_schedule,
    validate_static_schedule_invariants,
)
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tile_optimizer import VIRTUAL_OP_ID
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile
from triton_dist.mega_triton_kernel.core.tile_graph import EdgeOrigin, TileEdge, TileGraph, TileNode


@dataclass(frozen=True)
class _FakePrebuiltCall:
    function: DeviceFunction


def _fake_device_fn(symbol: str, mode: str, content_hash: str) -> DeviceFunction:
    fn = object.__new__(DeviceFunction)
    object.__setattr__(fn, "library", NS(symbol=symbol))
    object.__setattr__(fn, "mode", mode)
    object.__setattr__(fn, "arch", "Ascend950PR_9579")
    object.__setattr__(fn, "content_hash", content_hash)
    return fn


def _fake_program(num_layers: int = 4):
    """Build a minimal host-only Blade program with repeated op kinds."""
    op_table = {}
    tiling = {}
    graph_nodes = []
    ta_calls = {}

    fn_rms = _fake_device_fn("rms_norm_abcd1234", "aiv", "hash_rms_norm")

    next_op = 0
    for _ in range(num_layers):
        # 1) TA exported rms_norm (AIV)
        op_table[next_op] = NS(op_type="rms_norm", fusion=None)
        tiling[next_op] = NS(tilecnt=2, packed_args=b"\x01\x00\x00\x00\x00\x00\x00\x00")
        graph_nodes.append(NS(input_ids=[0, 1], output_ids=[2]))
        ta_calls[next_op] = _FakePrebuiltCall(fn_rms)
        next_op += 1

        # 2) AscendC AIV add_rms_norm
        op_table[next_op] = NS(op_type="ascendc_add_rms_norm", fusion=None)
        tiling[next_op] = NS(tilecnt=2, packed_args=b"\x02\x00\x00\x00\x00\x00\x00\x00")
        graph_nodes.append(NS(input_ids=[2, 1, 3], output_ids=[4, 5, 6]))
        next_op += 1

        # 3) AscendC MIX matmul_rope
        op_table[next_op] = NS(op_type="ascendc_matmul_rope", fusion=None)
        tiling[next_op] = NS(tilecnt=2, packed_args=b"\x03\x00\x00\x00\x00\x00\x00\x00")
        graph_nodes.append(NS(input_ids=[4, 7, 8], output_ids=[9]))
        next_op += 1

        # 4) AscendC AIC matmulA5_fp8_transB
        op_table[next_op] = NS(op_type="ascendc_matmulA5_fp8_transB", fusion=None)
        tiling[next_op] = NS(tilecnt=2, packed_args=b"\x04\x00\x00\x00\x00\x00\x00\x00")
        graph_nodes.append(NS(input_ids=[9, 10], output_ids=[11]))
        next_op += 1

        # 5) AscendC MIX grouped_matmul_down (dynamic active_count at runtime)
        op_table[next_op] = NS(op_type="ascendc_grouped_matmul_down", fusion=None)
        tiling[next_op] = NS(tilecnt=4, packed_args=b"\x05\x00\x00\x00\x00\x00\x00\x00")
        graph_nodes.append(NS(input_ids=[11, 12], output_ids=[13]))
        next_op += 1

    program = NS(
        _op_table=op_table,
        _tiling=tiling,
        _graph=NS(_nodes=graph_nodes),
    )
    return program, ta_calls


class DecentralizedBladeGraphTests(unittest.TestCase):
    def test_op_deduplication_across_layers(self):
        program, ta_calls = _fake_program(num_layers=4)
        self.assertEqual(len(program._op_table), 20)
        catalog = collect_decentralized_ops(program, ta_calls)
        self.assertEqual(len(catalog.ops), 5)
        self.assertEqual(catalog.launch_mode, "mix")
        self.assertEqual(
            [op.op_id for op in catalog.ops],
            [0, 1, 2, 3, 4],
        )

    def test_rejects_unexported_ta_and_static_fusion(self):
        prog_unexported = NS(_op_table={0: NS(op_type="rms_norm", fusion=None)})
        with self.assertRaisesRegex(NotImplementedError, "compile_ops"):
            collect_decentralized_ops(prog_unexported, {})

        prog_fused = NS(_op_table={0: NS(op_type="add", fusion=object())})
        with self.assertRaisesRegex(NotImplementedError, "Static fusion"):
            collect_decentralized_ops(prog_fused, {})

    def test_virtual_star_hub_and_known_empty_tile_filtering(self):
        program, ta_calls = _fake_program(num_layers=1)
        # Op 3 uses 0 tiles on host (known empty pass-through).
        program._tiling[3] = NS(tilecnt=0, packed_args=b"\x04\x00\x00\x00")
        catalog = collect_decentralized_ops(program, ta_calls)

        # Nodes 0..1: op0 (2t); Nodes 2..3: op1 (2t); Nodes 4..5: op2 (2t);
        # Node 6: op3 empty (tilecnt=0); Nodes 7..10: op4 (4t);
        # Node 11: VIRTUAL_OP_ID star hub linking op0 -> op1;
        # Node 12: VIRTUAL_OP_ID star hub linking op1 -> op2.
        nodes = [
            TileNode(0, 0, 0, 0),
            TileNode(1, 0, 1, 0),
            TileNode(2, 1, 0, 0),
            TileNode(3, 1, 1, 0),
            TileNode(4, 2, 0, 0),
            TileNode(5, 2, 1, 0),
            TileNode(6, 3, 0, 0),  # empty tilecnt=0 -> filtered out as pass-through
            TileNode(7, 4, 0, 0),
            TileNode(8, 4, 1, 0),
            TileNode(9, 4, 2, 0),
            TileNode(10, 4, 3, 0),
            TileNode(11, VIRTUAL_OP_ID, 0, 0),
            TileNode(12, VIRTUAL_OP_ID, 0, 0),
        ]
        edges = [
            TileEdge(0, 11, EdgeOrigin.Exact),
            TileEdge(1, 11, EdgeOrigin.Exact),
            TileEdge(11, 2, EdgeOrigin.Exact),
            TileEdge(11, 3, EdgeOrigin.Exact),
            TileEdge(2, 12, EdgeOrigin.Conservative),
            TileEdge(3, 12, EdgeOrigin.Conservative),
            TileEdge(12, 4, EdgeOrigin.Conservative),
            TileEdge(12, 5, EdgeOrigin.Conservative),
            TileEdge(4, 6, EdgeOrigin.Exact),
            TileEdge(5, 6, EdgeOrigin.Exact),
            TileEdge(6, 7, EdgeOrigin.Exact),
            TileEdge(6, 8, EdgeOrigin.Exact),
            TileEdge(6, 9, EdgeOrigin.Exact),
            TileEdge(6, 10, EdgeOrigin.Exact),
        ]
        tilegraph = TileGraph(nodes=nodes, edges=edges)
        tasks, tid_positions = lower_tilegraph_to_tasks(
            program, None, tilegraph, catalog,
            resolve_ptr=lambda tid: 0x1000 + tid * 64,
            num_core_groups=4,
        )
        # Expect 2 + 2 + 2 + 4 = 10 real tasks (virtual hubs & empty op3 removed).
        self.assertEqual(len(tasks), 10)
        # Dynamic MoE lanes (op4 has 4 valid tiles 0..3) are preserved intact!
        moe_tasks = [t for t in tasks if t.op_name == catalog.model_op_to_spec_name[4]]
        self.assertEqual([t.tile_id for t in moe_tasks], [0, 1, 2, 3])
        # Transitive deps through empty op3 link op4 tasks directly to op2 tasks.
        op2_task_ids = {t.task_id for t in tasks if t.op_name == catalog.model_op_to_spec_name[2]}
        for t in moe_tasks:
            self.assertEqual(set(t.deps), op2_task_ids)
        self.assertIn(0, tid_positions)

        sched = build_static_schedule(
            tasks, catalog.ops, num_core_groups=4, launch_mode="mix",
            completion_mode="per_role", slot_stride=16, device="cpu",
        )
        validate_static_schedule_invariants(sched, tasks, catalog.ops)
        self.assertEqual(sched.num_workers, 12)
        # Two tiles of op2 (2KB? no, args deduplicated) share args_blob offset cleanly.
        self.assertLessEqual(sched.args_blob.numel(), 4 * 64)

    def test_negative_schedule_checks_and_deadlocks(self):
        ops = [
            OpSpec(op_id=0, name="vec_op", core_mode="aiv", ascendc_symbol="dtile_ascendc_add"),
            OpSpec(op_id=1, name="cube_op", core_mode="aic", ascendc_symbol="dtile_ascendc_matmul_lmheadA5"),
            OpSpec(op_id=2, name="mix_op", core_mode="mix", ascendc_symbol="dtile_ascendc_matmul_rope"),
        ]

        # 1) Illegal role: AIC op scheduled on aiv0
        with self.assertRaisesRegex(ValueError, "aic op"):
            build_static_schedule(
                [TaskSpec(task_id=0, op_name="cube_op", core_group=0, role="aiv0")],
                ops, num_core_groups=1, launch_mode="mix",
            )

        # 2) Narrow uint16 AscendC ABI overflow
        with self.assertRaisesRegex(ValueError, "uint16 tile ABI overflow"):
            build_static_schedule(
                [TaskSpec(task_id=0, op_name="vec_op", core_group=0, role="aiv0", tile_id=0, tile_count=65536)],
                ops, num_core_groups=1, launch_mode="mix",
            )

        # 3) Cross-role MIX rendezvous deadlock: MIX M sits before AIV D on cg=0,
        # while M depends on D -> cycle across dep edge D->M and FIFO edge M->D on aiv0.
        with self.assertRaisesRegex(ValueError, "Cycle or cross-role MIX rendezvous deadlock"):
            build_static_schedule(
                [
                    TaskSpec(task_id=0, op_name="mix_op", core_group=0, role="mix", deps=(1,)),
                    TaskSpec(task_id=1, op_name="vec_op", core_group=0, role="aiv0"),
                ],
                ops, num_core_groups=1, launch_mode="mix",
            )

        # 4) Invariant check catches corrupted pub_slot collision
        valid_tasks = [
            TaskSpec(task_id=0, op_name="vec_op", core_group=0, role="aiv0"),
            TaskSpec(task_id=1, op_name="vec_op", core_group=0, role="aiv1", deps=(0,)),
        ]
        sched = build_static_schedule(valid_tasks, ops, num_core_groups=1, launch_mode="mix")
        validate_static_schedule_invariants(sched, valid_tasks, ops)
        corrupted = torch.clone(sched.task_table)
        corrupted[:, 7] = 0  # Force duplicate pub_slot=0
        bad_sched = NS(
            launch_mode=sched.launch_mode,
            completion_mode=sched.completion_mode,
            num_core_groups=sched.num_core_groups,
            num_workers=sched.num_workers,
            slot_stride=sched.slot_stride,
            num_completion_slots=sched.num_completion_slots,
            task_slots=sched.task_slots,
            worker_queues=sched.worker_queues,
            worker_queue_offsets=sched.worker_queue_offsets,
            worker_queue_counts=sched.worker_queue_counts,
            task_table=corrupted,
            dep_slots=sched.dep_slots,
            ios_blob=sched.ios_blob,
            args_blob=sched.args_blob,
            completion_buf=sched.completion_buf,
        )
        with self.assertRaisesRegex(ValueError, "duplicate publisher"):
            validate_static_schedule_invariants(bad_sched, valid_tasks, ops)

    def test_model_builder_decentralized_lowering_host(self):
        hw = HardwareProfile.pinned("950")
        builder = ModelBuilder(
            memory_policy="external",
            hardware=hw,
            execution_backend="decentralized",
        )
        x = torch.empty((16, 128), dtype=torch.bfloat16)
        r = torch.empty((16, 128), dtype=torch.bfloat16)
        y = torch.empty((16, 128), dtype=torch.bfloat16)
        y2 = torch.empty((16, 128), dtype=torch.bfloat16)

        builder.make_add(x, r, y, TILE_ROWS=8)
        builder.make_shared_for_add(y, r, y2, TILE_ROWS=8)
        meta = builder.configure_inactive_expert_dispatch(True)
        self.assertEqual(meta, {})
        self.assertFalse(builder._inactive_experts_enabled)

        fn_add = _fake_device_fn("add_host_test", "aiv", "hash_add")
        fn_shared = _fake_device_fn("shared_for_add_host_test", "aiv", "hash_shared")
        exported_calls = {
            0: _FakePrebuiltCall(fn_add),
            1: _FakePrebuiltCall(fn_shared),
        }
        catalog = collect_decentralized_ops(builder, exported_calls)
        self.assertEqual(catalog.launch_mode, "pure_aiv")
        self.assertEqual(len(catalog.ops), 2)

        from triton_dist.mega_triton_kernel.core.op_graph import build_opgraph_from_graph

        opgraph = build_opgraph_from_graph(builder._graph)
        tilegraph = builder._tilegraph()
        ext_addrs = {int(t.id): 0x200000 + int(t.id) * 4096 for t in opgraph.tensors}
        tasks, _ = lower_tilegraph_to_tasks(
            builder, opgraph, tilegraph, catalog,
            resolve_ptr=lambda tid: ext_addrs[int(tid)],
            num_core_groups=8,
        )
        sched = build_static_schedule(
            tasks, catalog.ops, num_core_groups=8,
            launch_mode=catalog.launch_mode, completion_mode="per_role",
            slot_stride=16, device="cpu",
        )
        validate_static_schedule_invariants(sched, tasks, catalog.ops)


if __name__ == "__main__":
    unittest.main()
