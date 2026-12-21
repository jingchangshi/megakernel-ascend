# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host equivalence, ABI, and 78L scaling tests for decentralized lowering and packing."""

from __future__ import annotations

from dataclasses import dataclass, field
import random
import unittest

import torch

from triton_dist.mega_triton_kernel.core.tile_graph import EdgeOrigin, TileEdge, TileGraph, TileNode
from triton_dist.mega_kernel_ascend.models_blade.decentralized_graph import (
    DecentralizedOpCatalog,
    DecentralizedSession,
    lower_tilegraph_to_tasks,
)
from triton_dist.mega_kernel_ascend.models_blade.decentralized_runner import (
    OpSpec,
    TaskSpec,
    build_static_schedule,
    pointer_as_i64,
    validate_static_schedule_invariants,
)
from triton_dist.mega_kernel_ascend.models_blade.tile_optimizer import (
    PlannedTileGraph,
    VIRTUAL_OP_ID,
    prune_edges,
    reduce_stars,
)


@dataclass
class _FakeNode:
    input_ids: tuple[int, ...]
    output_ids: tuple[int, ...]


@dataclass
class _FakeGraph:
    _nodes: list[_FakeNode]


@dataclass
class _FakeTiling:
    tilecnt: int
    packed_args: bytes = b"\x01\x02\x03\x04\x05\x06\x07\x08"


@dataclass
class _FakeTask:
    op_type: str
    extra_params: dict = field(default_factory=dict)


@dataclass
class _FakeProgram:
    _graph: _FakeGraph
    _tiling: dict[int, _FakeTiling]
    _op_table: dict[int, _FakeTask] = field(default_factory=dict)
    _memory_report: dict | None = None


@dataclass
class _FakeOp:
    id: int
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]


@dataclass
class _FakeOpGraph:
    ops: list[_FakeOp]


def _normalize_task_table(schedule) -> list[list[int]]:
    rows = schedule.task_table.detach().cpu().tolist()
    ios_base = int(schedule.ios_blob.data_ptr())
    args_base = int(schedule.args_blob.data_ptr())
    out = []
    for row in rows:
        ios_val = int(row[1])
        args_val = int(row[2])
        ios_u64 = ios_val if ios_val >= 0 else ios_val + (1 << 64)
        args_u64 = args_val if args_val >= 0 else args_val + (1 << 64)
        ios_off = -1 if ios_u64 == 0 else ios_u64 - ios_base
        args_off = -1 if args_u64 == 0 else args_u64 - args_base
        out.append([int(row[0]), ios_off, args_off, int(row[3]), int(row[4]), int(row[5]), int(row[6]), int(row[7])])
    return out


class TestDecentralizedLoweringPerfAndEquiv(unittest.TestCase):
    def _assert_schedules_equivalent(self, s1, s2):
        self.assertEqual(s1.worker_queues, s2.worker_queues)
        self.assertEqual(s1.task_slots, s2.task_slots)
        self.assertEqual(s1.num_completion_slots, s2.num_completion_slots)
        self.assertEqual(s1.worker_queue_offsets.tolist(), s2.worker_queue_offsets.tolist())
        self.assertEqual(s1.worker_queue_counts.tolist(), s2.worker_queue_counts.tolist())
        self.assertEqual(s1.dep_slots.tolist(), s2.dep_slots.tolist())
        self.assertEqual(s1.ios_blob.tolist(), s2.ios_blob.tolist())
        self.assertEqual(s1.args_blob.tolist(), s2.args_blob.tolist())
        self.assertEqual(_normalize_task_table(s1), _normalize_task_table(s2))

    def test_pruned_lowering_matches_unpruned_for_both_per_role_and_mix_leader(self):
        rng = random.Random(20261215)
        ops = (
            OpSpec(op_id=0, name="op_0_aiv", core_mode="aiv", ascendc_symbol="dtile_ascendc_add"),
            OpSpec(op_id=1, name="op_1_aic", core_mode="aic", ascendc_symbol="dtile_ascendc_matmulA5"),
            OpSpec(op_id=2, name="op_2_mix", core_mode="mix", ascendc_symbol="dtile_ascendc_matmul_rope"),
            OpSpec(op_id=3, name="op_3_ar", core_mode="aiv", ascendc_symbol="dtile_ascendc_all_reduce"),
        )
        mode_to_spec = {"aiv": "op_0_aiv", "aic": "op_1_aic", "mix": "op_2_mix", "coll": "op_3_ar"}
        mode_to_core = {"aiv": "aiv", "aic": "aic", "mix": "mix", "coll": "aiv"}

        for case_idx in range(40):
            num_ops = rng.randint(5, 10)
            num_cg = rng.choice((2, 3, 4))
            op_kinds = []
            tiling = {}
            nodes = []
            op_node_ids: dict[int, list[int]] = {}
            fake_nodes = []
            op_table = {}
            for op_id in range(num_ops):
                kind = rng.choice(("aiv", "aic", "mix", "aiv", "mix", "coll"))
                op_kinds.append(kind)
                if kind == "coll":
                    tcnt = rng.randint(2, min(4, 2 * num_cg))
                else:
                    tcnt = rng.randint(1, 5)
                tiling[op_id] = _FakeTiling(tilecnt=tcnt, packed_args=bytes([op_id & 0xFF] * 8))
                op_node_ids[op_id] = []
                for tile_id in range(tcnt):
                    nid = len(nodes)
                    nodes.append(TileNode(id=nid, op_id=op_id, tile_id=tile_id, output_index=0))
                    op_node_ids[op_id].append(nid)
                in_tid = op_id * 3
                out_tid = op_id * 3 + 1
                stage_tid = op_id * 3 + 2
                if kind == "coll":
                    fake_nodes.append(_FakeNode(input_ids=(in_tid,), output_ids=(out_tid, stage_tid)))
                    op_table[op_id] = _FakeTask(op_type="ascendc_all_reduce")
                else:
                    fake_nodes.append(_FakeNode(input_ids=(in_tid,), output_ids=(out_tid,)))
                    op_table[op_id] = _FakeTask(op_type="ascendc_add")

            edges = []
            for dst_op in range(1, num_ops):
                num_preds = rng.randint(1, min(3, dst_op))
                pred_ops = rng.sample(range(dst_op), num_preds)
                use_hub = rng.random() < 0.65
                if use_hub:
                    hub_id = len(nodes)
                    nodes.append(TileNode(id=hub_id, op_id=VIRTUAL_OP_ID, tile_id=0, output_index=0))
                    for p_op in pred_ops:
                        for s in op_node_ids[p_op]:
                            edges.append(TileEdge(src=s, dst=hub_id, origin=EdgeOrigin.Conservative))
                    for d in op_node_ids[dst_op]:
                        edges.append(TileEdge(src=hub_id, dst=d, origin=EdgeOrigin.Conservative))
                else:
                    for p_op in pred_ops:
                        for s in op_node_ids[p_op]:
                            for d in op_node_ids[dst_op]:
                                if rng.random() < 0.7:
                                    edges.append(TileEdge(src=s, dst=d, origin=EdgeOrigin.Exact))

            program = _FakeProgram(_graph=_FakeGraph(fake_nodes), _tiling=tiling, _op_table=op_table)
            opgraph = _FakeOpGraph(
                ops=[_FakeOp(id=i, inputs=n.input_ids, outputs=n.output_ids) for i, n in enumerate(fake_nodes)]
            )
            catalog = DecentralizedOpCatalog(
                ops=ops,
                model_op_to_spec_name={i: mode_to_spec[k] for i, k in enumerate(op_kinds)},
                model_op_to_core_mode={i: mode_to_core[k] for i, k in enumerate(op_kinds)},
                launch_mode="mix",
                model_op_to_op_type={i: op_table[i].op_type for i in range(num_ops)},
                collective_model_ops=frozenset(i for i, k in enumerate(op_kinds) if k == "coll"),
            )
            tg = TileGraph(nodes=nodes, edges=edges)
            resolve_ptr = lambda tid: 0x10000 + tid * 64

            for completion_mode in ("per_role", "mix_leader"):
                tasks_full, _ = lower_tilegraph_to_tasks(
                    program, opgraph, tg, catalog, resolve_ptr,
                    num_core_groups=num_cg, prune_deps=False, completion_mode=completion_mode,
                )
                tasks_pruned, _ = lower_tilegraph_to_tasks(
                    program, opgraph, tg, catalog, resolve_ptr,
                    num_core_groups=num_cg, prune_deps=True, completion_mode=completion_mode,
                )
                sched_full = build_static_schedule(
                    tasks_full, catalog.ops, num_core_groups=num_cg,
                    launch_mode="mix", completion_mode=completion_mode, device="cpu",
                )
                sched_pruned = build_static_schedule(
                    tasks_pruned, catalog.ops, num_core_groups=num_cg,
                    launch_mode="mix", completion_mode=completion_mode, device="cpu",
                )
                validate_static_schedule_invariants(sched_pruned, tasks_pruned, catalog.ops)
                self._assert_schedules_equivalent(sched_full, sched_pruned)

    def test_shmem_partial_overlap_preserves_all_uncovered_intervals(self):
        # A=[0,128), B=[0,64), C=[0,128): C must depend on BOTH A and B (not just B).
        ops = (OpSpec(op_id=0, name="op_0_ar", core_mode="aiv", ascendc_symbol="dtile_ascendc_all_reduce"),)
        nodes = [
            TileNode(id=0, op_id=0, tile_id=0, output_index=0),
            TileNode(id=1, op_id=0, tile_id=1, output_index=0),
            TileNode(id=2, op_id=1, tile_id=0, output_index=0),
            TileNode(id=3, op_id=1, tile_id=1, output_index=0),
            TileNode(id=4, op_id=2, tile_id=0, output_index=0),
            TileNode(id=5, op_id=2, tile_id=1, output_index=0),
        ]
        fake_nodes = [
            _FakeNode(input_ids=(0,), output_ids=(1, 10)),
            _FakeNode(input_ids=(2,), output_ids=(3, 11)),
            _FakeNode(input_ids=(4,), output_ids=(5, 12)),
        ]
        memory_report = {
            "tensors": {
                10: {"pool": 3, "offset": 0, "bytes": 128},
                11: {"pool": 3, "offset": 0, "bytes": 64},
                12: {"pool": 3, "offset": 0, "bytes": 128},
            }
        }
        program = _FakeProgram(
            _graph=_FakeGraph(fake_nodes),
            _tiling={0: _FakeTiling(2), 1: _FakeTiling(2), 2: _FakeTiling(2)},
            _op_table={i: _FakeTask(op_type="ascendc_all_reduce") for i in range(3)},
            _memory_report=memory_report,
        )
        opgraph = _FakeOpGraph(
            ops=[_FakeOp(id=i, inputs=n.input_ids, outputs=n.output_ids) for i, n in enumerate(fake_nodes)]
        )
        catalog = DecentralizedOpCatalog(
            ops=ops,
            model_op_to_spec_name={0: "op_0_ar", 1: "op_0_ar", 2: "op_0_ar"},
            model_op_to_core_mode={0: "aiv", 1: "aiv", 2: "aiv"},
            launch_mode="pure_aiv",
            model_op_to_op_type={0: "ascendc_all_reduce", 1: "ascendc_all_reduce", 2: "ascendc_all_reduce"},
            collective_model_ops=frozenset({0, 1, 2}),
        )
        # Unordered overlapping stages (or only B->C without A->C) must be rejected.
        with self.assertRaisesRegex(ValueError, "Overlapping ShmemRecyclable stages"):
            lower_tilegraph_to_tasks(
                program, opgraph, TileGraph(nodes=nodes, edges=[]), catalog,
                lambda tid: 0x20000 + tid * 16, num_core_groups=4,
                memory_report=memory_report, prune_deps=False,
            )
        only_bc_edges = [
            TileEdge(src=s, dst=d, origin=EdgeOrigin.Conservative)
            for s in (2, 3) for d in (4, 5)
        ]
        with self.assertRaisesRegex(ValueError, "Overlapping ShmemRecyclable stages"):
            lower_tilegraph_to_tasks(
                program, opgraph, TileGraph(nodes=nodes, edges=only_bc_edges), catalog,
                lambda tid: 0x20000 + tid * 16, num_core_groups=4,
                memory_report=memory_report, prune_deps=False,
            )
        # Canonical A -> B -> C ordering passes and preserves A, B -> C dependencies.
        ordered_edges = [
            TileEdge(src=s, dst=d, origin=EdgeOrigin.Conservative)
            for (s_pair, d_pair) in (((0, 1), (2, 3)), ((2, 3), (4, 5)), ((0, 1), (4, 5)))
            for s in s_pair for d in d_pair
        ]
        tasks_full, _ = lower_tilegraph_to_tasks(
            program, opgraph, TileGraph(nodes=nodes, edges=ordered_edges), catalog,
            lambda tid: 0x20000 + tid * 16, num_core_groups=4,
            memory_report=memory_report, prune_deps=False,
        )
        by_op_tile = {(t.model_op_id, t.tile_id): t for t in tasks_full}
        a_ids = {by_op_tile[(0, 0)].task_id, by_op_tile[(0, 1)].task_id}
        b_ids = {by_op_tile[(1, 0)].task_id, by_op_tile[(1, 1)].task_id}
        for tile_id in (0, 1):
            c_deps = set(by_op_tile[(2, tile_id)].deps)
            self.assertTrue(a_ids.issubset(c_deps), f"C tile {tile_id} missing A deps: {c_deps}")
            self.assertTrue(b_ids.issubset(c_deps), f"C tile {tile_id} missing B deps: {c_deps}")

    def test_uint64_high_bit_pointer_abi_packing_and_rebind(self):
        ops = (OpSpec(op_id=0, name="op_0_aiv", core_mode="aiv", ascendc_symbol="dtile_ascendc_add"),)
        hi_ptr_0 = 1 << 63
        hi_ptr_1 = (1 << 64) - 8
        tasks = (
            TaskSpec(
                task_id=0,
                op_name="op_0_aiv",
                core_group=0,
                role="pure_aiv",
                ios_ptrs=(hi_ptr_0, hi_ptr_1),
                args_bytes=b"\xaa" * 16,
            ),
        )
        sched = build_static_schedule(
            tasks, ops, num_core_groups=1, launch_mode="pure_aiv", device="cpu"
        )
        validate_static_schedule_invariants(sched, tasks, ops)
        self.assertEqual(int(sched.ios_blob[0].item()), pointer_as_i64(hi_ptr_0))
        self.assertEqual(int(sched.ios_blob[1].item()), pointer_as_i64(hi_ptr_1))
        self.assertIsNotNone(sched.ios_words_cpu)
        self.assertEqual(sched.ios_words_cpu.tolist(), sched.ios_blob.tolist())
        with self.assertRaises(ValueError):
            pointer_as_i64(1 << 64)
        with self.assertRaises(ValueError):
            pointer_as_i64(-1)

    def test_tile_optimizer_prune_and_reduce_stars_preserve_semantics(self):
        # Chain 0 -> 1 -> 2 -> 3 with skip edge 0 -> 2 and 0 -> 3; coarse bindings on (0,1), (1,2), (2,3).
        ops = [
            _FakeOp(id=0, inputs=(), outputs=(0,)),
            _FakeOp(id=1, inputs=(0,), outputs=(1,)),
            _FakeOp(id=2, inputs=(0, 1), outputs=(2,)),
            _FakeOp(id=3, inputs=(0, 2), outputs=(3,)),
        ]
        graph = _FakeOpGraph(ops=ops)
        nodes = [
            TileNode(id=op * 4 + t, op_id=op, tile_id=t, output_index=0)
            for op in range(4) for t in range(4)
        ]
        edges = []
        for s_op, d_op in ((0, 1), (1, 2), (2, 3), (0, 2), (0, 3)):
            for st in range(4):
                for dt in range(4):
                    edges.append(TileEdge(src=s_op * 4 + st, dst=d_op * 4 + dt, origin=EdgeOrigin.Conservative))
        ptg = PlannedTileGraph(nodes=nodes, edges=edges, coarse_bindings=((0, 1), (1, 2), (2, 3)))
        pruned = prune_edges(graph, ptg)
        hidden_pairs = {
            (pruned.nodes[e.src].op_id, pruned.nodes[e.dst].op_id)
            for e in pruned.edges if e.origin == EdgeOrigin.Hidden
        }
        live_pairs = {
            (pruned.nodes[e.src].op_id, pruned.nodes[e.dst].op_id)
            for e in pruned.edges if e.origin != EdgeOrigin.Hidden
        }
        self.assertEqual(hidden_pairs, {(0, 2), (0, 3)})
        self.assertEqual(live_pairs, {(0, 1), (1, 2), (2, 3)})
        reduced = reduce_stars(graph, pruned)
        virtual_nodes = [n for n in reduced.nodes if n.op_id == VIRTUAL_OP_ID]
        self.assertEqual(len(virtual_nodes), 3)

    def test_synthetic_78_layer_scale_lowering_and_schedule_packing(self):
        # 78 layers x (28 MIX tiles + 28 AIC tiles + 56 AIV tiles + 8-tile collective)
        # with star hubs between every consecutive op pair (~9,360 real tiles, ~312 star hubs, 78 collectives).
        num_layers = 78
        ops = (
            OpSpec(op_id=0, name="op_0_mix", core_mode="mix", ascendc_symbol="dtile_ascendc_matmul_rope"),
            OpSpec(op_id=1, name="op_1_aic", core_mode="aic", ascendc_symbol="dtile_ascendc_matmulA5"),
            OpSpec(op_id=2, name="op_2_aiv", core_mode="aiv", ascendc_symbol="dtile_ascendc_add"),
            OpSpec(op_id=3, name="op_3_ar", core_mode="aiv", ascendc_symbol="dtile_ascendc_all_reduce"),
        )
        nodes: list[TileNode] = []
        edges: list[TileEdge] = []
        fake_nodes: list[_FakeNode] = []
        tiling: dict[int, _FakeTiling] = {}
        op_table: dict[int, _FakeTask] = {}
        op_to_spec: dict[int, str] = {}
        op_to_mode: dict[int, str] = {}
        op_to_type: dict[int, str] = {}
        coll_ops: set[int] = set()
        tensors_mem: dict[int, dict[str, int]] = {}

        prev_op_nodes: list[int] = []
        next_tid = 0
        for layer in range(num_layers):
            for step_spec, step_mode, step_type, tcnt, is_coll in (
                ("op_0_mix", "mix", "ascendc_matmul_rope", 28, False),
                ("op_1_aic", "aic", "ascendc_matmulA5", 28, False),
                ("op_2_aiv", "aiv", "ascendc_add", 56, False),
                ("op_3_ar", "aiv", "ascendc_all_reduce", 8, True),
            ):
                op_id = len(fake_nodes)
                tiling[op_id] = _FakeTiling(tilecnt=tcnt)
                op_table[op_id] = _FakeTask(op_type=step_type)
                op_to_spec[op_id] = step_spec
                op_to_mode[op_id] = step_mode
                op_to_type[op_id] = step_type
                in_tid, out_tid = next_tid, next_tid + 1
                next_tid += 2
                if is_coll:
                    stage_tid = next_tid
                    next_tid += 1
                    coll_ops.add(op_id)
                    fake_nodes.append(_FakeNode(input_ids=(in_tid,), output_ids=(out_tid, stage_tid)))
                    tensors_mem[stage_tid] = {"pool": 3, "offset": 0, "bytes": 4096}
                else:
                    fake_nodes.append(_FakeNode(input_ids=(in_tid,), output_ids=(out_tid,)))

                cur_nodes = []
                for tile_id in range(tcnt):
                    nid = len(nodes)
                    nodes.append(TileNode(id=nid, op_id=op_id, tile_id=tile_id, output_index=0))
                    cur_nodes.append(nid)
                if prev_op_nodes:
                    hub_id = len(nodes)
                    nodes.append(TileNode(id=hub_id, op_id=VIRTUAL_OP_ID, tile_id=1, output_index=0))
                    for s in prev_op_nodes:
                        edges.append(TileEdge(src=s, dst=hub_id, origin=EdgeOrigin.Conservative))
                    for d in cur_nodes:
                        edges.append(TileEdge(src=hub_id, dst=d, origin=EdgeOrigin.Conservative))
                prev_op_nodes = cur_nodes

        memory_report = {"tensors": tensors_mem}
        program = _FakeProgram(
            _graph=_FakeGraph(fake_nodes),
            _tiling=tiling,
            _op_table=op_table,
            _memory_report=memory_report,
        )
        opgraph = _FakeOpGraph(
            ops=[_FakeOp(id=i, inputs=n.input_ids, outputs=n.output_ids) for i, n in enumerate(fake_nodes)]
        )
        catalog = DecentralizedOpCatalog(
            ops=ops,
            model_op_to_spec_name=op_to_spec,
            model_op_to_core_mode=op_to_mode,
            launch_mode="mix",
            model_op_to_op_type=op_to_type,
            collective_model_ops=frozenset(coll_ops),
        )

        tasks, _ = lower_tilegraph_to_tasks(
            program, opgraph, TileGraph(nodes=nodes, edges=edges), catalog,
            lambda tid: 0x100000 + tid * 64,
            num_core_groups=28,
            memory_report=memory_report,
            prune_deps=True,
            completion_mode="per_role",
        )
        sched = build_static_schedule(
            tasks, catalog.ops,
            num_core_groups=28,
            launch_mode="mix",
            completion_mode="per_role",
            device="cpu",
            include_debug=False,
        )
        self.assertEqual(len(tasks), num_layers * (28 + 28 + 56 + 8))
        self.assertEqual(sched.num_completion_slots, num_layers * (3 * 28 + 28 + 56 + 8))
        # Verify frontier pruning kept every task's deps bounded by num_workers (84).
        self.assertLessEqual(max(len(t.deps) for t in tasks), 84)


if __name__ == "__main__":
    unittest.main()
