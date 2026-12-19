# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host unit tests for Blade TileGraph to static decentralized queue lowering."""

from __future__ import annotations

from dataclasses import dataclass
import gc
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import weakref

import torch

from triton_dist.language.extra.ascend.device_export import DeviceFunction
from triton_dist.mega_kernel_ascend.models_blade.decentralized_graph import (
    DecentralizedSession,
    build_collective_descriptors,
    collect_decentralized_ops,
    extract_collective_order,
    lower_tilegraph_to_tasks,
    verify_cross_rank_collective_descriptors,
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

    def test_hidden_edges_preserve_uncovered_and_drop_covered(self):
        program, ta_calls = _fake_program(num_layers=1)
        for op_id in range(5):
            program._tiling[op_id] = NS(tilecnt=1, packed_args=b"\x01\x00\x00\x00")
        catalog = collect_decentralized_ops(program, ta_calls)
        nodes = [TileNode(i, i, 0, 0) for i in range(5)]
        # Exact path 0 -> 1 -> 2 covers Hidden(0 -> 2); Hidden(1 -> 4) has NO path and must stay.
        edges = [
            TileEdge(0, 1, EdgeOrigin.Exact),
            TileEdge(1, 2, EdgeOrigin.Conservative),
            TileEdge(0, 2, EdgeOrigin.Hidden),
            TileEdge(1, 4, EdgeOrigin.Hidden),
        ]
        tasks, _ = lower_tilegraph_to_tasks(
            program, None, TileGraph(nodes=nodes, edges=edges), catalog,
            resolve_ptr=lambda tid: 0x1000 + tid * 64, num_core_groups=2,
        )
        by_op = {t.op_name: t for t in tasks}
        op0 = by_op[catalog.model_op_to_spec_name[0]]
        op1 = by_op[catalog.model_op_to_spec_name[1]]
        op2 = by_op[catalog.model_op_to_spec_name[2]]
        op4 = by_op[catalog.model_op_to_spec_name[4]]
        # Transitively covered Hidden(0 -> 2) is dropped; only direct pred op1 remains.
        self.assertEqual(op2.deps, (op1.task_id,))
        self.assertNotIn(op0.task_id, op2.deps)
        # Uncovered barrier Hidden(1 -> 4) is preserved.
        self.assertEqual(op4.deps, (op1.task_id,))

    def test_invalid_tile_and_virtual_nodes_rejected(self):
        program, ta_calls = _fake_program(num_layers=1)
        catalog = collect_decentralized_ops(program, ta_calls)

        with self.assertRaisesRegex(ValueError, "out of range"):
            lower_tilegraph_to_tasks(
                program, None,
                TileGraph(nodes=[TileNode(0, 0, 99, 0)], edges=[]),
                catalog, resolve_ptr=lambda tid: 0x1000 + tid * 64, num_core_groups=1,
            )

        with self.assertRaisesRegex(ValueError, "duplicates"):
            lower_tilegraph_to_tasks(
                program, None,
                TileGraph(nodes=[TileNode(0, 0, 0, 0), TileNode(1, 0, 0, 0)], edges=[]),
                catalog, resolve_ptr=lambda tid: 0x1000 + tid * 64, num_core_groups=1,
            )

        with self.assertRaisesRegex(ValueError, "invalid VIRTUAL_OP_ID"):
            lower_tilegraph_to_tasks(
                program, None,
                TileGraph(nodes=[TileNode(0, VIRTUAL_OP_ID, 2, 0)], edges=[]),
                catalog, resolve_ptr=lambda tid: 0x1000 + tid * 64, num_core_groups=1,
            )

        program._tiling[3] = NS(tilecnt=0, packed_args=b"\x01\x00\x00\x00")
        with self.assertRaisesRegex(ValueError, "empty op_id=3 has out-of-range tile_id=1"):
            lower_tilegraph_to_tasks(
                program, None,
                TileGraph(nodes=[TileNode(0, 3, 1, 0)], edges=[]),
                catalog, resolve_ptr=lambda tid: 0x1000 + tid * 64, num_core_groups=1,
            )

        ops = [OpSpec(op_id=0, name="vec", core_mode="aiv", ascendc_symbol="dtile_ascendc_add")]
        with self.assertRaisesRegex(ValueError, "invalid tile bounds"):
            build_static_schedule(
                [TaskSpec(task_id=0, op_name="vec", core_group=0, role="aiv0", tile_id=1, tile_count=0)],
                ops, num_core_groups=1, launch_mode="mix",
            )

    def test_decentralized_session_lifecycle_ownership_and_quarantine(self):
        stream_log: list[tuple] = []

        class _FakeStream:
            def __init__(self, addr: int):
                self.npu_stream = addr
                self.waited_events: list = []

            def wait_event(self, ev):
                self.waited_events.append(ev)
                stream_log.append(("wait_event", self.npu_stream, ev.stream_addr))

        class _FakeStreamCtx:
            def __init__(self, st):
                self.st = st

            def __enter__(self):
                _FakeNpu.current = self.st
                return self.st

            def __exit__(self, *exc):
                _FakeNpu.current = _FakeNpu.default_stream

        class _FakeEvent:
            fail_sync = False

            def __init__(self):
                self.stream_addr = None
                self.synced = False

            def record(self, stream):
                self.stream_addr = int(stream.npu_stream)
                stream_log.append(("record_event", self.stream_addr))

            def synchronize(self):
                if _FakeEvent.fail_sync:
                    raise RuntimeError("simulated device sync failure")
                self.synced = True
                stream_log.append(("sync_event", self.stream_addr))

        class _FakeNpu:
            default_stream = _FakeStream(100)
            current = default_stream

            @staticmethod
            def current_stream(device_id=0):
                del device_id
                return _FakeNpu.current

            @staticmethod
            def ExternalStream(addr: int):
                return _FakeStream(addr)

            @staticmethod
            def stream(st):
                return _FakeStreamCtx(st)

            @staticmethod
            def Event():
                return _FakeEvent()

        class _OwnerObj:
            def __init__(self, ptr: int):
                self._ptr = ptr

            def data_ptr(self) -> int:
                return self._ptr

        class _FakeCompiled:
            def __init__(self):
                self.launches: list[tuple[int, int]] = []

            def launch(self, sched, expected_gen: int):
                del sched
                self.launches.append((int(_FakeNpu.current.npu_stream), int(expected_gen)))

        zero_streams: list[int] = []

        class _ZeroTrackingTensor:
            def __init__(self, data):
                self._t = torch.tensor(data, dtype=torch.int64)

            def detach(self):
                return self._t

            def copy_(self, src):
                self._t.copy_(src)
                stream_log.append(("ios_copy", int(_FakeNpu.current.npu_stream)))

            def zero_(self):
                zero_streams.append(int(_FakeNpu.current.npu_stream))
                self._t.zero_()

        sched = NS(
            ios_blob=_ZeroTrackingTensor([0, 0, 0]),
            completion_buf=_ZeroTrackingTensor([0, 0]),
            task_table=NS(data_ptr=lambda: 0x9000),
            task_ios_offsets={0: 0},
            task_slots=(0,),
            num_core_groups=1,
            num_workers=3,
            num_completion_slots=16,
        )
        compiled = _FakeCompiled()

        with patch.object(torch, "npu", _FakeNpu, create=True):
            base_owner = _OwnerObj(0x1000)
            sess = DecentralizedSession(
                compiled=compiled,
                schedule=sched,
                device_id=0,
                prepared_memory=None,
                tid_to_ios_positions={0: ((0, 1),)},
                owners=(base_owner,),
                tensor_names={"x": 0},
            )
            # 1) Cross-stream consumer recorded on stream 200 (no full-device sync).
            sess.run(100)
            sess.record_consumer(200)
            self.assertEqual(len(sess._consumer_events), 1)
            self.assertEqual([e for e in stream_log if e[0] == "sync_event"], [])

            # 2) Per-tid update_external_addrs awaits launch(100) + consumer(200) and frees old owner.
            ext1 = _OwnerObj(0x2000)
            ext2 = _OwnerObj(0x3000)
            ref1 = weakref.ref(ext1)
            sess.update_external_addrs({0: 0x2000}, {0: ext1})
            sync_streams = [e[1] for e in stream_log if e[0] == "sync_event"]
            self.assertIn(100, sync_streams)
            self.assertIn(200, sync_streams)
            del ext1
            sess.update_external_addrs({0: 0x3000}, {0: ext2})
            gc.collect()
            self.assertIsNone(ref1())
            self.assertIn(ext2, sess._owners)
            self.assertIn(base_owner, sess._owners)

            # 3) Wrap-around on external stream 300 zeroes completion_buf on stream 300 before launch.
            sess._expected_gen = sess._MAX_GEN
            sess.run(300)
            self.assertEqual(zero_streams, [300])
            self.assertEqual(compiled.launches[-1], (300, 1))

            # 4) Quarantine preserves owners across failed close() and subsequent mutation attempts.
            ext3 = _OwnerObj(0x4000)
            ref2 = weakref.ref(ext2)
            ref3 = weakref.ref(ext3)
            sess.update_external_addrs({0: 0x4000}, {0: ext3})
            del ext2
            del ext3
            gc.collect()
            self.assertIsNone(ref2())
            self.assertIsNotNone(ref3())
            sess.run(300)
            _FakeEvent.fail_sync = True
            try:
                with self.assertRaisesRegex(RuntimeError, "simulated device sync failure"):
                    sess.close()
                self.assertTrue(sess.quarantined)
                self.assertFalse(sess._closed)
                self.assertIsNotNone(ref3())
                with self.assertRaisesRegex(RuntimeError, "completion unknown"):
                    sess.update_external_addrs({0: 0x5000}, {0: _OwnerObj(0x5000)})
                self.assertIsNotNone(ref3())
            finally:
                _FakeEvent.fail_sync = False

    def test_planned_ascendc_collectives_and_coscheduling_invariants(self):
        # 1) ascendc_all_reduce & ascendc_all_gather lower cleanly onto distinct AIV workers
        op_table = {
            0: NS(op_type="ascendc_all_reduce", fusion=None, extra_params={"planned_collective": True}),
            1: NS(op_type="ascendc_abs", fusion=None),
            2: NS(op_type="ascendc_all_gather", fusion=None),
        }
        tiling = {
            0: NS(tilecnt=2, packed_args=b"\x01" * 16),
            1: NS(tilecnt=2, packed_args=b"\x02" * 8),
            2: NS(tilecnt=2, packed_args=b"\x03" * 16),
        }
        nodes_graph = [
            NS(input_ids=[0], output_ids=[1, 2, 3]),
            NS(input_ids=[1], output_ids=[4]),
            NS(input_ids=[4, 5], output_ids=[6, 7]),
        ]
        program = NS(_op_table=op_table, _tiling=tiling, _graph=NS(_nodes=nodes_graph))
        catalog = collect_decentralized_ops(program, {})
        self.assertEqual(catalog.launch_mode, "pure_aiv")
        self.assertEqual(catalog.collective_model_ops, frozenset({0, 2}))
        spec_names = {s.name for s in catalog.ops}
        self.assertTrue(any("dtile_ascendc_all_reduce" in n for n in spec_names))
        self.assertTrue(any("dtile_ascendc_all_gather" in n for n in spec_names))

        tile_nodes = [
            TileNode(0, 0, 0, 0),
            TileNode(1, 0, 1, 0),
            TileNode(2, 1, 0, 0),
            TileNode(3, 1, 1, 0),
            TileNode(4, 2, 0, 0),
            TileNode(5, 2, 1, 0),
        ]
        tile_edges = [
            TileEdge(src=0, dst=2, origin=EdgeOrigin.Exact),
            TileEdge(src=1, dst=3, origin=EdgeOrigin.Exact),
            TileEdge(src=2, dst=4, origin=EdgeOrigin.Exact),
            TileEdge(src=3, dst=5, origin=EdgeOrigin.Exact),
        ]
        tg = TileGraph(nodes=tile_nodes, edges=tile_edges)
        opgraph = NS(ops=[])
        tasks, tid_pos = lower_tilegraph_to_tasks(
            program, opgraph, tg, catalog, lambda tid: 0x10000 + tid * 64, num_core_groups=4
        )
        # Check distinct workers for every collective
        ar_workers = {(t.core_group, t.role) for t in tasks if "all_reduce" in t.op_name}
        ag_workers = {(t.core_group, t.role) for t in tasks if "all_gather" in t.op_name}
        self.assertEqual(len(ar_workers), 2)
        self.assertEqual(len(ag_workers), 2)
        coll_order = extract_collective_order(program, tasks, catalog, world_size=2)
        self.assertEqual(
            coll_order,
            (("ascendc_all_reduce", 2, 2), ("ascendc_all_gather", 2, 2)),
        )

        # 2) Reject tilecnt > avail_aiv in pure_aiv mode
        with self.assertRaisesRegex(ValueError, "concurrent AIV workers"):
            lower_tilegraph_to_tasks(
                program, opgraph, tg, catalog, lambda tid: 0x10000 + tid * 64, num_core_groups=1
            )

        # 3) Reject partial collective tiles
        bad_tg = TileGraph(nodes=[TileNode(0, 0, 0, 0)], edges=[])
        with self.assertRaisesRegex(ValueError, "must preserve all"):
            lower_tilegraph_to_tasks(
                program, opgraph, bad_tg, catalog, lambda tid: 0x10000 + tid * 64, num_core_groups=2
            )

        # 4) Reject intra-collective dependency between tiles
        dep_cycle_tg = TileGraph(
            nodes=[
                TileNode(0, 0, 0, 0),
                TileNode(1, 0, 1, 0),
            ],
            edges=[TileEdge(src=0, dst=1, origin=EdgeOrigin.Exact)],
        )
        with self.assertRaisesRegex(ValueError, "intra-collective tile dependency"):
            lower_tilegraph_to_tasks(
                program, opgraph, dep_cycle_tg, catalog, lambda tid: 0x10000 + tid * 64, num_core_groups=2
            )

        # 5) Reject worker FIFO co-scheduling deadlock around a collective
        from triton_dist.mega_kernel_ascend.models_blade.decentralized_graph import _verify_collective_co_schedulable
        synth_nodes = [
            TileNode(0, 0, 0, 0),
            TileNode(1, 1, 0, 0),
            TileNode(2, 0, 1, 0),
        ]
        synth_tasks = (
            TaskSpec(task_id=0, op_name="op_0", core_group=0, role="pure_aiv", ios_ptrs=(0x1000,), args_bytes=b"", tile_id=0, tile_count=2, deps=()),
            TaskSpec(task_id=1, op_name="op_1", core_group=0, role="pure_aiv", ios_ptrs=(0x1000,), args_bytes=b"", tile_id=0, tile_count=1, deps=()),
            TaskSpec(task_id=2, op_name="op_0", core_group=1, role="pure_aiv", ios_ptrs=(0x1000,), args_bytes=b"", tile_id=1, tile_count=2, deps=(1,)),
        )
        with self.assertRaisesRegex(ValueError, "deadlock"):
            _verify_collective_co_schedulable(synth_tasks, [0, 1, 2], synth_nodes, {0})

        # 6) DecentralizedSession.runtime_report includes collective_order
        with patch.object(torch, "npu", NS(current_stream=lambda dev=0: NS(npu_stream=100)), create=True):
            sess = DecentralizedSession(
                compiled=NS(launch=lambda *a, **k: None),
                schedule=NS(
                    task_table=NS(data_ptr=lambda: 0x1000),
                    num_core_groups=2,
                    num_workers=6,
                    task_slots=(0,),
                    num_completion_slots=4,
                    ios_blob=torch.zeros(4, dtype=torch.int64),
                    task_ios_offsets={0: 0},
                    completion_buf=torch.zeros(4, dtype=torch.int32),
                ),
                device_id=0,
                prepared_memory=None,
                tid_to_ios_positions={0: ((0, 0),)},
                owners=(),
                collective_order=coll_order,
            )
            rep = sess.runtime_report()
            self.assertEqual(
                rep["collective_order"],
                (("ascendc_all_reduce", 2, 2), ("ascendc_all_gather", 2, 2)),
            )

    def test_mix_decentralized_kernel_src_disables_auto_subblock_and_scopes_extern_calls(self):
        from triton_dist.mega_kernel_ascend.models_blade.decentralized_runner import (
            OpSpec,
            generate_decentralized_kernel_src,
        )

        ops = [
            OpSpec(op_id=0, name="matmul", core_mode="aic", ascendc_symbol="dtile_ascendc_matmulA5", device_fn=None),
            OpSpec(op_id=1, name="ascendc_all_reduce", core_mode="aiv", ascendc_symbol="dtile_ascendc_all_reduce", device_fn=None),
            OpSpec(op_id=2, name="ascendc_all_gather", core_mode="aiv", ascendc_symbol="dtile_ascendc_all_gather", device_fn=None),
        ]
        src = generate_decentralized_kernel_src(
            ops,
            launch_mode="mix",
            emit_mix_sync=True,
            enable_instrumentation=False,
        )
        self.assertIn("al.sub_vec_id()", src)
        self.assertIn('with al.scope(core_mode="vector"):\n                ascendc_device.call(\'dtile_ascendc_all_reduce\'', src)
        self.assertIn('with al.scope(core_mode="vector"):\n                ascendc_device.call(\'dtile_ascendc_all_gather\'', src)
        self.assertIn('with al.scope(core_mode="cube"):\n                ascendc_device.call(\'dtile_ascendc_matmulA5\'', src)

    def test_shared_shmem_stage_reuse_ordering_and_descriptors(self):
        op_table = {
            0: NS(op_type="ascendc_all_reduce", fusion=None, extra_params={"planned_collective": True}),
            1: NS(op_type="ascendc_all_reduce", fusion=None, extra_params={"planned_collective": True}),
        }
        tiling = {
            0: NS(tilecnt=2, packed_args=b"\x01" * 16),
            1: NS(tilecnt=2, packed_args=b"\x02" * 16),
        }
        nodes_graph = [
            NS(input_ids=[0], output_ids=[1, 2, 3]),  # stage=2, flags=3
            NS(input_ids=[4], output_ids=[5, 6, 7]),  # stage=6, flags=7
        ]
        # 1) Independent planned collectives sharing ShmemRecyclable offset 0 get serialized prev.tile0 -> next.all_tiles
        planned_mem_report = {
            "tensors": {
                2: {"id": 2, "pool": 3, "offset": 0, "bytes": 4096},
                3: {"id": 3, "pool": 4, "offset": 0, "bytes": 1024},
                6: {"id": 6, "pool": 3, "offset": 0, "bytes": 4096},
                7: {"id": 7, "pool": 4, "offset": 1024, "bytes": 1024},
            }
        }
        program = NS(_op_table=op_table, _tiling=tiling, _graph=NS(_nodes=nodes_graph))
        catalog = collect_decentralized_ops(program, {})
        tg = TileGraph(
            nodes=[
                TileNode(0, 0, 0, 0),
                TileNode(1, 0, 1, 0),
                TileNode(2, 1, 0, 0),
                TileNode(3, 1, 1, 0),
            ],
            edges=[],
        )
        tasks, _ = lower_tilegraph_to_tasks(
            program, NS(ops=[]), tg, catalog, lambda tid: 0x1000 + tid * 64,
            num_core_groups=4, memory_report=planned_mem_report,
        )
        by_op_tile = {(t.model_op_id, t.tile_id): t for t in tasks}
        op0_t0 = by_op_tile[(0, 0)].task_id
        self.assertIn(op0_t0, by_op_tile[(1, 0)].deps)
        self.assertIn(op0_t0, by_op_tile[(1, 1)].deps)
        descs = build_collective_descriptors(
            program, NS(ops=[]), tasks, catalog, world_size=2, memory_report=planned_mem_report,
        )
        self.assertEqual([d["model_op_id"] for d in descs], [0, 1])
        self.assertEqual(descs[0]["stage_offset"], 0)
        self.assertEqual(descs[1]["stage_offset"], 0)
        self.assertEqual(descs[0]["flags_offset"], 0)
        self.assertEqual(descs[1]["flags_offset"], 1024)
        verify_cross_rank_collective_descriptors([descs, descs])

        bad_offset = [dict(descs[0]), {**descs[1], "stage_offset": 4096}]
        with self.assertRaisesRegex(RuntimeError, "stage_offset"):
            verify_cross_rank_collective_descriptors([descs, bad_offset])
        bad_flags = [dict(descs[0]), {**descs[1], "flags_offset": 2048}]
        with self.assertRaisesRegex(RuntimeError, "flags_offset"):
            verify_cross_rank_collective_descriptors([descs, bad_flags])

        # 2) Partial-tile consumer path (op0 tile 1 -> op2 -> op1 all tiles) still enforces op0 tile 0 -> op1 all tiles
        op_table_p = {
            0: op_table[0],
            1: op_table[1],
            2: NS(op_type="ascendc_abs", fusion=None),
        }
        tiling_p = {**tiling, 2: NS(tilecnt=1, packed_args=b"\x03" * 8)}
        nodes_p = [*nodes_graph, NS(input_ids=[1], output_ids=[8])]
        prog_p = NS(_op_table=op_table_p, _tiling=tiling_p, _graph=NS(_nodes=nodes_p))
        cat_p = collect_decentralized_ops(prog_p, {})
        tg_p = TileGraph(
            nodes=[
                TileNode(0, 0, 0, 0),
                TileNode(1, 0, 1, 0),
                TileNode(2, 2, 0, 0),
                TileNode(3, 1, 0, 0),
                TileNode(4, 1, 1, 0),
            ],
            edges=[
                TileEdge(src=1, dst=2, origin=EdgeOrigin.Exact),
                TileEdge(src=2, dst=3, origin=EdgeOrigin.Exact),
                TileEdge(src=2, dst=4, origin=EdgeOrigin.Exact),
            ],
        )
        tasks_p, _ = lower_tilegraph_to_tasks(
            prog_p, NS(ops=[]), tg_p, cat_p, lambda tid: 0x1000 + tid * 64,
            num_core_groups=4, memory_report=planned_mem_report,
        )
        by_op_tile_p = {(t.model_op_id, t.tile_id): t for t in tasks_p}
        op0_t0_p = by_op_tile_p[(0, 0)].task_id
        self.assertIn(op0_t0_p, by_op_tile_p[(1, 0)].deps)
        self.assertIn(op0_t0_p, by_op_tile_p[(1, 1)].deps)

        # 3) Disjoint ShmemRecyclable offsets (e.g., source mode) inject NO artificial ordering edges
        src_op_table = {
            0: NS(op_type="ascendc_all_reduce", fusion=None, extra_params={}),
            1: NS(op_type="ascendc_all_gather", fusion=None, extra_params={}),
        }
        src_mem_report = {
            "tensors": {
                2: {"id": 2, "pool": 3, "offset": 0, "bytes": 4096},
                3: {"id": 3, "pool": 4, "offset": 0, "bytes": 1024},
                6: {"id": 6, "pool": 3, "offset": 4096, "bytes": 104857600},
            }
        }
        src_prog = NS(_op_table=src_op_table, _tiling=tiling, _graph=NS(_nodes=nodes_graph))
        src_cat = collect_decentralized_ops(src_prog, {})
        src_tasks, _ = lower_tilegraph_to_tasks(
            src_prog, NS(ops=[]), tg, src_cat, lambda tid: 0x1000 + tid * 64,
            num_core_groups=4, memory_report=src_mem_report,
        )
        for t in src_tasks:
            self.assertEqual(t.deps, ())

        # 4) Real OpGraph-backed nodes (without synthetic input_ids/output_ids on _graph._nodes)
        opgraph_only_prog = NS(_op_table=op_table, _tiling=tiling, _graph=NS(_nodes=[NS(), NS()]))
        opgraph_obj = NS(ops=[
            NS(inputs=[0], outputs=[1, 2, 3]),
            NS(inputs=[4], outputs=[5, 6, 7]),
        ])
        tasks_og, _ = lower_tilegraph_to_tasks(
            opgraph_only_prog, opgraph_obj, tg, catalog, lambda tid: 0x1000 + tid * 64,
            num_core_groups=4, memory_report=planned_mem_report,
        )
        by_og = {(t.model_op_id, t.tile_id): t for t in tasks_og}
        self.assertIn(by_og[(0, 0)].task_id, by_og[(1, 0)].deps)
        self.assertIn(by_og[(0, 0)].task_id, by_og[(1, 1)].deps)
        descs_og = build_collective_descriptors(
            opgraph_only_prog, opgraph_obj, tasks_og, catalog,
            world_size=2, memory_report=planned_mem_report,
        )
        self.assertEqual(descs_og[0]["stage_offset"], 0)
        self.assertEqual(descs_og[1]["stage_offset"], 0)
        self.assertEqual(descs_og[1]["flags_offset"], 1024)

        # 5) Real plan_memory() list-of-dicts tensors layout also resolves offsets & injects stage sync
        list_mem_report = {
            "tensors": [
                {"id": 0, "pool": 1, "offset": 0, "bytes": 4096},
                {"id": 1, "pool": 1, "offset": 4096, "bytes": 4096},
                {"id": 2, "pool": 3, "offset": 0, "bytes": 4096},
                {"id": 3, "pool": 4, "offset": 0, "bytes": 1024},
                {"id": 4, "pool": 1, "offset": 8192, "bytes": 4096},
                {"id": 5, "pool": 1, "offset": 12288, "bytes": 8192},
                {"id": 6, "pool": 3, "offset": 0, "bytes": 4096},
                {"id": 7, "pool": 4, "offset": 1024, "bytes": 1024},
            ]
        }
        tasks_list, _ = lower_tilegraph_to_tasks(
            opgraph_only_prog, opgraph_obj, tg, catalog, lambda tid: 0x1000 + tid * 64,
            num_core_groups=4, memory_report=list_mem_report,
        )
        by_list = {(t.model_op_id, t.tile_id): t for t in tasks_list}
        self.assertIn(by_list[(0, 0)].task_id, by_list[(1, 0)].deps)
        self.assertIn(by_list[(0, 0)].task_id, by_list[(1, 1)].deps)
        descs_list = build_collective_descriptors(
            opgraph_only_prog, opgraph_obj, tasks_list, catalog,
            world_size=2, memory_report=list_mem_report,
        )
        self.assertEqual(descs_list[0]["stage_offset"], 0)
        self.assertEqual(descs_list[1]["stage_offset"], 0)
        self.assertEqual(descs_list[1]["flags_offset"], 1024)

    def test_critical_path_ordering_and_load_aware_placement(self):
        op_table = {
            0: NS(op_type="ascendc_abs", fusion=None),                   # AIV (short root leaf)
            1: NS(op_type="ascendc_matmulA5", fusion=None),              # AIC (chain start, crit_height > op 0)
            2: NS(op_type="ascendc_grouped_matmul_down", fusion=None),   # MIX
            3: NS(op_type="ascendc_abs", fusion=None),                   # AIV (chain tail)
        }
        tiling = {
            0: NS(tilecnt=1, packed_args=b"\x01" * 8),
            1: NS(tilecnt=1, packed_args=b"\x02" * 8),
            2: NS(tilecnt=5, packed_args=b"\x03" * 8),
            3: NS(tilecnt=1, packed_args=b"\x04" * 8),
        }
        nodes_graph = [
            NS(input_ids=[0], output_ids=[1]),
            NS(input_ids=[2], output_ids=[3]),
            NS(input_ids=[3], output_ids=[4]),
            NS(input_ids=[4], output_ids=[5]),
        ]
        program = NS(_op_table=op_table, _tiling=tiling, _graph=NS(_nodes=nodes_graph))
        catalog = collect_decentralized_ops(program, {})
        # Build TileGraph where op 0 (short leaf) and op 1 (root of chain 1->2->3) are both ready at t=0.
        tg_nodes = [
            TileNode(0, 0, 0, 0),  # op 0 (short AIV leaf)
            TileNode(1, 1, 0, 0),  # op 1 (AIC) -> feeds op 2 (5 MIX tiles) -> op 3 (AIV)
            TileNode(2, 2, 0, 0),
            TileNode(3, 2, 1, 0),
            TileNode(4, 2, 2, 0),
            TileNode(5, 2, 3, 0),
            TileNode(6, 2, 4, 0),
            TileNode(7, 3, 0, 0),
        ]
        tg_edges = [
            TileEdge(src=1, dst=n, origin=EdgeOrigin.Exact) for n in (2, 3, 4, 5, 6)
        ] + [
            TileEdge(src=n, dst=7, origin=EdgeOrigin.Exact) for n in (2, 3, 4, 5, 6)
        ]
        tg = TileGraph(nodes=tg_nodes, edges=tg_edges)
        tasks_a, _ = lower_tilegraph_to_tasks(
            program, NS(ops=[]), tg, catalog, lambda tid: 0x1000 + tid * 64,
            num_core_groups=4,
        )
        tasks_b, _ = lower_tilegraph_to_tasks(
            program, NS(ops=[]), tg, catalog, lambda tid: 0x1000 + tid * 64,
            num_core_groups=4,
        )
        self.assertEqual(tasks_a, tasks_b)
        # Longer critical path op 1 schedules before short leaf op 0 despite higher model_op_id.
        self.assertEqual(tasks_a[0].model_op_id, 1)

        # Uneven MIX dispatch (5 tiles on 4 core groups) leaves group 0 at load +8 (after op 1 +2 and 2 MIX +8),
        # while groups 1,2,3 have +4; subsequent AIC tasks must land on groups 1,2,3 before hitting 0 again!
        mix_prog = NS(
            _op_table={
                0: NS(op_type="ascendc_grouped_matmul_down", fusion=None),
                1: NS(op_type="ascendc_matmulA5", fusion=None),
            },
            _tiling={
                0: NS(tilecnt=5, packed_args=b"\x01" * 8),
                1: NS(tilecnt=3, packed_args=b"\x02" * 8),
            },
            _graph=NS(_nodes=[NS(input_ids=[0], output_ids=[1]), NS(input_ids=[1], output_ids=[2])]),
        )
        mix_cat = collect_decentralized_ops(mix_prog, {})
        mix_tg = TileGraph(
            nodes=[TileNode(i, 0, i, 0) for i in range(5)] + [TileNode(5 + j, 1, j, 0) for j in range(3)],
            edges=[TileEdge(src=i, dst=5 + j, origin=EdgeOrigin.Exact) for i in range(5) for j in range(3)],
        )
        mix_tasks, _ = lower_tilegraph_to_tasks(
            mix_prog, NS(ops=[]), mix_tg, mix_cat, lambda tid: 0x1000 + tid * 64,
            num_core_groups=4,
        )
        aic_cgs = [t.core_group for t in mix_tasks if t.model_op_id == 1]
        self.assertEqual(sorted(aic_cgs), [1, 2, 3])

    def test_collective_sync_buffer_sizes_include_read_done_ack(self):
        from pathlib import Path
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.all_gather import _sync_words
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.allreduce import allreduce_sync_words
        import triton_dist.mega_kernel_ascend.kernels.allreduce as ar_mod
        import triton_dist.mega_kernel_ascend.kernels.all_gather as ag_mod

        self.assertEqual(_sync_words(2, 4), (2 * 2 + 2 * 4) * 16)
        self.assertEqual(allreduce_sync_words(2, 2), (2 + 2 * (2 + 1)) * 16)
        ar_src = Path(ar_mod.__file__).read_text(encoding="utf-8")
        ag_src = Path(ag_mod.__file__).read_text(encoding="utf-8")
        self.assertIn("ack_base = WORLD_SIZE + tilecnt", ar_src)
        self.assertIn("ack_base = ready_slots + tilecnt", ag_src)

        builder = ModelBuilder(
            rank=0, world_size=2, memory_policy="external",
            hardware=HardwareProfile.pinned("950"),
        )
        self.addCleanup(builder.finalize)
        with patch("triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"):
            x = torch.empty((1, 8192), dtype=torch.bfloat16)
            out = torch.empty((1, 8192), dtype=torch.bfloat16)
            stage = torch.empty((1, 8192), dtype=torch.bfloat16)
            old_small = torch.empty(((2 + 2) * 16,), dtype=torch.int32)
            with self.assertRaisesRegex(AssertionError, r"world_size \+ tilecnt \* \(world_size \+ 1\)"):
                builder.make_allreduce(x, out, stage, old_small, block_size=8192)
            exact_sync = torch.empty((allreduce_sync_words(2, 2),), dtype=torch.int32)
            builder.make_allreduce(x, out, stage, exact_sync, block_size=8192)

    def test_shared_shmem_stage_chains_all_tiles_and_ascendc_all_gather(self):
        op_table = {
            0: NS(op_type="ascendc_all_gather", fusion=None, extra_params={}),
            1: NS(op_type="ascendc_all_gather", fusion=None, extra_params={}),
        }
        tiling = {
            0: NS(tilecnt=2, packed_args=b"\x01" * 16),
            1: NS(tilecnt=2, packed_args=b"\x02" * 16),
        }
        nodes_graph = [
            NS(input_ids=[0, 1], output_ids=[2]),  # workspace tid=1 in pool 3
            NS(input_ids=[3, 4], output_ids=[5]),  # workspace tid=4 in pool 3 (overlaps)
        ]
        mem_report = {
            "tensors": {
                1: {"id": 1, "pool": 3, "offset": 0, "bytes": 8192},
                4: {"id": 4, "pool": 3, "offset": 2048, "bytes": 4096},
            }
        }
        prog = NS(_op_table=op_table, _tiling=tiling, _graph=NS(_nodes=nodes_graph))
        cat = collect_decentralized_ops(prog, {})
        tg = TileGraph(
            nodes=[
                TileNode(0, 0, 0, 0),
                TileNode(1, 0, 1, 0),
                TileNode(2, 1, 0, 0),
                TileNode(3, 1, 1, 0),
            ],
            edges=[],
        )
        tasks, _ = lower_tilegraph_to_tasks(
            prog, NS(ops=[]), tg, cat, lambda tid: 0x1000 + tid * 64,
            num_core_groups=4, memory_report=mem_report,
        )
        by_op = {(t.model_op_id, t.tile_id): t for t in tasks}
        for prev_tile in (0, 1):
            for next_tile in (0, 1):
                self.assertIn(by_op[(0, prev_tile)].task_id, by_op[(1, next_tile)].deps)

    def test_collective_descriptor_geometry_and_prepare_runtime_verification(self):
        from unittest.mock import Mock
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import (
            RuntimeModelBuilder,
            RuntimePlan,
        )

        def _make_ag_desc(cols: int):
            x = torch.empty((8, cols), dtype=torch.bfloat16)
            stage = torch.empty((2 * 8, cols), dtype=torch.bfloat16)
            flags = torch.empty((256,), dtype=torch.int32)
            out = torch.empty((8, cols * 2), dtype=torch.bfloat16)
            prog = NS(
                _op_table={
                    0: NS(
                        op_type="all_gather",
                        fusion=None,
                        extra_params={"planned_collective": True},
                        io_tensors=((x, stage, flags), (out,)),
                    )
                },
                _tiling={0: NS(tilecnt=1, packed_args=b"\x01" * 16)},
                _graph=NS(_nodes=[NS(input_ids=[0, 1, 2], output_ids=[3])]),
            )
            cat = collect_decentralized_ops(
                prog, {0: _FakePrebuiltCall(_fake_device_fn("all_gather", "aiv", "ag"))}
            )
            tg = TileGraph(nodes=[TileNode(0, 0, 0, 0)], edges=[])
            mem = {"tensors": {1: {"id": 1, "pool": 3, "offset": 0, "bytes": 8192}, 2: {"id": 2, "pool": 4, "offset": 0, "bytes": 1024}}}
            tasks, _ = lower_tilegraph_to_tasks(
                prog, NS(ops=[]), tg, cat, lambda tid: 0x1000 + tid * 64,
                num_core_groups=4, memory_report=mem,
            )
            return build_collective_descriptors(prog, NS(ops=[]), tasks, cat, world_size=2, memory_report=mem)

        d128 = _make_ag_desc(128)
        d256 = _make_ag_desc(256)
        self.assertEqual(d128[0]["input_bytes"][0], 2048)
        self.assertEqual(d256[0]["input_bytes"][0], 4096)
        with self.assertRaisesRegex(RuntimeError, "input_shapes|input_bytes"):
            verify_cross_rank_collective_descriptors([d128, d256])

        # Session preparation and launch before replay must verify cross-rank collective descriptors once.
        import sys

        ctx = RuntimeContext({}, device="cpu")
        comm = Mock()
        rt_builder = RuntimeModelBuilder(
            context=ctx, communication=comm, world_size=2,
            runtime_plan=RuntimePlan(execution_backend="decentralized"),
        )
        rt_builder._compiled = True
        rt_builder._callback_metadata = {}
        fake_session = Mock()
        fake_session.runtime_report.return_value = {"collective_descriptors": d128}
        fake_c = NS(_npu_getCurrentRawStream=lambda dev=0: 101)
        fake_torch_npu = NS(_C=fake_c)
        with patch.object(rt_builder, "_prepare_runtime", side_effect=lambda *a, **k: setattr(rt_builder, "_runtime_session", fake_session)), \
             patch.object(rt_builder, "_freeze_runtime"), \
             patch.dict(sys.modules, {"torch_npu": fake_torch_npu, "torch_npu._C": fake_c}), \
             patch("triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime.run_profiled_session") as run_sess:
            rt_builder._prepare_session()
            self.assertTrue(rt_builder._descriptors_verified)
            comm.verify_ready_descriptors.assert_called_once_with(d128)
            rt_builder.run_pipeline(device_id=0)
            comm.verify_ready_descriptors.assert_called_once_with(d128)
            run_sess.assert_called_once_with(fake_session, 101)

    def test_decentralized_session_quarantine_and_stream_safety(self):
        from triton_dist.mega_kernel_ascend.models_blade.decentralized_graph import (
            _QUARANTINED_SESSIONS,
        )

        class _Owned:
            pass

        owner = _Owned()
        owner_ref = weakref.ref(owner)
        sched = NS(
            ios_blob=torch.zeros((4,), dtype=torch.int64),
            completion_buf=torch.zeros((4,), dtype=torch.int32),
            num_core_groups=1, num_workers=1, task_slots=(), num_completion_slots=1,
            task_table=torch.zeros((1,), dtype=torch.int32),
        )
        compiled = NS(slot_stride=16, launch=lambda *a, **k: None)

        fake_ev = NS(record=lambda s: None, synchronize=lambda: (_ for _ in ()).throw(RuntimeError("sync fail")))
        cur_stream = NS(npu_stream=101, wait_event=lambda e: None)
        non_cur_raw = 202
        fake_npu = NS(
            current_stream=lambda dev=0: cur_stream,
            Event=lambda: fake_ev,
        )
        with patch.object(torch, "npu", fake_npu, create=True):
            sess = DecentralizedSession(
                compiled=compiled, schedule=sched, device_id=0,
                prepared_memory=None, tid_to_ios_positions={}, owners=(owner,),
            )
            del owner
            with self.assertRaisesRegex(RuntimeError, "non-current raw stream"):
                sess.run(non_cur_raw)
            self.assertEqual(sess._expected_gen, 0)
            with patch("triton_dist.mega_kernel_ascend.models_blade.decentralized_graph._synchronize_raw_stream") as sync_raw:
                sess.record_consumer(non_cur_raw)
                self.assertIn(non_cur_raw, sess._raw_consumer_streams)
                sess.synchronize()
                sync_raw.assert_called_once_with(0, non_cur_raw)
            sess.run(cur_stream)
            with self.assertRaisesRegex(RuntimeError, "sync fail"):
                sess.synchronize()
            with self.assertRaisesRegex(RuntimeError, "completion unknown"):
                sess.synchronize()
            with self.assertRaisesRegex(RuntimeError, "completion unknown"):
                sess.close()
            self.assertIn(sess, _QUARANTINED_SESSIONS)
            gc.collect()
            self.assertIsNotNone(owner_ref())
        _QUARANTINED_SESSIONS.remove(sess)

    def test_collective_co_scheduling_prioritizes_ready_collective_tiles_on_2_aiv(self):
        # Op 0: 2-tile collective on 2 pure_aiv workers. Consumers 1 (chain 1->3) and 2 depend only on tile 0.
        op_table = {
            0: NS(op_type="ascendc_all_reduce", fusion=None, extra_params={}),
            1: NS(op_type="ascendc_abs", fusion=None, extra_params={}),
            2: NS(op_type="ascendc_abs", fusion=None, extra_params={}),
            3: NS(op_type="ascendc_abs", fusion=None, extra_params={}),
        }
        tiling = {
            0: NS(tilecnt=2, packed_args=b"\x01" * 16),
            1: NS(tilecnt=1, packed_args=b"\x02" * 8),
            2: NS(tilecnt=1, packed_args=b"\x03" * 8),
            3: NS(tilecnt=1, packed_args=b"\x04" * 8),
        }
        nodes_g = [
            NS(input_ids=[0], output_ids=[1]),
            NS(input_ids=[1], output_ids=[2]),
            NS(input_ids=[1], output_ids=[3]),
            NS(input_ids=[2], output_ids=[4]),
        ]
        prog = NS(_op_table=op_table, _tiling=tiling, _graph=NS(_nodes=nodes_g))
        cat = collect_decentralized_ops(prog, {})
        tg = TileGraph(
            nodes=[
                TileNode(0, 0, 0, 0),
                TileNode(1, 0, 1, 0),
                TileNode(2, 1, 0, 0),
                TileNode(3, 2, 0, 0),
                TileNode(4, 3, 0, 0),
            ],
            edges=[
                TileEdge(src=0, dst=2, origin=EdgeOrigin.Exact),
                TileEdge(src=0, dst=3, origin=EdgeOrigin.Exact),
                TileEdge(src=2, dst=4, origin=EdgeOrigin.Exact),
            ],
        )
        tasks, _ = lower_tilegraph_to_tasks(
            prog, NS(ops=[]), tg, cat, lambda tid: 0x1000 + tid * 64, num_core_groups=2,
        )
        sched = build_static_schedule(
            tasks, cat.ops, num_core_groups=2, launch_mode=cat.launch_mode,
            completion_mode="per_role", slot_stride=16, device="cpu",
        )
        validate_static_schedule_invariants(sched, tasks, cat.ops)
        self.assertEqual([t.model_op_id for t in tasks[:2]], [0, 0])

    def test_reuse_shmem_disabled_for_unacked_ascendc_collectives_only(self):
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.allreduce import ALLREDUCE_BLOCK_N

        with patch("triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"):
            b_td = ModelBuilder(
                memory_policy="planned",
                auto_declare=True,
                hardware=HardwareProfile.pinned("950"),
                world_size=2,
                rank=0,
            )
            self.addCleanup(b_td.finalize)
            x = torch.empty((2, ALLREDUCE_BLOCK_N), dtype=torch.bfloat16)
            y = torch.empty((2, ALLREDUCE_BLOCK_N), dtype=torch.bfloat16)
            b_td.make_allreduce(x, y)
            with patch(
                "triton_dist.mega_kernel_ascend.models_blade.model_builder.plan_memory",
                return_value={"pools": {"ShmemPersistent": 0, "ShmemRecyclable": 0}, "tensors": {}},
            ) as mock_pm:
                b_td.prepare(plan_only=True)
            self.assertTrue(mock_pm.call_args.kwargs["reuse_shmem"])

            b_ac = ModelBuilder(
                memory_policy="planned",
                auto_declare=True,
                hardware=HardwareProfile.pinned("950"),
                world_size=2,
                rank=0,
            )
            self.addCleanup(b_ac.finalize)
            b_ac.make_ascendc_all_reduce(x, y)
            with patch(
                "triton_dist.mega_kernel_ascend.models_blade.model_builder.plan_memory",
                return_value={"pools": {"ShmemPersistent": 0, "ShmemRecyclable": 0}, "tensors": {}},
            ) as mock_pm_ac:
                b_ac.prepare(plan_only=True)
            self.assertFalse(mock_pm_ac.call_args.kwargs["reuse_shmem"])

    def test_collective_descriptors_verify_tile_geometry_mismatch(self):
        prog = NS(
            _op_table={0: NS(op_type="allreduce", fusion=None, extra_params={}, io_tensors=())},
            _tiling={0: NS(tilecnt=2, tile_geometry={"TILE_N": 8192})},
        )
        cat = NS(
            collective_model_ops=frozenset({0}),
            model_op_to_op_type={0: "allreduce"},
            model_op_to_spec_name={0: "allreduce.1d"},
        )
        tasks = [TaskSpec(task_id=0, op_name="allreduce", core_group=0, role="pure_aiv", model_op_id=0)]
        d0 = build_collective_descriptors(prog, NS(), tasks, cat, world_size=2, memory_report={"tensors": {}})
        self.assertEqual(d0[0]["tile_geometry"], [["TILE_N", 8192]])
        d1_bad = ({**d0[0], "tile_geometry": [["TILE_N", 16384]]},)
        with self.assertRaisesRegex(RuntimeError, "tile_geometry"):
            verify_cross_rank_collective_descriptors((d0, d1_bad))

    def test_all_gather_sync_words_single_source_and_atomic_claim(self):
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.all_gather import all_gather_sync_words
        from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingOptions

        self.assertEqual(all_gather_sync_words(2, 4), (2 * 2 + 2 * 4) * 16)
        with patch("triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"):
            b = ModelBuilder(
                rank=0,
                world_size=2,
                hardware=HardwareProfile.pinned("950"),
                tiling_options=TilingOptions(prune=False),
            )
            self.addCleanup(b.finalize)
            local = torch.empty((16, 64), dtype=torch.bfloat16)
            out = torch.empty((16, 128), dtype=torch.bfloat16)
            stage = torch.empty((2 * 16 * 64,), dtype=torch.bfloat16)
            short_sync = torch.zeros((all_gather_sync_words(2, 1),), dtype=torch.int32)
            ok_sync = torch.zeros((all_gather_sync_words(2, 2),), dtype=torch.int32)
            with self.assertRaisesRegex(ValueError, "sync_shmem needs >="):
                b.make_all_gather(local, out, stage, short_sync)
            self.assertEqual(b._comm_workspace_ranges, [])
            b.make_all_gather(local, out, stage, ok_sync)
            self.assertEqual(len(b._comm_workspace_ranges), 2)

    def test_record_consumer_event_failure_quarantines_and_tracks_raw_stream(self):
        from triton_dist.mega_kernel_ascend.models_blade.decentralized_graph import _QUARANTINED_SESSIONS

        sched = NS(
            ios_blob=torch.zeros((4,), dtype=torch.int64),
            completion_buf=torch.zeros((4,), dtype=torch.int32),
            num_core_groups=1, num_workers=1, task_slots=(), num_completion_slots=1,
            task_table=torch.zeros((1,), dtype=torch.int32),
        )
        compiled = NS(slot_stride=16, launch=lambda *a, **k: None)
        fake_stream = NS(npu_stream=0xDEAD, wait_event=lambda _e: None)

        class _BoomEvent:
            def record(self, _stream):
                raise RuntimeError("event record failed")

        with patch.object(
            torch, "npu",
            NS(current_stream=lambda _dev=0: fake_stream, Event=_BoomEvent),
            create=True,
        ):
            sess = DecentralizedSession(
                compiled=compiled, schedule=sched, device_id=0,
                prepared_memory=None, tid_to_ios_positions={}, owners=(),
            )
            with self.assertRaisesRegex(RuntimeError, "event record failed"):
                sess.record_consumer(fake_stream)
            self.assertTrue(sess.quarantined)
            self.assertIn(0xDEAD, sess._raw_consumer_streams)
            with self.assertRaisesRegex(RuntimeError, "completion unknown"):
                sess.record_consumer(fake_stream)
        _QUARANTINED_SESSIONS.remove(sess)

    def test_execution_backend_trailing_parameter_position(self):
        import inspect
        from dataclasses import fields
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import RuntimePlan

        mb_params = list(inspect.signature(ModelBuilder.__init__).parameters)
        self.assertEqual(mb_params[-1], "execution_backend")
        rp_fields = [f.name for f in fields(RuntimePlan)]
        self.assertEqual(rp_fields[-1], "execution_backend")

    def test_ascendc_all_gather_pinned_at_pool3_offset_zero(self):
        ag_mb = 100 * 1024 * 1024
        with patch("triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"):
            b = ModelBuilder(
                memory_policy="planned",
                auto_declare=True,
                hardware=HardwareProfile.pinned("950"),
                world_size=2,
                rank=0,
            )
            self.addCleanup(b.finalize)
            x_ar = torch.empty((2, 4096), dtype=torch.bfloat16)
            y_ar = torch.empty((2, 4096), dtype=torch.bfloat16)
            x_ag = torch.empty((2, 4096), dtype=torch.bfloat16)
            y_ag = torch.empty((2, 8192), dtype=torch.bfloat16)
            b.make_ascendc_all_reduce(x_ar, y_ar)
            b.make_ascendc_all_gather(x_ag, y_ag)
            report = b.prepare(plan_only=True)
        self.assertFalse(report["shmem_stage_reuse"])
        pool3 = [t for t in report["tensors"] if t["pool"] == 3]
        ag_rows = [t for t in pool3 if t["bytes"] == ag_mb]
        ar_rows = [t for t in pool3 if t["bytes"] != ag_mb]
        self.assertEqual(len(ag_rows), 1)
        self.assertEqual(ag_rows[0]["offset"], 0)
        self.assertGreaterEqual(len(ar_rows), 1)
        self.assertTrue(all(r["offset"] >= ag_mb for r in ar_rows))

    def test_cross_rank_preparation_runs_before_rendezvous_and_verifies_descriptors(self):
        import json
        import sys
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import (
            RuntimeModelBuilder,
            RuntimePlan,
        )
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.symmetric_memory import (
            SymmetricMemory,
        )

        events: list[str] = []

        class _FakeComm:
            def __init__(self, fail_mismatch: bool = False):
                self.fail_mismatch = fail_mismatch
                self.barrier_calls = 0
                self.quarantine_calls = 0

            def verify_ready_descriptors(self, descriptors=()):
                self.barrier_calls += 1
                events.append(f"verify_ready:{len(descriptors)}")
                if self.fail_mismatch:
                    raise RuntimeError("TP collective[0] field 'stage_offset' differs across ranks")

            def quarantine(self):
                self.quarantine_calls += 1

        class _FakeBuilder(RuntimeModelBuilder):
            def __init__(self, fail_prepare: bool = False, fail_mismatch: bool = False):
                self._session_closed = False
                self._memory_closed = False
                self._session_quarantined = False
                self._compiled = True
                self._runtime_frozen = False
                self._prepared_launch = None
                self._prepared_run = None
                self._descriptors_verified = False
                self._execution_backend = "decentralized"
                self._dump_dir = None
                self.context = NS(device=torch.device("cpu"), retained_outputs=())
                self._prepared_memory = NS(close=lambda: events.append("memory_close"))
                self._runtime_session = None
                self._world_size = 2
                self._rank = 0
                self._callback_metadata = {}
                self.runtime_plan = RuntimePlan(execution_backend="decentralized")
                self.communication = _FakeComm(fail_mismatch=fail_mismatch)
                self.fail_prepare = fail_prepare
                self.run_calls = 0

            def _prepare_runtime(self, *_args, **_kwargs):
                events.append("prepare_runtime")
                if self.fail_prepare:
                    raise ValueError("simulated graph preparation failure")
                self._prepared_run = object()
                self._runtime_session = NS(
                    close=lambda: events.append("session_close"),
                    runtime_report=lambda: {
                        "collective_descriptors": (
                            {
                                "model_op_id": 0,
                                "op_type": "ascendc_all_reduce",
                                "spec_name": "ar",
                                "tile_count": 2,
                                "world_size": 2,
                                "planned_collective": True,
                                "workers": [[0, 0, "aiv0"], [1, 0, "aiv1"]],
                                "stage_pool": 3,
                                "stage_offset": 0,
                                "stage_bytes": 4096,
                                "flags_pool": 4,
                                "flags_offset": 0,
                                "flags_bytes": 1024,
                            },
                        )
                    },
                )

            def _freeze_runtime(self):
                self._runtime_frozen = True

        fake_c = NS(_npu_getCurrentRawStream=lambda dev=0: 101)
        fake_torch_npu = NS(_C=fake_c)

        def _fake_run(_session, _stream):
            events.append("run")
            b.run_calls += 1

        b = _FakeBuilder()
        with patch.dict(sys.modules, {"torch_npu": fake_torch_npu, "torch_npu._C": fake_c}), \
             patch("triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime.run_profiled_session", side_effect=_fake_run):
            b._prepare_session()
            b.run_pipeline(device_id=0)
            self.assertEqual(events, ["prepare_runtime", "verify_ready:1", "run"])
            b.run_pipeline(device_id=0)
            self.assertEqual(events, ["prepare_runtime", "verify_ready:1", "run", "run"])
            self.assertEqual(b.communication.barrier_calls, 1)

        def _compile_fail(builder_obj):
            builder_obj._compiled = False
            with patch.object(builder_obj, "_configure_dispatch"), \
                 patch.object(builder_obj, "_apply_fusion_groups"), \
                 patch.object(builder_obj, "_compile_exported"), \
                 patch.object(builder_obj, "prepare", return_value={"pools": {"ShmemPersistent": 0, "ShmemRecyclable": 0}}), \
                 patch.object(torch, "npu", NS(synchronize=lambda *_a: None), create=True):
                builder_obj.compile_pipeline()

        events.clear()
        b_fail = _FakeBuilder(fail_prepare=True)
        with self.assertRaisesRegex(ValueError, "simulated graph preparation failure"):
            _compile_fail(b_fail)
        self.assertEqual(events, ["prepare_runtime", "memory_close"])
        self.assertEqual(b_fail.communication.barrier_calls, 0)
        self.assertTrue(b_fail._session_closed)

        events.clear()
        b_mis = _FakeBuilder(fail_mismatch=True)
        with self.assertRaisesRegex(RuntimeError, "stage_offset"):
            _compile_fail(b_mis)
        self.assertEqual(events, ["prepare_runtime", "verify_ready:1", "session_close", "memory_close"])
        self.assertTrue(b_mis._session_closed)
        self.assertIsNone(b_mis._runtime_session)
        self.assertIsNone(b_mis._prepared_run)
        with self.assertRaisesRegex(RuntimeError, "builder is closed"):
            b_mis.run_pipeline(device_id=0)
        with self.assertRaisesRegex(RuntimeError, "builder is closed"):
            RuntimeModelBuilder.run_prepared(b_mis, device_id=0)
        with self.assertRaisesRegex(RuntimeError, "builder is closed"):
            RuntimeModelBuilder.run(b_mis, device_id=0)

        class _MemStore:
            def __init__(self):
                self.data = {}
            def set(self, k, v):
                self.data[k] = v
            def wait(self, keys):
                assert all(k in self.data for k in keys)
            def get(self, k):
                return self.data[k]
            def add(self, k, inc):
                self.data[k] = self.data.get(k, 0) + inc
                return self.data[k]
            def delete_key(self, k):
                self.data.pop(k, None)

        shared_store = _MemStore()
        s0 = SymmetricMemory.__new__(SymmetricMemory)
        s0.rank, s0.world_size, s0._store, s0._host_sequence = 0, 2, shared_store, 0
        s1 = SymmetricMemory.__new__(SymmetricMemory)
        s1.rank, s1.world_size, s1._store, s1._host_sequence = 1, 2, shared_store, 0
        d0 = [{
            "model_op_id": 0, "op_type": "ascendc_all_reduce", "spec_name": "ar",
            "tile_count": 2, "world_size": 2, "planned_collective": True,
            "workers": [[0, 0, "aiv0"], [1, 0, "aiv1"]],
            "stage_pool": 3, "stage_offset": 0, "stage_bytes": 4096,
            "flags_pool": 4, "flags_offset": 0, "flags_bytes": 1024,
        }]
        shared_store.set("host/0/0", json.dumps(("ready", d0)).encode("utf-8"))
        s0._host_sequence = 1
        d1_bad = [{**d0[0], "stage_offset": 8192}]
        with self.assertRaisesRegex(RuntimeError, "stage_offset"):
            s1.verify_ready_descriptors(d1_bad)


if __name__ == "__main__":
    unittest.main()
