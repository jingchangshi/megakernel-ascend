# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Collective flag capacity, stage-reuse counterexamples, and SHMEM layout."""

import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from collections import deque

import torch

from triton_dist.mega_kernel_ascend.models_blade.memory import (
    ALIGNMENT,
    ASCENDC_AG_FLAG_BYTES,
    ASCENDC_AG_FLAG_OFFSET,
    ASCENDC_AG_WORKSPACE_BYTES,
    SHMEM_PREFIX_BYTES,
    verify_shmem_stage_ordering,
)
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.shmem import ShmemHeap
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.all_gather import all_gather_sync_words
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.allreduce import ALLREDUCE_BLOCK_N, allreduce_sync_words
from triton_dist.mega_triton_kernel.core.tile_graph import TileGraph, TileNode

BLOCKS_PER_CHUNK = ((0, 1), (2, 3))


def _explore_stage_reuse(*, read_done_ack, fence_before_ack=True):
    """Exhaustively explore interleavings of one shared-stage reuse round.

    The producer has two stagers writing disjoint striped blocks (as in
    all_gather). The peer has two read chunks; remote loads observe the stage
    when they retire, not when they are issued. A second collective/round may
    overwrite the stage once the producer's protocol permits reuse: immediately
    after its stagers publish when there is no READ_DONE_ACK; only after every
    reader acknowledged when ACK is enabled. A reader with ACK but no fence can
    acknowledge while its loads are still pending.

    Returns (all_interleavings_safe, counterexample_trace). This is a bounded
    protocol model: it proves that a missing ACK (or ACK without fence) admits
    a legal interleaving with corrupted output, while the fenced ACK handshake
    preserves every reader's round-0 data across all interleavings.
    """
    expected = tuple(f"round0-block{b}" for b in range(4))
    # (stage, p0, p1, issued, retired, acked, out0, out1, overwritten)
    start = (tuple([None] * 4), 0, 0, 0, 0, 0, None, None, False)
    queue = deque([(start, ())])
    seen = {start}
    while queue:
        state, trace = queue.popleft()
        stage, p0, p1, issued, retired, acked, out0, out1, overwritten = state
        if overwritten and retired == 3:
            observed = tuple(out0) + tuple(out1)
            if observed != expected:
                return False, trace
            continue
        ready = p0 == 2 and p1 == 2
        transitions = []
        if p0 < 2:
            idx = (0, 2)[p0]
            nxt_stage = list(stage)
            nxt_stage[idx] = f"round0-block{idx}"
            transitions.append((f"write-s0-b{idx}",
                                (tuple(nxt_stage), p0 + 1, p1, issued, retired, acked,
                                 out0, out1, overwritten)))
        if p1 < 2:
            idx = (1, 3)[p1]
            nxt_stage = list(stage)
            nxt_stage[idx] = f"round0-block{idx}"
            transitions.append((f"write-s1-b{idx}",
                                (tuple(nxt_stage), p0, p1 + 1, issued, retired, acked,
                                 out0, out1, overwritten)))
        can_overwrite = ready and not overwritten and (not read_done_ack or acked == 3)
        if can_overwrite:
            transitions.append(("overwrite-round1",
                                (tuple(f"round1-block{b}" for b in range(4)),
                                 p0, p1, issued, retired, acked, out0, out1, True)))
        for chunk_id, blocks in enumerate(BLOCKS_PER_CHUNK):
            bit = 1 << chunk_id
            if ready and not (issued & bit):
                transitions.append((f"issue-read-c{chunk_id}",
                                    (stage, p0, p1, issued | bit, retired, acked,
                                     out0, out1, overwritten)))
            if (issued & bit) and not (retired & bit):
                captured = tuple(stage[b] for b in blocks)
                new_out0 = captured if chunk_id == 0 else out0
                new_out1 = captured if chunk_id == 1 else out1
                transitions.append((f"retire-read-c{chunk_id}",
                                    (stage, p0, p1, issued, retired | bit, acked,
                                     new_out0, new_out1, overwritten)))
            if (read_done_ack and (issued & bit) and not (acked & bit)
                    and (not fence_before_ack or (retired & bit))):
                transitions.append((f"ack-read-c{chunk_id}",
                                    (stage, p0, p1, issued, retired, acked | bit,
                                     out0, out1, overwritten)))
        for action, nxt in transitions:
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, trace + (action,)))
    return True, ()


class StageReuseCounterexampleTests(unittest.TestCase):
    """Necessity proofs for the READ_DONE_ACK handshake ordering.

    Hardware necessity of single-writer SIGNAL_SET is documented at the
    kernels (all_gather.py / allreduce.py): aclshmemx_signal_op operates on
    int32_t via the async Scalar -> UB -> MTE3 -> remote GM path, and
    concurrent non-idempotent SIGNAL_ADD RMW on a shared address risks
    operand corruption and permanent counter drift; CANN SHMEM only
    explicitly guarantees signal_set atomicity on Ascend 950. A CI test must
    not intentionally issue that unsafe pattern; these host tests establish
    the correctness half of the protocol change by exhaustive interleaving
    search.
    """

    def test_without_read_done_ack_a_legal_interleaving_corrupts_output(self):
        safe, trace = _explore_stage_reuse(read_done_ack=False)
        self.assertFalse(safe)
        overwrite = trace.index("overwrite-round1")
        self.assertTrue(
            any(step.startswith("retire-read-") for step in trace[overwrite + 1:]),
            trace,
        )

    def test_ack_without_fence_admits_stale_ack_interleaving(self):
        safe, trace = _explore_stage_reuse(read_done_ack=True, fence_before_ack=False)
        self.assertFalse(safe)
        self.assertIn("ack-read-c0", trace)
        self.assertIn("overwrite-round1", trace)

    def test_fenced_read_done_ack_is_safe_for_all_interleavings(self):
        safe, trace = _explore_stage_reuse(read_done_ack=True, fence_before_ack=True)
        self.assertTrue(safe, trace)
        self.assertEqual(trace, ())


class CollectiveWorkspaceTests(unittest.TestCase):
    def builder(self, **kwargs):
        builder = ModelBuilder(world_size=2, hardware=HardwareProfile.pinned("950"), **kwargs)
        self.addCleanup(builder.finalize)
        return builder

    def test_allreduce_sync_includes_per_tile_reader_ack(self):
        self.assertEqual(allreduce_sync_words(2, 2), (2 + 2 + 2 * 2) * 16)
        builder = self.builder()
        x = torch.empty((1, ALLREDUCE_BLOCK_N), dtype=torch.bfloat16)
        out, stage = torch.empty_like(x), torch.empty_like(x)
        sync = torch.zeros(allreduce_sync_words(2, 2), dtype=torch.int32)
        with patch("triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"):
            with self.assertRaisesRegex(AssertionError, "sync_shmem needs >="):
                builder.make_allreduce(x, out, stage, sync[:-1])
            builder.make_allreduce(x, out, stage, sync)

    def test_all_gather_short_sync_does_not_claim_stage(self):
        self.assertEqual(all_gather_sync_words(2, 4), (2 * 2 + 2 * 4) * 16)
        builder = self.builder(tiling_options=TilingOptions(prune=False))
        local = torch.empty((16, 64), dtype=torch.bfloat16)
        out = torch.empty((16, 128), dtype=torch.bfloat16)
        stage = torch.empty_like(out)
        sync = torch.zeros(all_gather_sync_words(2, 2), dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "sync_shmem needs >="):
            builder.make_all_gather(local, out, stage, sync[:-1])
        self.assertEqual(builder._comm_workspace_ranges, [])
        builder.make_all_gather(local, out, stage, sync)
        self.assertEqual(len(builder._comm_workspace_ranges), 2)

    def test_stage_reuse_requires_ack(self):
        x = torch.empty((2, ALLREDUCE_BLOCK_N), dtype=torch.bfloat16)
        for op, reuse in (("make_allreduce", True), ("make_ascendc_all_reduce", False)):
            with self.subTest(op=op), patch("triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"):
                builder = self.builder(memory_policy="planned")
                getattr(builder, op)(x, torch.empty_like(x))
                self.assertEqual(builder.prepare(plan_only=True)["shmem_stage_reuse"], reuse)

    def _fake_shmem_heap(self, size_bytes, *, base=0x10000000, rank=0, world_size=2):
        class _FakeNpuTensor:
            device = torch.device("npu:0")
            dtype = torch.uint8

            def __init__(self, nbytes, ptr):
                self._nbytes = int(nbytes)
                self._ptr = int(ptr)
                self.shape = (self._nbytes,)

            def is_contiguous(self):
                return True

            def numel(self):
                return self._nbytes

            def element_size(self):
                return 1

            def stride(self):
                return (1,)

            def data_ptr(self):
                return self._ptr

        return ShmemHeap.from_initialized(
            _FakeNpuTensor(size_bytes, base), rank=rank, world_size=world_size
        )

    def test_shared_heap_rejects_cross_graph_ag_flag_clobber_both_orders(self):
        # Graph A: 1x ascendc_all_gather (embedded flags at Pool 3 +99 MiB).
        # Graph B: 9x 12 MiB ascendc_all_reduce (stage #9 at Pool 3 [96, 108) MiB).
        ag_flag_abs = SHMEM_PREFIX_BYTES + ASCENDC_AG_FLAG_OFFSET
        graph_a_protocols = [(ag_flag_abs, ASCENDC_AG_FLAG_BYTES, ("ascendc_all_gather", 2))]
        graph_a_writes = [(SHMEM_PREFIX_BYTES, ASCENDC_AG_FLAG_OFFSET)]
        twelve_mb = 12 * 1024 * 1024
        graph_b_writes = [(SHMEM_PREFIX_BYTES + i * twelve_mb, twelve_mb) for i in range(9)]

        # A -> B rejected
        heap_ab = self._fake_shmem_heap(256 * 1024 * 1024, base=0x20000000)
        heap_ab.verify(graph_a_protocols, recyclable_writes=graph_a_writes, shmem_stage_reuse=False)
        with self.assertRaisesRegex(ValueError, "overlaps persistent flag region"):
            heap_ab.verify([], recyclable_writes=graph_b_writes, shmem_stage_reuse=False)

        # B -> A rejected
        heap_ba = self._fake_shmem_heap(256 * 1024 * 1024, base=0x40000000)
        heap_ba.verify([], recyclable_writes=graph_b_writes, shmem_stage_reuse=False)
        with self.assertRaisesRegex(ValueError, "overlaps an earlier graph's recyclable stage"):
            heap_ba.verify(graph_a_protocols, recyclable_writes=graph_a_writes, shmem_stage_reuse=False)

    def test_shared_heap_rejects_multi_ag_mtp_and_mixed_reuse_regimes(self):
        # 8-step MTP: 8 AGs with embedded flags at +99, +199, ..., +799 MiB.
        mtp_protocols = [
            (SHMEM_PREFIX_BYTES + k * ASCENDC_AG_WORKSPACE_BYTES + ASCENDC_AG_FLAG_OFFSET,
             ASCENDC_AG_FLAG_BYTES, ("ascendc_all_gather", 8))
            for k in range(8)
        ]
        mtp_writes = [
            (SHMEM_PREFIX_BYTES + k * ASCENDC_AG_WORKSPACE_BYTES, ASCENDC_AG_FLAG_OFFSET)
            for k in range(8)
        ]
        # Target prefill: 1 AG at [0, 100) MiB + ARs spanning [100, 220) MiB (hits MTP AG #1 +199 MiB).
        prefill_protocols = [mtp_protocols[0]]
        prefill_writes = [
            (SHMEM_PREFIX_BYTES, ASCENDC_AG_FLAG_OFFSET),
            (SHMEM_PREFIX_BYTES + ASCENDC_AG_WORKSPACE_BYTES, 120 * 1024 * 1024),
        ]
        heap = self._fake_shmem_heap(1024 * 1024 * 1024, base=0x60000000, world_size=8)
        heap.verify(mtp_protocols, recyclable_writes=mtp_writes, shmem_stage_reuse=False)
        with self.assertRaisesRegex(ValueError, "overlaps persistent flag region"):
            heap.verify(prefill_protocols, recyclable_writes=prefill_writes, shmem_stage_reuse=False)

        # Mixing reuse_shmem=False (AscendC) and reuse_shmem=True (Triton) on one heap is rejected.
        heap_mix = self._fake_shmem_heap(256 * 1024 * 1024, base=0xB0000000, world_size=2)
        heap_mix.verify(
            [(SHMEM_PREFIX_BYTES + ASCENDC_AG_FLAG_OFFSET, ASCENDC_AG_FLAG_BYTES, ("ascendc_all_gather", 2))],
            recyclable_writes=[(SHMEM_PREFIX_BYTES, ASCENDC_AG_FLAG_OFFSET)],
            shmem_stage_reuse=False,
        )
        with self.assertRaisesRegex(ValueError, "cannot mix shmem_stage_reuse"):
            heap_mix.verify(
                [(0, 1024, ("allreduce_window", 2, 2))],
                recyclable_writes=[(SHMEM_PREFIX_BYTES, 120 * 1024 * 1024)],
                shmem_stage_reuse=True,
            )

    def test_aba_unacked_graphs_get_isolated_exact_heaps_under_planned_impl(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.symmetric_memory import SymmetricMemory

        allocs = []
        next_ptr = [0x100000000]

        class _FakeAshTensor:
            device = torch.device("npu:0")
            dtype = torch.uint8

            def __init__(self, nbytes, ptr):
                self._nbytes = int(nbytes)
                self._ptr = int(ptr)
                self.shape = (self._nbytes,)

            def is_contiguous(self):
                return True

            def numel(self):
                return self._nbytes

            def element_size(self):
                return 1

            def stride(self):
                return (1,)

            def data_ptr(self):
                return self._ptr

            def zero_(self):
                return self

        class _FakeAsh:
            def aclshmem_create_tensor(self, shape, dtype, device_id):
                nbytes = int(shape[0])
                ptr = next_ptr[0]
                next_ptr[0] += ((nbytes + 0xFFFFF) // 0x100000) * 0x100000
                t = _FakeAshTensor(nbytes, ptr)
                allocs.append((nbytes, ptr))
                return t

            def aclshmem_free_tensor(self, tensor):
                pass

            def aclshmem_finalize(self):
                pass

        sym = SymmetricMemory(rank=0, world_size=8, device="npu:0", heap_bytes=590 * 1024 * 1024)
        sym.ash = _FakeAsh()
        sym.barrier = lambda: None

        class _StubBuilder:
            def __init__(self, impl, report):
                self._ascendc_collective_impl = impl
                self._report = report
                self.bound_heap = None

            def memory_report(self):
                return self._report

            def bind_shmem(self, heap):
                self.bound_heap = heap

        # Simulate A (AG 116 MiB) -> B (9x12 MiB AR = 124 MiB) -> Prefill (512 tok, 78L = 1052 MiB)
        # under MK_ASCENDC_COLLECTIVE_IMPL=planned with shmem_stage_reuse=False.
        rep_a = {"shmem_stage_reuse": False, "pools": {"ShmemPersistent": SHMEM_PREFIX_BYTES, "ShmemRecyclable": 100 * 1024 * 1024}}
        rep_b = {"shmem_stage_reuse": False, "pools": {"ShmemPersistent": SHMEM_PREFIX_BYTES, "ShmemRecyclable": 108 * 1024 * 1024}}
        rep_prefill = {"shmem_stage_reuse": False, "pools": {"ShmemPersistent": SHMEM_PREFIX_BYTES, "ShmemRecyclable": 1036 * 1024 * 1024}}

        ba = _StubBuilder("planned", rep_a)
        bb = _StubBuilder("planned", rep_b)
        bp = _StubBuilder("planned", rep_prefill)
        with patch("torch.npu.synchronize", create=True):
            sym.bind(ba)
            sym.bind(bb)
            sym.bind(bp)

        # Each un-acked graph receives an isolated exact-sized heap (no 590 MiB OOM, no A->B->A flag clobber).
        self.assertEqual([sz for sz, _ in allocs], [116 * 1024 * 1024, 124 * 1024 * 1024, 1052 * 1024 * 1024])
        self.assertIsNot(ba.bound_heap, bb.bound_heap)
        self.assertIsNot(bb.bound_heap, bp.bound_heap)
        # A -> B -> A replay verifies cleanly because Graph A's heap is untouched by Graph B.
        ag_flag_abs = SHMEM_PREFIX_BYTES + ASCENDC_AG_FLAG_OFFSET
        ba.bound_heap.verify([(ag_flag_abs, ASCENDC_AG_FLAG_BYTES, ("ascendc_all_gather", 8))],
                             recyclable_writes=[(SHMEM_PREFIX_BYTES, ASCENDC_AG_FLAG_OFFSET)],
                             shmem_stage_reuse=False)
        bb.bound_heap.verify([], recyclable_writes=[(SHMEM_PREFIX_BYTES, 108 * 1024 * 1024)],
                             shmem_stage_reuse=False)
        ba.bound_heap.verify([(ag_flag_abs, ASCENDC_AG_FLAG_BYTES, ("ascendc_all_gather", 8))],
                             recyclable_writes=[(SHMEM_PREFIX_BYTES, ASCENDC_AG_FLAG_OFFSET)],
                             shmem_stage_reuse=False)

        # Stage-reusing Triton graphs still share one heap sized >= max(heap_bytes, needed).
        rep_triton = {"shmem_stage_reuse": True, "pools": {"ShmemPersistent": SHMEM_PREFIX_BYTES, "ShmemRecyclable": 32 * 1024 * 1024}}
        bt1 = _StubBuilder("planned", rep_triton)
        bt2 = _StubBuilder("planned", rep_triton)
        with patch("torch.npu.synchronize", create=True):
            sym.bind(bt1)
            sym.bind(bt2)
        self.assertIs(bt1.bound_heap, bt2.bound_heap)
        self.assertEqual(bt1.bound_heap.size, 590 * 1024 * 1024)

    def test_glm52_runtime_shared_heap_formula_includes_world_size_without_256_cap(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.model_args import ModelArgsGLM5
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import Glm52Runtime

        args = ModelArgsGLM5(num_hidden_layers=78, tp_size=8, tp_rank=0)
        capacity = 4096
        expected_stage = max(
            capacity * args.hidden_size * 2,
            8 * capacity * (args.vocab_size // args.tp_size) * 2,
        )
        expected_heap = ((SHMEM_PREFIX_BYTES + expected_stage + ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT
        with patch("torch.distributed.is_initialized", return_value=True), \
             patch("torch.distributed.get_world_size", return_value=8), \
             patch("torch.distributed.get_rank", return_value=0), \
             patch("triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime.infer_mlp_quantization"), \
             patch("triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime.SymmetricMemory.initialize"), \
             patch("triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime.RuntimeContext"), \
             patch("triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime.PagedKVState"):
            rt = Glm52Runtime(args, {}, device="npu:0", capacity=capacity, weights_rank_local=True)
        self.assertEqual(rt.communication.heap_bytes, expected_heap)
        self.assertGreater(rt.communication.heap_bytes, 1024 * 1024 * 1024)

    def test_aicpu_independent_triton_collectives_ordered_in_tilegraph(self):
        # Independent Triton allreduce + all_gather sharing Pool 3 offset 0 must have
        # canonical TileGraph order_deps so both AICPU and decentralized serialize them.
        builder = self.builder(memory_policy="planned", execution_backend="aicpu",
                               tiling_options=TilingOptions(prune=False))
        x_ar = torch.empty((4, ALLREDUCE_BLOCK_N), dtype=torch.bfloat16)
        y_ar = torch.empty_like(x_ar)
        x_ag = torch.empty((4, 128), dtype=torch.bfloat16)
        y_ag = torch.empty((4, 256), dtype=torch.bfloat16)
        with patch("triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"):
            ar_id = builder.make_allreduce(x_ar, y_ar)
            ag_id = builder.make_all_gather(x_ag, y_ag)
        report = builder.prepare(plan_only=True)
        self.assertTrue(report["shmem_stage_reuse"])
        pool3 = [t for t in report["tensors"] if t["pool"] == 3]
        self.assertTrue(all(t["offset"] == 0 for t in pool3))

        tg = builder._tilegraph()
        ar_tiles = {n.id for n in tg.nodes if n.op_id == ar_id}
        ag_tiles = {n.id for n in tg.nodes if n.op_id == ag_id}
        succs = {}
        for e in tg.edges:
            succs.setdefault(e.src, set()).add(e.dst)
        for src in ar_tiles:
            visited = set()
            stack = [src]
            while stack:
                cur = stack.pop()
                for nxt in succs.get(cur, ()):
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            self.assertTrue(ag_tiles <= visited, f"ar tile {src} does not precede all ag tiles")

    def test_verify_shmem_stage_ordering_rejects_unordered_overlap(self):
        graph = NS(ops=[
            NS(id=0, type="allreduce", inputs=[0, 1, 2], outputs=[3], workspaces=[]),
            NS(id=1, type="all_gather", inputs=[4, 5, 6], outputs=[7], workspaces=[]),
        ])
        report = {
            "tensors": [
                {"id": 0, "pool": 2, "offset": 0, "bytes": 1024},
                {"id": 1, "pool": 3, "offset": 0, "bytes": 1024},
                {"id": 2, "pool": 4, "offset": 0, "bytes": 1024},
                {"id": 3, "pool": 2, "offset": 0, "bytes": 1024},
                {"id": 4, "pool": 2, "offset": 0, "bytes": 1024},
                {"id": 5, "pool": 3, "offset": 0, "bytes": 2048},
                {"id": 6, "pool": 4, "offset": 1024, "bytes": 1024},
                {"id": 7, "pool": 2, "offset": 0, "bytes": 2048},
            ]
        }
        unordered_tg = TileGraph(
            nodes=[TileNode(0, 0, 0, 0), TileNode(1, 0, 1, 0),
                   TileNode(2, 1, 0, 0), TileNode(3, 1, 1, 0)],
            edges=[],
        )
        with self.assertRaisesRegex(RuntimeError, "overlapping ShmemRecyclable stages"):
            verify_shmem_stage_ordering(graph, unordered_tg, report, world_size=2, collective_ops=(0, 1))

    def test_unacked_disjoint_collectives_still_chained_to_prevent_coresidency_deadlock(self):
        # Two independent ascendc_all_reduce ops with tilecnt=2 each on intended_block_dim=2:
        # even with disjoint Pool 3 stages, order_deps must serialize them to prevent deadlock.
        builder = self.builder(memory_policy="planned", intended_block_dim=2,
                               tiling_options=TilingOptions(prune=False))
        x0 = torch.empty((4, 256), dtype=torch.bfloat16)
        x1 = torch.empty((4, 256), dtype=torch.bfloat16)
        with patch("triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"):
            op0 = builder.make_ascendc_all_reduce(x0, torch.empty_like(x0))
            op1 = builder.make_ascendc_all_reduce(x1, torch.empty_like(x1))
        report = builder.prepare(plan_only=True)
        self.assertFalse(report["shmem_stage_reuse"])
        self.assertIn(builder._graph._nodes[op0], builder._graph._nodes[op1].order_deps)

    def test_all_gather_stage_sync_overlap_and_post_tiling_short_sync_leave_zero_nodes(self):
        # Bug 4A: sync_shmem sliced from stage_shmem must fail BEFORE _register_op,
        # leaving zero nodes and zero claimed ranges so retry succeeds with 1 node.
        builder = self.builder(tiling_options=TilingOptions(prune=False), intended_block_dim=8)
        local = torch.empty((64, 64), dtype=torch.bfloat16)
        out = torch.empty((64, 128), dtype=torch.bfloat16)
        stage = torch.empty((16384,), dtype=torch.bfloat16)
        overlapping_sync = stage.view(torch.int32)[:all_gather_sync_words(2, 8)]
        with self.assertRaisesRegex(ValueError, "overlaps a workspace"):
            builder.make_all_gather(local, out, stage, overlapping_sync)
        self.assertEqual(len(builder._graph._nodes), 0)
        self.assertEqual(len(builder._op_table), 0)
        self.assertEqual(builder._comm_workspace_ranges, [])

        # Bug 4B: sync_shmem satisfies need_min (reps=1, tilecnt=2) but fails resolved tilecnt > 2
        # -> must fail BEFORE graph mutation, leaving zero orphan nodes!
        short_for_reps = torch.zeros(all_gather_sync_words(2, 2), dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "for (?:resolved )?tilecnt="):
            builder.make_all_gather(local, out, stage, short_for_reps)
        self.assertEqual(len(builder._graph._nodes), 0)
        self.assertEqual(len(builder._op_table), 0)
        self.assertEqual(builder._comm_workspace_ranges, [])

        # Retry with valid disjoint buffers succeeds with exactly 1 node.
        valid_sync = torch.zeros(all_gather_sync_words(2, 8), dtype=torch.int32)
        op_id = builder.make_all_gather(local, out, stage, valid_sync)
        self.assertEqual(op_id, 0)
        self.assertEqual(len(builder._graph._nodes), 1)
        self.assertEqual(len(builder._comm_workspace_ranges), 2)

    def test_allreduce_and_ascendc_collectives_do_not_leak_claims_on_failure(self):
        # Bug 4C: stage_shmem/sync_shmem overlap or _register_op failure must not leak claims.
        builder = self.builder(tiling_options=TilingOptions(prune=False))
        x = torch.empty((4, ALLREDUCE_BLOCK_N), dtype=torch.bfloat16)
        out = torch.empty_like(x)
        stage = torch.empty_like(x)
        overlap_sync = stage.view(torch.int32)[:allreduce_sync_words(2, 2)]
        with patch("triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"):
            with self.assertRaisesRegex(ValueError, "overlaps a workspace"):
                builder.make_allreduce(x, out, stage, overlap_sync)
            self.assertEqual(builder._comm_workspace_ranges, [])
            with self.assertRaisesRegex(ValueError, "overlaps a workspace"):
                builder.make_ascendc_all_reduce(x, out, stage, overlap_sync)
            self.assertEqual(builder._comm_workspace_ranges, [])

            valid_sync = torch.zeros(allreduce_sync_words(2, 2), dtype=torch.int32)
            with patch.object(builder, "_register_op", side_effect=RuntimeError("boom")):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    builder.make_allreduce(x, out, stage, valid_sync)
            self.assertEqual(builder._comm_workspace_ranges, [])
            builder.make_allreduce(x, out, stage, valid_sync)
            self.assertEqual(len(builder._comm_workspace_ranges), 2)
