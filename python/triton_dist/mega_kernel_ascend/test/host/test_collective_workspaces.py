# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Collective flag capacity, stage-reuse counterexamples, and SHMEM layout."""

import unittest
from unittest.mock import patch
from collections import deque

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.all_gather import all_gather_sync_words
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.allreduce import ALLREDUCE_BLOCK_N, allreduce_sync_words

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

    def test_ascendc_all_gather_pinned_at_pool3_offset_zero(self):
        ag_mb = 100 * 1024 * 1024
        with patch("triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"):
            b = self.builder(memory_policy="planned")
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
