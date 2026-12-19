# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-side AllGather tiling checks; no compilation or NPU launch."""

# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_all_gather_blade_auto -v

import struct
import unittest

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TileFootprint,
    TilingOptions,
    TilingProblem,
    TilingRequest,
    WorkEstimate,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.all_gather import ALL_GATHER
from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import resolve_request

M, N, WORLD_SIZE = 128, 256, 4
SYNC_STRIDE = 16


def make_tensors(m=M, n=N, world_size=WORLD_SIZE, dtype=torch.bfloat16, tile_rows=None):
    local = torch.empty((m, n), dtype=dtype, device="cpu")
    out = torch.empty((m, n * world_size), dtype=dtype, device="cpu")
    stage = torch.empty((world_size * m * n,), dtype=dtype, device="cpu")
    # Oversized when TILE_ROWS is unpinned so prune=True can still split.
    rows = 1 if tile_rows is None else tile_rows
    tilecnt = (m + rows - 1) // rows
    sync = torch.zeros((world_size * world_size + 2 * tilecnt) * SYNC_STRIDE, dtype=torch.int32)
    return local, out, stage, sync


class AllGatherAutoTilingTests(unittest.TestCase):
    def make_builder(self, configs=None, rank=0, world_size=WORLD_SIZE):
        builder = ModelBuilder(
            rank=rank,
            world_size=world_size,
            tiling_options=TilingOptions(prune=True, configs=configs),
            hardware=HardwareProfile.pinned("950"),
        )
        self.addCleanup(builder.finalize)
        return builder

    def test_resolved_args_and_column_concat_footprint(self):
        local, out, stage, sync = make_tensors()
        builder = self.make_builder()
        op_id = builder.make_all_gather(local, out, stage, sync)
        resolved = builder.tiling_table()[op_id]
        decision = builder.tiling_report()[op_id]

        self.assertEqual(decision.origin, "provisional")
        self.assertIsNone(decision.fallback_reason)
        self.assertEqual(resolved.inner_block, {"BLOCK_M": 32, "BLOCK_N": 256})
        tile_rows = resolved.tile_geometry["TILE_ROWS"]
        self.assertGreater(tile_rows, 0)
        self.assertEqual(struct.unpack("<3i", resolved.packed_args), (M, N, tile_rows))
        self.assertEqual(resolved.tilecnt, (M + tile_rows - 1) // tile_rows)

        local_fp = builder._tile_footprint(op_id, 0, local, role="input", index=0)
        stage_fp = builder._tile_footprint(op_id, 0, stage, role="input", index=1)
        sync_fp = builder._tile_footprint(op_id, 0, sync, role="input", index=2)
        out_fp = builder._tile_footprint(op_id, 0, out, role="output", index=0)
        self.assertEqual(local_fp, TileFootprint((0, 0), (tile_rows, N)))
        self.assertEqual(stage_fp, TileFootprint.whole(stage))
        self.assertEqual(sync_fp, TileFootprint.whole(sync))
        self.assertEqual(out_fp, TileFootprint((0, 0), (tile_rows, N * WORLD_SIZE)))

    def test_explicit_copy_blocks(self):
        for prune in (False, True):
            for bm, bn in ((32, 256), (16, 512), (8, 1024), (4, 2048), (2, 4096)):
                with self.subTest(prune=prune, block=(bm, bn)):
                    local, out, stage, sync = make_tensors(8, 19360, 8, tile_rows=8)
                    builder = self.make_builder(world_size=8)
                    op_id = builder.make_all_gather(
                        local,
                        out,
                        stage,
                        sync,
                        TILE_ROWS=8,
                        BLOCK_M=bm,
                        BLOCK_N=bn,
                        tiling_options=TilingOptions(prune=prune),
                    )
                    resolved = builder.tiling_table()[op_id]
                    self.assertEqual(
                        resolved.inner_block, {"BLOCK_M": bm, "BLOCK_N": bn}
                    )
                    self.assertEqual(resolved.tilecnt, 1)

    def test_rejects_unsupported_copy_block(self):
        local, out, stage, sync = make_tensors()
        builder = self.make_builder()
        with self.assertRaisesRegex(ValueError, "unsupported all_gather copy block"):
            builder.make_all_gather(local, out, stage, sync, BLOCK_M=8, BLOCK_N=256)

    def test_builtin_default_is_one_tile(self):
        builder = self.make_builder()
        local, out, stage, sync = make_tensors()
        op_id = builder.make_all_gather(
            local,
            out,
            stage,
            sync,
            tiling_options=TilingOptions(prune=False),
        )
        resolved = builder.tiling_table()[op_id]
        self.assertEqual(resolved.tile_geometry["TILE_ROWS"], M)
        self.assertEqual(resolved.tilecnt, 1)
        self.assertEqual(builder.tiling_report()[op_id].origin, "builtin")

    def test_unpinned_default_accepts_one_tile_sync(self):
        """Default path is one tile: (2 * world_size + 1) * 16 words is enough."""
        local, out, stage, _ = make_tensors()
        sync = torch.zeros((2 * WORLD_SIZE + 1) * SYNC_STRIDE, dtype=torch.int32)
        builder = self.make_builder()
        op_id = builder.make_all_gather(
            local,
            out,
            stage,
            sync,
            tiling_options=TilingOptions(prune=False),
        )
        self.assertEqual(builder.tiling_table()[op_id].tilecnt, 1)
        self.assertEqual(sync.numel(), 144)

    def test_multi_rank_can_split_rows(self):
        builder = self.make_builder()
        local, out, stage, sync = make_tensors(tile_rows=8)
        op_id = builder.make_all_gather(
            local,
            out,
            stage,
            sync,
            tiling=TilingRequest(tile_geometry={"TILE_ROWS": 8}),
            tiling_options=TilingOptions(prune=False),
        )
        resolved = builder.tiling_table()[op_id]
        self.assertEqual(resolved.tile_geometry["TILE_ROWS"], 8)
        self.assertEqual(resolved.tilecnt, 16)

    def test_multi_rank_rejects_oversubscribed_tiles(self):
        """tilecnt > resident AIVs deadlocks: each tile waits for all tiles."""
        builder = self.make_builder()
        local, out, stage, sync = make_tensors(tile_rows=1)
        with self.assertRaises(ValueError) as ctx:
            builder.make_all_gather(
                local,
                out,
                stage,
                sync,
                tiling=TilingRequest(tile_geometry={"TILE_ROWS": 1}),
                tiling_options=TilingOptions(prune=False),
            )
        self.assertIn("resident AIV", str(ctx.exception))

    def test_world_size_one_can_split_rows(self):
        builder = self.make_builder(world_size=1)
        local, out, stage, sync = make_tensors(world_size=1, tile_rows=8)
        op_id = builder.make_all_gather(
            local,
            out,
            stage,
            sync,
            tiling=TilingRequest(tile_geometry={"TILE_ROWS": 8}),
            tiling_options=TilingOptions(prune=False),
        )
        resolved = builder.tiling_table()[op_id]
        self.assertEqual(resolved.tile_geometry["TILE_ROWS"], 8)
        self.assertEqual(resolved.tilecnt, 16)
        self.assertEqual(builder.tiling_report()[op_id].origin, "builtin")

    def test_requires_contiguous_same_device(self):
        local, out, stage, sync = make_tensors()
        builder = self.make_builder()
        noncontig = torch.empty((M, N + 1), dtype=torch.bfloat16)[:, :N]
        self.assertFalse(noncontig.is_contiguous())
        with self.assertRaises(AssertionError):
            builder.make_all_gather(noncontig, out, stage, sync)
        out_nc = torch.empty((M, WORLD_SIZE * N + 1), dtype=torch.bfloat16)[
            :, : WORLD_SIZE * N
        ]
        with self.assertRaises(AssertionError):
            builder.make_all_gather(local, out_nc, stage, sync)

    def test_rejects_wrong_gathered_shape(self):
        local, out, stage, sync = make_tensors()
        builder = self.make_builder()
        bad = torch.empty((WORLD_SIZE * M, N), dtype=torch.bfloat16, device="cpu")
        with self.assertRaises(ValueError):
            builder.make_all_gather(local, bad, stage, sync)

    def test_rejects_small_stage_or_sync(self):
        local, out, stage, sync = make_tensors()
        builder = self.make_builder()
        tiny_stage = torch.empty((8,), dtype=torch.bfloat16)
        with self.assertRaises(AssertionError):
            builder.make_all_gather(local, out, tiny_stage, sync)
        tiny_sync = torch.zeros((4,), dtype=torch.int32)
        with self.assertRaises(AssertionError):
            builder.make_all_gather(local, out, stage, tiny_sync)

    def test_rejects_workspace_reuse(self):
        local, out, stage, sync = make_tensors()
        local2, out2, _, _ = make_tensors()
        builder = self.make_builder()
        builder.make_all_gather(local, out, stage, sync)
        with self.assertRaises(ValueError) as ctx:
            builder.make_all_gather(local2, out2, stage, sync)
        msg = str(ctx.exception)
        self.assertTrue(
            "cannot be reused" in msg or "overlaps a workspace" in msg,
            msg,
        )

    def test_make_overrides_builder_world_size(self):
        local, out, stage, sync = make_tensors(world_size=2)
        builder = self.make_builder(world_size=8)
        op_id = builder.make_all_gather(local, out, stage, sync, world_size=2, rank=1)
        extra = builder._op_table[op_id].extra_params
        self.assertEqual(extra["rank"], 1)
        self.assertEqual(extra["world_size"], 2)

    def test_work_estimate_counts_inner_blocks(self):
        """TILE_ROWS=4 still pays a 32x256 block per tile, times world shards."""
        cases = (
            (128, 256, 128, 1, WorkEstimate(32768, 32768, 32768, 0)),
            (128, 256, 128, 4, WorkEstimate(131072, 131072, 131072, 0)),
            (128, 256, 4, 1, WorkEstimate(32768, 262144, 8192, 229376)),
        )
        for m, n, rows, world_size, expected in cases:
            with self.subTest(m=m, n=n, tile_rows=rows, world_size=world_size):
                local, out, stage, sync = make_tensors(m, n, world_size, tile_rows=rows)
                problem = TilingProblem(
                    op_type="all_gather",
                    inputs=(local, stage, sync),
                    outputs=(out,),
                    hardware=HardwareProfile.pinned("950"),
                    intended_block_dim=24,
                    semantic_attrs={"rank": 0, "world_size": world_size},
                )
                resolved = resolve_request(
                    ALL_GATHER,
                    problem,
                    TilingRequest(tile_geometry={"TILE_ROWS": rows}),
                )
                work = ALL_GATHER.estimate_work(
                    problem, resolved.selection, resolved.runtime
                )
                self.assertEqual(work, expected)

    def test_estimate_resources_excludes_workspace_tiles(self):
        """stage/sync are not UB tiles; FP32 32x256 stays at 128 KiB."""
        inner = {"BLOCK_M": 32, "BLOCK_N": 256}
        for world_size in (1, 4):
            with self.subTest(world_size=world_size):
                local, out, stage, sync = make_tensors(
                    world_size=world_size, dtype=torch.float32
                )
                problem = TilingProblem(
                    op_type="all_gather",
                    inputs=(local, stage, sync),
                    outputs=(out,),
                    hardware=HardwareProfile.pinned("910B"),
                    intended_block_dim=24,
                    semantic_attrs={"rank": 0, "world_size": world_size},
                )
                resources = ALL_GATHER.estimate_resources(problem, inner)
                self.assertEqual(resources.ub_bytes, 128 * 1024)

    def test_fp32_910b_prune_fits_without_workspace_ub(self):
        """910B prune=True used to reject FP32 once stage/sync were billed."""
        local, out, stage, sync = make_tensors(world_size=1, dtype=torch.float32)
        builder = ModelBuilder(
            rank=0,
            world_size=1,
            tiling_options=TilingOptions(prune=True),
            hardware=HardwareProfile.pinned("910B"),
        )
        self.addCleanup(builder.finalize)
        op_id = builder.make_all_gather(local, out, stage, sync)
        resolved = builder.tiling_table()[op_id]
        self.assertEqual(resolved.inner_block, {"BLOCK_M": 32, "BLOCK_N": 256})
        self.assertEqual(builder.tiling_report()[op_id].origin, "provisional")


class PlannedAllGatherTilingTests(unittest.TestCase):
    def make_builder(self):
        builder = ModelBuilder(
            rank=0, world_size=WORLD_SIZE, memory_policy="planned",
            tiling_options=TilingOptions(prune=False),
            hardware=HardwareProfile.pinned("950"),
        )
        self.addCleanup(builder.finalize)
        return builder

    def test_native_workspaces_and_split_rows(self):
        from triton_dist.mega_triton_kernel.core.op_graph import MemoryPool

        builder = self.make_builder()
        local, out, _, _ = make_tensors()
        short_flags = builder.intermediate(
            "short_flags", shape=((2 * WORLD_SIZE + 1) * SYNC_STRIDE,),
            dtype=torch.int32, device="cpu", pool_hint=MemoryPool.ShmemPersistent,
        )
        with self.assertRaisesRegex(ValueError, "sync_shmem needs >="):
            builder.make_all_gather(local, out, TILE_ROWS=8, sync_shmem=short_flags)
        op_id = builder.make_all_gather(local, out, TILE_ROWS=8)
        self.assertEqual(op_id, 0)
        task = builder._op_table[op_id]
        inputs, outputs = task.io_tensors
        self.assertEqual(task.op_type, "all_gather")
        self.assertEqual(inputs[0], local)
        self.assertIs(outputs[0], out)
        stage, sync = inputs[1:]
        self.assertEqual(stage.numel(), WORLD_SIZE * local.numel())
        self.assertEqual(stage.pool_hint, MemoryPool.ShmemRecyclable)
        self.assertEqual(sync.pool_hint, MemoryPool.ShmemPersistent)
        self.assertGreaterEqual(sync.numel(), (WORLD_SIZE * WORLD_SIZE + 2 * 16) * SYNC_STRIDE)
        self.assertEqual(builder.tiling_table()[op_id].tilecnt, 16)
        self.assertEqual(
            builder._tile_footprint(op_id, 0, local, role="input", index=0),
            TileFootprint.whole(local),
        )


class AllGatherAdapterTests(unittest.TestCase):
    def test_td_adapter_uses_planned_workspaces(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import (
            RuntimeContext,
        )
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import (
            RuntimeModelBuilder,
        )
        from triton_dist.mega_triton_kernel.core.op_graph import MemoryPool

        ctx = RuntimeContext({}, device="cpu")
        m, n, world_size = 8, 19360, 8
        builder = RuntimeModelBuilder(
            context=ctx, communication=None, world_size=world_size,
            op_backends={"all_gather": "td"},
        )
        self.addCleanup(builder.finalize)
        local = torch.empty((m, n), dtype=torch.bfloat16)
        with ctx.capture(builder):
            output = builder.make_all_gather(local)
            ctx.record("logits", output)
        op_id = next(iter(builder._op_table))
        task = builder._op_table[op_id]
        inputs, outputs = task.io_tensors
        self.assertEqual(task.op_type, "all_gather")
        self.assertEqual(inputs[0], local)
        self.assertIs(outputs[0], output)
        stage, sync = inputs[1:]
        self.assertEqual(tuple(output.shape), (m, world_size * n))
        self.assertEqual(stage.numel(), world_size * local.numel())
        self.assertEqual(stage.pool_hint, MemoryPool.ShmemRecyclable)
        self.assertGreaterEqual(sync.numel(), (2 * WORLD_SIZE + 1) * SYNC_STRIDE)
        self.assertEqual(sync.pool_hint, MemoryPool.ShmemPersistent)
        self.assertEqual(builder.tiling_table()[op_id].tilecnt, 1)
        self.assertEqual(
            builder.tiling_table()[op_id].inner_block,
            {"BLOCK_M": 8, "BLOCK_N": 1024},
        )


if __name__ == "__main__":
    unittest.main()
