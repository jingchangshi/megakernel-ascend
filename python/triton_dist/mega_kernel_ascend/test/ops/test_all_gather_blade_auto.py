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


def make_tensors(m=M, n=N, world_size=WORLD_SIZE, dtype=torch.bfloat16):
    local = torch.empty((m, n), dtype=dtype, device="cpu")
    peer = torch.empty((world_size * m, n), dtype=dtype, device="cpu")
    out = torch.empty((world_size * m, n), dtype=dtype, device="cpu")
    return local, peer, out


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

    def test_resolved_args_and_peer_whole_footprint(self):
        local, peer, out = make_tensors()
        builder = self.make_builder()
        op_id = builder.make_all_gather(local, out, peer)
        resolved = builder.tiling_table()[op_id]
        decision = builder.tiling_report()[op_id]

        self.assertEqual(decision.origin, "provisional")
        self.assertIsNone(decision.fallback_reason)
        self.assertEqual(resolved.inner_block, {"BLOCK_M": 32, "BLOCK_N": 256})
        self.assertEqual(resolved.tile_geometry["TILE_ROWS"], M)
        self.assertEqual(struct.unpack("<3i", resolved.packed_args), (M, N, M))
        self.assertEqual(resolved.tilecnt, 1)

        local_fp = builder._tile_footprint(op_id, 0, local, role="input", index=0)
        peer_fp = builder._tile_footprint(op_id, 0, peer, role="input", index=1)
        out_fp = builder._tile_footprint(op_id, 0, out, role="output", index=0)
        self.assertEqual(local_fp, TileFootprint((0, 0), (M, N)))
        self.assertEqual(peer_fp, TileFootprint.whole(peer))
        self.assertEqual(out_fp, TileFootprint.whole(out))

    def test_builtin_default_is_one_tile(self):
        builder = self.make_builder()
        local, peer, out = make_tensors()
        op_id = builder.make_all_gather(
            local,
            out,
            peer,
            tiling_options=TilingOptions(prune=False),
        )
        resolved = builder.tiling_table()[op_id]
        self.assertEqual(resolved.tile_geometry["TILE_ROWS"], M)
        self.assertEqual(resolved.tilecnt, 1)
        self.assertEqual(builder.tiling_report()[op_id].origin, "builtin")

    def test_multi_rank_rejects_split_tiles(self):
        builder = self.make_builder()
        local, peer, out = make_tensors()
        with self.assertRaises(ValueError) as ctx:
            builder.make_all_gather(
                local,
                out,
                peer,
                tiling=TilingRequest(tile_geometry={"TILE_ROWS": 8}),
                tiling_options=TilingOptions(prune=False),
            )
        self.assertIn("one tile", str(ctx.exception))

    def test_world_size_one_can_split_rows(self):
        builder = self.make_builder(world_size=1)
        local, peer, out = make_tensors(world_size=1)
        op_id = builder.make_all_gather(
            local,
            out,
            peer,
            tiling=TilingRequest(tile_geometry={"TILE_ROWS": 8}),
            tiling_options=TilingOptions(prune=False),
        )
        resolved = builder.tiling_table()[op_id]
        self.assertEqual(resolved.tile_geometry["TILE_ROWS"], 8)
        self.assertEqual(resolved.tilecnt, 16)
        self.assertEqual(builder.tiling_report()[op_id].origin, "builtin")

    def test_requires_contiguous_same_device(self):
        local, peer, out = make_tensors()
        builder = self.make_builder()
        noncontig = torch.empty((M, N + 1), dtype=torch.bfloat16)[:, :N]
        self.assertFalse(noncontig.is_contiguous())
        with self.assertRaises(AssertionError):
            builder.make_all_gather(noncontig, out, peer)
        with self.assertRaises(AssertionError):
            builder.make_all_gather(local, noncontig, peer)
        peer_nc = torch.empty((WORLD_SIZE * M, N + 1), dtype=torch.bfloat16)[:, :N]
        with self.assertRaises(AssertionError):
            builder.make_all_gather(local, out, peer_nc)

    def test_rejects_wrong_gathered_shape(self):
        local, peer, out = make_tensors()
        builder = self.make_builder()
        bad = torch.empty((M, N), dtype=torch.bfloat16, device="cpu")
        with self.assertRaises(ValueError):
            builder.make_all_gather(local, bad, peer)
        with self.assertRaises(ValueError):
            builder.make_all_gather(local, out, bad)

    def test_rejects_reused_peer_mem(self):
        builder = self.make_builder()
        local, peer, out = make_tensors()
        builder.make_all_gather(local, out, peer)
        other_local, _, other_out = make_tensors()
        with self.assertRaises(ValueError) as ctx:
            builder.make_all_gather(other_local, other_out, peer)
        self.assertIn("cannot be reused", str(ctx.exception))

    def test_distinct_peer_mems_are_allowed(self):
        builder = self.make_builder()
        local_a, peer_a, out_a = make_tensors()
        local_b, peer_b, out_b = make_tensors()
        first = builder.make_all_gather(local_a, out_a, peer_a)
        second = builder.make_all_gather(local_b, out_b, peer_b)
        self.assertEqual((first, second), (0, 1))

    def test_make_overrides_builder_world_size(self):
        local, peer, out = make_tensors(world_size=2)
        builder = self.make_builder(world_size=8)
        op_id = builder.make_all_gather(local, out, peer, world_size=2, rank=1)
        extra = builder._op_table[op_id].extra_params
        self.assertEqual(extra["rank"], 1)
        self.assertEqual(extra["world_size"], 2)

    def test_work_estimate_counts_inner_blocks(self):
        """TILE_ROWS=4 still pays a 32x256 block per tile, times publish+gather."""
        # M, N, TILE_ROWS, world_size, expected work.
        cases = (
            (128, 256, 128, 1, WorkEstimate(32768, 65536, 65536, 32768)),
            (128, 256, 128, 4, WorkEstimate(131072, 163840, 163840, 32768)),
            (128, 256, 4, 1, WorkEstimate(32768, 524288, 16384, 491520)),
        )
        for m, n, rows, world_size, expected in cases:
            with self.subTest(m=m, n=n, tile_rows=rows, world_size=world_size):
                local, peer, out = make_tensors(m, n, world_size)
                problem = TilingProblem(
                    op_type="all_gather",
                    inputs=(local, peer),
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


if __name__ == "__main__":
    unittest.main()
