# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-side SharedForAdd tiling checks; no compilation or NPU launch."""

# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_shared_for_add_blade_auto -v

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
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.shared_for_add import (
    SHARED_FOR_ADD,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import resolve_request
from triton import cdiv

M, N = 128, 256


def make_tensors(m=M, n=N):
    lhs = torch.empty((m, n), dtype=torch.bfloat16, device="cpu")
    shared = torch.empty((m, n), dtype=torch.bfloat16, device="cpu")
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cpu")
    return lhs, shared, out


class SharedForAddAutoTilingTests(unittest.TestCase):
    def make_builder(self, configs=None):
        builder = ModelBuilder(
            tiling_options=TilingOptions(prune=True, configs=configs),
            hardware=HardwareProfile.pinned("950"),
        )
        self.addCleanup(builder.finalize)
        return builder

    def test_resolved_args_and_shared_whole_footprint(self):
        lhs, shared, out = make_tensors()
        builder = self.make_builder()
        op_id = builder.make_shared_for_add(lhs, shared, out)
        resolved = builder.tiling_table()[op_id]
        decision = builder.tiling_report()[op_id]
        rows = resolved.tile_geometry["TILE_ROWS"]

        self.assertEqual(decision.origin, "provisional")
        self.assertGreater(decision.candidate_count, 1)
        self.assertIsNone(decision.fallback_reason)
        self.assertEqual(resolved.inner_block, {"BLOCK_M": 32, "BLOCK_N": 256})
        self.assertEqual(struct.unpack("<3i", resolved.packed_args), (M, N, rows))
        self.assertEqual(resolved.tilecnt, cdiv(M, rows))

        for tile in range(resolved.tilecnt):
            start = tile * rows
            x_fp = builder._tile_footprint(op_id, tile, lhs, role="input", index=0)
            shared_fp = builder._tile_footprint(
                op_id, tile, shared, role="input", index=1
            )
            y_fp = builder._tile_footprint(op_id, tile, out, role="output", index=0)
            self.assertEqual(x_fp, TileFootprint((start, 0), (rows, N)))
            self.assertEqual(shared_fp, TileFootprint.whole(shared))
            self.assertEqual(y_fp, TileFootprint((start, 0), (rows, N)))

    def test_per_op_options_override_automatic_builder(self):
        builder = self.make_builder()
        op_id = builder.make_shared_for_add(
            *make_tensors(),
            tiling=TilingRequest(tile_geometry={"TILE_ROWS": 8}),
            tiling_options=TilingOptions(prune=False),
        )
        resolved = builder.tiling_table()[op_id]
        self.assertEqual(resolved.tile_geometry["TILE_ROWS"], 8)
        self.assertEqual(resolved.tilecnt, 16)
        self.assertEqual(builder.tiling_report()[op_id].origin, "builtin")

    def test_requires_contiguous_same_device(self):
        lhs, shared, out = make_tensors()
        builder = self.make_builder()
        noncontig = torch.empty((M, N + 1), dtype=torch.bfloat16)[:, :N]
        self.assertFalse(noncontig.is_contiguous())
        with self.assertRaises(AssertionError):
            builder.make_shared_for_add(noncontig, shared, out)
        with self.assertRaises(AssertionError):
            builder.make_shared_for_add(lhs, noncontig, out)
        with self.assertRaises(AssertionError):
            builder.make_shared_for_add(lhs, shared, noncontig)

    def test_work_estimate_counts_inner_blocks(self):
        """TILE_ROWS=4 still pays one 32x256 block per tile, not 4*256."""
        # M, N, TILE_ROWS, expected (logical, executed, tile volume, padding).
        cases = (
            (128, 256, 4, WorkEstimate(32768, 262144, 8192, 229376)),
            (128, 256, 32, WorkEstimate(32768, 32768, 8192, 0)),
            (128, 257, 32, WorkEstimate(32896, 65536, 16384, 32640)),
        )
        for m, n, rows, expected in cases:
            with self.subTest(m=m, n=n, tile_rows=rows):
                lhs, shared, out = make_tensors(m, n)
                problem = TilingProblem(
                    op_type="shared_for_add",
                    inputs=(lhs, shared),
                    outputs=(out,),
                    hardware=HardwareProfile.pinned("950"),
                    intended_block_dim=24,
                )
                resolved = resolve_request(
                    SHARED_FOR_ADD,
                    problem,
                    TilingRequest(tile_geometry={"TILE_ROWS": rows}),
                )
                work = SHARED_FOR_ADD.estimate_work(
                    problem, resolved.selection, resolved.runtime
                )
                self.assertEqual(work, expected)


if __name__ == "__main__":
    unittest.main()
