# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-side Index3D auto-tiling checks; no compilation or NPU launch."""

# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_index_3d_blade_auto -v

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
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.index_3d import INDEX_3D
from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import resolve_request


def make_tensors(d0=8, d1=7, m=19, n=513):
    x = torch.empty((d0, d1, n), dtype=torch.bfloat16, device="cpu")
    idx0 = torch.empty(m, dtype=torch.int32, device="cpu")
    idx1 = torch.empty(m, dtype=torch.int32, device="cpu")
    y = torch.empty((m, n), dtype=x.dtype, device="cpu")
    return x, idx0, idx1, y


class Index3DAutoTilingTests(unittest.TestCase):
    def make_builder(self, configs=None):
        builder = ModelBuilder(
            tiling_options=TilingOptions(prune=True, configs=configs),
            hardware=HardwareProfile.pinned("950"),
        )
        self.addCleanup(builder.finalize)
        return builder

    def test_resolved_args_tile_count_and_tail_footprints(self):
        """Check selected geometry, packed args, tile count, and tail footprints."""
        for configs in (None, ({"TILE_ROWS": 4}, {"TILE_ROWS": 8})):
            with self.subTest(configs=configs):
                d0, d1, m, n = 8, 7, 19, 513
                x, idx0, idx1, y = make_tensors(d0, d1, m, n)
                builder = self.make_builder(configs)
                op_id = builder.make_index_3d(x, idx0, idx1, y)
                resolved = builder.tiling_table()[op_id]
                decision = builder.tiling_report()[op_id]
                self.assertEqual(decision.origin, "provisional")
                self.assertGreater(decision.candidate_count, 1)
                self.assertIsNone(decision.fallback_reason)
                self.assertEqual(decision.hardware_source, "pinned")

                rows = resolved.tile_geometry["TILE_ROWS"]
                self.assertGreater(rows, 0)
                if configs is not None:
                    self.assertIn(rows, [config["TILE_ROWS"] for config in configs])
                    self.assertNotEqual(m % rows, 0)
                self.assertEqual(resolved.inner_block, {"BLOCK_M": 1, "BLOCK_N": 256})
                self.assertEqual(
                    resolved.runtime.args, {"M": m, "N": n, "TILE_ROWS": rows}
                )
                self.assertEqual(
                    struct.unpack("<3i", resolved.packed_args), (m, n, rows)
                )
                self.assertEqual(resolved.tilecnt, (m + rows - 1) // rows)

                for tile in range(resolved.tilecnt):
                    start = tile * rows
                    table = builder._tile_footprint(
                        op_id, tile, x, role="input", index=0
                    )
                    ids0 = builder._tile_footprint(
                        op_id, tile, idx0, role="input", index=1
                    )
                    ids1 = builder._tile_footprint(
                        op_id, tile, idx1, role="input", index=2
                    )
                    out = builder._tile_footprint(
                        op_id, tile, y, role="output", index=0
                    )
                    self.assertEqual(table, TileFootprint((0, 0, 0), (d0, d1, n)))
                    self.assertEqual(ids0, TileFootprint((start,), (rows,)))
                    self.assertEqual(ids1, TileFootprint((start,), (rows,)))
                    self.assertEqual(out, TileFootprint((start, 0), (rows, n)))

                self.assertTrue(
                    ids0.overlaps(TileFootprint((m - 1,), (1,)), idx0.shape)
                )
                self.assertFalse(
                    ids0.overlaps(TileFootprint((m,), (rows,)), idx0.shape)
                )
                self.assertTrue(
                    out.overlaps(TileFootprint((m - 1, 0), (1, n)), y.shape)
                )
                self.assertFalse(
                    out.overlaps(TileFootprint((m, 0), (rows, n)), y.shape)
                )

    def test_work_estimate_counts_column_blocks_without_row_padding(self):
        """Count masked column lanes without charging for rows the kernel skips."""
        cases = (
            (19, 513, 4, WorkEstimate(9747, 14592, 3072, 4845)),
            (19, 513, 8, WorkEstimate(9747, 14592, 6144, 4845)),
            (19, 513, 32, WorkEstimate(9747, 14592, 14592, 4845)),
            (19, 512, 4, WorkEstimate(9728, 9728, 2048, 0)),
            (1, 1, 8, WorkEstimate(1, 256, 256, 255)),
        )
        for m, n, rows, expected in cases:
            with self.subTest(m=m, n=n, tile_rows=rows):
                x, idx0, idx1, y = make_tensors(8, 7, m, n)
                problem = TilingProblem(
                    op_type="index_3d",
                    inputs=(x, idx0, idx1),
                    outputs=(y,),
                    hardware=HardwareProfile.pinned("950"),
                    intended_block_dim=24,
                )
                resolved = resolve_request(
                    INDEX_3D, problem, TilingRequest(tile_geometry={"TILE_ROWS": rows})
                )
                work = INDEX_3D.estimate_work(
                    problem, resolved.selection, resolved.runtime
                )
                self.assertEqual(work, expected)

    def test_per_op_options_override_automatic_builder(self):
        builder = self.make_builder()
        op_id = builder.make_index_3d(
            *make_tensors(),
            tiling=TilingRequest(tile_geometry={"TILE_ROWS": 3}),
            tiling_options=TilingOptions(prune=False),
        )
        resolved = builder.tiling_table()[op_id]
        self.assertEqual(resolved.tile_geometry["TILE_ROWS"], 3)
        self.assertEqual(resolved.tilecnt, 7)
        self.assertEqual(builder.tiling_report()[op_id].origin, "builtin")


if __name__ == "__main__":
    unittest.main()
