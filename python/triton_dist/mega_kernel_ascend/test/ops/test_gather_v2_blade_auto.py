# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-side GatherV2 auto-tiling checks; no compilation or NPU launch."""

# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_gather_v2_blade_auto -v

from dataclasses import replace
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
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.gather_v2 import GATHER_V2
from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import resolve_request


class GatherV2AutoTilingTests(unittest.TestCase):
    def make_builder(self, configs=None):
        builder = ModelBuilder(
            tiling_options=TilingOptions(prune=True, configs=configs),
            hardware=HardwareProfile.pinned("950"),
        )
        self.addCleanup(builder.finalize)
        return builder

    def test_resolved_args_tile_count_and_tail_footprints(self):
        """Check selected geometry, packed args, tile count, and tail footprints."""
        # None exercises generated candidates. Restricting candidates to 4/8
        # guarantees a partial final tile because neither divides M=19.
        for configs in (None, ({"TILE_ROWS": 4}, {"TILE_ROWS": 8})):
            with self.subTest(configs=configs):
                v, m, n = 37, 19, 513
                weight = torch.empty((v, n), dtype=torch.bfloat16, device="cpu")
                indices = torch.empty(m, dtype=torch.int32, device="cpu")
                y = torch.empty((m, n), dtype=weight.dtype, device="cpu")
                builder = self.make_builder(configs)
                op_id = builder.make_gather_v2(weight, indices, y)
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
                self.assertEqual(resolved.inner_block, {"BLOCK_M": 1, "BLOCK_N": 1024})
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
                        op_id, tile, weight, role="input", index=0
                    )
                    ids = builder._tile_footprint(
                        op_id, tile, indices, role="input", index=1
                    )
                    out = builder._tile_footprint(
                        op_id, tile, y, role="output", index=0
                    )
                    self.assertEqual(table, TileFootprint((0, 0), (v, n)))
                    self.assertEqual(ids, TileFootprint((start,), (rows,)))
                    self.assertEqual(out, TileFootprint((start, 0), (rows, n)))

                # Tail footprints may include padding; overlap clips to shape.
                self.assertTrue(
                    ids.overlaps(TileFootprint((m - 1,), (1,)), indices.shape)
                )
                self.assertFalse(
                    ids.overlaps(TileFootprint((m,), (rows,)), indices.shape)
                )
                self.assertTrue(
                    out.overlaps(TileFootprint((m - 1, 0), (1, n)), y.shape)
                )
                self.assertFalse(
                    out.overlaps(TileFootprint((m, 0), (rows, n)), y.shape)
                )

    def test_work_estimate_counts_column_blocks_without_row_padding(self):
        """Count masked column lanes without charging for rows the kernel skips."""
        # M, N, TILE_ROWS, expected (logical, executed, tile volume, padding).
        cases = (
            # 513 columns use one masked 1024-lane block; the fifth tile has 3 rows.
            (19, 513, 4, WorkEstimate(9747, 19456, 4096, 9709)),
            # Larger row tiles change per-tile volume, not total visited rows.
            (19, 513, 8, WorkEstimate(9747, 19456, 8192, 9709)),
            # A tile larger than M still visits only 19 rows.
            (19, 513, 32, WorkEstimate(9747, 19456, 19456, 9709)),
            # Aligned columns have no masked lanes, even with a row-tile tail.
            (19, 512, 4, WorkEstimate(9728, 9728, 2048, 0)),
            # One valid element still uses one column block, not eight rows.
            (1, 1, 8, WorkEstimate(1, 256, 256, 255)),
        )
        for m, n, rows, expected in cases:
            with self.subTest(m=m, n=n, tile_rows=rows):
                weight = torch.empty((37, n), dtype=torch.bfloat16, device="cpu")
                indices = torch.empty(m, dtype=torch.int32, device="cpu")
                y = torch.empty((m, n), dtype=weight.dtype, device="cpu")
                problem = TilingProblem(
                    op_type="gather_v2",
                    inputs=(weight, indices),
                    outputs=(y,),
                    hardware=HardwareProfile.pinned("950"),
                    intended_block_dim=24,
                )
                resolved = resolve_request(
                    GATHER_V2, problem, TilingRequest(tile_geometry={"TILE_ROWS": rows})
                )
                work = GATHER_V2.estimate_work(
                    problem, resolved.selection, resolved.runtime
                )
                self.assertEqual(work, expected)

    def test_embedding_row_copy_and_legacy_pin(self):
        weight = torch.empty((1, 6144), dtype=torch.bfloat16)
        indices = torch.zeros(8, dtype=torch.int32)
        y = torch.empty((8, 6144), dtype=weight.dtype)
        problem = TilingProblem(op_type="gather_v2", inputs=(weight, indices),
                                outputs=(y,), hardware=HardwareProfile.pinned("950"),
                                intended_block_dim=24)
        for pin, expected in ((None, 8192), ({"BLOCK_N": 256}, 256)):
            request = TilingRequest(inner_block=pin)
            resolved = resolve_request(GATHER_V2, problem, request)
            self.assertEqual(resolved.inner_block["BLOCK_N"], expected)
            self.assertEqual(resolved.tilecnt, 8)
            self.assertEqual(GATHER_V2.generate_inner_blocks(problem, request),
                             (resolved.inner_block,))

        narrow_ub = replace(problem, hardware=HardwareProfile(ub_bytes=16 * 1024))
        self.assertEqual(resolve_request(GATHER_V2, narrow_ub, TilingRequest()).inner_block["BLOCK_N"], 256)

    def test_indirect_weight_edges_use_resolved_tile_counts(self):
        """Check every Gather tile depends on all tiles producing its weight table."""
        # V=M catches an accidental row-aligned footprint for the weight table.
        m, n = 19, 513
        weight = torch.empty((m, n), dtype=torch.bfloat16, device="cpu")
        indices = torch.empty(m, dtype=torch.int32, device="cpu")
        y = torch.empty_like(weight)
        builder = self.make_builder(({"TILE_ROWS": 4}, {"TILE_ROWS": 8}))
        producer = builder.make_add(
            torch.empty_like(weight), torch.empty_like(weight), weight
        )
        consumer = builder.make_gather_v2(weight, indices, y)
        table = builder.tiling_table()
        self.assertGreater(table[producer].tilecnt, 1)
        self.assertGreater(table[consumer].tilecnt, 1)
        self.assertEqual(builder.tiling_report()[consumer].origin, "provisional")
        self.assertIsNone(builder.tiling_report()[consumer].fallback_reason)

        node_ids = {
            (op_id, tile): node_id
            for node_id, (op_id, tile) in enumerate(
                (op_id, tile)
                for op_id, resolved in table.items()
                for tile in range(resolved.tilecnt)
            )
        }
        edges = builder._tile_edges(node_ids)
        # Indices are runtime data: any consumer tile may read any weight row.
        expected = {
            (node_ids[producer, src], node_ids[consumer, dst])
            for src in range(table[producer].tilecnt)
            for dst in range(table[consumer].tilecnt)
        }
        self.assertEqual({(edge.src, edge.dst) for edge in edges}, expected)


if __name__ == "__main__":
    unittest.main()
