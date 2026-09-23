# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-side SelectV2 tiling and dependency checks; no compilation or NPU launch."""

# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_select_v2_blade_auto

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
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.select_v2 import SELECT_V2
from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import resolve_request


def make_tensors(m=19, n=513):
    cond = torch.empty(m, dtype=torch.bool, device="cpu")
    true_val, false_val, y = [
        torch.empty((m, n), dtype=torch.bfloat16, device="cpu") for _ in range(3)
    ]
    return cond, true_val, false_val, y


class SelectV2AutoTilingTests(unittest.TestCase):
    def make_builder(self, configs=None):
        builder = ModelBuilder(
            tiling_options=TilingOptions(prune=True, configs=configs),
            hardware=HardwareProfile.pinned("950"),
        )
        self.addCleanup(builder.finalize)
        return builder

    def test_resolved_args_tile_count_and_tail_footprints(self):
        # Restricting candidates to 4/8 guarantees a partial final tile for M=19.
        for configs in (None, ({"TILE_ROWS": 4}, {"TILE_ROWS": 8})):
            with self.subTest(configs=configs):
                m, n = 19, 513
                cond, true_val, false_val, y = make_tensors(m, n)
                builder = self.make_builder(configs)
                op_id = builder.make_select_v2(cond, true_val, false_val, y)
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
                    struct.unpack("<3i", resolved.packed_args), (m, n, rows)
                )
                self.assertEqual(resolved.tilecnt, (m + rows - 1) // rows)

                for tile in range(resolved.tilecnt):
                    start = tile * rows
                    condition = builder._tile_footprint(
                        op_id, tile, cond, role="input", index=0
                    )
                    self.assertEqual(condition, TileFootprint((start,), (rows,)))
                    for role, index, tensor in (
                        ("input", 1, true_val),
                        ("input", 2, false_val),
                        ("output", 0, y),
                    ):
                        footprint = builder._tile_footprint(
                            op_id, tile, tensor, role=role, index=index
                        )
                        self.assertEqual(
                            footprint, TileFootprint((start, 0), (rows, n))
                        )

                # Footprints can extend past M; overlap clips them to the tensor.
                self.assertTrue(
                    condition.overlaps(TileFootprint((m - 1,), (1,)), cond.shape)
                )
                self.assertFalse(
                    condition.overlaps(TileFootprint((m,), (rows,)), cond.shape)
                )
                self.assertTrue(
                    footprint.overlaps(TileFootprint((m - 1, 0), (1, n)), y.shape)
                )
                self.assertFalse(
                    footprint.overlaps(TileFootprint((m, 0), (rows, n)), y.shape)
                )

    def test_per_op_options_override_automatic_builder(self):
        builder = self.make_builder()
        op_id = builder.make_select_v2(
            *make_tensors(),
            tiling=TilingRequest(tile_geometry={"TILE_ROWS": 3}),
            tiling_options=TilingOptions(prune=False),
        )
        resolved = builder.tiling_table()[op_id]
        self.assertEqual(resolved.tile_geometry["TILE_ROWS"], 3)
        self.assertEqual(resolved.tilecnt, 7)
        self.assertEqual(builder.tiling_report()[op_id].origin, "builtin")

    def test_work_estimate_counts_column_blocks_without_row_padding(self):
        # M, N, TILE_ROWS, expected (logical, executed, tile volume, padding).
        cases = (
            (19, 513, 4, WorkEstimate(9747, 14592, 3072, 4845)),
            (19, 513, 8, WorkEstimate(9747, 14592, 6144, 4845)),
            (19, 513, 32, WorkEstimate(9747, 14592, 14592, 4845)),
            (19, 512, 4, WorkEstimate(9728, 9728, 2048, 0)),
            (1, 1, 8, WorkEstimate(1, 256, 256, 255)),
        )
        for m, n, rows, expected in cases:
            with self.subTest(m=m, n=n, tile_rows=rows):
                cond, true_val, false_val, y = make_tensors(m, n)
                problem = TilingProblem(
                    op_type="select_v2",
                    inputs=(cond, true_val, false_val),
                    outputs=(y,),
                    hardware=HardwareProfile.pinned("950"),
                    intended_block_dim=24,
                )
                resolved = resolve_request(
                    SELECT_V2, problem, TilingRequest(tile_geometry={"TILE_ROWS": rows})
                )
                self.assertEqual(
                    SELECT_V2.estimate_work(
                        problem, resolved.selection, resolved.runtime
                    ),
                    expected,
                )

    def test_both_value_producers_and_output_consumer_edges(self):
        """Each SelectV2 tile waits for overlapping rows from both value inputs."""
        m, n = 19, 513
        cond, true_val, false_val, y = make_tensors(m, n)
        builder = self.make_builder()
        producers = [
            builder.make_add(
                torch.empty_like(value), torch.empty_like(value), value, TILE_ROWS=rows
            )
            for value, rows in ((true_val, 5), (false_val, 7))
        ]
        select = builder.make_select_v2(
            cond,
            true_val,
            false_val,
            y,
            configs=({"TILE_ROWS": 4}, {"TILE_ROWS": 8}),
        )
        consumer = builder.make_add(
            y, torch.empty_like(y), torch.empty_like(y), TILE_ROWS=3
        )
        table = builder.tiling_table()
        self.assertEqual(builder.tiling_report()[select].origin, "provisional")
        self.assertIsNone(builder.tiling_report()[select].fallback_reason)
        self.assertGreater(table[select].tilecnt, 1)
        node_ids = {
            (op_id, tile): node_id
            for node_id, (op_id, tile) in enumerate(
                (op_id, tile)
                for op_id, resolved in table.items()
                for tile in range(resolved.tilecnt)
            )
        }
        expected = set()
        for source, destination in (
            (producers[0], select),
            (producers[1], select),
            (select, consumer),
        ):
            source_rows = table[source].tile_geometry["TILE_ROWS"]
            destination_rows = table[destination].tile_geometry["TILE_ROWS"]
            for src in range(table[source].tilecnt):
                for dst in range(table[destination].tilecnt):
                    start = max(src * source_rows, dst * destination_rows)
                    end = min((src + 1) * source_rows, (dst + 1) * destination_rows, m)
                    if start < end:
                        expected.add(
                            (node_ids[source, src], node_ids[destination, dst])
                        )
        self.assertEqual(
            {(edge.src, edge.dst) for edge in builder._tile_edges(node_ids)}, expected
        )


if __name__ == "__main__":
    unittest.main()
