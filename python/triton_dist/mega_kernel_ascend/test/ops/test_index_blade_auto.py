# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Index tiling checks and NPU-backed registration; no kernel launch."""

# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_index_blade_auto -v

import struct
import unittest
from types import SimpleNamespace

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tasks.index import codegen_index
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TileFootprint,
    TilingOptions,
    TilingProblem,
    TilingRequest,
    WorkEstimate,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.index import INDEX_ROWS
from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import resolve_request


def make_tensors(d=11, m=19, n=513, dtype=torch.bfloat16, index_dtype=torch.int32, device="cpu"):
    """Return x, indices, and the outputs the dtype path writes."""
    x = torch.empty((d, n), dtype=dtype, device=device)
    indices = torch.empty(m, dtype=index_dtype, device=device)
    count = 2 if dtype == torch.int32 else 1
    outputs = [torch.empty((m, n), dtype=dtype, device=device) for _ in range(count)]
    return x, indices, outputs


class IndexAutoTilingTests(unittest.TestCase):
    def make_builder(self, configs=None):
        builder = ModelBuilder(
            tiling_options=TilingOptions(prune=True, configs=configs),
            hardware=HardwareProfile.pinned("950"),
        )
        self.addCleanup(builder.finalize)
        return builder

    def test_resolved_args_tile_count_and_tail_footprints(self):
        """Check selected geometry, packed args, tile count, and tail footprints."""
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            self.skipTest("ModelBuilder registration requires NPU tensors")
        d, m, n = 11, 19, 513
        for dtype in (torch.bfloat16, torch.int32):
            for configs in (None, ({"TILE_ROWS": 4}, {"TILE_ROWS": 8})):
                with self.subTest(dtype=dtype, configs=configs):
                    x, indices, outputs = make_tensors(d, m, n, dtype, device="npu")
                    builder = self.make_builder(configs)
                    op_id = builder.make_index(x, indices, *outputs)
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
                    self.assertEqual(
                        resolved.inner_block, {"BLOCK_M": 1, "BLOCK_N": 256}
                    )
                    self.assertEqual(
                        resolved.runtime.args,
                        {"M": m, "N": n, "TILE_ROWS": rows, "D": d},
                    )
                    self.assertEqual(
                        struct.unpack("<4i", resolved.packed_args), (m, n, rows, d)
                    )
                    self.assertEqual(resolved.tilecnt, (m + rows - 1) // rows)

                    for tile in range(resolved.tilecnt):
                        start = tile * rows
                        table = builder._tile_footprint(
                            op_id, tile, x, role="input", index=0
                        )
                        ids = builder._tile_footprint(
                            op_id, tile, indices, role="input", index=1
                        )
                        self.assertEqual(table, TileFootprint((0, 0), (d, n)))
                        self.assertEqual(ids, TileFootprint((start,), (rows,)))
                        for index, output in enumerate(outputs):
                            out = builder._tile_footprint(
                                op_id, tile, output, role="output", index=index
                            )
                            self.assertEqual(
                                out, TileFootprint((start, 0), (rows, n))
                            )

                    self.assertTrue(
                        ids.overlaps(TileFootprint((m - 1,), (1,)), indices.shape)
                    )
                    self.assertFalse(
                        ids.overlaps(TileFootprint((m,), (rows,)), indices.shape)
                    )
                    self.assertTrue(
                        out.overlaps(TileFootprint((m - 1, 0), (1, n)), (m, n))
                    )
                    self.assertFalse(
                        out.overlaps(TileFootprint((m, 0), (rows, n)), (m, n))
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
                x, indices, outputs = make_tensors(11, m, n)
                problem = TilingProblem(
                    op_type="index",
                    inputs=(x, indices),
                    outputs=tuple(outputs),
                    hardware=HardwareProfile.pinned("950"),
                    intended_block_dim=24,
                )
                resolved = resolve_request(
                    INDEX_ROWS, problem, TilingRequest(tile_geometry={"TILE_ROWS": rows})
                )
                work = INDEX_ROWS.estimate_work(
                    problem, resolved.selection, resolved.runtime
                )
                self.assertEqual(work, expected)

    def test_int32_keeps_the_incremented_copy_resident(self):
        """The INT32 path holds x + 1 beside x; BF16 holds one block."""
        ub = {}
        for dtype in (torch.bfloat16, torch.int32):
            x, indices, outputs = make_tensors(dtype=dtype)
            problem = TilingProblem(
                op_type="index",
                inputs=(x, indices),
                outputs=tuple(outputs),
                hardware=HardwareProfile.pinned("950"),
                intended_block_dim=24,
            )
            ub[dtype] = INDEX_ROWS.estimate_resources(
                problem, INDEX_ROWS.fixed_inner_block
            ).ub_bytes
        self.assertEqual(ub[torch.bfloat16], 256 * (2 + 8 + 1) + 32)
        self.assertEqual(ub[torch.int32], 256 * (8 + 8 + 1) + 32)

    def test_outputs_follow_the_dtype_path(self):
        """INT32 writes y and y_before; BF16 writes y alone."""
        x, indices, (y, y_before) = make_tensors(dtype=torch.int32)
        builder = self.make_builder()
        with self.assertRaisesRegex(AssertionError, "y_before"):
            builder.make_index(x, indices, y)
        bf16_x, bf16_indices, (bf16_y,) = make_tensors()
        with self.assertRaisesRegex(AssertionError, "y only"):
            builder.make_index(bf16_x, bf16_indices, bf16_y, bf16_y)
        for inputs, outputs in (
            ((x, indices), (y,)),
            ((bf16_x, bf16_indices), (bf16_y, bf16_y)),
        ):
            problem = TilingProblem(
                op_type="index",
                inputs=inputs,
                outputs=outputs,
                hardware=HardwareProfile.pinned("950"),
                intended_block_dim=24,
            )
            with self.subTest(outputs=len(outputs)):
                with self.assertRaisesRegex(ValueError, "expects outputs"):
                    resolve_request(INDEX_ROWS, problem, TilingRequest())

    def test_codegen_specializes_dtype_indices_and_negative_wrap(self):
        """Each constexpr comes from the tensors or the support_negative flag."""
        cases = (
            (torch.bfloat16, torch.int32, True,
             "DTYPE=tl.bfloat16, INDEX_DTYPE=tl.int32, ADD_ONE=0, SUPPORT_NEGATIVE=1"),
            (torch.int32, torch.int64, False,
             "DTYPE=tl.int32, INDEX_DTYPE=tl.int64, ADD_ONE=1, SUPPORT_NEGATIVE=0"),
        )
        for dtype, index_dtype, support_negative, expected in cases:
            with self.subTest(dtype=dtype, index_dtype=index_dtype):
                x, indices, outputs = make_tensors(dtype=dtype, index_dtype=index_dtype)
                problem = TilingProblem(op_type="index", inputs=(x, indices), outputs=tuple(outputs),
                                        hardware=HardwareProfile.pinned("950"), intended_block_dim=24)
                resolved = resolve_request(INDEX_ROWS, problem, TilingRequest())
                code = codegen_index(SimpleNamespace(
                    io_tensors=((x, indices), outputs), inner_block=resolved.inner_block,
                    extra_params={"support_negative": support_negative}))
                self.assertIn("BLOCK_M=1, BLOCK_N=256, " + expected, code)

    def test_per_op_options_override_automatic_builder(self):
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            self.skipTest("ModelBuilder registration requires NPU tensors")
        x, indices, outputs = make_tensors(device="npu")
        builder = self.make_builder()
        op_id = builder.make_index(
            x,
            indices,
            *outputs,
            tiling=TilingRequest(tile_geometry={"TILE_ROWS": 3}),
            tiling_options=TilingOptions(prune=False),
        )
        resolved = builder.tiling_table()[op_id]
        self.assertEqual(resolved.tile_geometry["TILE_ROWS"], 3)
        self.assertEqual(resolved.tilecnt, 7)
        self.assertEqual(builder.tiling_report()[op_id].origin, "builtin")


if __name__ == "__main__":
    unittest.main()
