# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host checks for AddRMSNorm's resident row block and hardware filtering."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling.hardware import HardwareProfile, fits_hardware
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.add_rms_norm import ADD_RMS_NORM, reduction_mode
from triton_dist.mega_kernel_ascend.models_blade.tiling.types import (
    ResourceEstimate, TilingProblem, TilingRequest, TilingSelection,
)


class AddRMSNormTilingTests(unittest.TestCase):
    def problem(self, m, n):
        x = torch.empty(m, n, dtype=torch.bfloat16)
        gamma = torch.empty(n, dtype=torch.bfloat16)
        rstd = torch.empty(m, 1, dtype=torch.float32)
        return TilingProblem(
            op_type="add_rms_norm", inputs=(x, x, gamma), outputs=(x, x, rstd),
            hardware=HardwareProfile.pinned("910B"), intended_block_dim=24)

    def test_shape_selected_blocks_and_hardware_filter(self):
        for m, n, mode, chunk in ((1, 6144, 1, 64), (16, 6144, 1, 64),
                                  (17, 6144, 2, 64), (50, 6144, 2, 64),
                                  (17, 6133, 0, 128), (50, 7144, 0, 128)):
            with self.subTest(m=m, n=n):
                problem = self.problem(m, n)
                baseline = ADD_RMS_NORM.baseline(problem, TilingRequest())
                block_m = min(32, 1 << (m - 1).bit_length())
                if n == 6144 and m <= 16:
                    block_m = 1
                if chunk == 128:
                    block_m = min(block_m, 16)
                self.assertEqual(baseline.inner_block, {"BLOCK_M": block_m, "BLOCK_N": chunk})
                self.assertEqual(reduction_mode(m, n), mode)
                candidates = ADD_RMS_NORM.generate_inner_blocks(problem, TilingRequest())
                self.assertEqual(candidates[0], baseline.inner_block)
                for inner_block in candidates:
                    self.assertTrue(fits_hardware(problem.hardware, ADD_RMS_NORM.estimate_resources(
                        problem, inner_block))[0])
                estimate = ADD_RMS_NORM.estimate_resources(problem, baseline.inner_block)
                self.assertTrue(fits_hardware(problem.hardware, estimate)[0])
                self.assertGreater(estimate.ub_bytes, 0)
                self.assertFalse(fits_hardware(problem.hardware, ResourceEstimate(
                    engine="aiv", ub_bytes=257824))[0])

    def test_geometry_does_not_change_reduction_or_resident_block(self):
        problem = self.problem(17, 6144)
        estimates = []
        for tile_rows in (1, 8, 32):
            selection = ADD_RMS_NORM.baseline(problem, TilingRequest(
                tile_geometry={"TILE_ROWS": tile_rows}))
            runtime = ADD_RMS_NORM.resolve(problem, selection)
            self.assertEqual(runtime.args, {"M": 17, "N": 6144, "TILE_ROWS": tile_rows})
            self.assertEqual(runtime.tilecnt, (17 + tile_rows - 1) // tile_rows)
            self.assertEqual(selection.inner_block, {"BLOCK_M": 32, "BLOCK_N": 64})
            self.assertEqual(reduction_mode(17, 6144), 2)
            estimates.append(ADD_RMS_NORM.estimate_resources(problem, selection.inner_block))
        self.assertTrue(all(value == estimates[0] for value in estimates))

    def test_stale_inner_blocks_are_rejected(self):
        problem = self.problem(16, 6144)
        for inner in ({"BLOCK_M": 32, "BLOCK_N": 128},
                      {"BLOCK_M": 1, "BLOCK_N": 128},
                      {"BLOCK_M": 16, "BLOCK_N": 64}):
            with self.subTest(inner=inner):
                with self.assertRaises(ValueError):
                    ADD_RMS_NORM.baseline(problem, TilingRequest(inner_block=inner))
                with self.assertRaises(ValueError):
                    ADD_RMS_NORM.generate_inner_blocks(problem, TilingRequest(inner_block=inner))
                with self.assertRaises(ValueError):
                    ADD_RMS_NORM.resolve(problem, TilingSelection(inner, {"TILE_ROWS": 1}))

    def test_explicit_candidate_matches_four_row_window(self):
        problem = self.problem(50, 6144)
        request = TilingRequest(inner_block={"BLOCK_M": 4, "BLOCK_N": 64},
                                tile_geometry={"TILE_ROWS": 4})
        selection = ADD_RMS_NORM.baseline(problem, request)
        self.assertEqual(selection.inner_block, request.inner_block)
        self.assertEqual(ADD_RMS_NORM.resolve(problem, selection).tilecnt, 13)

    def test_wider_prefill_reduction_candidates_preserve_row_task_count(self):
        problem = replace(self.problem(120, 6144), hardware=HardwareProfile.pinned("950"))
        block = {"BLOCK_M": 1, "BLOCK_N": 8192}
        self.assertIn(block, ADD_RMS_NORM.generate_inner_blocks(
            problem, TilingRequest()))
        selection = ADD_RMS_NORM.baseline(
            problem, TilingRequest(inner_block=block,
                                   tile_geometry={"TILE_ROWS": 8}))
        self.assertEqual(ADD_RMS_NORM.resolve(problem, selection).tilecnt, 15)
        self.assertTrue(fits_hardware(
            problem.hardware, ADD_RMS_NORM.estimate_resources(
                problem, selection.inner_block))[0])
        from triton_dist.mega_kernel_ascend.models_blade.tasks.norm import codegen_add_rms_norm
        source = codegen_add_rms_norm(SimpleNamespace(
            extra_params={'rms_eps': 1e-5}, io_tensors=(problem.inputs, problem.outputs),
            inner_block=selection.inner_block))
        self.assertIn("RESIDENT_GROUPS=96", source)

    def test_work_counts_masked_rows_and_column_tail(self):
        problem = self.problem(17, 6133)
        selection = ADD_RMS_NORM.baseline(problem, TilingRequest(tile_geometry={"TILE_ROWS": 8}))
        runtime = ADD_RMS_NORM.resolve(problem, selection)
        work = ADD_RMS_NORM.estimate_work(problem, selection, runtime)
        self.assertEqual(work.logical_work, 2 * 17 * 6133)
        self.assertEqual(work.executed_work, 2 * 48 * 6144)
        self.assertEqual(work.padding, 2 * (48 * 6144 - 17 * 6133))
        self.assertEqual(work.tile_volume, 2 * 16 * 6144)

    def test_shape_and_hardware_limit_resident_rows(self):
        for m, n in ((1, 6144), (8, 6144), (50, 6144), (50, 7144)):
            problem = self.problem(m, n)
            selection = ADD_RMS_NORM.baseline(problem, TilingRequest())
            estimate = ADD_RMS_NORM.estimate_resources(problem, selection.inner_block)
            self.assertTrue(fits_hardware(problem.hardware, estimate)[0])
            self.assertLessEqual(selection.inner_block["BLOCK_M"], 32)
        problem = self.problem(50, 6144)
        selection = ADD_RMS_NORM.baseline(problem, TilingRequest())
        self.assertEqual(selection.inner_block["BLOCK_M"], 32)
        self.assertGreater(ADD_RMS_NORM.estimate_resources(
            problem, selection.inner_block).ub_bytes,
            ADD_RMS_NORM.estimate_resources(problem, {"BLOCK_M": 1, "BLOCK_N": 64}).ub_bytes)

    def test_work_counts_multiple_blocks_and_final_tile(self):
        problem = self.problem(65, 6144)
        selection = ADD_RMS_NORM.baseline(problem, TilingRequest(tile_geometry={"TILE_ROWS": 64}))
        runtime = ADD_RMS_NORM.resolve(problem, selection)
        work = ADD_RMS_NORM.estimate_work(problem, selection, runtime)
        self.assertEqual(runtime.tilecnt, 2)
        self.assertEqual(work.logical_work, 2 * 65 * 6144)
        self.assertEqual(work.executed_work, 2 * 96 * 6144)
        self.assertEqual(work.tile_volume, 2 * 64 * 6144)
        self.assertEqual(work.padding, 2 * 31 * 6144)

    def test_semantic_tensor_contract_is_enforced(self):
        problem = self.problem(8, 6144)
        ADD_RMS_NORM.baseline(problem, TilingRequest())

        bad_cases = (
            (problem.inputs[:2], problem.outputs, "three inputs"),
            (problem.inputs, problem.outputs[:2], "three outputs"),
            (
                (problem.inputs[0], problem.inputs[1],
                 torch.empty(6143, dtype=torch.bfloat16)),
                problem.outputs,
                "gamma shape",
            ),
            (
                problem.inputs,
                (problem.outputs[0], problem.outputs[1],
                 torch.empty(8, 1, dtype=torch.bfloat16)),
                "rstd dtype",
            ),
        )
        for inputs, outputs, message in bad_cases:
            with self.subTest(message=message):
                invalid = TilingProblem(
                    op_type="add_rms_norm", inputs=inputs, outputs=outputs,
                    hardware=problem.hardware, intended_block_dim=24)
                with self.assertRaisesRegex((TypeError, ValueError), message):
                    ADD_RMS_NORM.baseline(invalid, TilingRequest())

    def test_generic_make_op_cannot_bypass_semantic_validation(self):
        x1 = torch.empty(8, 6144, dtype=torch.bfloat16)
        x2 = torch.empty_like(x1)
        gamma = torch.empty(6144, dtype=torch.bfloat16)
        y = torch.empty_like(x1)
        x = torch.empty_like(x1)
        bad_rstd = torch.empty(8, 1, dtype=torch.bfloat16)
        builder = ModelBuilder(platform="950")
        with self.assertRaisesRegex(TypeError, "rstd dtype float32"):
            builder.make_op(
                "add_rms_norm", (x1, x2, gamma), (y, x, bad_rstd))
        self.assertEqual(builder.tiling_table(), {})
        self.assertEqual(builder._op_table, {})

    def test_codegen_keeps_width_in_runtime_args(self):
        from triton_dist.mega_kernel_ascend.models_blade.tasks.norm import codegen_add_rms_norm

        sources = []
        for n in (6133, 7144):
            problem = self.problem(50, n)
            selection = ADD_RMS_NORM.baseline(problem, TilingRequest())
            runtime = ADD_RMS_NORM.resolve(problem, selection)
            source = codegen_add_rms_norm(SimpleNamespace(
                extra_params={}, io_tensors=(problem.inputs, problem.outputs),
                inner_block=selection.inner_block))
            self.assertEqual(runtime.args["N"], n)
            self.assertNotIn("WIDTH", source)
            self.assertIn("REDUCTION_MODE=0", source)
            sources.append(source)
        self.assertEqual(sources[0], sources[1])


if __name__ == "__main__":
    unittest.main()
