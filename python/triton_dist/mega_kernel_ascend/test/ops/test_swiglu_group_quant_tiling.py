# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_swiglu_group_quant_tiling
# CONDITION: ASCEND
"""Host checks for swiglu_group_quant's column block, task counts and codegen.

No NPU is required: this pins the operator-owned tiling defaults and the
constants the codegen bakes into the kernel, so a block or width change is
caught without a device.
"""
import unittest
from types import SimpleNamespace

import torch

from triton_dist.mega_kernel_ascend.models_blade.tasks.swiglu_group_quant import (
    codegen_swiglu_group_quant,
    codegen_swiglu_group_quant_grouped,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingRequest,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.hardware import (
    fits_hardware,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.swiglu_group_quant import (
    SWIGLU_GROUP_QUANT,
    SWIGLU_GROUP_QUANT_GROUPED,
    _USABLE_UB_BYTES,
    _filter_blocks,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.types import (
    TilingProblem,
    TilingSelection,
)


A5 = HardwareProfile.pinned("950")
A910B = HardwareProfile.pinned("910B")
# Deliberately smaller than one A5 tile: only the narrow block fits here.
SMALL_UB = HardwareProfile(name="small-ub", ub_bytes=64 * 1024, aiv_count=48)


def empty(shape, dtype=torch.bfloat16):
    return torch.empty(shape, dtype=dtype)


def dense_problem(m=8, n=2048, hardware=A5):
    return TilingProblem(
        op_type=SWIGLU_GROUP_QUANT.key,
        inputs=(empty((m, 2 * n)),),
        outputs=(empty((m, n), torch.float8_e4m3fn),
                 empty((m, (n + 31) // 32), torch.uint8),
                 empty((m, n))),
        hardware=hardware,
        intended_block_dim=28,
    )


def grouped_problem(m=256, n=1088, lanes=32, hardware=A5):
    return TilingProblem(
        op_type=SWIGLU_GROUP_QUANT_GROUPED.key,
        inputs=(empty((m, 2 * n)),
                torch.empty((lanes,), dtype=torch.int64)),
        outputs=(empty((m, n), torch.float8_e4m3fn),
                 empty((m, (n + 31) // 32), torch.uint8),
                 empty((m, n)),
                 empty((lanes,), torch.int32)),
        hardware=hardware,
        intended_block_dim=28,
    )


class SwigluGroupQuantTilingTests(unittest.TestCase):
    def test_wide_column_block_is_the_operator_default(self):
        problem = dense_problem()
        blocks = SWIGLU_GROUP_QUANT.generate_inner_blocks(
            problem, TilingRequest())
        self.assertEqual(dict(blocks[0]), {"BLOCK_M": 8, "BLOCK_N": 512})
        selection = SWIGLU_GROUP_QUANT.baseline(problem, TilingRequest())
        self.assertEqual(dict(selection.inner_block),
                         {"BLOCK_M": 8, "BLOCK_N": 512})
        self.assertEqual(SWIGLU_GROUP_QUANT.policy_version,
                         "v2-operator-defaults")

    def test_narrow_block_stays_reachable_by_pin(self):
        problem = dense_problem()
        request = TilingRequest(inner_block={"BLOCK_N": 256})
        blocks = SWIGLU_GROUP_QUANT.generate_inner_blocks(problem, request)
        self.assertEqual([dict(block) for block in blocks],
                         [{"BLOCK_M": 8, "BLOCK_N": 256}])
        selection = SWIGLU_GROUP_QUANT.baseline(problem, request)
        self.assertEqual(int(selection.inner_block["BLOCK_N"]), 256)
        with self.assertRaises(ValueError):
            SWIGLU_GROUP_QUANT.generate_inner_blocks(
                problem, TilingRequest(inner_block={"BLOCK_N": 1024}))

    def test_wide_block_is_the_largest_that_fits_the_usable_ub(self):
        problem = dense_problem()
        wide = SWIGLU_GROUP_QUANT.estimate_resources(
            problem, {"BLOCK_M": 8, "BLOCK_N": 512})
        wider = SWIGLU_GROUP_QUANT.estimate_resources(
            problem, {"BLOCK_M": 8, "BLOCK_N": 1024})
        self.assertTrue(fits_hardware(A5, wide)[0])
        self.assertLessEqual(wide.ub_bytes, _USABLE_UB_BYTES)
        self.assertGreater(wider.ub_bytes, _USABLE_UB_BYTES)

    def test_block_filter_uses_the_usable_budget_not_the_raw_profile(self):
        # The A5 profile reports 512 KiB; a 1024-wide block fits that raw
        # figure, so only the capped budget can reject it.
        problem = dense_problem()
        wider = ({"BLOCK_M": 8, "BLOCK_N": 1024},)
        self.assertEqual(
            _filter_blocks(SWIGLU_GROUP_QUANT.estimate_resources, problem,
                           wider),
            ())
        wide = ({"BLOCK_M": 8, "BLOCK_N": 512},)
        self.assertEqual(
            len(_filter_blocks(SWIGLU_GROUP_QUANT.estimate_resources, problem,
                               wide)),
            1)

    def test_910b_preset_keeps_the_wide_block_and_rejects_1024(self):
        # 910B reports 192 KiB raw: the 512-wide block still fits, so the
        # narrow fallback stays a genuinely small-profile path.
        problem = dense_problem(hardware=A910B)
        blocks = SWIGLU_GROUP_QUANT.generate_inner_blocks(
            problem, TilingRequest())
        self.assertEqual([dict(block)["BLOCK_N"] for block in blocks],
                         [512, 256])
        with self.assertRaises(ValueError):
            SWIGLU_GROUP_QUANT.generate_inner_blocks(
                problem, TilingRequest(inner_block={"BLOCK_N": 1024}))

    def test_profile_without_a_ub_figure_keeps_the_candidates(self):
        # An unknown capacity must not reject every block.
        problem = dense_problem(hardware=HardwareProfile(name="generic"))
        blocks = SWIGLU_GROUP_QUANT.generate_inner_blocks(
            problem, TilingRequest())
        self.assertEqual([dict(block)["BLOCK_N"] for block in blocks],
                         [512, 256])

    def test_small_ub_profile_falls_back_to_the_narrow_block(self):
        problem = dense_problem(hardware=SMALL_UB)
        blocks = SWIGLU_GROUP_QUANT.generate_inner_blocks(
            problem, TilingRequest())
        self.assertEqual([dict(block)["BLOCK_N"] for block in blocks], [256])

    def test_without_a_profile_the_wide_default_survives(self):
        problem = dense_problem(hardware=None)
        blocks = SWIGLU_GROUP_QUANT.generate_inner_blocks(
            problem, TilingRequest())
        self.assertEqual([dict(block)["BLOCK_N"] for block in blocks],
                         [512, 256])

    def test_dense_task_count_follows_the_row_window(self):
        problem = dense_problem(m=512)
        selection = SWIGLU_GROUP_QUANT.baseline(
            problem, TilingRequest(tile_geometry={"TILE_ROWS": 64}))
        self.assertEqual(SWIGLU_GROUP_QUANT.resolve(problem, selection).tilecnt,
                         8)
        single = dense_problem(m=8)
        selection = SWIGLU_GROUP_QUANT.baseline(
            single, TilingRequest(tile_geometry={"TILE_ROWS": 8}))
        self.assertEqual(SWIGLU_GROUP_QUANT.resolve(single, selection).tilecnt,
                         1)

    def test_grouped_column_block_matches_the_dense_default(self):
        problem = grouped_problem(lanes=32)
        blocks = SWIGLU_GROUP_QUANT_GROUPED.generate_inner_blocks(
            problem, TilingRequest())
        self.assertEqual([dict(block) for block in blocks],
                         [{"BLOCK_M": 8, "BLOCK_N": 512},
                          {"BLOCK_M": 8, "BLOCK_N": 256}])
        selection = SWIGLU_GROUP_QUANT_GROUPED.baseline(
            problem, TilingRequest())
        self.assertEqual(dict(selection.inner_block),
                         {"BLOCK_M": 8, "BLOCK_N": 512})

    def test_grouped_tile_count_is_the_lane_count(self):
        problem = grouped_problem(lanes=32)
        selection = SWIGLU_GROUP_QUANT_GROUPED.baseline(
            problem, TilingRequest())
        resolved = SWIGLU_GROUP_QUANT_GROUPED.resolve(problem, selection)
        self.assertEqual(resolved.tilecnt, 32)
        self.assertEqual(dict(selection.inner_block),
                         {"BLOCK_M": 8, "BLOCK_N": 512})
        self.assertEqual(dict(resolved.args),
                         {"M": 256, "N": 1088, "GROUPS": 32})
        pinned = SWIGLU_GROUP_QUANT_GROUPED.baseline(
            problem, TilingRequest(inner_block={"BLOCK_N": 256}))
        self.assertEqual(int(pinned.inner_block["BLOCK_N"]), 256)
        self.assertEqual(SWIGLU_GROUP_QUANT_GROUPED.resolve(
            problem, pinned).tilecnt, 32)

    def test_grouped_resolve_rejects_blocks_the_profile_cannot_hold(self):
        problem = grouped_problem(lanes=32, hardware=SMALL_UB)
        narrow = SWIGLU_GROUP_QUANT_GROUPED.baseline(
            problem, TilingRequest())
        self.assertEqual(int(narrow.inner_block["BLOCK_N"]), 256)
        self.assertEqual(SWIGLU_GROUP_QUANT_GROUPED.resolve(
            problem, narrow).tilecnt, 32)
        wide = TilingSelection({"BLOCK_M": 8, "BLOCK_N": 512}, {})
        with self.assertRaises(ValueError):
            SWIGLU_GROUP_QUANT_GROUPED.resolve(problem, wide)

    def test_codegen_bakes_the_output_width(self):
        dense = dense_problem(m=8, n=2048)
        source = codegen_swiglu_group_quant(SimpleNamespace(
            extra_params={}, io_tensors=(dense.inputs, dense.outputs),
            inner_block={"BLOCK_M": 8, "BLOCK_N": 512}))
        self.assertIn("BLOCK_N=512", source)
        self.assertIn("HAS_GROUPS=0", source)
        self.assertIn("N_COLS=2048", source)
        grouped = grouped_problem()
        source = codegen_swiglu_group_quant_grouped(SimpleNamespace(
            extra_params={}, io_tensors=(grouped.inputs, grouped.outputs),
            inner_block={"BLOCK_M": 8, "BLOCK_N": 512}))
        self.assertIn("HAS_GROUPS=1", source)
        self.assertIn("N_COLS=1088", source)


if __name__ == '__main__':
    unittest.main()
