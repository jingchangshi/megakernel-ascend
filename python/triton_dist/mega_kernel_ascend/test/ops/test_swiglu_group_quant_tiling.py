# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_swiglu_group_quant_tiling
# CONDITION: ASCEND
"""Host checks for swiglu_group_quant's fallback block, column pass and codegen.

No NPU is required: the AscendC tiling reader is stubbed to ``None`` so these
cases pin what the spec does when no vendor window exists (a host without the
built ext, or a vendor split column pass).  The aligned path has its own cases
in ``test_swiglu_group_quant_vendor_tiling.py``.
"""
import unittest
from types import SimpleNamespace

import torch

from triton_dist.mega_kernel_ascend.kernels.swiglu_group_quant import (
    column_pass,
)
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
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops import (
    swiglu_group_quant as swiglu_tiling,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.swiglu_group_quant import (
    SWIGLU_GROUP_QUANT,
    SWIGLU_GROUP_QUANT_GROUPED,
    _VENDOR_UB_BYTES,
    _filter_blocks,
    _round_up,
    vendor_ub_bytes,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.types import (
    TilingProblem,
    TilingSelection,
)


A5 = HardwareProfile.pinned("950")
A910B = HardwareProfile.pinned("910B")
# Deliberately smaller than the 512-wide default: only the narrow block fits.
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


class SwigluGroupQuantFallbackTests(unittest.TestCase):
    """Pin the operator-default path, independent of the AscendC ext."""

    def setUp(self):
        self._vendor = swiglu_tiling._vendor_tiling
        swiglu_tiling._vendor_tiling = lambda *args, **kwargs: None

    def tearDown(self):
        swiglu_tiling._vendor_tiling = self._vendor

    def test_vendor_budget_reproduces_the_vendor_row_factor(self):
        # ``rowFactor`` is the largest row count whose vendor UB footprint fits
        # ``ubSize`` (253952 on A5).  These three widths are the ones the real
        # ext reports, so the formula has to land on exactly 6 / 12 / 26.
        for cols, factor in ((2048, 6), (1088, 12), (512, 26)):
            self.assertLessEqual(vendor_ub_bytes(factor, cols),
                                 _VENDOR_UB_BYTES, cols)
            self.assertGreater(vendor_ub_bytes(factor + 1, cols),
                               _VENDOR_UB_BYTES, cols)

    def test_vendor_formula_counts_weight_and_origin(self):
        base = vendor_ub_bytes(8, 512)
        self.assertEqual(
            vendor_ub_bytes(8, 512, has_weight=True) - base,
            2 * _round_up(8, 8) * 4)
        self.assertEqual(
            base - vendor_ub_bytes(8, 512, output_origin=False),
            8 * 4 * _round_up(512, 16))

    def test_wide_column_block_is_the_operator_default(self):
        problem = dense_problem()
        blocks = SWIGLU_GROUP_QUANT.generate_inner_blocks(
            problem, TilingRequest())
        self.assertEqual([dict(block) for block in blocks],
                         [{"BLOCK_M": 8, "BLOCK_N": 512},
                          {"BLOCK_M": 8, "BLOCK_N": 256}])
        selection = SWIGLU_GROUP_QUANT.baseline(problem, TilingRequest())
        self.assertEqual(dict(selection.inner_block),
                         {"BLOCK_M": 8, "BLOCK_N": 512})
        self.assertEqual(SWIGLU_GROUP_QUANT.policy_version,
                         "v4-ascendc-schedule")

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

    def test_block_filter_uses_the_vendor_budget_not_the_raw_profile(self):
        # The A5 profile reports 512 KiB and an 8x2048 block fits that raw
        # figure, so only the vendor budget can reject it.  8x1024 fits both.
        problem = dense_problem()
        self.assertTrue(fits_hardware(A5, SWIGLU_GROUP_QUANT.estimate_resources(
            problem, {"BLOCK_M": 8, "BLOCK_N": 2048}))[0])
        self.assertEqual(
            _filter_blocks(SWIGLU_GROUP_QUANT.estimate_resources, problem,
                           ({"BLOCK_M": 8, "BLOCK_N": 2048},)),
            ())
        self.assertEqual(
            len(_filter_blocks(SWIGLU_GROUP_QUANT.estimate_resources, problem,
                               ({"BLOCK_M": 8, "BLOCK_N": 1024},))),
            1)

    def test_910b_preset_keeps_the_default_blocks(self):
        # 910B reports 192 KiB raw, which still holds the 512-wide default.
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

    def test_dense_row_windows_snap_to_whole_blocks(self):
        problem = dense_problem(m=64)
        block = {"BLOCK_M": 8, "BLOCK_N": 512}
        geometries = SWIGLU_GROUP_QUANT.generate_tile_geometries(
            problem, block, TilingRequest())
        self.assertTrue(geometries)
        for geometry in geometries:
            self.assertEqual(int(geometry["TILE_ROWS"]) % 8, 0, geometry)
        self.assertEqual(
            int(SWIGLU_GROUP_QUANT.baseline(
                problem, TilingRequest()).tile_geometry["TILE_ROWS"]) % 8,
            0)

    def test_dense_task_count_follows_the_row_window(self):
        problem = dense_problem(m=512)
        selection = SWIGLU_GROUP_QUANT.baseline(
            problem, TilingRequest(tile_geometry={"TILE_ROWS": 64}))
        self.assertEqual(SWIGLU_GROUP_QUANT.resolve(problem, selection).tilecnt,
                         8)
        single = dense_problem(m=8)
        selection = SWIGLU_GROUP_QUANT.baseline(single, TilingRequest())
        self.assertEqual(int(selection.tile_geometry["TILE_ROWS"]), 8)
        self.assertEqual(SWIGLU_GROUP_QUANT.resolve(single, selection).tilecnt,
                         1)

    def test_grouped_column_block_uses_the_full_width_window(self):
        problem = grouped_problem(lanes=32)
        blocks = SWIGLU_GROUP_QUANT_GROUPED.generate_inner_blocks(
            problem, TilingRequest())
        self.assertEqual([dict(block) for block in blocks],
                         [{"BLOCK_M": 8, "BLOCK_N": 1024}])
        selection = SWIGLU_GROUP_QUANT_GROUPED.baseline(
            problem, TilingRequest())
        self.assertEqual(dict(selection.inner_block),
                         {"BLOCK_M": 8, "BLOCK_N": 1024})

    def test_grouped_tile_count_is_the_vendor_tile_width(self):
        problem = grouped_problem(lanes=32)
        selection = SWIGLU_GROUP_QUANT_GROUPED.baseline(
            problem, TilingRequest())
        resolved = SWIGLU_GROUP_QUANT_GROUPED.resolve(problem, selection)
        self.assertEqual(resolved.tilecnt, 32)
        self.assertEqual(dict(selection.inner_block),
                         {"BLOCK_M": 8, "BLOCK_N": 1024})
        self.assertEqual(dict(resolved.args),
                         {"M": 256, "N": 1088, "GROUPS": 32,
                          "ROW_FACTOR": 12, "D_FACTOR": 1088, "D_LOOP": 1,
                          "TAIL_D_FACTOR": 1088})
        with self.assertRaises(ValueError):
            SWIGLU_GROUP_QUANT_GROUPED.baseline(
                problem, TilingRequest(inner_block={"BLOCK_N": 256}))

    def test_grouped_tile_count_never_exceeds_the_expert_count(self):
        # expertTileCount = min(32, experts): a four-expert layer dispatches
        # four tiles, whatever the compiled block is.
        problem = grouped_problem(lanes=4)
        selection = SWIGLU_GROUP_QUANT_GROUPED.baseline(
            problem, TilingRequest())
        self.assertEqual(SWIGLU_GROUP_QUANT_GROUPED.resolve(
            problem, selection).tilecnt, 4)

    def test_grouped_resolve_rejects_blocks_the_profile_cannot_hold(self):
        problem = grouped_problem(lanes=32, hardware=SMALL_UB)
        wide = TilingSelection({"BLOCK_M": 8, "BLOCK_N": 512}, {})
        with self.assertRaises(ValueError):
            SWIGLU_GROUP_QUANT_GROUPED.resolve(problem, wide)
        selection = SWIGLU_GROUP_QUANT_GROUPED.baseline(problem, TilingRequest())
        self.assertEqual(dict(selection.inner_block), {"BLOCK_M": 8, "BLOCK_N": 256})
        resolved = SWIGLU_GROUP_QUANT_GROUPED.resolve(problem, selection)
        self.assertEqual(resolved.args["ROW_FACTOR"], 12)
        self.assertEqual(resolved.args["D_FACTOR"], 1088)

    def test_column_pass_covers_the_width_in_whole_groups(self):
        self.assertEqual(column_pass(2048, 2048), (2048, 0))
        self.assertEqual(column_pass(1088, 1024), (1024, 64))
        self.assertEqual(column_pass(1088, 512), (1024, 64))
        self.assertEqual(column_pass(256, 512), (0, 256))
        # A tail narrower than one microscaling group still compiles as a full
        # 32-column block: a 1-column tail would give BLOCK_N // 32 == 0 and
        # the reshape has no shape.  The surplus columns are masked, not stored.
        self.assertEqual(column_pass(513, 512), (512, 32))
        self.assertEqual(column_pass(33, 32), (32, 32))
        self.assertEqual(column_pass(17, 64), (0, 32))
        # Every compiled block stays a whole number of 32-element groups, so no
        # group reduction ever straddles two column blocks and every scale
        # group fits inside its block.
        for cols, block in ((2048, 2048), (1088, 1024), (1088, 512),
                            (256, 512), (513, 512), (100, 64), (33, 32),
                            (17, 64)):
            full, tail = column_pass(cols, block)
            self.assertEqual(full % 32, 0, (cols, block))
            self.assertEqual(tail % 32, 0, (cols, block))
            self.assertEqual(tail & (tail - 1), 0, (cols, block))
            if block >= 64:  # a 32-wide block is 0 + tail by construction
                self.assertGreaterEqual(full + tail, cols, (cols, block))
            if cols % block == 0:
                self.assertEqual(tail, 0, (cols, block))
            else:
                self.assertGreaterEqual(tail, 32, (cols, block))

    def test_codegen_bakes_the_output_width(self):
        dense = dense_problem(m=8, n=2048)
        source = codegen_swiglu_group_quant(SimpleNamespace(
            extra_params={}, io_tensors=(dense.inputs, dense.outputs),
            inner_block={"BLOCK_M": 8, "BLOCK_N": 512}))
        self.assertIn("BLOCK_N=512, N_FULL=2048, BLOCK_N_TAIL=0", source)
        self.assertIn("HAS_GROUPS=0", source)
        self.assertIn("N_COLS=2048", source)
        grouped = grouped_problem()
        source = codegen_swiglu_group_quant_grouped(SimpleNamespace(
            extra_params={}, io_tensors=(grouped.inputs, grouped.outputs),
            inner_block={"BLOCK_M": 8, "BLOCK_N": 512}))
        self.assertIn("BLOCK_N=512, N_FULL=1024, BLOCK_N_TAIL=64", source)
        self.assertIn("HAS_GROUPS=1", source)
        self.assertIn("N_COLS=1088", source)


if __name__ == '__main__':
    unittest.main()
