# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_swiglu_group_quant_vendor_tiling
# CONDITION: ASCEND
"""Host checks for swiglu_group_quant's AscendC geometry alignment.

No NPU is required and the built tiling ext is not needed: the vendor window
(``dFactor``/``rowFactor``/``dLoop``/``expertTileCount``) is injected so the
derivation is pinned without a device.  These cases say what the spec does with
a given window, whether or not this host can load the real ext.
"""
import unittest

import torch

from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingRequest,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops import (
    swiglu_group_quant as swiglu_tiling,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc import (
    _ext_loader,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.swiglu_group_quant import (
    SWIGLU_GROUP_QUANT,
    SWIGLU_GROUP_QUANT_GROUPED,
    _VendorTiling,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.types import (
    TilingProblem,
)


A5 = HardwareProfile.pinned("950")
# 64 KiB: holds a single 2048-wide row, so the wide window must shrink to one
# row instead of falling back to the operator default.
SMALL_UB = HardwareProfile(name="small-ub", ub_bytes=64 * 1024, aiv_count=48)
# A profile that reports no UB figure at all: nothing can be rejected, so the
# full vendor window survives.
NO_UB = HardwareProfile(name="no-ub", ub_bytes=None, aiv_count=48)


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


class VendorGeometryTests(unittest.TestCase):
    """What the spec derives from one vendor tiling window."""

    def setUp(self):
        self._vendor = swiglu_tiling._vendor_tiling

    def tearDown(self):
        swiglu_tiling._vendor_tiling = self._vendor

    def stub(self, geometry):
        swiglu_tiling._vendor_tiling = lambda *args, **kwargs: geometry

    def test_dense_full_width_window_is_the_only_block(self):
        # The vendor keeps all 2048 columns and 6 rows per UB pass; the widest
        # power-of-two row block inside that window is 4 rows.
        self.stub(_VendorTiling(2048, 6, 1, 1))
        problem = dense_problem(m=8, n=2048)
        blocks = [dict(block) for block in
                  SWIGLU_GROUP_QUANT.generate_inner_blocks(
                      problem, TilingRequest())]
        self.assertEqual(blocks, [{"BLOCK_M": 4, "BLOCK_N": 2048}])
        selection = SWIGLU_GROUP_QUANT.baseline(problem, TilingRequest())
        self.assertEqual(dict(selection.inner_block),
                         {"BLOCK_M": 4, "BLOCK_N": 2048})
        # The row window snaps to whole row blocks, so eight rows are two tiles
        # of one block each instead of eight padded tiles.
        self.assertEqual(int(selection.tile_geometry["TILE_ROWS"]), 4)
        self.assertEqual(SWIGLU_GROUP_QUANT.resolve(problem, selection).tilecnt,
                         2)

    def test_vendor_row_block_never_exceeds_the_vendor_window(self):
        # rowFactor=1 means one row per UB pass; the row block follows.
        self.stub(_VendorTiling(512, 1, 1, 1))
        problem = dense_problem(m=256, n=512)
        selection = SWIGLU_GROUP_QUANT.baseline(problem, TilingRequest())
        self.assertEqual(dict(selection.inner_block),
                         {"BLOCK_M": 1, "BLOCK_N": 512})

    def test_narrow_window_keeps_its_full_width(self):
        # A 256-wide window is one column pass of 256, not the 512-wide default
        # masking half its extent, and a 16-row window lifts the row block.
        self.stub(_VendorTiling(256, 16, 1, 1))
        problem = dense_problem(m=16, n=256)
        selection = SWIGLU_GROUP_QUANT.baseline(problem, TilingRequest())
        self.assertEqual(dict(selection.inner_block),
                         {"BLOCK_M": 16, "BLOCK_N": 256})

    def test_grouped_width_without_a_power_of_two_divisor_keeps_one_pass(self):
        # 1088 = 1024 + 64: the column pass is a 1024-wide block plus a 64-wide
        # tail, so the row block is not sacrificed to an exact divisor.
        self.stub(_VendorTiling(1088, 12, 1, 32))
        problem = grouped_problem(m=256, n=1088, lanes=32)
        blocks = [dict(block) for block in
                  SWIGLU_GROUP_QUANT_GROUPED.generate_inner_blocks(
                      problem, TilingRequest())]
        self.assertEqual(blocks, [{"BLOCK_M": 8, "BLOCK_N": 1024}])
        selection = SWIGLU_GROUP_QUANT_GROUPED.baseline(
            problem, TilingRequest())
        self.assertEqual(dict(selection.inner_block),
                         {"BLOCK_M": 8, "BLOCK_N": 1024})

    def test_wide_window_shrinks_the_row_block_to_the_profile(self):
        # 64 KiB cannot hold a four-row 2048-wide block, so the vendor window
        # degrades to one row instead of dropping the 2048-wide pass.
        self.stub(_VendorTiling(2048, 6, 1, 1))
        problem = dense_problem(m=8, n=2048, hardware=SMALL_UB)
        selection = SWIGLU_GROUP_QUANT.baseline(problem, TilingRequest())
        self.assertEqual(dict(selection.inner_block),
                         {"BLOCK_M": 1, "BLOCK_N": 2048})

    def test_profile_without_a_ub_figure_keeps_the_vendor_window(self):
        self.stub(_VendorTiling(2048, 6, 1, 1))
        problem = dense_problem(m=8, n=2048, hardware=NO_UB)
        selection = SWIGLU_GROUP_QUANT.baseline(problem, TilingRequest())
        self.assertEqual(dict(selection.inner_block),
                         {"BLOCK_M": 4, "BLOCK_N": 2048})

    def test_explicit_pin_still_wins(self):
        self.stub(_VendorTiling(2048, 6, 1, 1))
        problem = dense_problem(m=8, n=2048)
        request = TilingRequest(inner_block={"BLOCK_N": 2048})
        blocks = [dict(block) for block in
                  SWIGLU_GROUP_QUANT.generate_inner_blocks(problem, request)]
        self.assertEqual(blocks, [{"BLOCK_M": 4, "BLOCK_N": 2048}])
        # The vendor block is the only candidate, so a pin must match it.
        with self.assertRaises(ValueError):
            SWIGLU_GROUP_QUANT.generate_inner_blocks(
                problem, TilingRequest(inner_block={"BLOCK_N": 512}))

    def test_grouped_dispatch_stripes_the_active_experts(self):
        # Vendor Process() counts only non-empty experts: tile t takes the
        # active lanes t, t + tilecnt, ...  A sparse layer therefore spreads
        # over as many tiles as it has experts, instead of piling onto the
        # tiles its expert ids happen to land on.
        def vendor_plan(group_list, tile_cnt):
            plan = {}
            active = 0
            prev = 0
            for lane, cur in enumerate(group_list):
                if cur > prev:
                    plan.setdefault(active % tile_cnt, []).append(lane)
                    active += 1
                prev = cur
            return plan

        # 256 experts, only ids 0, 16, ... 112 hold rows (4 rows each).
        group_list, rows = [], 0
        for lane in range(256):
            if lane % 16 == 0 and lane < 128:
                rows += 4
            group_list.append(rows)

        plan = vendor_plan(group_list, 32)
        self.assertEqual(sorted(plan), list(range(8)))
        self.assertTrue(all(len(lanes) == 1 for lanes in plan.values()), plan)
        self.assertEqual(plan[0], [0])
        self.assertEqual(plan[1], [16])

        # Every active lane is assigned exactly once and no empty lane is.
        assigned = [lane for lanes in plan.values() for lane in lanes]
        active = [lane for lane, cur in enumerate(group_list)
                  if cur > (group_list[lane - 1] if lane else 0)]
        self.assertEqual(sorted(assigned), active)
        self.assertEqual(len(assigned), len(set(assigned)))

        # A fully active layer keeps the plain stride: eight lanes per tile.
        full = list(range(1, 257))
        plan = vendor_plan(full, 32)
        self.assertEqual(sorted(plan), list(range(32)))
        for tile, lanes in plan.items():
            self.assertEqual(lanes, list(range(tile, 256, 32)), tile)

    def test_grouped_tile_count_is_the_vendor_expert_tile_count(self):
        # The vendor dispatches expertTileCount tiles that stripe the active
        # experts, so tilecnt follows that field, not the lane count.
        self.stub(_VendorTiling(1088, 12, 1, 32))
        problem = grouped_problem(m=256, n=1088, lanes=256)
        selection = SWIGLU_GROUP_QUANT_GROUPED.baseline(
            problem, TilingRequest())
        resolved = SWIGLU_GROUP_QUANT_GROUPED.resolve(problem, selection)
        self.assertEqual(resolved.tilecnt, 32)
        self.assertEqual(dict(resolved.args),
                         {"M": 256, "N": 1088, "GROUPS": 256})

    def test_grouped_row_block_narrows_to_one_lane(self):
        # 256 experts over 256 rows means one row per lane; a deeper row block
        # would only pad every lane, so the compiled block follows the lane.
        self.stub(_VendorTiling(1088, 12, 1, 32))
        problem = grouped_problem(m=256, n=1088, lanes=256)
        selection = SWIGLU_GROUP_QUANT_GROUPED.baseline(
            problem, TilingRequest())
        self.assertEqual(dict(selection.inner_block),
                         {"BLOCK_M": 1, "BLOCK_N": 1024})

    def test_split_column_pass_falls_back_to_the_operator_default(self):
        # dLoop > 1 means the vendor itself splits the width; the TD kernel
        # runs one pass, so that window is not one it can align with.
        self.stub(_VendorTiling(512, 1, 2, 1))
        dense = dense_problem(m=8, n=2048)
        self.assertEqual(
            [dict(block) for block in
             SWIGLU_GROUP_QUANT.generate_inner_blocks(dense, TilingRequest())],
            [{"BLOCK_M": 8, "BLOCK_N": 512}, {"BLOCK_M": 8, "BLOCK_N": 256}])

    def test_missing_geometry_falls_back_to_the_operator_default(self):
        self.stub(None)
        dense = dense_problem(m=8, n=2048)
        self.assertEqual(
            [dict(block) for block in
             SWIGLU_GROUP_QUANT.generate_inner_blocks(dense, TilingRequest())],
            [{"BLOCK_M": 8, "BLOCK_N": 512}, {"BLOCK_M": 8, "BLOCK_N": 256}])
        grouped = grouped_problem(m=256, n=1088, lanes=32)
        self.assertEqual(
            [dict(block) for block in
             SWIGLU_GROUP_QUANT_GROUPED.generate_inner_blocks(
                 grouped, TilingRequest())],
            [{"BLOCK_M": 8, "BLOCK_N": 512}, {"BLOCK_M": 8, "BLOCK_N": 256}])

    def test_policy_version_records_the_alignment(self):
        self.assertEqual(SWIGLU_GROUP_QUANT.policy_version,
                         "v4-ascendc-schedule")
        self.assertEqual(SWIGLU_GROUP_QUANT_GROUPED.policy_version,
                         "v4-ascendc-schedule")

    def test_vendor_reader_swallows_a_broken_ext(self):
        # The reader must degrade to None, not raise: a missing .so surfaces
        # as RuntimeError, a .so with missing dependencies as ImportError.
        saved = _ext_loader.load_op_tiling_ext
        reader = swiglu_tiling._vendor_tiling.__wrapped__
        try:
            for exc in (RuntimeError, ImportError, KeyError):
                def raise_it(op_type, exc=exc):
                    raise exc(f"no usable ext for {op_type}")
                _ext_loader.load_op_tiling_ext = raise_it
                self.assertIsNone(reader(8, 2048, 1, 1))
        finally:
            _ext_loader.load_op_tiling_ext = saved

    def test_vendor_reader_builds_the_ascendc_route_context(self):
        # The proxy context must be the one the AscendC route builds, or the
        # two routes read different windows again.  Compare the two contexts
        # field by field without needing the built ext.
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc \
            import ascendc_swiglu_group_quant as ascendc_route

        sent = []

        class _Stop(Exception):
            pass

        def record(op_type, inputs, outputs, *, attrs=None, **kwargs):
            sent.append({
                "op": op_type,
                "attrs": dict(attrs or {}),
                "shapes": [tuple(t.shape) for t in inputs],
            })
            raise _Stop  # only the context construction matters here

        class _Ext:
            def swiglu_group_quant_tiling(self, ctx):
                raise AssertionError("the context should stop the call")

        saved = (_ext_loader.make_ctx, _ext_loader.load_op_tiling_ext,
                 ascendc_route.make_ctx, ascendc_route.load_op_tiling_ext)
        _ext_loader.make_ctx = record
        _ext_loader.load_op_tiling_ext = lambda op_type: _Ext()
        ascendc_route.make_ctx = record
        ascendc_route.load_op_tiling_ext = lambda op_type: _Ext()
        try:
            reader = swiglu_tiling._vendor_tiling.__wrapped__
            with self.assertRaises(_Stop):
                reader(256, 1088, 32, 1)
            problem = grouped_problem(m=256, n=1088, lanes=32)
            with self.assertRaises(_Stop):
                ascendc_route.ASCENDC_SWIGLU_GROUP_QUANT_ROWS.resolve(
                    problem, None)
        finally:
            (_ext_loader.make_ctx, _ext_loader.load_op_tiling_ext,
             ascendc_route.make_ctx, ascendc_route.load_op_tiling_ext) = saved

        vendor, route = sent
        self.assertEqual(vendor["op"], route["op"])
        self.assertEqual(vendor["attrs"], route["attrs"])
        self.assertEqual(vendor["shapes"][0], route["shapes"][0])
        self.assertEqual(vendor["shapes"][1], route["shapes"][1])


if __name__ == '__main__':
    unittest.main()
