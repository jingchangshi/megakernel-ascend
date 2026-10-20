# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host contract and automatic tiling checks for rms_norm; no NPU launch.

Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_rms_norm_blade_auto
"""

from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
    TilingRequest,
)
from triton_dist.mega_kernel_ascend.test.ops.test_rms_norm_blade import (
    make_case,
    register_case,
)

OPERATOR = "rms_norm"
SAMPLE = "rms_tail"
PINS = {"BLOCK_N": 128}
STAGES = 1


# Graph/tiling tests use CPU metadata and never compile or launch. Only these
# tests bypass the device guard; the public CPU-rejection test below keeps it.
NPU_GUARD = "triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"


class AutoTilingTests(unittest.TestCase):
    def setUp(self):
        _, self.inputs, self.outputs, self.attrs = make_case(SAMPLE, torch.bfloat16)

    def make_builder(self, prune=True, options=None, **kwargs):
        builder = ModelBuilder(
            hardware=HardwareProfile.pinned("950"),
            tiling_options=options or TilingOptions(prune=prune, fallback="error"),
            **kwargs,
        )
        self.addCleanup(builder.finalize)
        return builder

    @patch(NPU_GUARD)
    def test_baseline_and_auto_registration(self, _npu_guard):
        for prune in (False, True):
            with self.subTest(prune=prune):
                builder = self.make_builder(prune)
                op_id = register_case(builder, self.inputs, self.outputs, self.attrs)
                decision = builder.tiling_report()[op_id]
                self.assertIsNone(decision.fallback_reason)
                if prune:
                    self.assertGreater(decision.candidate_count, 1)
                self.assertFalse(builder.tile_dependency_gap())
                self.assertEqual(len(builder._op_table), STAGES)
                self.assertTrue(builder.build_opgraph())
                self.assertTrue(builder.build_tilegraph())
                source = builder._code_generator.generate_code(builder._op_table)
                self.assertIn(OPERATOR + "_compute", source)

    @patch(NPU_GUARD)
    def test_explicit_inner_block(self, _npu_guard):
        builder = self.make_builder()
        tiling = TilingRequest(inner_block=PINS)
        op_id = register_case(builder, self.inputs, self.outputs, self.attrs, tiling=tiling)
        actual = builder.tiling_table()[op_id].inner_block
        for key, value in PINS.items():
            self.assertEqual(actual[key], value)

    @patch(NPU_GUARD)
    def test_invalid_output_does_not_register_partial_graph(self, _npu_guard):
        builder = self.make_builder()
        name = next(iter(self.outputs))
        self.outputs[name] = self.outputs[name].flatten()[:-1]
        with self.assertRaises((ValueError, TypeError)):
            register_case(builder, self.inputs, self.outputs, self.attrs)
        self.assertFalse(builder._op_table)
        self.assertFalse(builder._declared)

    @patch(NPU_GUARD)
    def test_exported_plan_replays_the_same_tiling(self, _npu_guard):
        builder = self.make_builder(options=TilingOptions(autotune=False))
        register_case(builder, self.inputs, self.outputs, self.attrs)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "plan.json")
            builder.export_tiling_plan(path)
            replay = self.make_builder(tiling_plan=path)
            register_case(replay, self.inputs, self.outputs, self.attrs)
            replay._finalize_plan()
            self.assertEqual(builder._pack_tiling_data(), replay._pack_tiling_data())

    @patch(NPU_GUARD)
    def test_layout_payload_and_cache_use_gamma_extent(self, _npu_guard):
        for case, expected in (
            ("rms_offset", (3, 33, 69, 5, 1)),
            ("rms_stride", (4, 65, 80, 7, 1)),
            ("rms_heads", (15, 33, 111, 4, 3)),
            ("rms_heads_cached", (24, 128, 5120, 1024, 8)),
            ("rms_multi_tail", (6, 35, 35, 0, 1)),
        ):
            with self.subTest(case=case):
                _, ins, outs, attrs = make_case(case, torch.bfloat16)
                builder = self.make_builder()
                oid = register_case(builder, ins, outs, attrs)
                resolved = builder.tiling_table()[oid]
                m, n, rows, stride, offset, heads = struct.unpack("<6i", resolved.packed_args)
                self.assertEqual((m, n, stride, offset, heads), expected)
                self.assertGreater(rows, 0)
                source = builder._code_generator.generate_code(builder._op_table)
                self.assertIn("CACHE_N=True", source)
                self.assertEqual(len(builder._op_table), 1)
                # Decode addresses independently of the host layout helper.
                addresses = [offset + (r // heads) * stride + (r % heads) * n + c for r in range(m) for c in range(n)]
                self.assertEqual(len(addresses), len(set(addresses)))
                self.assertLess(max(addresses), ins["input"].numel())

    @patch(NPU_GUARD)
    def test_logical_tile_count_covers_rows_with_small_launch_width(self, _npu_guard):
        for m, rows in ((1, 8), (16, 8), (53, 8)):
            with self.subTest(m=m, rows=rows):
                builder = self.make_builder(intended_block_dim=2)
                oid = builder.make_rms_norm(torch.empty(m, 17), torch.empty(17), torch.empty(m, 17), TILE_ROWS=rows)
                resolved = builder.tiling_table()[oid]
                pm, _, pr, *_ = struct.unpack("<6i", resolved.packed_args)
                self.assertEqual((pm, pr), (m, rows))
                self.assertEqual(resolved.tilecnt, (m + rows - 1) // rows)
                tiles = [node.tile_id for node in builder._tilegraph().nodes if node.op_id == oid]
                self.assertEqual(tiles, list(range(resolved.tilecnt)))
                covered = [r for tile in tiles for r in range(tile * pr, min((tile + 1) * pr, pm))]
                self.assertEqual(covered, list(range(m)))
                if m == 53:
                    self.assertGreater(resolved.tilecnt, 2)

    @patch(NPU_GUARD)
    def test_cache_boundary_is_derived_from_normalization_size(self, _npu_guard):
        for n, expected in ((127, True), (128, True), (129, False)):
            with self.subTest(n=n):
                builder = self.make_builder()
                oid = builder.make_rms_norm(
                    torch.empty(3, n),
                    torch.empty(n),
                    torch.empty(3, n),
                    tiling=TilingRequest(inner_block={"BLOCK_N": 128}),
                )
                self.assertEqual(builder.tiling_table()[oid].runtime.args["N"], n)
                from triton_dist.mega_kernel_ascend.models_blade.tasks.norm import codegen_rms_norm

                self.assertIn(f"CACHE_N={expected}", codegen_rms_norm(builder._op_table[oid]))
                # The physical backing row is wider than BLOCK_N, while each
                # normalized head still fits: CACHE_N must use gamma's extent.
                head_builder = self.make_builder()
                hid = head_builder.make_rms_norm(
                    torch.empty(3, 1024),
                    torch.empty(n),
                    torch.empty(3, 2, n),
                    offset=32,
                    head_dim=n,
                    num_heads=2,
                    tiling=TilingRequest(inner_block={"BLOCK_N": 128}),
                )
                self.assertIn(f"CACHE_N={expected}", codegen_rms_norm(head_builder._op_table[hid]))

    @patch(NPU_GUARD)
    def test_bad_layouts_do_not_register(self, _npu_guard):
        x = torch.empty(3, 64)
        gamma = torch.empty(16)
        for attrs, shape in (
            ({"head_dim": 16}, (3, 16)),
            ({"num_heads": 2}, (3, 16)),
            ({"head_dim": 8, "num_heads": 2}, (3, 16)),
            ({"head_dim": 16, "num_heads": 2, "stride": 16}, (3, 32)),
            ({"head_dim": 16, "num_heads": 2, "offset": 40}, (3, 32)),
            ({"stride": 64, "offset": -1}, (3, 16)),
            ({"stride": 64, "offset": 49}, (3, 16)),
            ({"stride": True}, (3, 16)),
            ({"stride": 64}, (3, 64)),
        ):
            with self.subTest(attrs=attrs):
                builder = self.make_builder()
                with self.assertRaises((ValueError, TypeError)):
                    builder.make_rms_norm(x, gamma, torch.empty(shape), **attrs)
                self.assertFalse(builder._op_table)
                self.assertFalse(builder._declared)

    @patch(NPU_GUARD)
    def test_alias_rules_and_rstd_layout(self, _npu_guard):
        x = torch.empty(3, 64)
        self.make_builder().make_rms_norm(x, torch.empty(64), x)
        self.make_builder().make_rms_norm(x, torch.empty(16), x.view(3, 4, 16), head_dim=16, num_heads=4)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            self.make_builder().make_rms_norm(x, torch.empty(16), x.flatten()[:48].view(3, 16), stride=64, offset=8)
        with self.assertRaisesRegex(ValueError, "rstd"):
            self.make_builder().make_rms_norm(
                x, torch.empty(16), torch.empty(3, 32), head_dim=16, num_heads=2, rstd=torch.empty(3, 1)
            )
        with self.assertRaisesRegex(ValueError, "contiguous"):
            self.make_builder().make_rms_norm(x[:, ::2], torch.empty(32), torch.empty(3, 32))

    @patch(NPU_GUARD)
    def test_head_layout_plan_replay(self, _npu_guard):
        _, ins, outs, attrs = make_case("rms_heads_cached", torch.bfloat16)
        builder = self.make_builder(options=TilingOptions(autotune=False))
        register_case(builder, ins, outs, attrs)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "heads.json")
            builder.export_tiling_plan(path)
            replay = self.make_builder(tiling_plan=path)
            register_case(replay, ins, outs, attrs)
            replay._finalize_plan()
            self.assertEqual(builder._pack_tiling_data(), replay._pack_tiling_data())

    def test_cpu_ports_are_rejected_before_registration(self):
        builder = self.make_builder()
        with self.assertRaisesRegex(AssertionError, "requires all tensors on one NPU"):
            register_case(builder, self.inputs, self.outputs, self.attrs)
        self.assertFalse(builder._op_table)
        self.assertFalse(builder._declared)

    def test_generic_registration_retains_dense_layout_defaults(self):
        builder = self.make_builder(False)
        oid = builder.make_op(
            OPERATOR,
            [torch.empty(3, 17), torch.empty(17)],
            [torch.empty(3, 17)],
            attrs={"epsilon": 1e-6, "write_rstd": False},
        )
        m, n, rows, stride, offset, heads = struct.unpack("<6i", builder.tiling_table()[oid].packed_args)
        self.assertEqual((m, n, stride, offset, heads), (3, 17, 17, 0, 1))
        self.assertGreater(rows, 0)


if __name__ == "__main__":
    unittest.main()
