# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host contract and automatic tiling checks for swiglu; no NPU launch.

Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_swiglu_blade_auto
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
from triton_dist.mega_kernel_ascend.test.ops.test_swiglu_blade import (
    make_case,
    register_case,
)

OPERATOR = "swiglu"
SAMPLE = "swiglu_groups"
STAGES = 1


# Graph/tiling tests use CPU metadata and never compile or launch. Only these
# tests bypass the device guard; the public CPU-rejection test below keeps it.
NPU_GUARD = "triton_dist.mega_kernel_ascend.models_blade.op_builders._checks._assert_same_npu"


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
                self.assertEqual(decision.candidate_count, 1)
                self.assertEqual(builder.tiling_table()[op_id].tilecnt, 6)
                self.assertFalse(builder.tile_dependency_gap())
                self.assertEqual(len(builder._op_table), STAGES)
                self.assertTrue(builder.build_opgraph())
                self.assertTrue(builder.build_tilegraph())
                source = builder._code_generator.generate_code(builder._op_table)
                self.assertIn(OPERATOR + "_compute", source)

    @patch(NPU_GUARD)
    def test_fixed_native_geometry(self, _npu_guard):
        builder = self.make_builder()
        pin = TilingRequest(tile_geometry={"TILE_ROWS": 1})
        op_id = register_case(builder, self.inputs, self.outputs, self.attrs, tiling=pin)
        self.assertEqual(dict(builder.tiling_table()[op_id].tile_geometry), {"TILE_ROWS": 1})
        with self.assertRaises(ValueError):
            register_case(builder, self.inputs, self.outputs, self.attrs,
                          tiling=TilingRequest(inner_block={"BLOCK_N": 128}))

    @patch(NPU_GUARD)
    def test_native_abi_and_physical_input_identity(self, _npu_guard):
        for case, expected, has_groups in (
            ("swiglu_dense", (5, 17), False),
            ("swiglu_groups", (6, 129), True),
        ):
            with self.subTest(case=case):
                _, inputs, outputs, attrs = make_case(case, torch.bfloat16)
                builder = self.make_builder()
                oid = register_case(builder, inputs, outputs, attrs)
                resolved = builder.tiling_table()[oid]
                args = resolved.runtime.args
                fields = ("rowLen", "colLen", "TILE_ROWS", "colLenPerTile",
                          "tileNumPerLine", "basicRowLen", "basicColLen", "dataType")
                self.assertEqual(struct.unpack("<5I3H2x", resolved.packed_args),
                                 tuple(args[key] for key in fields))
                self.assertEqual((args["rowLen"], args["colLen"]), expected)
                self.assertIs(builder._op_table[oid].io_tensors[0][0], inputs["input"])
                self.assertEqual(builder._op_table[oid].extra_params["has_groups"], has_groups)
                self.assertEqual(len(builder._op_table[oid].io_tensors[0]), 1 + has_groups)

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

    def test_cpu_ports_are_rejected_before_registration(self):
        builder = self.make_builder()
        with self.assertRaisesRegex(AssertionError, "requires all tensors on one NPU"):
            register_case(builder, self.inputs, self.outputs, self.attrs)
        self.assertFalse(builder._op_table)
        self.assertFalse(builder._declared)


if __name__ == "__main__":
    unittest.main()
