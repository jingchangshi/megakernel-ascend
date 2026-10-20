# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host contract and automatic tiling checks for moe_gating_topk; no NPU launch.

Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_moe_gating_topk_blade_auto
"""

from pathlib import Path
import tempfile
import struct
import unittest
from unittest.mock import patch

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
    TilingRequest,
)
from triton_dist.mega_kernel_ascend.test.ops.test_moe_gating_topk_blade import (
    make_case,
    register_case,
)

OPERATOR = "moe_gating_topk"
SAMPLE = "gating_groups"
PINS = {"BLOCK_E": 64}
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
                self.assertEqual(op_id, 0)
                task = builder._op_table[op_id]
                self.assertEqual(len(task.io_tensors[0]), 2)
                self.assertEqual(len(task.io_tensors[1]), 5)
                for workspace in task.io_tensors[1][-2:]:
                    self.assertEqual(workspace.shape, (2, 4, 128))
                    self.assertEqual(workspace.dtype, torch.float32)
                self.assertEqual(struct.unpack("<2i", builder.tiling_table()[op_id].packed_args), (2, 36))
                self.assertEqual(len(builder._tilegraph().edges), 0)
                self.assertTrue(builder.build_opgraph())
                self.assertTrue(builder.build_tilegraph())
                source = builder._code_generator.generate_code(builder._op_table)
                self.assertIn(OPERATOR + "_compute", source)

    @patch(NPU_GUARD)
    def test_bias_workspace_is_private_per_token_and_prepare_is_not_registered(self, _npu_guard):
        builder = self.make_builder()
        register_case(builder, self.inputs, self.outputs, self.attrs)
        from triton_dist.mega_kernel_ascend.core.registry import registry

        self.assertEqual({name for name in registry.supported_ops() if name.startswith(OPERATOR)}, {OPERATOR})
        workspace = builder._op_table[0].io_tensors[1][-1]
        self.assertNotEqual(workspace[0].data_ptr(), workspace[1].data_ptr())
        self.assertEqual(workspace.stride(0), 4 * 128)

    @patch(NPU_GUARD)
    def test_optional_ports_and_row_ownership(self, _npu_guard):
        for case in ("gating_single", "gating_top1", "gating_out_disabled", "gating_many_rows"):
            with self.subTest(case=case):
                _, inputs, outputs, attrs = make_case(case, torch.float32)
                builder = self.make_builder()
                op = register_case(builder, inputs, outputs, attrs)
                task = builder._op_table[op]
                p = task.extra_params
                self.assertEqual(len(task.io_tensors[0]), 1 + p["has_bias"])
                self.assertEqual(len(task.io_tensors[1]), 3 + p["has_bias"] + (p["out_mode"] != 0))
                if attrs.get("out_flag") is False:
                    self.assertTrue(all(t is not outputs["out"] for t in task.io_tensors[1]))
                count = builder.tiling_table()[op].tilecnt
                t = inputs["input"].shape[0]
                owners = [row for tile in range(count) for row in range(tile, t, count)]
                self.assertEqual(sorted(owners), list(range(t)))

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

    def test_cpu_ports_are_rejected_before_registration(self):
        builder = self.make_builder()
        with self.assertRaisesRegex(AssertionError, "requires all tensors on one NPU"):
            register_case(builder, self.inputs, self.outputs, self.attrs)
        self.assertFalse(builder._op_table)
        self.assertFalse(builder._declared)

    def test_invalid_groups_are_rejected_before_simplification(self):
        # E, groups, selected groups, K, group-score mode.
        for e, groups, selected, k, mode in (
            (4, 4, 1, 2, 0),  # Review counterexample: only one expert is available.
            (4, 4, 1, 1, 1),  # Top-2 group scoring needs two experts per group.
            (4, 4, 4, 1, 1),  # Selecting every group does not legalize bad inputs.
            (4, 3, 3, 2, 0),  # Check divisibility even before an all-group collapse.
        ):
            with self.subTest(e=e, groups=groups, selected=selected, k=k, mode=mode):
                builder = self.make_builder()
                x, y = torch.empty((1, e)), torch.empty((1, k))
                indices = torch.empty((1, k), dtype=torch.int32)
                with self.assertRaisesRegex(ValueError, "expert groups"):
                    builder.make_moe_gating_topk(
                        x,
                        y,
                        indices,
                        k=k,
                        group_count=groups,
                        k_group=selected,
                        group_select_mode=mode,
                    )
                self.assertFalse(builder._op_table)
                self.assertFalse(builder._declared)

    def test_valid_singleton_groups_remain_grouped_in_host_metadata(self):
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.moe_gating_topk import (
            validate_gating,
        )

        attrs = validate_gating(
            torch.empty((1, 4)),
            None,
            torch.empty((1, 2)),
            torch.empty((1, 2), dtype=torch.int32),
            k=2,
            group_count=4,
            k_group=2,
        )
        self.assertEqual(
            (attrs["group_count"], attrs["k_group"], attrs["group_select_mode"]),
            (4, 2, 0),
        )

    def test_valid_all_group_selection_can_still_collapse(self):
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.moe_gating_topk import (
            validate_gating,
        )

        attrs = validate_gating(
            torch.empty((1, 4)),
            None,
            torch.empty((1, 2)),
            torch.empty((1, 2), dtype=torch.int32),
            k=2,
            group_count=4,
            k_group=4,
        )
        self.assertEqual(
            (attrs["group_count"], attrs["k_group"], attrs["group_select_mode"]),
            (1, 1, 0),
        )


if __name__ == "__main__":
    unittest.main()
