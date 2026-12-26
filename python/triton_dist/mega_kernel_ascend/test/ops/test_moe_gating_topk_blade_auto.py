# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host contract and automatic tiling checks for moe_gating_topk; no NPU launch.

Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_moe_gating_topk_blade_auto
"""

import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
    TilingRequest,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops._primitive import tensors
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.moe_gating_topk import validate_gating
from triton_dist.mega_kernel_ascend.test.ops.test_moe_gating_topk_blade import (
    make_case,
    register_case,
)

OPERATOR = "moe_gating_topk"
SAMPLE = "gating_glm_full_outputs"
STAGES = 1


# Graph/tiling tests use CPU metadata and never compile or launch. Only these
# tests bypass the device guard; the public CPU-rejection test below keeps it.
NPU_GUARD = "triton_dist.mega_kernel_ascend.models_blade.op_builders._checks._assert_same_npu"


class AutoTilingTests(unittest.TestCase):
    def setUp(self):
        _, self.inputs, self.outputs, self.attrs = make_case(SAMPLE, torch.float32)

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
                    self.assertEqual(decision.candidate_count, 1)
                self.assertFalse(builder.tile_dependency_gap())
                self.assertEqual(len(builder._op_table), STAGES)
                self.assertEqual(op_id, 0)
                task = builder._op_table[op_id]
                self.assertEqual(len(task.io_tensors[0]), 2)
                self.assertEqual(len(task.io_tensors[1]), 5)
                for workspace in task.io_tensors[1][-2:]:
                    self.assertEqual(workspace.shape, (16, 1, 256))
                    self.assertEqual(workspace.dtype, torch.float32)
                self.assertEqual(struct.unpack("<2i", builder.tiling_table()[op_id].packed_args), (16, 256))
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
        self.assertEqual(workspace.stride(0), 256)

    @patch(NPU_GUARD)
    def test_prepared_workspace_and_allocator_keep_bf16_rounding(self, _npu_guard):
        for supplied in (False, True):
            with self.subTest(supplied=supplied):
                allocations = []

                def allocate(shape, dtype, *, name):
                    value = torch.empty(shape, dtype=dtype)
                    allocations.append(value)
                    return value

                prepared = [torch.empty((16, 1, 256)) for _ in range(2)] if supplied else None
                builder = self.make_builder(tensor_allocator=allocate)
                op = register_case(builder, self.inputs, self.outputs,
                                   dict(self.attrs, round_bf16_io=True), prepared=prepared)
                task = builder._op_table[op]
                expected = prepared if supplied else allocations
                self.assertEqual(len(allocations), 0 if supplied else 2)
                self.assertTrue(all(a is b for a, b in zip(task.io_tensors[1][-2:], expected)))
                self.assertTrue(task.extra_params["round_bf16_io"])
                self.assertIn("ROW_BATCH=", builder._code_generator.generate_code(builder._op_table))

    @patch(NPU_GUARD)
    def test_explicit_inner_block(self, _npu_guard):
        builder = self.make_builder()
        first = register_case(builder, self.inputs, self.outputs, self.attrs)
        pins = dict(builder.tiling_table()[first].inner_block)
        tiling = TilingRequest(inner_block=pins)
        op_id = register_case(builder, self.inputs, self.outputs, self.attrs, tiling=tiling)
        actual = builder.tiling_table()[op_id].inner_block
        for key, value in pins.items():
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


class Metadata:
    def __init__(self, shape, dtype=torch.float32):
        self.shape, self.dtype, self.device = shape, dtype, torch.device("cpu")
        self.ndim = len(shape)
        self._meta = torch.empty(shape, dtype=dtype, device="meta")

    def data_ptr(self):
        raise AssertionError("metadata validation must not read a physical pointer")

    def numel(self):
        return self._meta.numel()

    def element_size(self):
        return self._meta.element_size()

    def is_contiguous(self):
        return True


class GatingContractTests(unittest.TestCase):
    @patch(NPU_GUARD)
    def test_glm_adapter_enables_bf16_rounding_without_external_cast(self, _npu_guard):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import ShapeOnlyContext
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import RuntimeProviderBuilder

        for use_td in (False, True):
            with self.subTest(use_td=use_td), ShapeOnlyContext().activate() as ctx, \
                 patch.object(ModelBuilder, "make_ascendc_moe_gating_topk") as native:
                b = RuntimeProviderBuilder(auto_declare=False,
                    op_backends={"moe_gating_topk": "td"} if use_td else {})
                self.addCleanup(b.finalize)
                x = ctx.tensor((8, 256), torch.float32)
                bias = ctx.tensor((256,), torch.float32)
                weights, ids, scores = b.make_moe_gating_topk(x, bias, None, k=8)
                self.assertEqual(weights.dtype, torch.float32)
                self.assertEqual(ids.dtype, torch.int32)
                if use_td:
                    native.assert_not_called()
                    self.assertEqual(len(b._op_table), 1)
                    task = b._op_table[0]
                    self.assertEqual(task.op_type, "moe_gating_topk")
                    self.assertIs(task.io_tensors[0][0], x)
                    self.assertTrue(task.extra_params["round_bf16_io"])
                    self.assertEqual(task.extra_params["norm_type"], 1)
                    self.assertEqual(task.extra_params["routed_scaling_factor"], 1.0)
                    self.assertIn("ROW_BATCH=", b._code_generator.generate_code(b._op_table))
                else:
                    native.assert_called_once()
                    self.assertFalse(b._op_table)

    def test_default_script_runs_comparisons_and_propagates_failure(self):
        from triton_dist.mega_kernel_ascend.test.ops import test_moe_gating_topk_blade as module

        with tempfile.TemporaryDirectory() as root:
            with patch.object(module.sys, "argv", [module.__file__, "--device", "1"]), \
                 patch.dict(module.os.environ, {"DEVICE_ID": "9"}), \
                 patch.object(module.subprocess, "run") as legacy, \
                 patch.object(module.tempfile, "mkdtemp", return_value=root), \
                 patch.object(module, "run_ascendc_comparison") as compare:
                module.main()
                self.assertEqual(legacy.call_count, len(module.CASES))
                self.assertEqual(module.os.environ["DEVICE_ID"], "1")
                compare.assert_called_once()
                compare.side_effect = RuntimeError("comparison failed")
                with self.assertRaisesRegex(RuntimeError, "comparison failed"):
                    module.main()

    def test_metadata_and_mixed_ports_preserve_gating_contract(self):
        for real_bias in [False, True]:
            with self.subTest(real_bias=real_bias):
                x, y, ids = Metadata((8, 256)), Metadata((8, 8)), Metadata((8, 8), torch.int32)
                bias = torch.zeros(256) if real_bias else Metadata((256,))
                attrs = validate_gating(x, bias, y, ids, k=8, norm_type=1, routed_scaling_factor=1.0)
                assert attrs["norm_type"] == 1 and attrs["routed_scaling_factor"] == 1
                with self.assertRaisesRegex(ValueError, "outputs"):
                    validate_gating(x, bias, y, Metadata((8, 8)), k=8)
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    validate_gating(x, bias, y, ids, x, k=8)

    def test_alias_device_and_type_checks_are_not_bypassed(self):
        x = Metadata((64,))
        with self.assertRaisesRegex(ValueError, "overlaps"):
            tensors([x], [x])
        tensors([x], [x], inplace=(x, x))
        tensors([x], [Metadata((64,))])
        tensors([torch.zeros(64)], [x])
        tensors([x], [torch.zeros(64)])
        with self.assertRaisesRegex(TypeError, "ports"):
            tensors([SimpleNamespace(shape=(64,))], [x])
        with self.assertRaisesRegex(ValueError, "nonempty"):
            tensors([Metadata((0,))], [x])
        y = Metadata((64,))
        y.device = torch.device("meta")
        with self.assertRaisesRegex(ValueError, "one device"):
            tensors([x], [y])
        physical = torch.zeros(64)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            tensors([physical[:32]], [physical[16:48]])
        tensors([physical[:32]], [physical[32:]])
        view = physical[:32]
        tensors([physical], [view], inplace=(physical, view))
        noncontiguous = Metadata((8, 8))
        noncontiguous.is_contiguous = lambda: False
        with self.assertRaisesRegex(ValueError, "contiguous"):
            tensors([noncontiguous], [x])

if __name__ == "__main__":
    unittest.main()
