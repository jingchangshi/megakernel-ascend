# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host contract and automatic tiling checks for moe_init_routing; no NPU launch.

Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_moe_init_routing_blade_auto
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
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.moe_init_routing import MOE_INIT_ROUTING
from triton_dist.mega_kernel_ascend.test.ops.test_moe_init_routing_blade import (
    make_case,
    register_case,
)

OPERATOR = "moe_init_routing"
SAMPLE = "routing_partition"
PINS = {"BLOCK_R": 256, "BLOCK_H": 256}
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
                    self.assertEqual(decision.candidate_count, 1)
                self.assertEqual(dict(decision.resolved.inner_block), PINS)
                self.assertFalse(builder.tile_dependency_gap())
                self.assertEqual(len(builder._op_table), STAGES)
                self.assertEqual(op_id, 0)
                self.assertEqual(builder._op_table[op_id].io_tensors[0], list(self.inputs.values()))
                self.assertEqual(len(builder._tilegraph().edges), 0)
                self.assertEqual(struct.unpack("<3i", builder.tiling_table()[op_id].packed_args), (65, 17, 3))
                self.assertTrue(builder.build_opgraph())
                self.assertTrue(builder.build_tilegraph())
                source = builder._code_generator.generate_code(builder._op_table)
                self.assertIn(OPERATOR + "_compute", source)

    @patch(NPU_GUARD)
    def test_skew_auto_uses_the_passing_baseline_specialization(self, _npu_guard):
        from triton_dist.mega_kernel_ascend.core.registry import registry

        _, inputs, outputs, attrs = make_case("routing_skew", torch.float32)
        calls = []
        for prune in (False, True):
            builder = self.make_builder(prune)
            oid = register_case(builder, inputs, outputs, attrs)
            decision = builder.tiling_report()[oid]
            self.assertEqual(dict(decision.resolved.inner_block), dict(BLOCK_R=256, BLOCK_H=256))
            self.assertIsNone(decision.fallback_reason)
            calls.append(registry.get_codegen(OPERATOR)(builder._op_table[oid]))
        self.assertEqual(calls[0], calls[1])

    @patch(NPU_GUARD)
    def test_unqualified_route_width_256_pins_are_rejected(self, _npu_guard):
        for h in (64, 128):
            builder = self.make_builder()
            with self.assertRaises(ValueError):
                register_case(
                    builder,
                    self.inputs,
                    self.outputs,
                    self.attrs,
                    tiling=TilingRequest(inner_block={"BLOCK_R": 256, "BLOCK_H": h}),
                )
            self.assertFalse(builder._op_table)

    @patch(NPU_GUARD)
    def test_other_sort_widths_keep_feature_block_candidates(self, _npu_guard):
        for routes, width in ((257, 512), (513, 1024), (2048, 2048)):
            inputs = dict(
                input=torch.zeros(routes, 1),
                row_idx=torch.arange(routes, dtype=torch.int32).view(routes, 1),
                expert_idx=torch.zeros(routes, 1, dtype=torch.int32),
            )
            outputs = dict(
                expanded_x=torch.empty(routes, 1),
                expanded_row_idx=torch.empty(routes, dtype=torch.int32),
                expanded_expert_idx=torch.empty(routes, dtype=torch.int32),
            )
            attrs = dict(num_experts=4)
            auto = self.make_builder()
            oid = register_case(auto, inputs, outputs, attrs)
            self.assertEqual(auto.tiling_report()[oid].candidate_count, 3)
            for h in (64, 128, 256):
                pinned = self.make_builder()
                oid = register_case(
                    pinned,
                    inputs,
                    outputs,
                    attrs,
                    tiling=TilingRequest(inner_block={"BLOCK_R": width, "BLOCK_H": h}),
                )
                self.assertEqual(dict(pinned.tiling_table()[oid].inner_block), dict(BLOCK_R=width, BLOCK_H=h))

    @patch(NPU_GUARD)
    def test_explicit_inner_block(self, _npu_guard):
        builder = self.make_builder()
        tiling = TilingRequest(inner_block=PINS)
        tiling = {OPERATOR: tiling}
        op_id = register_case(builder, self.inputs, self.outputs, self.attrs, tiling=tiling)
        actual = builder.tiling_table()[op_id].inner_block
        for key, value in PINS.items():
            self.assertEqual(actual[key], value)

    @patch(NPU_GUARD)
    def test_direct_pins_and_removed_stage_options(self, _npu_guard):
        builder = self.make_builder()
        oid = register_case(builder, self.inputs, self.outputs, self.attrs, tiling=TilingRequest(inner_block=PINS))
        self.assertEqual(dict(builder.tiling_table()[oid].inner_block), PINS)
        for key in ("tiling", "configs"):
            bad = self.make_builder()
            value = TilingRequest() if key == "tiling" else [{}]
            with self.assertRaisesRegex(ValueError, "single-compute"):
                register_case(bad, self.inputs, self.outputs, self.attrs, **{key: {"moe_init_routing_map": value}})
            self.assertFalse(bad._op_table)

    @patch(NPU_GUARD)
    def test_private_workspace_and_single_schema(self, _npu_guard):
        builder = self.make_builder(False)
        oid = register_case(builder, self.inputs, self.outputs, self.attrs)
        outs = builder._op_table[oid].io_tensors[1]
        self.assertEqual(outs[:3], list(self.outputs.values()))
        self.assertEqual(outs[3].shape, (6, 256))
        self.assertEqual(outs[3].dtype, torch.int32)
        self.assertEqual(builder.tiling_table()[oid].tilecnt, 1)
        from triton_dist.mega_kernel_ascend.core.registry import registry

        routing = {name for name in registry.supported_ops() if name.startswith("moe_init_routing")}
        self.assertEqual(routing, {"moe_init_routing"})
        self.assertEqual(MOE_INIT_ROUTING.policy_version, "routing-hybrid-reduction-sort-v8")

    @patch(NPU_GUARD)
    def test_sort_capacity_and_tile_constraints(self, _npu_guard):
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.moe_init_routing import routing_sort_width

        self.assertEqual(routing_sort_width(1), 256)
        self.assertEqual(routing_sort_width(33), 256)
        self.assertEqual(routing_sort_width(2048), 2048)
        with self.assertRaises(ValueError):
            routing_sort_width(2049)
        for request in (TilingRequest(inner_block={"BLOCK_R": 64}), TilingRequest(tile_geometry={"NUM_WORKERS": 2})):
            builder = self.make_builder()
            with self.assertRaises(ValueError):
                register_case(builder, self.inputs, self.outputs, self.attrs, tiling=request)
            self.assertFalse(builder._op_table)

    @patch(NPU_GUARD)
    def test_registered_sort_width_covers_every_route(self, _npu_guard):
        for routes in (1, 31, 32, 33, 127, 128, 129, 255, 256, 257, 2048, 2049):
            with self.subTest(routes=routes):
                builder = self.make_builder(False)
                args = (
                    torch.empty(routes, 1),
                    torch.empty(routes, 1, dtype=torch.int32),
                    torch.empty(routes, 1, dtype=torch.int32),
                    torch.empty(routes, 1),
                    torch.empty(routes, dtype=torch.int32),
                    torch.empty(routes, dtype=torch.int32),
                )
                if routes > 2048:
                    with self.assertRaises(ValueError):
                        builder.make_moe_init_routing(*args, num_experts=4)
                    self.assertFalse(builder._op_table)
                    continue
                oid = builder.make_moe_init_routing(*args, num_experts=4)
                resolved = builder.tiling_table()[oid]
                t, _, k = struct.unpack("<3i", resolved.packed_args)
                width = resolved.inner_block["BLOCK_R"]
                self.assertEqual(t * k, routes)
                self.assertGreaterEqual(width, t * k)
                self.assertEqual(width, max(256, 1 << (routes - 1).bit_length()))
                self.assertEqual(builder._op_table[oid].io_tensors[1][-1].numel(), 6 * width)

    @patch(NPU_GUARD)
    def test_small_routes_use_qualified_tiles_in_both_modes(self, _npu_guard):
        for case in ("routing_tiny", "routing_sort31", "routing_sort32", "routing_sort33", "routing_sort128"):
            _, inputs, outputs, attrs = make_case(case, torch.float32)
            for prune in (False, True):
                with self.subTest(case=case, prune=prune):
                    builder = self.make_builder(prune)
                    oid = register_case(builder, inputs, outputs, attrs)
                    self.assertEqual(dict(builder.tiling_table()[oid].inner_block), PINS)
                    self.assertEqual(builder._op_table[oid].io_tensors[1][0].shape[0], inputs["row_idx"].numel())
            for width in (32, 64, 128):
                builder = self.make_builder()
                with self.assertRaises(ValueError):
                    register_case(builder, inputs, outputs, attrs, tiling=TilingRequest(inner_block={"BLOCK_R": width}))
                self.assertFalse(builder._op_table)

    @patch(NPU_GUARD)
    def test_single_tile_work_covers_sort_and_feature_copy(self, _npu_guard):
        from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingProblem

        builder = self.make_builder(False)
        oid = register_case(builder, self.inputs, self.outputs, self.attrs)
        resolved = builder.tiling_table()[oid]
        routes, h = self.inputs["row_idx"].numel(), self.inputs["input"].shape[1]
        owners = [r for tile in range(resolved.tilecnt) for r in range(tile, routes, resolved.tilecnt)]
        self.assertEqual(sorted(owners), list(range(routes)))
        problem = TilingProblem(
            op_type=OPERATOR,
            inputs=tuple(self.inputs.values()),
            outputs=tuple(builder._op_table[oid].io_tensors[1]),
            semantic_attrs=self.attrs,
            intended_block_dim=24,
            hardware=HardwareProfile.pinned("950"),
        )
        logical, executed = MOE_INIT_ROUTING._work(problem, resolved.selection, resolved.runtime)
        width = resolved.inner_block["BLOCK_R"]
        self.assertEqual(width, 256)
        self.assertEqual(logical, 3 * width * width + routes * (h + 14))
        self.assertGreaterEqual(executed, logical)

    def test_fp32_sort_preserves_integer_keys_and_padding(self):
        # Adjacent keys at the largest supported expert and route indices
        # must remain distinct; include padding and both permutation sorts.
        for width in (32, 256, 2048):
            lanes = torch.arange(width, dtype=torch.int64)
            keys = torch.cat(
                (
                    -(4095 * width + lanes),
                    -lanes,
                    -((width - 1) * width + lanes),
                    -(4096 * width + lanes),
                )
            )
            fp32 = keys.float()
            torch.testing.assert_close(fp32.long(), keys, atol=0, rtol=0)
            torch.testing.assert_close(
                fp32.sort(descending=True).values.int(), keys.sort(descending=True).values.int(), atol=0, rtol=0
            )
        # The bound is necessary: the next odd integer above 2**24 is lost.
        self.assertNotEqual(torch.tensor(2**24 + 1, dtype=torch.int64).float().long().item(), 2**24 + 1)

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
