# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host contract and automatic tiling checks for moe_init_routing; no NPU launch.

Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_moe_init_routing_blade_auto
"""

import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from triton_dist.mega_kernel_ascend.models_blade.inactive_experts import build_inactive_tilegraph, callback_metadata
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
    TilingRequest,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.moe_init_routing import MOE_INIT_ROUTING
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.moe_init_routing_v3 import (
    MOE_INIT_ROUTING_V3,
    validate_quantized_routing as validate,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.types import TilingProblem
from triton_dist.mega_kernel_ascend.test.ops.test_moe_init_routing_blade import (
    make_case,
    register_case,
)
from triton_dist.mega_triton_kernel.core.tile_graph import TileEdge, TileGraph, TileNode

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
        self.assertEqual(routing, {"moe_init_routing", "moe_init_routing_v3"})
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


def _quantized_callback_fixture():
    kinds = ["ascendc_moe_sort_expertidx_and_token_count", "ascendc_moe_init_routing_v3",
             "ascendc_grouped_matmul_gateup_swiglu", "ascendc_grouped_matmul_down", "finalize"]
    tasks = {i: NS(op_type=k, io_tensors=([NS(shape=(64, 64)), NS(shape=(256,))], []))
             for i, k in enumerate(kinds)}
    builder = NS(_op_table=tasks, _tiling={i: NS(tilecnt=1) for i in tasks},
                 _inactive_expert_groups=[(1, 2, 3)])
    graph = TileGraph([TileNode(i, i, 0, 0) for i in tasks],
                      [TileEdge(i, i + 1) for i in range(4)])
    return builder, graph


def _quantized_problem():
    return TilingProblem("moe_init_routing_v3",
        [torch.empty(8, 6144, dtype=torch.bfloat16), torch.empty(8, 8, dtype=torch.int32),
         torch.empty(64, dtype=torch.int32), torch.empty(640, dtype=torch.int32)],
        [torch.empty(64, 6144, dtype=torch.float8_e4m3fn), torch.empty(64, 96, 2, dtype=torch.uint8)],
        None, 24, {})


class QuantizedRoutingTests(unittest.TestCase):
    @patch(NPU_GUARD)
    def test_glm_wrapper_connects_native_sort_outputs_to_v3(self, _npu_guard):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import ShapeOnlyContext
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.moe import MoeInitRouting
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import RuntimeProviderBuilder

        # Native registrations require CANN and are stubbed. TD v3 uses the
        # real Builder, validation, tiling and codegen on symbolic tensors.
        for provider in ("td", "auto", "ascendc"):
            with self.subTest(provider=provider), ShapeOnlyContext().activate() as ctx, \
                 patch.object(ModelBuilder, "make_ascendc_moe_sort_expertidx_and_token_count") as native_sort, \
                 patch.object(ModelBuilder, "make_ascendc_moe_init_routing_v3", return_value=73) as native_v3:
                b = RuntimeProviderBuilder(auto_declare=False, op_backends={"moe_init_routing_v3": provider})
                self.addCleanup(b.finalize)
                x, ids = ctx.tensor((9, 256), torch.bfloat16), ctx.tensor((9, 4), torch.int32)
                expanded, inverse, counts, scale, active, completion = MoeInitRouting(b)(x, ids)
                native_sort.assert_called_once()
                sort_ids, order, sort_inverse, sort_counts, sort_active = native_sort.call_args.args
                self.assertIs(sort_ids, ids)
                self.assertIs(sort_inverse, inverse)
                self.assertIs(sort_counts, counts)
                self.assertIs(sort_active, active)
                self.assertIs(completion, active)
                self.assertEqual(order.numel(), 2 * 40 + 512)
                self.assertEqual(expanded.shape, (36, 256))
                self.assertEqual(expanded.dtype, torch.float8_e4m3fn)
                self.assertEqual(scale.shape, (36, 4, 2))
                self.assertEqual(counts.dtype, torch.int64)
                if provider == "ascendc":
                    native_v3.assert_called_once_with(x, ids, inverse, order, expanded, scale)
                    self.assertFalse(b._op_table)
                else:
                    native_v3.assert_not_called()
                    self.assertEqual(len(b._op_table), 1)
                    task = b._op_table[0]
                    self.assertEqual(task.op_type, "moe_init_routing_v3")
                    self.assertTrue(all(a is c for a, c in zip(task.io_tensors[0], (x, ids, inverse, order))))

    @patch(NPU_GUARD)
    def test_glm_v3_six_port_interface_returns_op_id(self, _npu_guard):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import ShapeOnlyContext
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import RuntimeProviderBuilder

        for provider in ("ascendc", "td"):
            with self.subTest(provider=provider), ShapeOnlyContext().activate() as ctx, \
                 patch.object(ModelBuilder, "make_ascendc_moe_init_routing_v3", return_value=73) as native, \
                 patch.object(ModelBuilder, "make_ascendc_moe_sort_expertidx_and_token_count") as sort:
                b = RuntimeProviderBuilder(auto_declare=False, op_backends={"moe_init_routing_v3": provider})
                self.addCleanup(b.finalize)
                p = _quantized_problem()
                ports = [ctx.tensor(v.shape, v.dtype) for v in (*p.inputs, *p.outputs)]
                op_id = b.make_moe_init_routing_v3(*ports, layer_id=2)
                sort.assert_not_called()
                if provider == "ascendc":
                    self.assertEqual(op_id, 73)
                    native.assert_called_once_with(*ports, layer_id=2)
                else:
                    native.assert_not_called()
                    self.assertEqual(op_id, 0)
                    self.assertEqual(b._op_table[op_id].extra_params["layer_id"], 2)
                    self.assertTrue(all(a is c for a, c in zip(b._op_table[op_id].io_tensors[1], ports[4:])))

    def test_glm_wrapper_rejects_incompatible_sort_before_registration(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import ShapeOnlyContext
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.moe import MoeInitRouting
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import RuntimeProviderBuilder

        for routing in ("td", "ascendc"):
            for provider in ("td", "auto"):
                with self.subTest(routing=routing, provider=provider), ShapeOnlyContext().activate() as ctx:
                    b = RuntimeProviderBuilder(auto_declare=False, op_backends={
                        "moe_init_routing_v3": routing, "moe_sort_expertidx_and_token_count": provider})
                    self.addCleanup(b.finalize)
                    with self.assertRaisesRegex(NotImplementedError, "AscendC sort/count"):
                        MoeInitRouting(b)(ctx.tensor((9, 256), torch.bfloat16), ctx.tensor((9, 4), torch.int32))
                    self.assertFalse(b._op_table)

    def test_default_script_runs_comparisons_and_propagates_failure(self):
        from triton_dist.mega_kernel_ascend.test.ops import test_moe_init_routing_blade as module

        with tempfile.TemporaryDirectory() as root:
            with patch.object(module.sys, "argv", [module.__file__, "--device", "1"]), \
                 patch.dict(module.os.environ, {"DEVICE_ID": "9"}), \
                 patch.object(module.subprocess, "run") as legacy, \
                 patch.object(module.tempfile, "mkdtemp", return_value=root), \
                 patch.object(module, "run_quantized_routing") as compare:
                module.main()
                self.assertEqual(legacy.call_count, len(module.CASES))
                self.assertEqual(module.os.environ["DEVICE_ID"], "1")
                self.assertEqual(compare.call_count, len(module.QUANTIZED_CASES) * 2)
                self.assertEqual({call.args[:2] for call in compare.call_args_list},
                                 {(case, mode) for case in module.QUANTIZED_CASES for mode in ("baseline", "prune")})
                compare.side_effect = RuntimeError("comparison failed")
                for directory in Path(root).iterdir():
                    directory.rmdir()
                with self.assertRaisesRegex(RuntimeError, "comparison failed"):
                    module.main()

    def test_tiling_full_input_dependencies_and_complete_output_coverage(self):
        p, spec = _quantized_problem(), MOE_INIT_ROUTING_V3
        selection = spec.baseline(p, TilingRequest(inner_block={"BLOCK_H": 256}))
        runtime = spec.resolve(p, selection)
        assert runtime.args["K"] == 8 and runtime.args["T"] * runtime.args["K"] == 64
        resolved = NS(runtime=runtime)
        for tile in range(runtime.tilecnt):
            footprint = spec.tile_footprint(resolved, tile, p.outputs[0], role="output")
            assert footprint.sizes == tuple(p.outputs[0].shape)
            assert spec.tile_footprint(resolved, tile, p.inputs[0]).sizes == tuple(p.inputs[0].shape)

    def test_scale_lines_belong_to_one_route_tile(self):
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.moe_init_routing_v3 import routing_layout
        for t, h, k, width in ((8, 6144, 8, 2048), (37, 320, 5, 256), (17, 1152, 7, 256)):
            window, buckets, blocks = routing_layout(t, h, k, width)
            owners = {}
            for dst in range(t * k):
                source = (dst * 7) % t
                for scale in range(h // 32):
                    owner = dst // window, source % buckets, scale // (width * blocks // 32)
                    line = (dst * (h // 32) + scale) // 32
                    assert owners.setdefault(line, owner) == owner

    def test_quantized_output_contract_rejects_float_output_and_short_workspace(self):
        p = _quantized_problem()
        validate(*p.inputs, *p.outputs)
        with self.assertRaisesRegex(ValueError, "FP8"):
            validate(*p.inputs, p.outputs[0].bfloat16(), p.outputs[1])
        with self.assertRaisesRegex(ValueError, "workspace"):
            validate(*p.inputs[:3], p.inputs[3][:128], *p.outputs)

    def test_quantized_workspace_uses_32_byte_segments(self):
        for routes in [36, 40]:
            with self.subTest(routes=routes):
                x = torch.empty(routes // 4, 64, dtype=torch.bfloat16)
                ids = torch.empty(routes // 4, 4, dtype=torch.int32)
                inverse = torch.empty(routes, dtype=torch.int32)
                y = torch.empty(routes, 64, dtype=torch.float8_e4m3fn)
                scale = torch.empty(routes, 1, 2, dtype=torch.uint8)
                # Both route counts need 40 INT32 slots per segment, then metadata.
                order = torch.empty(2 * 40 + 257, dtype=torch.int32)
                validate(x, ids, inverse, order, y, scale)
                with self.assertRaisesRegex(ValueError, "workspace"):
                    validate(x, ids, inverse, order[:-1], y, scale)
                if routes == 36:
                    with self.assertRaisesRegex(ValueError, "workspace"):
                        validate(x, ids, inverse, order[:2 * 36 + 257], y, scale)

    def test_quantized_ports_check_byte_overlap(self):
        for alias in ['input_output', 'input_scale', 'output_scale', 'disjoint']:
            with self.subTest(alias=alias):
                # All views are contiguous and have valid shapes/dtypes; only storage
                # overlap distinguishes the three invalid cases from the valid one.
                raw = torch.empty(512, dtype=torch.uint8)
                x = raw[:256].view(torch.bfloat16).reshape(2, 64)
                y_offset = 64 if alias == "input_output" else 256
                y = raw[y_offset:y_offset + 128].view(torch.float8_e4m3fn).reshape(2, 64)
                scale_offset = {"input_scale": 16, "output_scale": 288}.get(alias, 400)
                scale = raw[scale_offset:scale_offset + 4].reshape(2, 1, 2)
                ids, inverse = torch.zeros(2, 1, dtype=torch.int32), torch.arange(2, dtype=torch.int32)
                order = torch.empty(520, dtype=torch.int32)
                if alias == "disjoint":
                    validate(x, ids, inverse, order, y, scale)
                else:
                    with self.assertRaisesRegex(ValueError, "overlaps"):
                        validate(x, ids, inverse, order, y, scale)

    def test_quantized_nonfinite_arithmetic_preserves_invalid_blocks(self):
        """Run the production arithmetic on CPU; not an Ascend lowering test."""
        import ast

        source = Path(__file__).resolve().parents[2] / "kernels/moe_init_routing_v3.py"
        tree = ast.parse(source.read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_quantize_block")
        function.decorator_list = []

        class Value(torch.Tensor):
            def to(self, dtype, *, bitcast=False):
                return self.view(dtype) if bitcast else super().to(dtype)

        values = torch.ones(256, dtype=torch.bfloat16)
        values[:32] = 0
        values[32:64] = torch.tensor([1] * 32, dtype=torch.uint16).view(torch.bfloat16)
        # With block maximum 1, inverse=256: exercise below/at/above the
        # first FP8 midpoint and a tie rounding to an even nonzero encoding.
        values[192:199] = torch.tensor([1., 2**-19, 2**-18, 3*2**-19,
                                        3*2**-18, -3*2**-19, -3*2**-18]).bfloat16()
        values[224:256] = torch.tensor([1], dtype=torch.int16).bitwise_left_shift(7).view(torch.bfloat16)[0]
        values[96], values[128], values[160] = float("inf"), -float("inf"), float("nan")
        tl = NS(uint16=torch.uint16, int16=torch.int16, int32=torch.int32, bfloat16=torch.bfloat16,
                float32=torch.float32, float8e4nv=torch.float8_e4m3fn,
                where=torch.where, reshape=torch.reshape, abs=torch.abs,
                max=lambda x, axis: x.max(dim=axis).values,
                # Model the clamp using maxnum/minnum semantics.
                maximum=lambda x, y: torch.fmax(x, torch.as_tensor(y, dtype=x.dtype)),
                minimum=lambda x, y: torch.fmin(x, torch.as_tensor(y, dtype=x.dtype)))
        tl.constexpr = int
        tl.uint8 = torch.uint8
        namespace = dict(tl=tl)
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                if isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "constexpr":
                    namespace[node.targets[0].id] = ast.literal_eval(node.value.args[0])
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
        quantized, scales = namespace["_quantize_block"](values.as_subclass(Value), 256)
        out = quantized.float().reshape(8, 32)
        assert bool((scales[3:6] == 255).all())
        payload = quantized.view(torch.uint8).reshape(8, 32)
        assert bool((payload[3:6] == 0).all())  # +0, not NaN or negative zero.
        assert bool((out[:2] == 0).all())
        assert bool((scales[:2] == 0).all())
        torch.testing.assert_close(out[6, :7], torch.tensor([256., 0., 0., 2**-9, 2**-8, -2**-9, -2**-8]), atol=0, rtol=0)
        # scale=0 alone must NOT zero a block with a nonzero exponent.
        assert int(scales[7]) == 0
        assert bool((out[7] == 2).all())
        assert bool((out[2] == 256).all())
        assert bool(torch.isfinite(out[:3]).all())

    def test_builder_registers_quantized_kernel(self):
        from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
        class HostNPU(torch.Tensor):
            @property
            def device(self):
                return torch.device("npu:0")
        p = _quantized_problem()
        args = [v.as_subclass(HostNPU) for v in (*p.inputs, *p.outputs)]
        b = ModelBuilder(auto_declare=False)
        self.addCleanup(b.finalize)
        op = b.make_moe_init_routing_v3(*args)
        task = b._op_table[op]
        assert task.op_type == "moe_init_routing_v3"
        from triton_dist.mega_kernel_ascend.models_blade.model_builder import _OP_KERNEL_TYPE
        assert _OP_KERNEL_TYPE[task.op_type] == 1
        assert dict(b.tiling_table()[op].inner_block) == {"BLOCK_H": 2048}
        assert b.tiling_table()[op].tilecnt == 24
        assert "quantized" not in task.extra_params
        assert "moe_init_routing_v3_compute(" in b._code_generator.generate_code(b._op_table)
        assert b.tiling_table()[op].runtime.args["T"] == 8

    def test_quantized_producer_keeps_native_callback_edges(self):
        builder, graph = _quantized_callback_fixture()
        reference = build_inactive_tilegraph(builder, graph)
        metadata = callback_metadata(builder)
        builder._op_table[1].op_type = "moe_init_routing_v3"
        assert callback_metadata(builder) == metadata
        assert build_inactive_tilegraph(builder, graph).edges == reference.edges
        builder._op_table[1].op_type = "moe_init_routing"
        with self.assertRaisesRegex(ValueError, "quantized"):
            callback_metadata(builder)


if __name__ == "__main__":
    unittest.main()
