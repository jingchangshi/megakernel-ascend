# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_grouped_matmul_w4a8_swiglu_quant_blade_auto
"""Device-free contract, auto-tiling, codegen and dependency checks.

NPU numerical auto cases are in test_grouped_matmul_w4a8_swiglu_quant_blade
and run with ``--auto``. Host checks inspect compiler requests without running
the device compiler.
CPU planning uses ``make_op``; the named public entry requires NPU tensors.
"""

import struct
import tempfile
from unittest.mock import patch
import unittest

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import (
    ModelBuilder,
    _op_kernel_type,
)
from triton_dist.mega_kernel_ascend.models_blade.tasks.grouped_matmul_w4a8_swiglu_quant import (
    codegen_grouped_matmul_w4a8_swiglu_quant,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TileFootprint,
    TilingProblem,
    TilingRequest,
    get_tiling_spec,
)


def tensors(m=21, n=160, k=96, g=6):
    pairs, out_pairs = (k + 63) // 64, (n // 2 + 63) // 64
    return (
        torch.empty(m, k, dtype=torch.float8_e4m3fn),
        torch.empty(g, k // 32, n // 16, 16, 16, dtype=torch.uint8),
        torch.empty(g, dtype=torch.int64),
        torch.empty(m, pairs, 2, dtype=torch.uint8),
        torch.empty(g, n, pairs, 2, dtype=torch.uint8),
        torch.empty(g + 1, dtype=torch.int32),
        torch.empty(g, dtype=torch.int64),
        torch.empty(m, n, dtype=torch.bfloat16),
        torch.empty(m, n // 2, dtype=torch.float8_e4m3fn),
        torch.empty(m, out_pairs, 2, dtype=torch.uint8),
        torch.empty(m, n // 2, dtype=torch.bfloat16),
        torch.empty(g, dtype=torch.int64),
    )


def plan_op(builder, args, **kwargs):
    """Exercise host planning through the generic registration path."""
    return builder.make_op(
        "grouped_matmul_w4a8_swiglu_quant", args[:7], args[7:], **kwargs)


class GroupedMatmulW4A8SwigluQuantTests(unittest.TestCase):
    def builder(self, auto=False):
        builder = ModelBuilder(prune=auto, hardware=HardwareProfile.pinned("950"))
        self.addCleanup(builder.finalize)
        return builder

    def test_public_entry_rejects_non_npu_tensors_before_registration(self):
        for auto in (False, True):
            for device in ("cpu", "meta"):
                with self.subTest(auto=auto, device=device):
                    args = tuple(t.to(device) for t in tensors())
                    builder = self.builder(auto=auto)
                    with self.assertRaisesRegex(
                        AssertionError,
                        "grouped_matmul_w4a8_swiglu_quant requires all tensors on one NPU",
                    ):
                        builder.make_grouped_matmul_w4a8_swiglu_quant(*args)
                    self.assertFalse(builder._op_table)
                    self.assertFalse(builder._graph._nodes)
                    self.assertFalse(builder._declared)

    def test_native_abi_and_dynamic_worker_footprints(self):
        args = tensors()
        builder = self.builder()
        op = plan_op(builder, args)
        resolved = builder.tiling_table()[op]
        self.assertEqual(struct.unpack("<4Q", resolved.packed_args), (21, 160, 96, 6))
        self.assertEqual(resolved.tilecnt, 6)
        self.assertEqual(_op_kernel_type("grouped_matmul_w4a8_swiglu_quant"), 2)
        self.assertEqual(dict(resolved.tile_geometry), {})
        self.assertEqual(dict(resolved.inner_block), {
            "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "L0_K": 128,
        })
        for tid in range(resolved.tilecnt):
            for role, values in (("input", args[:7]), ("output", args[7:])):
                for index, tensor in enumerate(values):
                    self.assertEqual(
                        builder._tile_footprint(op, tid, tensor, role=role, index=index),
                        TileFootprint.whole(tensor),
                    )
        self.assertTrue(builder.build_opgraph())
        self.assertTrue(builder.build_tilegraph())

    def test_raw_bytes_flattened_rows_and_paired_scales(self):
        args = list(tensors(m=24))
        args[0] = args[0].view(torch.uint8).reshape(6, 4, 96)
        args[1] = args[1].view(torch.int8)
        args[3] = args[3].reshape(24, 4)
        args[4] = args[4].reshape(6, 160, 4)
        args[8] = args[8].view(torch.int8)
        args[9] = args[9].reshape(24, 4)
        builder = self.builder()
        op = plan_op(builder, args)
        self.assertEqual(struct.unpack("<4Q", builder.tiling_table()[op].packed_args), (24, 160, 96, 6))

    def test_ascendc_packed_weight_and_native_scale_dtypes(self):
        args = list(tensors(n=256, k=128))
        args[1] = args[1].reshape(6, 2, 16, 16, 32)
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        if e8m0 is not None:
            for index in (3, 4, 9):
                args[index] = args[index].view(e8m0)
        builder = self.builder()
        op = plan_op(builder, args)
        self.assertEqual(
            struct.unpack("<4Q", builder.tiling_table()[op].packed_args),
            (21, 256, 128, 6))
        self.assertIn("weight_layout='k32'",
                      codegen_grouped_matmul_w4a8_swiglu_quant(builder._op_table[op]))

    def test_genuine_k64_layout_is_explicit(self):
        args = list(tensors(n=256, k=128))
        args[1] = args[1].reshape(6, 2, 16, 16, 32)
        builder = self.builder()
        op = plan_op(builder, args, attrs={"weight_layout": "k64"})
        self.assertEqual(builder.tiling_table()[op].inner_block["BLOCK_SIZE_N"], 64)
        self.assertIn("weight_layout='k64'",
                      codegen_grouped_matmul_w4a8_swiglu_quant(builder._op_table[op]))
        for inputs, layout in ((tensors(), "k64"), (args, "unknown")):
            with self.subTest(layout=layout), self.assertRaises(ValueError):
                plan_op(self.builder(), inputs, attrs={"weight_layout": layout})

    def test_legacy_port_count_is_rejected(self):
        args = tensors()
        builder = self.builder()
        with self.assertRaises(ValueError):
            builder.make_op("grouped_matmul_w4a8_swiglu_quant", args[:5], args[8:10])
        self.assertFalse(builder._op_table)

    def test_auto_dispatch_matches_static_tiling_and_codegen(self):
        builder = self.builder(auto=True)
        args = tensors()
        op = plan_op(builder, args)
        report = builder.tiling_report()[op]
        self.assertEqual(report.candidate_count, 1)
        self.assertIsNone(report.fallback_reason)
        static_builder = self.builder()
        other = plan_op(static_builder, args)
        self.assertEqual(builder.tiling_table()[op], static_builder.tiling_table()[other])
        distinct = plan_op(builder, tensors(m=1, n=288, k=288, g=2))
        self.assertNotEqual(
            codegen_grouped_matmul_w4a8_swiglu_quant(builder._op_table[op]),
            codegen_grouped_matmul_w4a8_swiglu_quant(builder._op_table[distinct]),
        )
        source = builder._code_generator.generate_code(builder._op_table)
        self.assertIn("grouped_matmul_w4a8_swiglu_quant_compute(", source)
        self.assertIn("BLOCK_SIZE_M=16", source)
        self.assertIn("BLOCK_SIZE_N=64", source)
        self.assertIn("BLOCK_SIZE_K=128", source)
        self.assertIn("weight_layout='k32'", source)

    def test_layout_and_shape_select_compiled_tiles_and_scale_loading(self):
        # Meta tensors cover GLM dimensions without allocating expert weights.
        for auto in (False, True):
            for n, k, g, layout, block_n, block_k in (
                (512, 6144, 256, "k32", 256, 256),
                (1024, 6144, 256, "k32", 256, 256),
                (2048, 6144, 256, "k32", 256, 256),
                (4096, 6144, 256, "k32", 256, 256),
                (768, 6144, 256, "k32", 64, 256),
                (1024, 6144, 256, "k64", 64, 128),
                (160, 96, 6, "k32", 64, 128),
                (512, 6144, 256, "k64", 64, 128),
                (288, 320, 3, "k64", 64, 128),
            ):
                with self.subTest(auto=auto, n=n, k=k, layout=layout):
                    with torch.device("meta"):
                        args = list(tensors(n=n, k=k, g=g))
                    if layout == "k64":
                        args[1] = args[1].reshape(g, k // 64, n // 16, 16, 32)
                    builder = self.builder(auto=auto)
                    op = plan_op(builder, args, attrs={"weight_layout": layout})
                    resolved = builder.tiling_table()[op]
                    self.assertEqual(dict(resolved.inner_block), {
                        "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": block_n,
                        "BLOCK_SIZE_K": block_k, "L0_K": 128,
                    })
                    source = codegen_grouped_matmul_w4a8_swiglu_quant(builder._op_table[op])
                    self.assertIn(f"BLOCK_SIZE_N={block_n}", source)
                    self.assertIn(f"weight_layout={layout!r}", source)
                    self.assertIn(f"BLOCK_SIZE_K={block_k}", source)
                    self.assertIn("L0_K=128", source)
                    self.assertNotIn("CUBE_SCALE_LOADS", source)

    def test_export_uses_tla_frontend_with_layout_constants(self):
        from triton_dist.mega_kernel_ascend.core.registry import registry
        spec = registry.get_op_mapping("grouped_matmul_w4a8_swiglu_quant")
        self.assertIsNotNone(getattr(type(spec.compute), "ASTSource", None))
        self.assertTrue(spec.compiler_options["disable_hivm_auto_inject_sync"])
        builder = self.builder()
        args = list(tensors(n=288, k=320))
        args[1] = args[1].reshape(6, 5, 18, 16, 32)
        plan_op(builder, args, attrs={"weight_layout": "k64"})
        from triton_dist.mega_kernel_ascend.models_blade.exports import _make_export_definition, _source
        task = next(iter(builder._op_table.values()))
        definition = _make_export_definition(task)
        with _source(definition) as source:
            self.assertEqual(source.parse_options(), {"_frontend_kind": "tla"})
            constants = {source.fn.arg_names[key[0]]: value
                         for key, value in source.constants.items()}
        self.assertEqual((constants["N"], constants["K"], constants["L0_K"],
                          constants["weight_layout"]), (288, 320, 128, "k64"))

    def test_manual_sync_option_is_scoped_to_grouped_export(self):
        from triton_dist.mega_kernel_ascend.core.registry import registry
        from triton_dist.mega_kernel_ascend.models_blade import exports

        builder = self.builder()
        grouped = plan_op(builder, tensors())
        x, y = (torch.empty((21, 160), dtype=torch.float32) for _ in range(2))
        other = builder.make_op("abs", [x], [y])
        spec = registry.get_op_mapping("grouped_matmul_w4a8_swiglu_quant")
        # Automatic inline fusion must not lift this option into the caller.
        self.assertFalse(spec.static_fusion)
        self.assertTrue(all(task.fusion is None for task in builder._op_table.values()))
        with tempfile.TemporaryDirectory() as directory, patch.object(
                exports, "_compile_op", side_effect=lambda *args, **kwargs: object()) as compile_op:
            calls = exports.compile_ops(builder._op_table, directory, target=None)
        self.assertEqual(set(calls), {grouped, other})
        flags = {call.args[0].op_type: call.kwargs["flags"]
                 for call in compile_op.call_args_list}
        self.assertTrue(flags["grouped_matmul_w4a8_swiglu_quant"]["disable_hivm_auto_inject_sync"])
        self.assertNotIn("disable_hivm_auto_inject_sync", flags["abs"])
        self.assertNotIn("disable_hivm_auto_inject_sync", registry.get_op_mapping("abs").compiler_options)
        from triton_dist.mega_kernel_ascend.models_blade.compiler import inline_fusion_options
        caller_flags = inline_fusion_options(builder._op_table, registry, {},
                                             {"disable_auto_inject_block_sync": True})
        self.assertNotIn("disable_hivm_auto_inject_sync", caller_flags)

    def test_invalid_metadata_is_rejected_before_registration(self):
        mutations = [
            (0, torch.empty(21, 96, dtype=torch.float16)),
            (0, torch.empty(96, 21, dtype=torch.float8_e4m3fn).T),
            (1, torch.empty(6, 160, 48, dtype=torch.uint8)),
            (1, torch.empty(6, 3, 10, 16, 16, dtype=torch.uint8, device="meta")),
            (2, torch.empty(6, dtype=torch.int32)),
            (2, torch.empty(7, dtype=torch.int64)),
            (3, torch.empty(21, 3, dtype=torch.uint8)),
            (3, torch.empty(21, 2, 2, dtype=torch.float32)),
            (4, torch.empty(6, 160, 3, dtype=torch.uint8)),
            (5, torch.empty(7, dtype=torch.int64)),
            (5, torch.empty(6, dtype=torch.int32)),
            (6, torch.empty(6, dtype=torch.int32)),
            (6, torch.empty(7, dtype=torch.int64)),
            (7, torch.empty(21, 160, dtype=torch.float32)),
            (7, torch.empty(21, 80, dtype=torch.bfloat16)),
            (8, torch.empty(21, 80, dtype=torch.bfloat16)),
            (8, torch.empty(22, 80, dtype=torch.float8_e4m3fn)),
            (9, torch.empty(21, 3, dtype=torch.uint8)),
            (9, torch.empty(21, 2, 2, dtype=torch.float32)),
            (10, torch.empty(21, 80, dtype=torch.float32)),
            (10, torch.empty(22, 80, dtype=torch.bfloat16)),
            (11, torch.empty(6, dtype=torch.int32)),
            (11, torch.empty(7, dtype=torch.int64)),
        ]
        for index, replacement in mutations:
            with self.subTest(index=index, shape=replacement.shape, dtype=replacement.dtype):
                builder = self.builder()
                args = list(tensors())
                args[index] = replacement
                with self.assertRaises(ValueError):
                    plan_op(builder, args)
                self.assertFalse(builder._op_table)

    def test_overlapping_buffers_are_rejected_before_registration(self):
        names = ("X", "weight", "group_list", "scale_a", "scale_b",
                 "active_experts", "expert_depend", "gate_up", "Y", "Y_scale",
                 "y_origin", "expert")
        for auto in (False, True):
            for output_index in range(7, 12):
                for other_index in range(output_index):
                    for layout in ("same_start", "output_at_tail", "output_before"):
                        with self.subTest(auto=auto, output=names[output_index],
                                          other=names[other_index], layout=layout):
                            args = list(tensors())
                            output, other = args[output_index], args[other_index]
                            # Keep every typed view aligned while testing both
                            # ends of the overlapping byte intervals.
                            other_start = 8
                            alignment = output.element_size()
                            output_start = {
                                "same_start": other_start,
                                "output_at_tail": ((other_start + other.nbytes - 1)
                                                   // alignment * alignment),
                                "output_before": other_start - alignment,
                            }[layout]
                            storage = torch.empty(
                                max(output_start + output.nbytes, other_start + other.nbytes),
                                dtype=torch.uint8)
                            for index, start in ((output_index, output_start),
                                                 (other_index, other_start)):
                                original = args[index]
                                args[index] = storage[start:start + original.nbytes].view(
                                    original.dtype).reshape(original.shape)
                            builder = self.builder(auto=auto)
                            message = f"{names[output_index]} must not overlap {names[other_index]}"
                            with self.assertRaisesRegex(ValueError, message):
                                plan_op(builder, args)
                            self.assertFalse(builder._op_table)
                            self.assertFalse(builder._graph._nodes)
                            self.assertFalse(builder._declared)

    def test_disjoint_views_in_shared_storage_are_allowed(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                args = list(tensors())
                storage = torch.empty(sum(t.nbytes + 7 for t in args), dtype=torch.uint8)
                offset = 0
                order = reversed(range(len(args))) if reverse else range(len(args))
                for index in order:
                    original = args[index]
                    alignment = original.element_size()
                    offset = (offset + alignment - 1) // alignment * alignment
                    args[index] = storage[offset:offset + original.nbytes].view(
                        original.dtype).reshape(original.shape)
                    offset += original.nbytes
                builder = self.builder()
                op = plan_op(builder, args)
                self.assertIn(op, builder._op_table)

    def test_overlapping_inputs_are_allowed(self):
        args = list(tensors())
        # Both buffers are read-only; only output aliases are forbidden.
        args[4] = args[1].flatten()[:args[4].numel()].reshape(args[4].shape)
        builder = self.builder()
        op = plan_op(builder, args)
        self.assertIn(op, builder._op_table)

    def test_lane_count_matches_native_down_for_small_m_and_many_experts(self):
        for groups, rows in ((6, 1), (40, 1), (40, 80)):
            args = list(tensors())
            m, n, k = rows, 160, 96
            shapes = ((m, k), (groups, k // 32, n // 16, 16, 16),
                      (groups,), (m, 2, 2), (groups, n, 2, 2),
                      (groups + 1,), (groups,), (m, n), (m, n // 2),
                      (m, 2, 2), (m, n // 2), (groups,))
            args = tuple(torch.empty(shape, dtype=t.dtype, device="meta")
                         for shape, t in zip(shapes, args))
            problem = TilingProblem(
                op_type="grouped_matmul_w4a8_swiglu_quant",
                inputs=args[:7], outputs=args[7:], hardware=None, intended_block_dim=1)
            spec = get_tiling_spec("grouped_matmul_w4a8_swiglu_quant.workers")
            self.assertEqual(spec.resolve(problem, None).tilecnt, min(rows, groups, 32))

    def test_meta_tiling_does_not_compare_placeholder_addresses(self):
        args = tuple(t.to("meta") for t in tensors())
        problem = TilingProblem(
            op_type="grouped_matmul_w4a8_swiglu_quant",
            inputs=args[:7], outputs=args[7:],
            hardware=None, intended_block_dim=1)
        spec = get_tiling_spec("grouped_matmul_w4a8_swiglu_quant.workers")
        runtime = spec.resolve(problem, None)
        self.assertEqual(dict(runtime.args), {"M": 21, "N": 160, "K": 96, "numGroups": 6})

    def test_unsupported_geometry_block_and_alignment(self):
        for tiling in (
            TilingRequest(tile_geometry={"TILE_N": 64}),
            TilingRequest(inner_block={"BLOCK_SIZE_K": 64}),
            TilingRequest(inner_block={"L0_K": 64}),
            TilingRequest(inner_block={"BLOCK_SIZE_N": 128}),
        ):
            with self.subTest(tiling=tiling), self.assertRaises(ValueError):
                plan_op(self.builder(), tensors(), tiling=tiling)
        for n, k in ((48, 96), (160, 80)):
            with self.subTest(n=n, k=k), self.assertRaises(ValueError):
                plan_op(self.builder(), tensors(n=n, k=k))

    def test_data_and_expert_outputs_create_all_worker_dependencies(self):
        # Check each dependency separately so data edges cannot hide a missing
        # expert token edge. Device-resident groups require whole-tensor waits.
        for producer_index, consumer_index in ((8, 0), (9, 3), (11, 6)):
            with self.subTest(output=producer_index, input=consumer_index):
                builder = self.builder()
                first = tensors(n=256)
                second = list(tensors(k=128))
                second[consumer_index] = first[producer_index]
                producer = plan_op(builder, first)
                consumer = plan_op(builder, second)
                table = builder.tiling_table()
                nodes = {
                    pair: node
                    for node, pair in enumerate(
                        (op, tid) for op, r in table.items() for tid in range(r.tilecnt))
                }
                expected = {
                    (nodes[producer, p], nodes[consumer, c])
                    for p in range(table[producer].tilecnt)
                    for c in range(table[consumer].tilecnt)
                }
                self.assertEqual(
                    {(edge.src, edge.dst) for edge in builder._tile_edges(nodes)}, expected)
                self.assertTrue(builder.build_opgraph())
                self.assertTrue(builder.build_tilegraph())


if __name__ == "__main__":
    unittest.main()
