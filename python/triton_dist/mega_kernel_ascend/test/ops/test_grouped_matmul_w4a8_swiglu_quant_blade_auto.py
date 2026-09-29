# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Device-free contract, auto-tiling, codegen and dependency checks.

NPU numerical auto cases are in test_grouped_matmul_w4a8_swiglu_quant_blade
and run with ``--auto``. No device kernel is mocked by these host tests.
CPU planning uses ``make_op``; the named public entry requires NPU tensors.
"""

import struct
import unittest

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import (
    ModelBuilder,
    _OP_KERNEL_TYPE,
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
        torch.empty(m, n // 2, dtype=torch.float8_e4m3fn),
        torch.empty(m, out_pairs, 2, dtype=torch.uint8),
    )


def plan_op(builder, args, **kwargs):
    """Exercise host planning through the generic registration path."""
    return builder.make_op(
        "grouped_matmul_w4a8_swiglu_quant", args[:5], args[5:], **kwargs)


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
        self.assertEqual(_OP_KERNEL_TYPE["grouped_matmul_w4a8_swiglu_quant"], 2)
        self.assertEqual(dict(resolved.tile_geometry), {})
        self.assertEqual(dict(resolved.inner_block), {
            "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128,
        })
        for tid in range(resolved.tilecnt):
            for role, values in (("input", args[:5]), ("output", args[5:])):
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
        args[5] = args[5].view(torch.int8)
        args[6] = args[6].reshape(24, 4)
        builder = self.builder()
        op = plan_op(builder, args)
        self.assertEqual(struct.unpack("<4Q", builder.tiling_table()[op].packed_args), (24, 160, 96, 6))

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
        self.assertEqual(
            codegen_grouped_matmul_w4a8_swiglu_quant(builder._op_table[op]),
            codegen_grouped_matmul_w4a8_swiglu_quant(builder._op_table[distinct]),
        )
        source = builder._code_generator.generate_code(builder._op_table)
        self.assertIn("grouped_matmul_w4a8_swiglu_quant_compute(", source)
        self.assertIn("BLOCK_SIZE_M=16", source)
        self.assertIn("BLOCK_SIZE_N=64", source)
        self.assertIn("BLOCK_SIZE_K=128", source)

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
            (5, torch.empty(21, 80, dtype=torch.bfloat16)),
            (5, torch.empty(22, 80, dtype=torch.float8_e4m3fn)),
            (6, torch.empty(21, 3, dtype=torch.uint8)),
            (6, torch.empty(21, 2, 2, dtype=torch.float32)),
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
        names = ("X", "weight", "group_counts", "scale_a", "scale_b", "Y", "Y_scale")
        for auto in (False, True):
            for output_index in (5, 6):
                for other_index in range(output_index):
                    for layout in ("same_start", "output_at_tail", "output_before"):
                        with self.subTest(auto=auto, output=names[output_index],
                                          other=names[other_index], layout=layout):
                            args = list(tensors())
                            output, other = args[output_index], args[other_index]
                            # Keep the INT64 counts view aligned. The tail case
                            # overlaps only the last byte, including for counts.
                            other_start = 8
                            output_start = {
                                "same_start": other_start,
                                "output_at_tail": other_start + other.nbytes - 1,
                                "output_before": other_start - 1,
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

    def test_meta_tiling_does_not_compare_placeholder_addresses(self):
        args = tuple(t.to("meta") for t in tensors())
        problem = TilingProblem(
            op_type="grouped_matmul_w4a8_swiglu_quant",
            inputs=args[:5], outputs=args[5:],
            hardware=None, intended_block_dim=1)
        spec = get_tiling_spec("grouped_matmul_w4a8_swiglu_quant.workers")
        runtime = spec.resolve(problem, None)
        self.assertEqual(dict(runtime.args), {"M": 21, "N": 160, "K": 96, "numGroups": 6})

    def test_unsupported_geometry_block_and_alignment(self):
        for tiling in (
            TilingRequest(tile_geometry={"TILE_N": 64}),
            TilingRequest(inner_block={"BLOCK_SIZE_K": 64}),
            TilingRequest(inner_block={"BLOCK_SIZE_N": 128}),
        ):
            with self.subTest(tiling=tiling), self.assertRaises(ValueError):
                plan_op(self.builder(), tensors(), tiling=tiling)
        for n, k in ((48, 96), (160, 80)):
            with self.subTest(n=n, k=k), self.assertRaises(ValueError):
                plan_op(self.builder(), tensors(n=n, k=k))

    def test_both_outputs_create_all_worker_dependencies(self):
        # A second fused op can consume the first one's FP8 and paired MX
        # scales directly. Counts are device data, so each consumer worker
        # conservatively waits for every producer worker.
        builder = self.builder()
        first = tensors(n=256)
        second = list(tensors(k=128))
        second[0], second[3] = first[5:]
        producer = plan_op(builder, first)
        consumer = plan_op(builder, second)
        table = builder.tiling_table()
        nodes = {
            pair: node
            for node, pair in enumerate((op, tid) for op, r in table.items() for tid in range(r.tilecnt))
        }
        expected = {
            (nodes[producer, p], nodes[consumer, c])
            for p in range(table[producer].tilecnt)
            for c in range(table[consumer].tilecnt)
        }
        self.assertEqual({(edge.src, edge.dst) for edge in builder._tile_edges(nodes)}, expected)
        self.assertTrue(builder.build_opgraph())
        self.assertTrue(builder.build_tilegraph())


if __name__ == "__main__":
    unittest.main()
