# EXEC: timeout --signal=KILL 120s %test_cmd -v
# CONDITION: ASCEND
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Metadata-only DynamicQuantV2 API, tiling, dependency, and validation tests.

Run from the repository root without NPU hardware:
    PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" python -u \
        python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_host.py -v
"""

import shutil
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import patch


_which = shutil.which


def _host_which(name):
    # Enable Ascend package selection for metadata-only tests on CPU hosts.
    return _which(name) or ("/usr/bin/true" if name == "npu-smi" else None)


with patch.object(shutil, "which", side_effect=_host_which):
    import torch

    from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
    from triton_dist.mega_kernel_ascend.models_blade.tiling import (
        HardwareProfile,
        TileFootprint,
        TilingOptions,
        TilingRequest,
    )
    from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.dynamic_quant_v2 import DYNAMIC_QUANT_V2
    from triton_dist.mega_kernel_ascend.models_blade.tiling.plan import PlanError


def make_tensors(shape=(19, 513)):
    return (
        torch.empty(shape, dtype=torch.bfloat16),
        torch.empty(shape, dtype=torch.float8_e4m3fn),
        torch.empty(shape[:1], dtype=torch.float32),
        torch.empty(shape[:1], dtype=torch.float32),
    )


class DynamicQuantV2BladeHostTests(unittest.TestCase):
    def make_builder(self):
        builder = ModelBuilder(prune=False, hardware=HardwareProfile.pinned("950"))
        self.addCleanup(builder.finalize)
        return builder

    def test_modes_io_and_runtime_metadata(self):
        for mode in (False, True, 0, 1):
            with self.subTest(mode=mode):
                builder = self.make_builder()
                tensors = make_tensors()
                op = builder.make_dynamic_quant_v2(*tensors, is_symmetrical=mode, TILE_ROWS=4)
                task = builder._op_table[op]
                self.assertIs(task.extra_params["is_symmetrical"], bool(mode))
                self.assertEqual(len(task.io_tensors[0]), 1)
                self.assertEqual(len(task.io_tensors[1]), 3)
                for actual, expected in zip(task.io_tensors[0] + task.io_tensors[1], tensors):
                    self.assertIs(actual, expected)
                resolved = builder.tiling_table()[op]
                self.assertEqual(struct.unpack("<3i", resolved.packed_args), (19, 513, 4))
                self.assertEqual(resolved.tilecnt, 5)
                self.assertEqual(dict(resolved.inner_block), {"BLOCK_M": 1, "BLOCK_N": 256})
        builder = self.make_builder()
        op = builder.make_dynamic_quant_v2(*make_tensors())
        self.assertIs(builder._op_table[op].extra_params["is_symmetrical"], False)

    def test_exact_footprints_and_row_coverage(self):
        for shape in ((1, 1), (19, 513), (2, 4097)):
            for rows in (1, 4, 32):
                with self.subTest(shape=shape, rows=rows):
                    builder = self.make_builder()
                    tensors = make_tensors(shape)
                    op = builder.make_dynamic_quant_v2(*tensors, TILE_ROWS=rows)
                    resolved = builder.tiling_table()[op]
                    covered = []
                    for tile in range(resolved.tilecnt):
                        start = tile * rows
                        count = min(rows, shape[0] - start)
                        covered.extend(range(start, start + count))
                        for tensor, role, index in zip(tensors, ("input", "output", "output", "output"), (0, 0, 1, 2)):
                            expected = (TileFootprint((start, 0), (count, shape[1]))
                                        if tensor.ndim == 2 else TileFootprint((start,), (count,)))
                            self.assertEqual(builder._tile_footprint(op, tile, tensor, role=role, index=index), expected)
                    self.assertEqual(covered, list(range(shape[0])))
                    for tile in (-1, resolved.tilecnt):
                        self.assertIsNone(DYNAMIC_QUANT_V2.tile_footprint(resolved, tile, tensors[0]))
                    self.assertIsNone(DYNAMIC_QUANT_V2.tile_footprint(resolved, 0, tensors[0], index=1))

    def test_indexer_matches_ascendc_head_and_tail_windows(self):
        for m in (1, 8, 23, 24, 25, 32, 69, 120, 256, 3840, 3841):
            with self.subTest(m=m):
                builder = self.make_builder()
                tensors = make_tensors((m, 128))
                op = builder.make_dynamic_quant_v2(*tensors)
                resolved = builder.tiling_table()[op]
                self.assertEqual(resolved.tilecnt, min(m, 24))
                rows, heads = divmod(m, resolved.tilecnt)
                start = 0
                for tile in range(resolved.tilecnt):
                    count = rows + int(tile < heads)
                    for tensor, role, index in zip(tensors, ("input", "output", "output", "output"), (0, 0, 1, 2)):
                        expected = (TileFootprint((start, 0), (count, 128)) if tensor.ndim == 2
                                    else TileFootprint((start,), (count,)))
                        self.assertEqual(builder._tile_footprint(op, tile, tensor, role=role, index=index), expected)
                    start += count
                self.assertEqual(start, m)

    def test_indexer_manual_windows_are_not_rebalanced(self):
        builder = self.make_builder()
        x, y, scale, offset = make_tensors((70, 128))
        op = builder.make_dynamic_quant_v2(x, y, scale, offset, TILE_ROWS=3)
        self.assertEqual(builder._tile_footprint(op, 23, x, role="input", index=0),
                         TileFootprint((69, 0), (1, 128)))

    def test_indexer_keeps_custom_search_space(self):
        builder = ModelBuilder(tiling_options=TilingOptions(prune=True), hardware=HardwareProfile.pinned("950"))
        self.addCleanup(builder.finalize)
        op = builder.make_dynamic_quant_v2(*make_tensors((128, 128)), configs=({"TILE_ROWS": 4},))
        self.assertEqual(builder.tiling_table()[op].tilecnt, 32)

    def test_variable_size_launch_payloads_keep_dynamic_quant_op_order(self):
        builder = self.make_builder()
        builder.make_dynamic_quant_v2(*make_tensors(), TILE_ROWS=4)
        lhs = torch.empty(77, dtype=torch.bfloat16)
        builder.make_add_1d(lhs, torch.empty_like(lhs), torch.empty_like(lhs), TILE_N=256)
        builder.make_dynamic_quant_v2(
            *make_tensors((3, 7)), is_symmetrical=True, TILE_ROWS=2,
        )
        # DynamicQuantV2's own ABI is three int32s; launch payloads are unpadded.
        self.assertEqual(builder._pack_tiling_data(), [
            struct.pack("<3i", 19, 513, 4),
            struct.pack("<2i", 77, 256),
            struct.pack("<3i", 3, 7, 2),
        ])

    def test_fp8_codegen_specializes_mode_and_fixed_io(self):
        self.assertEqual(DYNAMIC_QUANT_V2.policy_version, "v6")
        for mode in (False, True):
            with self.subTest(mode=mode):
                builder = self.make_builder()
                builder.make_dynamic_quant_v2(
                    *make_tensors(), is_symmetrical=mode, TILE_ROWS=4,
                )
                source = builder._code_generator.generate_code(builder._op_table)
                self.assertIn("from triton_dist.mega_kernel_ascend.kernels import *", source)
                self.assertIn(
                    "dynamic_quant_v2_compute(ios, args, tileid, tilecnt, "
                    "BLOCK_M=1, BLOCK_N=256, "
                    f"IS_SYMMETRICAL={mode})",
                    source,
                )
                self.assertNotIn("INPUT_DTYPE=", source)
                self.assertNotIn("HAS_SMOOTH=", source)
                self.assertNotIn("ASYMMETRIC=", source)


class DynamicQuantV2AutoHostTests(unittest.TestCase):
    def make_builder(self):
        builder = ModelBuilder(tiling_options=TilingOptions(prune=True), hardware=HardwareProfile.pinned("950"))
        self.addCleanup(builder.finalize)
        return builder

    def test_automatic_and_manual_controls(self):
        for mode in (False, True):
            for configs in (None, ({"TILE_ROWS": 4}, {"TILE_ROWS": 8})):
                with self.subTest(mode=mode, configs=configs):
                    builder = self.make_builder()
                    op = builder.make_dynamic_quant_v2(*make_tensors(), is_symmetrical=mode, configs=configs)
                    resolved = builder.tiling_table()[op]
                    decision = builder.tiling_report()[op]
                    self.assertEqual(decision.origin, "provisional")
                    self.assertGreater(decision.candidate_count, 1)
                    self.assertIsNone(decision.fallback_reason)
                    rows = resolved.tile_geometry["TILE_ROWS"]
                    if configs:
                        self.assertIn(rows, (4, 8))
                    self.assertEqual(struct.unpack("<3i", resolved.packed_args), (19, 513, rows))
                    self.assertEqual(resolved.tilecnt, (19 + rows - 1) // rows)
        builder = self.make_builder()
        op = builder.make_dynamic_quant_v2(
            *make_tensors(), tiling=TilingRequest(tile_geometry={"TILE_ROWS": 3}),
            tiling_options=TilingOptions(prune=False),
        )
        self.assertEqual(struct.unpack("<3i", builder.tiling_table()[op].packed_args), (19, 513, 3))
        self.assertEqual(builder.tiling_report()[op].origin, "builtin")

    def test_producer_and_all_three_output_consumers(self):
        # All operations are metadata-only; no FP8 add kernel is executed.
        for mode in (False, True):
            builder = self.make_builder()
            x, y, scale, offset = make_tensors((513, 7))
            producer = builder.make_add(torch.empty_like(x), torch.empty_like(x), x, TILE_ROWS=64)
            quant = builder.make_dynamic_quant_v2(x, y, scale, offset, is_symmetrical=mode, TILE_ROWS=128)
            y_consumer = builder.make_add(y, torch.empty_like(y), torch.empty_like(y), TILE_ROWS=100)
            scalar_consumers = [
                builder.make_add_1d(t, torch.empty_like(t), torch.empty_like(t), TILE_N=256)
                for t in (scale, offset)
            ]
            table = builder.tiling_table()
            node_ids = {
                pair: node_id for node_id, pair in enumerate(
                    (op, tile) for op, resolved in table.items() for tile in range(resolved.tilecnt))
            }
            edges = {(edge.src, edge.dst) for edge in builder._tile_edges(node_ids)}
            expected = set()
            for qt in range(table[quant].tilecnt):
                qstart, qend = qt * 128, min(513, (qt + 1) * 128)
                for op, rows, upstream in ((producer, 64, True), (y_consumer, 100, False),
                                           *((op, 256, False) for op in scalar_consumers)):
                    for tile in range(table[op].tilecnt):
                        if max(qstart, tile * rows) < min(qend, min(513, (tile + 1) * rows)):
                            source, dest = ((op, tile), (quant, qt)) if upstream else ((quant, qt), (op, tile))
                            expected.add((node_ids[source], node_ids[dest]))
            self.assertEqual(edges, expected)
            self.assertIsNone(builder.tile_dependency_gap())


class DynamicQuantV2ValidationTests(unittest.TestCase):
    make_builder = DynamicQuantV2BladeHostTests.make_builder

    def test_reject_y_overlapping_scale_or_offset(self):
        # Byte offsets exercise FP8/FP32 aliases, not just equal data pointers.
        cases = (
            ("same_bytes", 0, 4, 0),
            ("scalar_before_y", 1, 4, 0),
            ("scalar_after_y", 3, 4, 1),
            ("scalar_contains_y", 1, 1, 0),
            ("y_contains_scalar", 0, 8, 1),
        )
        for mode in (False, True):
            for automatic in (False, True):
                controls = ({"tiling_options": TilingOptions(prune=True)} if automatic
                            else {"TILE_ROWS": 1})
                for output_name, index in (("scale", 2), ("offset", 3)):
                    for name, y_start, n, scalar_index in cases:
                        with self.subTest(mode=mode, automatic=automatic, output=output_name, case=name):
                            storage = torch.empty(2, dtype=torch.float32)
                            tensors = list(make_tensors((1, n)))
                            tensors[1] = storage.view(torch.float8_e4m3fn)[y_start:y_start + n].reshape(1, n)
                            tensors[index] = storage[scalar_index:scalar_index + 1]
                            builder = self.make_builder()
                            with self.assertRaisesRegex(ValueError, f"y and {output_name} must not overlap"):
                                builder.make_dynamic_quant_v2(*tensors, is_symmetrical=mode, **controls)
                            self.assertEqual(len(builder._op_table), 0)
                            self.assertEqual(len(builder._graph._nodes), 0)

    def test_allow_disjoint_mixed_dtype_output_views(self):
        cases = (
            ("y_first", 0, 1, 2),
            ("y_between", 4, 0, 2),
            ("y_last", 8, 0, 1),
            ("separated", 4, 0, 3),
            ("unaligned_y", 1, 2, 3),
        )
        for mode in (False, True):
            for automatic in (False, True):
                controls = ({"tiling_options": TilingOptions(prune=True)} if automatic
                            else {"TILE_ROWS": 1})
                for name, y_start, scale_index, offset_index in cases:
                    with self.subTest(mode=mode, automatic=automatic, case=name):
                        storage = torch.empty(4, dtype=torch.float32)
                        x, _, _, _ = make_tensors((1, 4))
                        y = storage.view(torch.float8_e4m3fn)[y_start:y_start + 4].reshape(1, 4)
                        scale = storage[scale_index:scale_index + 1]
                        offset = storage[offset_index:offset_index + 1]
                        builder = self.make_builder()
                        op = builder.make_dynamic_quant_v2(x, y, scale, offset, is_symmetrical=mode, **controls)
                        outputs = builder._op_table[op].io_tensors[1]
                        for actual, expected in zip(outputs, (y, scale, offset)):
                            self.assertIs(actual, expected)

    def test_reject_overlapping_scale_and_offset(self):
        m = 4
        storage = torch.empty(m + 1, dtype=torch.float32)
        scale = storage[:m]
        cases = (
            ("same_tensor", scale, scale),
            ("same_region", scale, storage[:m]),
            ("offset_after_scale", scale, storage[1:]),
            ("offset_before_scale", storage[1:], scale),
        )
        for mode in (False, True):
            for automatic in (False, True):
                controls = ({"tiling_options": TilingOptions(prune=True)} if automatic
                            else {"TILE_ROWS": 2})
                for name, scale, offset in cases:
                    with self.subTest(mode=mode, automatic=automatic, case=name):
                        builder = self.make_builder()
                        x, y, _, _ = make_tensors((m, 7))
                        with self.assertRaisesRegex(ValueError, "scale and offset must not overlap"):
                            builder.make_dynamic_quant_v2(
                                x, y, scale, offset, is_symmetrical=mode, **controls,
                            )
                        self.assertEqual(len(builder._op_table), 0)
                        self.assertEqual(len(builder._graph._nodes), 0)

    def test_allow_disjoint_scale_and_offset_views(self):
        m = 4
        storage = torch.empty(2 * m + 1, dtype=torch.float32)
        cases = (
            ("adjacent", storage[:m], storage[m:2 * m]),
            ("separated", storage[:m], storage[m + 1:]),
            ("reverse_order", storage[m:2 * m], storage[:m]),
        )
        for mode in (False, True):
            for automatic in (False, True):
                controls = ({"tiling_options": TilingOptions(prune=True)} if automatic
                            else {"TILE_ROWS": 2})
                for name, scale, offset in cases:
                    with self.subTest(mode=mode, automatic=automatic, case=name):
                        builder = self.make_builder()
                        x, y, _, _ = make_tensors((m, 7))
                        op = builder.make_dynamic_quant_v2(
                            x, y, scale, offset, is_symmetrical=mode, **controls,
                        )
                        outputs = builder._op_table[op].io_tensors[1]
                        self.assertIs(outputs[1], scale)
                        self.assertIs(outputs[2], offset)

    def test_previous_policy_selection_is_rejected(self):
        builder = self.make_builder()
        spec = DYNAMIC_QUANT_V2
        record = SimpleNamespace(origin="plan", validation_key={
            "tiling_spec_key": spec.key,
            "policy_version": "v5",
            "packed_fields": spec.contract.packed_layout.fields,
        })
        with self.assertRaisesRegex(PlanError, "policy_version='v5'.*'v6'"):
            builder._decide_from_selection_source(
                "dynamic_quant_v2", spec, spec.contract, None,
                ("dynamic_quant_v2", 0), record, None,
            )

    def test_invalid_tensor_metadata(self):
        cases = []
        for index, dtype in ((0, torch.float16), (0, torch.float32), (1, torch.int8),
                             (1, torch.float8_e5m2), (2, torch.float16), (3, torch.bfloat16)):
            tensors = list(make_tensors())
            tensors[index] = tensors[index].to(dtype)
            cases.append(tensors)
        for shape in ((19,), (2, 3, 7), (0, 7), (3, 0)):
            cases.append(list(make_tensors(shape)))
        for index in (1, 2, 3):
            tensors = list(make_tensors())
            tensors[index] = tensors[index][:-1]
            cases.append(tensors)
        for index in range(4):
            tensors = list(make_tensors())
            shape = list(tensors[index].shape)
            shape[-1] *= 2
            tensors[index] = torch.empty(shape, dtype=tensors[index].dtype)[..., ::2]
            cases.append(tensors)
        tensors = list(make_tensors())
        tensors[3] = torch.empty(19, dtype=torch.float32, device="meta")
        cases.append(tensors)
        tensors = list(make_tensors())
        tensors[3] = None
        cases.append(tensors)
        for number, tensors in enumerate(cases):
            with self.subTest(case=number):
                builder = self.make_builder()
                with self.assertRaises((ValueError, TypeError)):
                    builder.make_dynamic_quant_v2(*tensors)
                self.assertEqual(len(builder._op_table), 0)

    def test_reject_modes_and_removed_keywords(self):
        builder = self.make_builder()
        tensors = make_tensors()
        for mode in (-1, 2, 0.0, 1.0, None, "sym", torch.tensor(True)):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "bool or integer"):
                builder.make_dynamic_quant_v2(*tensors, is_symmetrical=mode)
        for name in ("smooth_scales", "group_index", "dst_type", "smooth_scales2"):
            with self.subTest(keyword=name), self.assertRaises(TypeError):
                builder.make_dynamic_quant_v2(*tensors, **{name: None})
        with self.assertRaises(TypeError):
            builder.make_dynamic_quant_v2(*tensors[:3])
        for kwargs in ({"TILE_ROWS": 0}, {"TILE_ROWS": -1}, {"BLOCK_M": 2}, {"BLOCK_N": 128}):
            with self.subTest(tiling=kwargs), self.assertRaises(ValueError):
                builder.make_dynamic_quant_v2(*tensors, **kwargs)

    def test_low_level_count_attributes_and_device(self):
        x, y, scale, offset = make_tensors()
        for inputs, outputs, attrs in (
            ((x, x), (y, scale, offset), {}),
            ((x,), (y, scale), {}),
            ((x,), (y, scale, offset), {"smooth": True}),
            ((x,), (y, scale, offset), {"is_symmetrical": 2}),
        ):
            with self.assertRaises(ValueError):
                DYNAMIC_QUANT_V2._shape(SimpleNamespace(inputs=inputs, outputs=outputs, semantic_attrs=attrs))
        meta = tuple(torch.empty_like(t, device="meta") for t in (x, y, scale, offset))
        with self.assertRaisesRegex(ValueError, "CPU metadata or NPU"):
            DYNAMIC_QUANT_V2._shape(SimpleNamespace(inputs=meta[:1], outputs=meta[1:], semantic_attrs={}))
        huge = tuple(torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in (
            ((2**31, 1), torch.bfloat16), ((2**31, 1), torch.float8_e4m3fn),
            ((2**31,), torch.float32), ((2**31,), torch.float32),
        ))
        with self.assertRaisesRegex(ValueError, "positive int32"):
            DYNAMIC_QUANT_V2._shape(SimpleNamespace(inputs=huge[:1], outputs=huge[1:], semantic_attrs={}))


if __name__ == "__main__":
    unittest.main()
