"""Host tests for operator-owned native tiling, standard TD exports and plan replay."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch
import triton
import triton.language as tl

from triton_dist.mega_kernel_ascend.kernels.moe_init_routing_v3 import _valid_count, _valid_sources

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import ShapeTensor
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingRequest
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc import load_op_tiling_ext


def has_op_tiling_ext(name):
    try:
        load_op_tiling_ext(name)
    except (RuntimeError, ImportError, OSError):
        return False
    return True


@triton.jit
def _routing_metadata_probe(metadata, output):
    count = tl.load(metadata)
    count = tl.where(_valid_count(count, 8), count, 0)
    lanes = tl.arange(0, 8)
    live = lanes < count
    valid = _valid_sources(tl.load(metadata + 1 + lanes), live, 8)
    tl.store(output, count)
    tl.store(output + 1 + lanes, (live & valid).to(tl.int32))


class NativeOperatorTests(unittest.TestCase):
    def builder(self, **kwargs):
        b = ModelBuilder(hardware=HardwareProfile.pinned("950"), **kwargs)
        self.addCleanup(b.finalize)
        return b

    def swiglu(self, b, t, **kwargs):
        return b.make_swiglu(ShapeTensor((t, 3072)), ShapeTensor((t, 1536)), **kwargs)

    @unittest.skipUnless(has_op_tiling_ext("swiglu_forward_2d"), "native tiler not installed")
    def test_swiglu_uses_native_rows_for_long_inputs(self):
        b = self.builder()
        for t in (1, 120, 2048, 4095, 4096, 4097, 8192):
            with self.subTest(rows=t):
                x = ShapeTensor((t, 3072))
                y = ShapeTensor((t, 1536))
                td = b.make_swiglu(x, y)
                ac = b.make_ascendc_swiglu_forward_2d(x, ShapeTensor((1,), torch.int32), y)
                actual, native = (b.tiling_table()[op] for op in (td, ac))
                self.assertEqual(b._op_table[td].op_type, "swiglu")
                self.assertEqual(actual.packed_args, native.packed_args)
                self.assertEqual(actual.tilecnt, native.tilecnt)
                self.assertEqual(actual.tilecnt, t)

    @unittest.skipUnless(has_op_tiling_ext("swiglu_forward_2d"), "native tiler not installed")
    def test_swiglu_replay_and_incompatible_plans(self):
        with TemporaryDirectory() as tmp:
            original = self.builder(autotune=False)
            self.swiglu(original, 16)
            path = Path(tmp) / "plan.json"
            original.export_tiling_plan(str(path))
            replay = self.builder(tiling_plan=str(path))
            self.swiglu(replay, 16)
            replay._finalize_plan()
            self.assertEqual(original._pack_tiling_data(), replay._pack_tiling_data())
            legacy = json.loads(path.read_text())
            legacy["entries"][0]["policy_version"] = "swiglu-mn-v3"
            legacy["entries"][0]["packed_fields"] = ["M", "N"]
            path.write_text(json.dumps(legacy))
            with self.assertRaises(ValueError):
                self.swiglu(self.builder(tiling_plan=str(path)), 16)
        for geometry in ({"TILE_ROWS": 2}, {"NUM_WORKERS": 2}):
            with self.subTest(pin=geometry), self.assertRaises(ValueError):
                self.swiglu(self.builder(), 16, tiling=TilingRequest(tile_geometry=geometry))

    @staticmethod
    def finalize_ports(t, h=6144, k=8, dtype=torch.bfloat16):
        return dict(
            expanded_x=ShapeTensor((t * k, h), dtype),
            expanded_src_to_dst_row=ShapeTensor((t * k,), torch.int32),
            out=ShapeTensor((t, h), dtype),
            skip1=ShapeTensor((t, h), dtype),
            scales=ShapeTensor((t, k), torch.float32),
            round_routed_before_skip=True,
        )

    @unittest.skipUnless(has_op_tiling_ext("moe_finalize_routing_v2"), "native tiler not installed")
    def test_finalize_decode_and_prefill_use_the_native_cut_h_plan(self):
        b = self.builder()
        for t, h in ((1, 6144), (8, 6144), (16, 6144), (27, 6144), (120, 7168)):
            with self.subTest(tokens=t, hidden=h):
                ports = self.finalize_ports(t, h)
                td = b.make_moe_finalize_routing_v2(**ports)
                empty = ShapeTensor((0, h))
                ac = b.make_ascendc_moe_finalize_routing_v2(
                    ports["expanded_x"],
                    ports["expanded_src_to_dst_row"],
                    ports["skip1"],
                    empty,
                    empty,
                    ports["scales"],
                    ShapeTensor((t, 8), torch.int32),
                    ShapeTensor((64 * 1024 * 1024,)),
                    ports["out"],
                    round_routed_before_skip=1,
                )
                resolved = b.tiling_table()[td]
                self.assertEqual(b._op_table[td].op_type, "moe_finalize_routing_v2")
                self.assertEqual(resolved.runtime.args["tilingKey"], 20033)
                self.assertEqual(len(resolved.packed_args), 29 * 8)
                self.assertEqual(resolved.packed_args, b.tiling_table()[ac].packed_args)
                self.assertEqual(resolved.tilecnt, b.tiling_table()[ac].tilecnt)
                width = max(resolved.runtime.args["normalH"], resolved.runtime.args["unnormalH"])
                self.assertEqual(resolved.inner_block["BLOCK_H"], 1 << (width - 1).bit_length())

    @unittest.skipUnless(has_op_tiling_ext("moe_finalize_routing_v2"), "native tiler not installed")
    def test_finalize_allocates_typed_compact_placeholders(self):
        from triton_dist.mega_triton_kernel.core.op_graph import DType, deserialize_opgraph, resolve_op_input_descs

        for policy in ("planned", "external"):
            with self.subTest(policy=policy):
                b = self.builder(memory_policy=policy, prune=True, tensor_allocator=ShapeTensor)
                ports = self.finalize_ports(8)
                ports.pop("skip1")
                idx = b.make_moe_finalize_routing_v2(**ports)
                task = b._op_table[idx]
                self.assertEqual(task.extra_params["skip1_null"], 1)
                self.assertIs(task.io_tensors[0][5], ports["scales"])
                graph = deserialize_opgraph(b.build_opgraph())
                desc = resolve_op_input_descs(graph, graph.ops[idx])
                self.assertEqual([(d.shape, d.dtype) for d in desc[2:]], [
                    ([1, 6144], DType.BF16), ([1, 6144], DType.BF16), ([1, 6144], DType.BF16),
                    ([8, 8], DType.F32), ([8, 1], DType.I32),
                ])
                self.assertTrue(b.build_tilegraph())

    @unittest.skipUnless(has_op_tiling_ext("moe_finalize_routing_v2"), "native tiler not installed")
    def test_finalize_uses_caller_placeholders_only_for_absent_ports(self):
        b = self.builder()
        ports = self.finalize_ports(8)
        ports.pop("skip1")
        placeholders = dict(skip1_placeholder=ShapeTensor((1, 6144)), skip2_placeholder=ShapeTensor((1, 6144)),
                            bias_placeholder=ShapeTensor((1, 6144)), scales_placeholder=ShapeTensor((8, 1), torch.float32),
                            expert_placeholder=ShapeTensor((8, 1), torch.int32))
        with patch.object(b, "_allocate_tensor", side_effect=AssertionError("unexpected allocation")):
            idx = b.make_moe_finalize_routing_v2(**ports, **placeholders)
        actual = b._op_table[idx].io_tensors[0]
        self.assertEqual(len(actual), 7)
        expected = [placeholders["skip1_placeholder"], placeholders["skip2_placeholder"],
                    placeholders["bias_placeholder"], ports["scales"], placeholders["expert_placeholder"]]
        for actual_port, expected_port in zip(actual[2:7], expected):
            self.assertIs(actual_port, expected_port)

    @unittest.skipUnless(has_op_tiling_ext("moe_finalize_routing_v2"), "native tiler not installed")
    def test_finalize_managed_inputs_use_compact_typed_null_ports(self):
        b = self.builder(memory_policy="planned")
        x = b.managed_input("x", shape=(64, 6144), dtype=torch.bfloat16, device="cpu")
        rows = b.managed_input("rows", shape=(64,), dtype=torch.int32, device="cpu")
        scales = b.managed_input("scales", shape=(8, 8), dtype=torch.float32, device="cpu")
        out = torch.empty(8, 6144, dtype=torch.bfloat16)
        i = b.make_moe_finalize_routing_v2(x, rows, out, scales=scales, round_routed_before_skip=True)
        inputs = b._op_table[i].io_tensors[0]
        self.assertEqual((inputs[2].shape, inputs[2].dtype), ((1, 6144), torch.bfloat16))
        self.assertEqual((inputs[6].shape, inputs[6].dtype), ((8, 1), torch.int32))
        self.assertTrue(b.prepare(plan_only=True))

    def test_finalize_rejects_unsupported_inputs_before_registering(self):
        b = self.builder()
        for name, ports in (
            ("FP32", self.finalize_ports(8, dtype=torch.float32)),
            ("Top-2", self.finalize_ports(8, k=2)),
            ("second skip", dict(self.finalize_ports(8), skip2=ShapeTensor((8, 6144)))),
            (
                "expert bias",
                dict(
                    self.finalize_ports(8),
                    bias=ShapeTensor((256, 6144)),
                    expert_for_source_row=ShapeTensor((8, 8), torch.int32),
                ),
            ),
            ("missing scales", dict(self.finalize_ports(8), scales=None)),
            ("BF16 scales", dict(self.finalize_ports(8), scales=ShapeTensor((8, 8)))),
            ("unrounded", dict(self.finalize_ports(8), round_routed_before_skip=False)),
            ("token-major", dict(self.finalize_ports(8), drop_pad_mode=2)),
            ("scale factor", dict(self.finalize_ports(8), moe_scale=1.0)),
        ):
            with self.subTest(name=name), self.assertRaises((ValueError, AssertionError)):
                b.make_moe_finalize_routing_v2(**ports)
        self.assertFalse(b._op_table)

    @unittest.skipUnless(has_op_tiling_ext("moe_finalize_routing_v2"), "native tiler not installed")
    def test_finalize_pins_and_plan_replay(self):
        with TemporaryDirectory() as tmp:
            ports = self.finalize_ports(8)
            b = self.builder(autotune=False)
            idx = b.make_moe_finalize_routing_v2(**ports)
            path = Path(tmp) / "plan.json"
            b.export_tiling_plan(str(path))
            replay = self.builder(tiling_plan=str(path))
            idx2 = replay.make_moe_finalize_routing_v2(**ports)
            replay._finalize_plan()
            self.assertEqual(b.tiling_table()[idx].packed_args, replay.tiling_table()[idx2].packed_args)
            legacy = json.loads(path.read_text())
            legacy["entries"][0]["policy_version"] = "v1"
            legacy["entries"][0]["packed_fields"] = [
                "M",
                "H",
                "K",
                "TILE_ROWS",
                "SKIP1_NULL",
                "SKIP2_NULL",
                "BIAS_NULL",
                "SCALES_NULL",
                "ROUND_ROUTED",
            ]
            path.write_text(json.dumps(legacy))
            with self.assertRaises(ValueError):
                self.builder(tiling_plan=str(path)).make_moe_finalize_routing_v2(**ports)
            for constraint in ({"BLOCK_M": 1}, {"BLOCK_H": 1}, {"TILE_ROWS": 100}):
                with self.subTest(pin=constraint), self.assertRaises(ValueError):
                    b.make_moe_finalize_routing_v2(**ports, **constraint)

    @unittest.skipUnless(has_op_tiling_ext("moe_finalize_routing_v2"), "native tiler not installed")
    def test_finalize_other_native_key_is_rejected_and_glm_supplies_an_absent_residual(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import (
            RuntimeProviderBuilder,
        )

        b = self.builder()
        with self.assertRaisesRegex((ValueError, RuntimeError), "20033|CutH"):
            b.make_moe_finalize_routing_v2(**self.finalize_ports(8, h=128))
        self.assertFalse(b._op_table)
        glm = RuntimeProviderBuilder(
            hardware=HardwareProfile.pinned("950"), op_backends={"moe_finalize_routing_v2": "td"}
        )
        self.addCleanup(glm.finalize)
        v = self.finalize_ports(1)
        y = glm.make_moe_finalize_routing_v2(
            v["expanded_x"], v["expanded_src_to_dst_row"], ShapeTensor((1, 8), torch.int32), v["scales"]
        )
        self.assertEqual(y.shape, (1, 6144))
        self.assertEqual(glm._op_table[0].op_type, "moe_finalize_routing_v2")
        residual = glm._op_table[0].io_tensors[0][2]
        self.assertEqual(glm._op_table[0].extra_params["skip1_null"], 1)
        self.assertEqual(residual.shape, (1, y.shape[1]))

    @unittest.skipUnless(has_op_tiling_ext("moe_gating_topk"), "native tiler not installed")
    def test_gating_native_schedule(self):
        for t in (8, 16, 120, 4096):
            with self.subTest(t=t):
                b = self.builder(prune=True)
                x = ShapeTensor((t, 256), torch.float32)
                bias = ShapeTensor((256,), torch.float32)
                w = ShapeTensor((t, 8), torch.float32)
                ids = ShapeTensor((t, 8), torch.int32)
                scores = ShapeTensor(x.shape, torch.float32)
                prepared = [ShapeTensor((t, 1, 256), torch.float32) for _ in range(2)]
                options = dict(k=8, bias=bias, out=scores, prepared=prepared, norm_type=1,
                               routed_scaling_factor=1.0, round_bf16_io=True)
                td = b.make_moe_gating_topk(x, w, ids, **options)
                ac = b.make_ascendc_moe_gating_topk(x, bias, ShapeTensor(x.shape, x.dtype),
                                                    w, ids, scores, k=8)
                actual, native = (b.tiling_table()[i] for i in (td, ac))
                self.assertEqual(len(actual.packed_args), 8)
                self.assertEqual(actual.tilecnt, native.tilecnt)
                self.assertEqual(actual.inner_block["NATIVE_ROWS"], native.runtime.args["TILE_ROWS"])
                self.assertEqual(actual.inner_block["NATIVE_TAIL"], native.runtime.args["lastCoreRowCount"])

    def test_routing_metadata_diagnostics_on_cpu(self):
        if os.environ.get("TRITON_INTERPRET") != "1":
            # JIT decorators choose the interpreter at import time.
            child = subprocess.run([sys.executable, __file__, f"NativeOperatorTests.{self._testMethodName}"],
                                   env={**os.environ, "TRITON_INTERPRET": "1"}, text=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
            self.assertEqual(child.returncode, 0, child.stdout)
            return
        from triton.runtime.errors import InterpreterError
        from triton.runtime.interpreter import interpreter_builder

        def run(count, routes):
            metadata = torch.tensor([count, *routes], dtype=torch.int32)
            output = torch.empty_like(metadata)
            _routing_metadata_probe[(1,)](metadata, output)
            return output.tolist()

        with patch.object(interpreter_builder, "options", replace(interpreter_builder.options, debug=True)):
            for count in (0, 2, 8):
                self.assertEqual(run(count, list(range(count)) + [-1] * (8 - count)),
                                 [count] + [1] * count + [0] * (8 - count))
            for count in (-1, 9):
                with self.assertRaisesRegex(InterpreterError, "invalid expertTotalCount"):
                    run(count, [0] * 8)
            for index in (-1, 8):
                with self.assertRaisesRegex(InterpreterError, "invalid sorted source"):
                    run(1, [index] + [0] * 7)

    def test_routing_native_extension_and_tiler_errors_propagate(self):
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops import moe_init_routing_v3 as routing

        t, h, k = 16, 6144, 8
        n = t * k
        ports = (ShapeTensor((t, h)), ShapeTensor((t, k), torch.int32), ShapeTensor((n,), torch.int32),
                 ShapeTensor((2 * n + 512,), torch.int32), ShapeTensor((n, h), torch.float8_e4m3fn),
                 ShapeTensor((n, h // 64, 2), torch.uint8))
        for error in (RuntimeError("missing entry"), ImportError("missing module"), OSError("missing dependency")):
            with self.subTest(error=type(error)), patch.object(routing, "load_op_tiling_ext", side_effect=error):
                b = self.builder(prune=True)
                with self.assertRaises(type(error)):
                    b.make_moe_init_routing_v3(*ports)
                self.assertFalse(b._op_table)
        ext = Mock()
        ext.moe_init_routing_v3_tiling.side_effect = RuntimeError("vendor calculation failed")
        with patch.object(routing, "load_op_tiling_ext", return_value=ext), patch.object(routing, "make_ctx"):
            b = self.builder()
            with self.assertRaisesRegex(RuntimeError, "vendor calculation failed"):
                b.make_moe_init_routing_v3(*ports)
            self.assertFalse(b._op_table)

    @unittest.skipUnless(has_op_tiling_ext("moe_init_routing_v3"), "native tiler not installed")
    def test_presorted_routing_specializes_directly_from_the_native_plan(self):
        for t, h in ((16, 6144), (120, 6144), (2048, 7168)):
            with self.subTest(t=t, h=h):
                b = self.builder()
                n = t * 8
                ports = [ShapeTensor((t, h)), ShapeTensor((t, 8), torch.int32),
                         ShapeTensor((n,), torch.int32), ShapeTensor((2 * n + 512,), torch.int32),
                         ShapeTensor((n, h), torch.float8_e4m3fn), ShapeTensor((n, h // 64, 2), torch.uint8)]
                td = b.make_moe_init_routing_v3(*ports)
                ac = b.make_ascendc_moe_init_routing_v3(*ports, num_experts=256)
                actual, native = (b.tiling_table()[i] for i in (td, ac))
                self.assertEqual(len(actual.packed_args), 12)
                self.assertEqual(actual.tilecnt, native.tilecnt)
                self.assertGreater(actual.inner_block["INDEX_BATCH"], 0)
                self.assertEqual(actual.inner_block["COLUMN_SPAN"], native.runtime.args["gor_perLoopCols"])
                self.assertEqual(actual.inner_block["LAST_COLUMN_SPAN"], native.runtime.args["gor_lastLoopCols"])


if __name__ == "__main__":
    unittest.main()
