# EXEC: timeout --signal=KILL 120s %test_cmd -v
# CONDITION: ASCEND
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Standalone CPU tests; no Triton, Blade, ACLNN, or NPU hardware needed.

Includes 13 reference tests and 13 direct input/reporting/runner checks.

Run: python -u \
    python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_reference.py -v
"""

import struct
from contextlib import redirect_stdout
import io
import os
import sys
from types import ModuleType
import unittest
from unittest.mock import MagicMock, call, patch

# Keep the framework's default invocation CPU-only, even in an NPU environment.
with patch.dict(os.environ, {"TORCH_DEVICE_BACKEND_AUTOLOAD": "0"}):
    import torch

import test_dynamic_quant_v2_direct as direct_runner

from dynamic_quant_v2_reference import (
    SOURCE_EXAMPLE_SHAPES,
    SOURCE_PYTHON_TEST_SHAPE,
    dynamic_quant_v2_reference,
    source_example_input,
    source_python_test_input,
)


class DynamicQuantV2ReferenceTests(unittest.TestCase):
    def assert_exact(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_upstream_bf16_conversion_roundtrip(self):
        # Same samples as runSelfCheck() in the upstream C++ example. PyTorch
        # supplies the conversion here instead of upstream's manual encoder.
        values = torch.tensor(
            [0., 1., -1., 3.14, -2.5, 0.001, 65504.], dtype=torch.float32,
        )
        encoded = values.to(torch.bfloat16)
        self.assertEqual(encoded.view(torch.uint16).tolist(), [
            0x0000, 0x3F80, 0xBF80, 0x4049, 0xC020, 0x3A83, 0x4780,
        ])
        decoded = encoded.float()
        self.assert_exact(decoded, torch.tensor([
            0., 1., -1., 3.140625, -2.5, 0.00099945068359375, 65536.,
        ], dtype=torch.float32))
        error = (values - decoded).abs() / torch.maximum(torch.ones_like(values), values.abs())
        self.assertTrue((error <= 0.01).all().item())

    def test_upstream_fp8_conversion_roundtrip(self):
        # Preserve all upstream FP8 sanity samples, with independent exact
        # byte/decoded-value expectations as well as its round-trip bound.
        values = torch.tensor([
            0., 1., -1., 2.5, -2.5, 448., -448., 0.125, 0.001, 300., -300.,
        ], dtype=torch.float32)
        encoded = values.to(torch.float8_e4m3fn)
        self.assertEqual(encoded.view(torch.uint8).tolist(), [
            0x00, 0x38, 0xB8, 0x42, 0xC2, 0x7E, 0xFE, 0x20, 0x01, 0x79, 0xF9,
        ])
        decoded = encoded.float()
        self.assert_exact(decoded, torch.tensor([
            0., 1., -1., 2.5, -2.5, 448., -448., 0.125, 2**-9, 288., -288.,
        ], dtype=torch.float32))
        error = (values - decoded).abs() / torch.maximum(torch.ones_like(values), values.abs())
        self.assertTrue((error <= 0.25).all().item())

    def test_upstream_python_random_case(self):
        rng_state = torch.random.get_rng_state().clone()
        x = source_python_test_input()
        self.assert_exact(x, source_python_test_input())
        self.assert_exact(torch.random.get_rng_state(), rng_state)
        self.assertEqual(tuple(x.shape), SOURCE_PYTHON_TEST_SHAPE)
        self.assertEqual(x.dtype, torch.bfloat16)
        self.assertEqual(x.device.type, "cpu")
        self.assertTrue(x.is_contiguous())
        before = x.clone()
        for mode in (False, True):
            with self.subTest(mode=mode):
                y, scale, offset = dynamic_quant_v2_reference(x, mode)
                for tensor, dtype, shape in (
                    (y, torch.float8_e4m3fn, SOURCE_PYTHON_TEST_SHAPE),
                    (scale, torch.float32, SOURCE_PYTHON_TEST_SHAPE[:1]),
                    (offset, torch.float32, SOURCE_PYTHON_TEST_SHAPE[:1]),
                ):
                    self.assertEqual(tuple(tensor.shape), shape)
                    self.assertEqual(tensor.dtype, dtype)
                    self.assertEqual(tensor.device.type, "cpu")
                    self.assertTrue(torch.isfinite(tensor.float()).all().item())
                self.assertTrue((scale > 0).all().item())
                self.assertTrue((y.float().abs() <= 448).all().item())
                if mode:
                    self.assert_exact(offset, torch.zeros_like(offset))
        self.assert_exact(x, before)

    def test_hand_calculated_modes_and_default(self):
        x = torch.tensor([[-448, -224, 0, 224, 448], [0, 224, 448, 672, 896]], dtype=torch.bfloat16)
        y, scale, offset = dynamic_quant_v2_reference(x)
        self.assert_exact(y.view(torch.uint8), torch.tensor([[254, 246, 0, 118, 126]] * 2, dtype=torch.uint8))
        self.assert_exact(scale, torch.tensor([1., 1.]))
        self.assert_exact(offset, torch.tensor([0., -448.]))
        y, scale, offset = dynamic_quant_v2_reference(x, True)
        self.assert_exact(y.view(torch.uint8), torch.tensor([[254, 246, 0, 118, 126], [0, 110, 118, 122, 126]], dtype=torch.uint8))
        self.assert_exact(scale, torch.tensor([1., 2.]))
        self.assert_exact(offset, torch.zeros(2))

    def test_rounding_ties_subnormals_and_no_integer_rounding(self):
        # Extrema make scale exactly 1 and offset 0 in both modes. Hex bytes
        # are independently specified E4M3FN encodings, including ties to even.
        values = [-448, 448, 1.0625, 1.1875, -1.0625, -1.1875,
                  0.5, 2**-10, 3 * 2**-10, -2**-10, 416, 432]
        expected = [0xFE, 0x7E, 0x38, 0x3A, 0xB8, 0xBA,
                    0x30, 0x00, 0x02, 0x80, 0x7D, 0x7E]
        for mode in (False, True):
            with self.subTest(mode=mode):
                y, _, _ = dynamic_quant_v2_reference(torch.tensor([values], dtype=torch.bfloat16), mode)
                self.assertEqual(y.view(torch.uint8).tolist(), [expected])

    def test_values_on_both_sides_of_rounding_boundary(self):
        x = torch.tensor([[-448, 448, 1.0546875, 1.0703125]], dtype=torch.bfloat16)
        for mode in (False, True):
            y, _, _ = dynamic_quant_v2_reference(x, mode)
            self.assertEqual(y.view(torch.uint8).tolist(), [[254, 126, 56, 57]])

    def test_reported_asymmetric_midpoints(self):
        # Preserve the original BF16 inputs independently of sine generation.
        # The interior values normalize just above 400, exactly 336 (twice),
        # and exactly 84. These exercise FP32 division as well as FP8 RNE.
        x = torch.tensor([
            [-7.40625, 4.1875, 4.84375],
            [-3.625, 6.0, 7.375],
            [-6.875, 5.59375, 7.375],
            [-6.125, 1.890625, 7.375],
        ], dtype=torch.bfloat16)
        y, _, _ = dynamic_quant_v2_reference(x)
        self.assertEqual(y.view(torch.uint8)[:, 1].tolist(), [125, 122, 122, 106])

    def test_fp32_arithmetic_order(self):
        # Round scalar operations independently of the tensor expressions.
        def f32(value):
            return struct.unpack("f", struct.pack("f", value))[0]

        x = torch.tensor([[-3, 1, 10], [-7, -2, 4]], dtype=torch.bfloat16)
        for mode in (False, True):
            _, scale, offset = dynamic_quant_v2_reference(x, mode)
            expected_scale, expected_offset = [], []
            for low, high in ((-3., 10.), (-7., 4.)):
                if mode:
                    s = f32(max(abs(low), abs(high)) * f32(1 / 448))
                else:
                    s = f32(f32(high - low) * f32(1 / 896))
                expected_scale.append(s)
                expected_offset.append(0. if mode else f32(448. - f32(high / s)))
            self.assert_exact(scale, torch.tensor(expected_scale))
            self.assert_exact(offset, torch.tensor(expected_offset))

    def test_zero_and_constant_rows(self):
        x = torch.tensor([0., 7., -7., 2**30], dtype=torch.bfloat16)[:, None].expand(4, 5).contiguous()
        y, scale, offset = dynamic_quant_v2_reference(x)
        self.assert_exact(scale, torch.ones(4))
        self.assert_exact(offset, 448.0 - x[:, 0].float())
        self.assertTrue((y.view(torch.uint8) == 126).all().item())
        y, scale, offset = dynamic_quant_v2_reference(x, True)
        self.assertEqual(y.view(torch.uint8)[:, 0].tolist(), [0, 126, 254, 126])
        self.assert_exact(scale, torch.tensor([0., 7 / 448, 7 / 448, (2**30) / 448]))
        self.assert_exact(offset, torch.zeros(4))

    def test_symmetric_zero_scale_and_small_nonzero_rows(self):
        # Zero rows must report the mathematical scale without dividing by
        # it. Include signed zeros and a small row to catch epsilon clamping
        # or a fallback that changes legitimate nonzero scales.
        small = 7 * 2**-20
        x = torch.tensor([
            [0., 0., 0.],
            [-0., 0., -0.],
            [-small, 0., small],
            [-448., 0., 448.],
        ], dtype=torch.bfloat16)
        y, scale, offset = dynamic_quant_v2_reference(x, True)
        self.assert_exact(scale, torch.tensor([0., 0., 2**-26, 1.]))
        self.assert_exact(offset, torch.zeros(4))
        self.assertEqual(y.view(torch.uint8).tolist(), [
            [0x00, 0x00, 0x00],
            [0x80, 0x00, 0x80],
            [0xFE, 0x00, 0x7E],
            [0xFE, 0x00, 0x7E],
        ])
        self.assertTrue(torch.isfinite(y.float()).all().item())
        self.assert_exact(y.float() * scale[:, None], x.float())

    def test_source_examples_and_tail_shapes(self):
        for shape in SOURCE_EXAMPLE_SHAPES + ((1, 1), (3, 7), (19, 513), (2, 4097)):
            x = source_example_input(shape)
            before = x.clone()
            for mode in (False, True):
                with self.subTest(shape=shape, mode=mode):
                    y, scale, offset = dynamic_quant_v2_reference(x, mode)
                    for tensor, dtype, dims in ((y, torch.float8_e4m3fn, shape), (scale, torch.float32, (shape[0],)), (offset, torch.float32, (shape[0],))):
                        self.assertEqual(tensor.dtype, dtype)
                        self.assertEqual(tuple(tensor.shape), dims)
                        self.assertEqual(tensor.device.type, "cpu")
                        self.assertTrue(tensor.is_contiguous())
                        self.assertTrue(torch.isfinite(tensor.float()).all().item())
                    self.assertTrue((scale > 0).all().item())
                    self.assertTrue((y.float().abs() <= 448).all().item())
                    # Row processing must be independent of the other rows.
                    row = dynamic_quant_v2_reference(x[-1:].clone(), mode)
                    self.assert_exact(y[-1:].view(torch.uint8), row[0].view(torch.uint8))
                    self.assert_exact(scale[-1:], row[1])
                    self.assert_exact(offset[-1:], row[2])
            self.assert_exact(x, before)

    def test_mode_validation(self):
        x = source_example_input((2, 7))
        for integer, boolean in ((0, False), (1, True)):
            a = dynamic_quant_v2_reference(x, integer)
            b = dynamic_quant_v2_reference(x, boolean)
            self.assert_exact(a[0].view(torch.uint8), b[0].view(torch.uint8))
            self.assert_exact(a[1], b[1])
            self.assert_exact(a[2], b[2])
        for mode in (-1, 2, 0.0, 1.0, "sym", None, torch.tensor(True)):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "bool or integer"):
                dynamic_quant_v2_reference(x, mode)

    def test_invalid_inputs(self):
        with self.assertRaises(TypeError):
            dynamic_quant_v2_reference([[1]])
        for shape in ((2,), (1, 2, 3), (0, 3), (3, 0)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "positive 2-D"):
                dynamic_quant_v2_reference(torch.empty(shape, dtype=torch.bfloat16))
        for dtype in (torch.float16, torch.float32, torch.int8):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, "bfloat16"):
                dynamic_quant_v2_reference(torch.ones((2, 3), dtype=dtype))
        with self.assertRaisesRegex(ValueError, "contiguous"):
            dynamic_quant_v2_reference(torch.ones((2, 6), dtype=torch.bfloat16)[:, ::2])
        with self.assertRaisesRegex(ValueError, "CPU"):
            dynamic_quant_v2_reference(torch.empty((2, 3), device="meta", dtype=torch.bfloat16))
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                dynamic_quant_v2_reference(torch.tensor([[value]], dtype=torch.bfloat16))


class DynamicQuantV2DirectDiagnosticTests(unittest.TestCase):
    def test_row_subsets_preserve_original_bits_and_reference_outputs(self):
        original = source_example_input((69, 128))
        before = original.view(torch.uint8).clone()
        expected = dynamic_quant_v2_reference(original, False)
        for variant, start, stop in (("first56", 0, 56), ("last13", 56, 69)):
            with self.subTest(variant=variant):
                transformed = direct_runner.make_diagnostic_input(original, variant)
                self.assertEqual(tuple(transformed.shape), (stop - start, 128))
                self.assertEqual(transformed.dtype, torch.bfloat16)
                self.assertEqual(transformed.device.type, "cpu")
                self.assertTrue(transformed.is_contiguous())
                self.assertTrue(torch.equal(transformed.view(torch.uint8), original[start:stop].view(torch.uint8)))
                direct_runner.check_outputs(dynamic_quant_v2_reference(transformed, False),
                                            tuple(tensor[start:stop] for tensor in expected))
                if variant == "last13":
                    regenerated = source_example_input((13, 128))
                    self.assertFalse(torch.equal(transformed.view(torch.uint8), regenerated.view(torch.uint8)))
                transformed[0, 0] += 1.
                self.assertTrue(torch.equal(original.view(torch.uint8), before))

    def test_duplicated_columns_preserve_original_bits_extrema_and_reference(self):
        original = source_example_input((69, 128))
        before = original.view(torch.uint8).clone()
        transformed = direct_runner.make_diagnostic_input(original, "duplicate_columns")
        self.assertEqual(tuple(transformed.shape), (69, 256))
        self.assertEqual(transformed.dtype, torch.bfloat16)
        self.assertEqual(transformed.device.type, "cpu")
        self.assertTrue(transformed.is_contiguous())
        for half in (transformed[:, :128], transformed[:, 128:]):
            self.assertTrue(torch.equal(half.view(torch.uint8), before))
        for reduce in (torch.amin, torch.amax):
            self.assertTrue(torch.equal(reduce(transformed.float(), dim=1), reduce(original.float(), dim=1)))
        expected = dynamic_quant_v2_reference(original, False)
        duplicate_raw = torch.cat((expected[0].view(torch.uint8), expected[0].view(torch.uint8)), dim=1)
        direct_runner.check_outputs(dynamic_quant_v2_reference(transformed, False),
                                    (duplicate_raw.view(torch.float8_e4m3fn), *expected[1:]))
        transformed[0, 0] += 1.
        self.assertTrue(torch.equal(original.view(torch.uint8), before))
        self.assertTrue(torch.equal(transformed[:, 128:].view(torch.uint8), before))

    def test_112_rows_preserve_original_prefix_and_repeat_reference_outputs(self):
        original = source_example_input((69, 128))
        before = original.view(torch.uint8).clone()
        transformed = direct_runner.make_diagnostic_input(original, "rows112")
        self.assertEqual(tuple(transformed.shape), (112, 128))
        self.assertEqual(transformed.shape[0], 2 * 56)
        self.assertEqual(transformed.dtype, torch.bfloat16)
        self.assertEqual(transformed.device.type, "cpu")
        self.assertTrue(transformed.is_contiguous())
        self.assertTrue(torch.equal(transformed[:69].view(torch.uint8), before))
        self.assertTrue(torch.equal(transformed[69:].view(torch.uint8), before[:43]))
        for mode in (False, True):
            with self.subTest(mode=mode):
                expected = dynamic_quant_v2_reference(original, mode)
                repeated_raw = torch.cat((expected[0].view(torch.uint8), expected[0][:43].view(torch.uint8)))
                direct_runner.check_outputs(dynamic_quant_v2_reference(transformed, mode), (
                    repeated_raw.view(torch.float8_e4m3fn),
                    torch.cat((expected[1], expected[1][:43])),
                    torch.cat((expected[2], expected[2][:43])),
                ))
        transformed[69, 0] += 1.
        self.assertTrue(torch.equal(transformed[:69].view(torch.uint8), before))
        self.assertTrue(torch.equal(original.view(torch.uint8), before))

    def test_input_transformations_reject_wrong_source_shapes_and_unknown_variants(self):
        for shape in ((56, 128), (13, 128), (69, 256), (69, 127), (112, 128)):
            for variant in direct_runner.DIAGNOSTIC_INPUT_ROWS:
                with self.subTest(shape=shape, variant=variant), self.assertRaisesRegex(ValueError, "69x128"):
                    direct_runner.make_diagnostic_input(torch.zeros(shape, dtype=torch.bfloat16), variant)
        with self.assertRaisesRegex(ValueError, "unknown input variant"):
            direct_runner.make_diagnostic_input(source_example_input((69, 128)), "other")

    def test_report_rows_includes_every_matching_row_without_mutation(self):
        x = source_example_input((69, 128))
        expected = dynamic_quant_v2_reference(x, False)
        actual = tuple(tensor.clone() for tensor in expected)
        output = io.StringIO()
        with redirect_stdout(output), patch("builtins.print", wraps=print) as printing:
            bad = direct_runner.report_cpu_mismatches(x, actual, expected, include_matching_rows=True)
        text = output.getvalue()
        self.assertFalse(bad.any().item())
        self.assertIn("[DIAG] mismatches: y=0 scale=0 offset=0", text)
        self.assertIn("row values (actual/reference): all 69 rows", text)
        self.assertEqual(text.count("[DIAG] row="), 69)
        self.assertIn("[DIAG] row=68 y_mismatches=0 ", text)
        self.assertTrue(all(call.kwargs.get("flush") is True for call in printing.call_args_list))
        direct_runner.check_outputs(actual, expected)

    def test_passing_validation_reports_rows_only_when_requested(self):
        x = source_example_input((3, 7))
        expected = dynamic_quant_v2_reference(x, False)
        for report_rows in (False, True):
            output = io.StringIO()
            with self.subTest(report_rows=report_rows), redirect_stdout(output):
                direct_runner.validate_outputs(x, expected, expected,
                                               report_rows=report_rows)
            self.assertEqual(output.getvalue().count("[DIAG] row="), 3 if report_rows else 0)

    def test_failure_reports_cpu_values_and_preserves_exact_checks(self):
        x = source_example_input((3, 7))
        expected = dynamic_quant_v2_reference(x, False)
        actual = tuple(tensor.clone() for tensor in expected)
        actual[1][1] += 1.
        for report_rows in (False, True):
            output = io.StringIO()
            with self.subTest(report_rows=report_rows), redirect_stdout(output), \
                    self.assertRaises(AssertionError):
                direct_runner.validate_outputs(x, actual, expected, report_rows=report_rows)
            self.assertIn("[DIAG] scale mismatch rows: [1]", output.getvalue())
            self.assertIn("[DIAG] row=1 ", output.getvalue())
            self.assertNotIn("[PASS]", output.getvalue())

    def test_failure_reporting_preserves_original_assertion(self):
        failure = AssertionError("original exact check")
        x = source_example_input((3, 7))
        expected = dynamic_quant_v2_reference(x, False)
        with redirect_stdout(io.StringIO()), \
                patch.object(direct_runner, "check_outputs", side_effect=failure), \
                patch.object(direct_runner, "report_cpu_mismatches",
                             side_effect=RuntimeError("report unavailable")) as report, \
                self.assertRaises(AssertionError) as error:
            direct_runner.validate_outputs(x, expected, expected, report_rows=True)
        self.assertIs(error.exception, failure)
        report.assert_called_once_with(x, expected, expected, include_matching_rows=True)

    def test_mapping_option_applied_before_backend_loading_and_preserves_defaults(self):
        original_import = __import__
        for inherited in (None, "1", "true", "0", "false"):
            for disabled in (False, True):
                expected = "0" if disabled else inherited
                observed = []
                failure = RuntimeError("stop before device work")

                def import_backend(name, *args, **kwargs):
                    if name == "torch_npu":
                        observed.append(("torch_npu", os.environ.get("TRITON_ALL_BLOCKS_PARALLEL")))
                        return ModuleType(name)
                    return original_import(name, *args, **kwargs)

                def load_kernel():
                    observed.append(("kernel", os.environ.get("TRITON_ALL_BLOCKS_PARALLEL")))
                    raise failure

                output = io.StringIO()
                with self.subTest(inherited=inherited, disabled=disabled), \
                        patch.dict(os.environ, {"PYTHONPATH": "/vendor/python:/configured/python"}), \
                        patch.dict(sys.modules), \
                        patch("builtins.__import__", side_effect=import_backend), \
                        patch.object(direct_runner.tempfile, "mkdtemp", return_value="/tmp/dqv2-test-cache"), \
                        patch.object(direct_runner, "load_direct_kernel", side_effect=load_kernel), \
                        redirect_stdout(output):
                    if inherited is None:
                        os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
                    else:
                        os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = inherited
                    with self.assertRaises(RuntimeError) as error:
                        direct_runner._run_cases([], (False,), disable_auto_block_mapping=disabled)
                    self.assertIs(error.exception, failure)
                    self.assertEqual(observed, [("torch_npu", expected), ("kernel", expected)])
                    self.assertEqual(os.environ.get("TRITON_ALL_BLOCKS_PARALLEL"), expected)
                    self.assertEqual(os.environ["PYTHONPATH"], "/vendor/python:/configured/python")
                    self.assertEqual(os.environ["TRITON_CACHE_DIR"], "/tmp/dqv2-test-cache")
                value = expected if expected is not None else "<unset>"
                source = "test option" if disabled else "inherited environment"
                self.assertIn(f"[CONFIG] TRITON_ALL_BLOCKS_PARALLEL={value} source={source}",
                              output.getvalue())
                self.assertNotIn("[PASS]", output.getvalue())

    def test_runner_launches_selected_width_and_keeps_exact_checks_and_guards(self):
        # Simulate device transfers/launches on CPU; this tests runner plumbing,
        # not Triton compilation or NPU correctness.
        original = source_example_input((69, 128))
        inputs = [original] + [direct_runner.make_diagnostic_input(original, variant)
                               for variant in direct_runner.DIAGNOSTIC_INPUT_ROWS]
        tensor_to = torch.Tensor.to

        def cpu_transfer(tensor, *args, **kwargs):
            if args and args[0] == "npu":
                return tensor.clone()
            return tensor_to(tensor, *args, **kwargs)

        def simulate_kernel(x, y, scale, offset, **options):
            result = dynamic_quant_v2_reference(x, options["IS_SYMMETRICAL"])
            y.view(torch.uint8).copy_(result[0].view(torch.uint8))
            scale.copy_(result[1])
            offset.copy_(result[2])

        for block_n, x_cpu, disabled in ((width, x, setting) for width in (64, 128, 256)
                                         for x in inputs for setting in (False, True)):
            kernel = MagicMock()
            kernel.__getitem__.return_value.side_effect = simulate_kernel
            with self.subTest(block_n=block_n, shape=tuple(x_cpu.shape), disabled=disabled), \
                    patch.dict(os.environ, {"TRITON_ALL_BLOCKS_PARALLEL": "1"}), \
                    patch.dict(sys.modules, {"torch_npu": ModuleType("torch_npu")}), \
                    patch.object(torch.Tensor, "to", cpu_transfer), \
                    patch.object(torch, "npu", MagicMock(), create=True), \
                    patch.object(direct_runner.tempfile, "mkdtemp", return_value="/tmp/dqv2-test-cache"), \
                    patch.object(direct_runner, "load_direct_kernel", return_value=kernel), \
                    patch.object(direct_runner, "check_outputs", wraps=direct_runner.check_outputs) as checks, \
                    redirect_stdout(io.StringIO()):
                count = direct_runner._run_cases([(str(tuple(x_cpu.shape)), x_cpu)], (False, True), block_n=block_n,
                                                 report_rows=True,
                                                 disable_auto_block_mapping=disabled)
                self.assertEqual(os.environ["TRITON_ALL_BLOCKS_PARALLEL"], "0" if disabled else "1")
            self.assertEqual(count, 2)
            self.assertEqual(checks.call_count, 2)
            self.assertEqual(kernel.__getitem__.call_args_list, [call((x_cpu.shape[0],))] * 2)
            launches = kernel.__getitem__.return_value.call_args_list
            self.assertEqual([call.kwargs for call in launches], [
                dict(N=x_cpu.shape[1], BLOCK_N=block_n, IS_SYMMETRICAL=mode, enable_fp_fusion=False)
                for mode in (False, True)
            ])

    def test_cpu_report_lists_original_rows_and_values_without_mutation(self):
        x = torch.tensor([[-1., 0., 1.], [2., 3., 4.], [5., 6., 7.]], dtype=torch.bfloat16)
        expected = dynamic_quant_v2_reference(x, False)
        raw = expected[0].view(torch.uint8).clone()
        raw[1, 0] = int(raw[1, 0]) ^ 1
        scale, offset = expected[1].clone(), expected[2].clone()
        scale[0] += 1.
        offset[2] -= 2.
        actual = (raw.view(torch.float8_e4m3fn), scale, offset)
        before = [tensor.clone() for tensor in (x, raw, scale, offset, *expected[1:])]
        output = io.StringIO()
        with redirect_stdout(output):
            bad = direct_runner.report_cpu_mismatches(x, actual, expected)
        text = output.getvalue()
        self.assertEqual(bad.nonzero().tolist(), [[1, 0]])
        self.assertIn("[DIAG] mismatches: y=1 scale=1 offset=1", text)
        self.assertIn("[DIAG] y mismatch rows: [1]", text)
        self.assertIn("[DIAG] scale mismatch rows: [0]", text)
        self.assertIn("[DIAG] offset mismatch rows: [2]", text)
        self.assertIn("row=0 y_mismatches=0 input_min=-1 input_max=1", text)
        self.assertIn(
            f"scale(actual/reference)={scale[0].item():.9g}/{expected[1][0].item():.9g}", text,
        )
        self.assertIn(
            f"offset(actual/reference)={offset[2].item():.9g}/{expected[2][2].item():.9g}", text,
        )
        self.assertIn(
            f"output(1,0) bytes(actual/reference)=0x{int(raw[1, 0]):02x}/"
            f"0x{int(expected[0].view(torch.uint8)[1, 0]):02x}", text,
        )
        for tensor, original in zip((x, raw, scale, offset, *expected[1:]), before):
            self.assertTrue(torch.equal(tensor, original))

    def test_cpu_report_is_bounded_for_many_mismatching_rows(self):
        x = torch.zeros((70, 2), dtype=torch.bfloat16)
        expected = dynamic_quant_v2_reference(x, False)
        actual = (
            torch.full(x.shape, 0x55, dtype=torch.uint8).view(torch.float8_e4m3fn),
            torch.full((70,), -12345., dtype=torch.float32),
            torch.full((70,), -12345., dtype=torch.float32),
        )
        output = io.StringIO()
        with redirect_stdout(output):
            direct_runner.report_cpu_mismatches(x, actual, expected)
        text = output.getvalue()
        self.assertIn("[DIAG] mismatches: y=140 scale=70 offset=70", text)
        self.assertIn(f"[DIAG] y mismatch rows: {list(range(32))} ... (70 total)", text)
        self.assertIn("first 16 of 70 mismatching rows", text)
        self.assertEqual(text.count("[DIAG] row="), 16)
        self.assertNotIn("[DIAG] row=16 ", text)
        self.assertEqual(text.count("[DIAG] output("), 3)

    def test_cpu_report_handles_nan_and_initialization_values(self):
        x = torch.zeros((2, 2), dtype=torch.bfloat16)
        expected = dynamic_quant_v2_reference(x, False)
        actual = (
            torch.full(x.shape, 0x55, dtype=torch.uint8).view(torch.float8_e4m3fn),
            torch.tensor([float("nan"), -12345.], dtype=torch.float32),
            torch.full((2,), -12345., dtype=torch.float32),
        )
        output = io.StringIO()
        with redirect_stdout(output):
            direct_runner.report_cpu_mismatches(x, actual, expected)
        text = output.getvalue()
        self.assertIn("[DIAG] mismatches: y=4 scale=2 offset=2", text)
        self.assertIn("scale(actual/reference)=nan/1", text)
        self.assertIn("scale(actual/reference)=-12345/1", text)
        self.assertIn("offset(actual/reference)=-12345/448", text)
        self.assertIn("bytes(actual/reference)=0x55/0x7e", text)


if __name__ == "__main__":
    unittest.main()
