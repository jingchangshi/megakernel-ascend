# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host/CPU unit tests for the GLM 5.2 (TP=2, 32L, 120T) matmul_rope suite."""
from __future__ import annotations

from pathlib import Path
import struct
import unittest

import torch
from triton import cdiv

from _file_import import load_module_from_path
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.model_args import (
    ModelArgsGLM5,
)

_suite = load_module_from_path(
    "matmul_rope_glm52_suite",
    Path(__file__).resolve().parents[1] / "ops/test_matmul_rope_glm52_suite.py",
)
Glm52MatmulRopeScenario = _suite.Glm52MatmulRopeScenario
allocate_layer_tensors = _suite.allocate_layer_tensors
build_backend_graph = _suite.build_backend_graph
evaluate_precision = _suite.evaluate_precision
parse_args = _suite.parse_args
reference_matmul_rope = _suite.reference_matmul_rope


def _naive_per_head_reference(x, weight, sin, cos, kc, kr):
    m, heads = x.shape[0], weight.shape[0]
    kn = weight.shape[2]
    out = torch.empty((m, heads, kn + kr), dtype=torch.bfloat16, device=x.device)
    stride = kc + kr
    for h in range(heads):
        base = h * stride
        qc = x[:, base:base + kc].to(torch.bfloat16).float()
        qr = x[:, base + kc:base + stride].to(torch.bfloat16).float()
        out[:, h, :kn] = torch.matmul(qc, weight[h].float()).to(torch.bfloat16)
        even = qr[:, 0::2]
        odd = qr[:, 1::2]
        out[:, h, kn::2] = (even * cos[:, :kr // 2].float() - odd * sin[:, :kr // 2].float()).to(torch.bfloat16)
        out[:, h, kn + 1::2] = (odd * cos[:, kr // 2:].float() + even * sin[:, kr // 2:].float()).to(torch.bfloat16)
    return out


class Glm52MatmulRopeSuiteHostTest(unittest.TestCase):
    def test_scenario_derives_exact_glm52_tp2_32layer_120token_dims(self):
        model_args = ModelArgsGLM5(num_hidden_layers=32, tp_size=2)
        scenario = Glm52MatmulRopeScenario.from_model_args(
            tp_size=2, layers=32, tokens=120, args=model_args,
        )
        self.assertEqual(scenario.num_heads, 32)
        self.assertEqual(scenario.matmul_k, 192)
        self.assertEqual(scenario.matmul_n, 512)
        self.assertEqual(scenario.rope_k, 64)
        self.assertEqual(scenario.x_shape, (120, 32 * (192 + 64)))
        self.assertEqual(scenario.weight_shape, (32, 192, 512))
        self.assertEqual(scenario.rope_coeff_shape, (120, 64))
        self.assertEqual(scenario.output_shape, (120, 32, 512 + 64))
        self.assertEqual(scenario.workspace_shape, (120, 32 * 192))

        with self.assertRaises(ValueError):
            Glm52MatmulRopeScenario.from_model_args(tp_size=3, layers=32, tokens=120)
        with self.assertRaises(ValueError):
            Glm52MatmulRopeScenario.from_model_args(tp_size=2, layers=0, tokens=120)

    def test_vectorized_reference_matches_per_head_and_bf16_boundary(self):
        torch.manual_seed(123)
        m, h, kc, kn, kr = 5, 4, 32, 64, 16
        x = torch.randn((m, h * (kc + kr)), dtype=torch.float32)
        w = torch.randn((h, kc, kn), dtype=torch.bfloat16)
        sin = torch.randn((m, kr), dtype=torch.bfloat16)
        cos = torch.randn((m, kr), dtype=torch.bfloat16)

        actual = reference_matmul_rope(x, w, sin, cos, matmul_k=kc, rope_k=kr)
        expected = _naive_per_head_reference(x, w, sin, cos, kc, kr)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

        # Exact BF16 rounding boundary check on RoPE inputs (257.0 -> 256.0).
        xb = torch.zeros((1, 2 * (kc + kr)), dtype=torch.float32)
        rot = xb.reshape(1, 2, kc + kr)[..., kc:]
        rot[..., 0::2] = 257.0
        rot[..., 1::2] = 256.0
        wb = torch.zeros((2, kc, kn), dtype=torch.bfloat16)
        sb = torch.ones((1, kr), dtype=torch.bfloat16)
        cb = torch.ones((1, kr), dtype=torch.bfloat16)
        yb = reference_matmul_rope(xb, wb, sb, cb, matmul_k=kc, rope_k=kr)
        self.assertTrue(bool((yb[..., kn::2] == 0).all()))
        self.assertTrue(bool((yb[..., kn + 1::2] == 512).all()))

    def test_precision_evaluator_accept_and_reject_pairs(self):
        expected = torch.zeros((4, 2, 16 + 8), dtype=torch.bfloat16)
        ok = evaluate_precision(expected.clone(), expected, matmul_n=16)
        self.assertTrue(ok.passed)
        self.assertEqual(ok.full.mismatch_count, 0)

        bad_matmul = expected.clone()
        bad_matmul[0, 0, 0] = 1.0
        rep_mm = evaluate_precision(bad_matmul, expected, matmul_n=16)
        self.assertFalse(rep_mm.passed)
        self.assertFalse(rep_mm.matmul.passed)
        self.assertTrue(rep_mm.rope.passed)

        bad_rope = expected.clone()
        bad_rope[0, 0, 16] = 1.0
        rep_rope = evaluate_precision(bad_rope, expected, matmul_n=16)
        self.assertFalse(rep_rope.passed)
        self.assertTrue(rep_rope.matmul.passed)
        self.assertFalse(rep_rope.rope.passed)

        bad_input = evaluate_precision(expected.clone(), expected, matmul_n=16, inputs_unchanged=False)
        self.assertFalse(bad_input.passed)

    def test_triton_graph_builder_single_and_multilayer_cpu(self):
        scenario = Glm52MatmulRopeScenario.from_model_args(tp_size=2, layers=4, tokens=120)
        layers_io, sin, cos = allocate_layer_tensors(scenario, num_layers=4, device="cpu", seed=7)
        builder, op_ids, workspaces = build_backend_graph(
            backend="triton",
            layers_io=layers_io,
            sin=sin,
            cos=cos,
        )
        try:
            self.assertEqual(len(op_ids), 4)
            self.assertEqual(workspaces, [])
            resolved0 = builder.tiling_table()[op_ids[0]]
            tile_m = resolved0.tile_geometry["TILE_M"]
            tile_heads = resolved0.tile_geometry["TILE_HEADS"]
            self.assertEqual(resolved0.tilecnt, cdiv(120, tile_m) * cdiv(32, tile_heads))
            unpacked = struct.unpack("<8i", resolved0.packed_args)
            self.assertEqual(unpacked[0], 120)
            self.assertEqual(unpacked[1], 32)
            self.assertEqual(unpacked[2], 512)
            self.assertEqual(unpacked[3], 192)
            self.assertEqual(unpacked[4], 64)
        finally:
            builder.finalize()

    def test_cli_parse_defaults_and_backend_selection(self):
        args = parse_args(["--backend", "triton", "--mode", "layers", "--device-id", "1"])
        self.assertEqual(args.backend, "triton")
        self.assertEqual(args.mode, "layers")
        self.assertEqual(args.tp_size, 2)
        self.assertEqual(args.layers, 32)
        self.assertEqual(args.tokens, 120)
        self.assertEqual(args.device_id, 1)


if __name__ == "__main__":
    unittest.main()
