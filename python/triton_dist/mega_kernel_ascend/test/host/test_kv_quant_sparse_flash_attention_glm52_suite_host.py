# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host/CPU unit tests for the GLM 5.2 kv_quant_sparse_flash_attention suite."""
from __future__ import annotations

from pathlib import Path
import unittest

import torch

from _file_import import load_module_from_path
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.model_args import (
    ModelArgsGLM5,
)

_suite = load_module_from_path(
    "kv_quant_sparse_flash_attention_glm52_suite",
    Path(__file__).resolve().parents[1] / "ops/test_kv_quant_sparse_flash_attention_glm52_suite.py",
)
GLM52_SCENARIOS = _suite.GLM52_SCENARIOS
Glm52SparseAttentionScenario = _suite.Glm52SparseAttentionScenario
allocate_layer_tensors = _suite.allocate_layer_tensors
build_backend_graph = _suite.build_backend_graph
build_cpu_case = _suite.build_cpu_case
evaluate_sparse_attention_precision = _suite.evaluate_sparse_attention_precision
golden_kv_quant_sparse_flash_attention = _suite.golden_kv_quant_sparse_flash_attention
parse_args = _suite.parse_args


class Glm52SparseAttentionSuiteHostTest(unittest.TestCase):
    def test_scenarios_match_glm52_defaults(self):
        args = ModelArgsGLM5()
        by_name = {sc.name: sc for sc in GLM52_SCENARIOS}
        self.assertIn("glm52_prefill_tp2_120", by_name)
        self.assertIn("glm52_32layer_tp2_120", by_name)
        self.assertIn("glm52_78layer_tp2_decode_b16", by_name)

        sc = by_name["glm52_32layer_tp2_120"]
        self.assertEqual(sc.layers, 32)
        self.assertEqual(sc.batch, 1)
        self.assertEqual(sc.q_seq, 120)
        self.assertEqual(sc.heads, 32)
        self.assertEqual(sc.kv_capacity, 4096)
        self.assertEqual(sc.sparse_count, args.index_topk)
        self.assertAlmostEqual(sc.scale_value, args.qk_head_dim ** -0.5)
        self.assertEqual(sc.query_dtype, "bfloat16")
        self.assertEqual(sc.key_dtype, "float8_e4m3fn")
        self.assertEqual(sc.layout_kv, "PA_BSND")
        self.assertEqual(sc.block_size, 128)
        self.assertEqual(sc.sparse_mode, 3)

        with self.assertRaises(ValueError):
            Glm52SparseAttentionScenario.from_model_args(name="bad", layers=0)
        with self.assertRaises(ValueError):
            Glm52SparseAttentionScenario.from_model_args(name="bad_mode", sparse_mode=1)

    def test_cpu_case_golden_and_triton_graph_registration(self):
        sc = Glm52SparseAttentionScenario.from_model_args(
            name="cpu_smoke",
            layers=1,
            batch=2,
            q_seq=3,
            tp_size=2,
            kv_capacity=128,
            sparse_count=64,
            actual_kv_override=(64, 2),
        )
        cpu = build_cpu_case(sc, seed=17)
        self.assertEqual(tuple(cpu["query"].shape), sc.query_shape)
        self.assertEqual(tuple(cpu["key_u8"].shape), sc.key_shape)
        self.assertEqual(tuple(cpu["sparse_indices"].shape), sc.sparse_shape)
        ref = golden_kv_quant_sparse_flash_attention(
            cpu["query"],
            cpu["packed_logical_u8"],
            cpu["sparse_indices"],
            cpu["actual_kv"],
            scale_value=sc.scale_value,
            sparse_mode=sc.sparse_mode,
            key_dtype=sc.key_dtype,
        )
        self.assertEqual(tuple(ref.shape), sc.output_shape)
        # Batch 1 has actual_kv=2, q_seq=3 -> query position 0 has empty causal range -> exact zeros.
        self.assertTrue(bool((ref[1, 0] == 0).all()))
        rep = evaluate_sparse_attention_precision(
            ref,
            ref,
            actual_kv=cpu["actual_kv"],
            sparse_count=sc.sparse_count,
            sparse_mode=sc.sparse_mode,
            q_seq=sc.q_seq,
            query_dtype=torch.bfloat16,
            guard_ok=True,
        )
        self.assertTrue(rep.passed)
        self.assertTrue(rep.empty_row_zero)

        _, layers_io = allocate_layer_tensors(sc, num_layers=1, backend="triton", device="cpu", seed=17)
        builder, op_ids = build_backend_graph(backend="triton", scenario=sc, layers_io=layers_io)
        try:
            self.assertEqual(len(op_ids), 1)
            self.assertEqual(builder._op_table[op_ids[0]].op_type, "kv_quant_sparse_flash_attention")
        finally:
            builder.finalize()

    def test_parse_args(self):
        ns = parse_args(["--case", "glm52_prefill_tp2_120", "--device-id", "1", "--backend", "both"])
        self.assertEqual(ns.case, "glm52_prefill_tp2_120")
        self.assertEqual(ns.device_id, 1)
        self.assertEqual(ns.backend, "both")


if __name__ == "__main__":
    unittest.main()
