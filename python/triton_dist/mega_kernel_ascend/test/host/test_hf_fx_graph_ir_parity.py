# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Run: TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_RT_VISIBLE_DEVICES= python3 -m unittest python/triton_dist/mega_kernel_ascend/test/host/test_hf_fx_graph_ir_parity.py -v
"""Host-side verification for HF FX -> StageGraphIR -> Passes -> BladeIREmitter parity."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

_HOST_DIR = str(Path(__file__).resolve().parent)
if _HOST_DIR not in sys.path:
    sys.path.insert(0, _HOST_DIR)

from _file_import import load_module_from_path

_RANDOM_CKPT_MOD = load_module_from_path(
    "hf_fx_test_glm5_2_random_checkpoint",
    Path(__file__).resolve().parents[1] / "models/glm5_2_random_checkpoint.py",
)

# Import glm5_2 package so the glm_moe_dsa HF adapter is auto-registered.
import triton_dist.mega_kernel_ascend.models_blade.models.glm5_2  # noqa: F401
from triton_dist.mega_kernel_ascend.models_blade import tensor_meta
from triton_dist.mega_kernel_ascend.models_blade.engine.visualize import tiling_report_json
from triton_dist.mega_kernel_ascend.models_blade.frontend import (
    CheckpointManifest,
    LeafModuleFXTracer,
    export_hf_stage_graph,
    get_hf_architecture,
)
from triton_dist.mega_kernel_ascend.models_blade.ir import (
    IR_EMBEDDING,
    IR_LINEAR,
    IR_PAGED_SPARSE_LATENT_ATTN,
    IR_RMS_NORM,
    IR_ROUTED_MOE,
    IR_SWIGLU_MLP,
    IR_VIEW,
    ExecutionSpec,
    IRVerificationError,
    IRVerifier,
    StageGraphIR,
)
from triton_dist.mega_kernel_ascend.models_blade.ir.ops import BLADE_MATMUL_LMHEAD
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.glm5_2_model import (
    ModelArgsGLM5,
    build_glm5_2_graph,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.hf_adapter import (
    _hf_config_from_model_args,
    build_glm5_2_hf_ir_graph,
)
from triton_dist.mega_kernel_ascend.models_blade.passes import (
    ParallelPartitionPass,
    ProviderSelectionPass,
    QuantSpecializationPass,
    run_pass_pipeline,
)


class HFFXGraphIRParityTests(unittest.TestCase):
    def test_leaf_module_fx_tracer_captures_real_hf_glm_moe_dsa_on_meta(self):
        from transformers import AutoModelForCausalLM

        args = ModelArgsGLM5(num_hidden_layers=4)
        cfg = _hf_config_from_model_args(args)
        adapter = get_hf_architecture("glm_moe_dsa")()
        prepared = adapter.prepare_config(cfg)

        with torch.device("meta"):
            meta_model = AutoModelForCausalLM.from_config(prepared)
        meta_model.eval()
        # Verify zero materialized storage on meta device.
        self.assertTrue(all(p.is_meta for p in meta_model.parameters()))

        tracer = LeafModuleFXTracer(adapter)
        fx_graph = tracer.trace(meta_model, concrete_args=adapter.trace_concrete_args(meta_model))
        call_modules = [node.target for node in fx_graph.nodes if node.op == "call_module"]

        self.assertIn("model.embed_tokens", call_modules)
        self.assertIn("model.norm", call_modules)
        self.assertIn("lm_head", call_modules)
        for lid in range(4):
            self.assertIn(f"model.layers.{lid}.input_layernorm", call_modules)
            self.assertIn(f"model.layers.{lid}.self_attn", call_modules)
            self.assertIn(f"model.layers.{lid}.post_attention_layernorm", call_modules)
            self.assertIn(f"model.layers.{lid}.mlp", call_modules)

        # Ensure export_hf_stage_graph preserves the real FX GraphModule and emits Tier-H ops.
        tier_h = export_hf_stage_graph(cfg, stage="prefill", num_tokens=8)
        self.assertEqual(tier_h.sharding_state, "unsharded")
        self.assertEqual(tier_h.quant_state, "logical_fp")
        self.assertIn("fx_graph_module", tier_h.metadata)
        self.assertEqual(set(tier_h.outputs.keys()), {"final_hidden", "logits"})

        tier_h_ops = [n.op for n in tier_h.nodes]
        self.assertEqual(tier_h_ops[0], IR_EMBEDDING)
        self.assertEqual(tier_h_ops[-1], IR_LINEAR)
        self.assertEqual(tier_h_ops.count(IR_PAGED_SPARSE_LATENT_ATTN), 4)
        self.assertEqual(tier_h_ops.count(IR_SWIGLU_MLP), 3)
        self.assertEqual(tier_h_ops.count(IR_ROUTED_MOE), 1)
        self.assertEqual(tier_h_ops.count(IR_RMS_NORM), 9)  # 4*2 layer norms + final norm

    def test_ir_verifier_enforces_ssa_views_and_state_invariants(self):
        # 1. Use-before-def SSA violation
        g = StageGraphIR(stage="decode", model_type="glm_moe_dsa")
        g.add_input("x", (1, 16), torch.bfloat16)
        g.add_tensor("undef", (1, 16), torch.bfloat16, role="activation")
        g.add_tensor("y", (1, 16), torch.bfloat16, role="activation")
        g.add_node(IR_RMS_NORM, ("undef",), ("y",))
        g.mark_output("out", "y")
        with self.assertRaises(IRVerificationError):
            IRVerifier.verify(g)

        # 2. Byte-conservation violation on ir.view
        g2 = StageGraphIR(stage="decode", model_type="glm_moe_dsa")
        g2.add_input("x", (1, 16), torch.uint8)
        g2.add_tensor("bad_view", (1, 16), torch.float32, role="view", view_source="x", view_kind="dtype_view")
        g2.add_node(IR_VIEW, ("x",), ("bad_view",))
        g2.mark_output("out", "bad_view")
        with self.assertRaises(IRVerificationError):
            IRVerifier.verify(g2)

        # 3. Illegal state: quantized_abi without rank_local
        g3 = StageGraphIR(
            stage="decode",
            model_type="glm_moe_dsa",
            sharding_state="unsharded",
            quant_state="quantized_abi",
        )
        with self.assertRaises(IRVerificationError):
            IRVerifier.verify(g3)

        # 4. Unlowered Tier-H op inside quantized_abi graph
        g4 = StageGraphIR(
            stage="decode",
            model_type="glm_moe_dsa",
            sharding_state="rank_local",
            quant_state="quantized_abi",
        )
        g4.add_input("x", (1, 16), torch.bfloat16)
        g4.add_tensor("y", (1, 16), torch.bfloat16, role="activation")
        g4.add_node(IR_RMS_NORM, ("x",), ("y",))
        g4.mark_output("out", "y")
        with self.assertRaises(IRVerificationError):
            IRVerifier.verify(g4)

    def test_pass_idempotency_and_provider_selection(self):
        cfg = _hf_config_from_model_args(ModelArgsGLM5(num_hidden_layers=4, tp_size=8))
        spec = ExecutionSpec(tp_size=8, tp_rank=0, op_backends={"*": "td"})
        tier_h = export_hf_stage_graph(cfg, stage="prefill", num_tokens=8, execution_spec=spec)

        part_pass = ParallelPartitionPass()
        part1 = part_pass.run(tier_h)
        self.assertEqual(part1.sharding_state, "rank_local")
        part2 = part_pass.run(part1)
        self.assertIs(part2, part1)

        quant_pass = QuantSpecializationPass()
        q1 = quant_pass.run(part1)
        self.assertEqual(q1.quant_state, "quantized_abi")
        q2 = quant_pass.run(q1)
        self.assertIs(q2, q1)

        sel1 = ProviderSelectionPass().run(q1)
        self.assertTrue(all(n.provider is not None for n in sel1.nodes))
        lm_nodes = [n for n in sel1.nodes if n.op == BLADE_MATMUL_LMHEAD]
        self.assertEqual(len(lm_nodes), 1)
        self.assertEqual(lm_nodes[0].provider, "td")

        # Full pipeline run twice is structurally identical.
        pipe2 = run_pass_pipeline(sel1)
        self.assertEqual([(n.op, n.provider, n.fusion_mode) for n in pipe2.nodes],
                         [(n.op, n.provider, n.fusion_mode) for n in sel1.nodes])
        self.assertEqual(pipe2.outputs, sel1.outputs)

    def test_checkpoint_manifest_zero_payload_scan_on_random_fixture(self):
        import safetensors

        cfg = _RANDOM_CKPT_MOD.configuration(None, layers=4, full_model=False)
        # Shrink dimensions for a fast, tiny host fixture (<2 MB on disk).
        cfg.update(
            vocab_size=256,
            pad_token_id=0,
            eos_token_id=[1],
            hidden_size=128,
            intermediate_size=128,
            moe_intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=4,
            q_lora_rank=64,
            kv_lora_rank=128,
            qk_nope_head_dim=32,
            qk_rope_head_dim=64,
            qk_head_dim=96,
            v_head_dim=32,
            index_n_heads=4,
            index_head_dim=64,
            index_topk=64,
            n_routed_experts=4,
            num_experts_per_tok=2,
            first_k_dense_replace=2,
            num_hidden_layers=4,
            num_nextn_predict_layers=1,
        )

        with tempfile.TemporaryDirectory(prefix="hf_manifest_test_") as tmpdir:
            ckpt_dir = _RANDOM_CKPT_MOD.generate(tmpdir, cfg, seed=7, share_layers=True)

            # Poison safetensors.safe_open to prove CheckpointManifest never opens/loads payloads.
            def _forbid_safe_open(*args, **kwargs):
                raise AssertionError("CheckpointManifest must not invoke safetensors.safe_open")

            with patch.object(safetensors, "safe_open", side_effect=_forbid_safe_open):
                manifest = CheckpointManifest.from_dir(ckpt_dir, layers_override=4)

            self.assertTrue(manifest.has_any_quantized_weights())
            self.assertTrue(manifest.has_tensor("model.embed_tokens.weight"))
            self.assertTrue(manifest.has_tensor("lm_head.weight"))
            self.assertEqual(manifest.infer_module_quant("model.layers.0.mlp"), "w8a8_mxfp8")
            self.assertEqual(manifest.infer_module_quant("model.layers.1.mlp"), "w8a8_mxfp8")
            self.assertEqual(
                manifest.infer_module_quant("model.layers.2.mlp.shared_experts"),
                "w8a8_mxfp8",
            )
            self.assertEqual(
                manifest.infer_module_quant("model.layers.2.mlp.experts"),
                "w4a8_mxfp",
            )
            # Also verify exporting directly from checkpoint directory whose config.json
            # carries only `architectures` (without `model_type`).
            tier_h = export_hf_stage_graph(ckpt_dir, stage="prefill", num_tokens=4, layers_override=4)
            self.assertEqual(tier_h.model_type, "glm_moe_dsa")
            self.assertEqual(len([n for n in tier_h.nodes if n.op == IR_PAGED_SPARSE_LATENT_ATTN]), 4)

    def test_checkpoint_manifest_zero_payload_scan_on_real_checkpoint_if_present(self):
        import safetensors

        real_dir = Path("/data/share/GLM-5.2-w4a4c8-mxfp4/layers5-nextn")
        if not real_dir.is_dir():
            self.skipTest("local real GLM-5.2 checkpoint not available")

        def _forbid_safe_open(*args, **kwargs):
            raise AssertionError("CheckpointManifest must not invoke safetensors.safe_open")

        with patch.object(safetensors, "safe_open", side_effect=_forbid_safe_open):
            manifest = CheckpointManifest.from_dir(real_dir, layers_override=4)

        self.assertTrue(manifest.has_any_quantized_weights())
        self.assertEqual(manifest.infer_module_quant("model.layers.0.mlp"), "w8a8_mxfp8")
        self.assertEqual(
            manifest.infer_module_quant("model.layers.3.mlp.shared_experts"),
            "w8a8_mxfp8",
        )
        self.assertEqual(
            manifest.infer_module_quant("model.layers.3.mlp.experts"),
            "w4a8_mxfp",
        )

    def _assert_byte_for_byte_parity(self, *, layers: int, tokens: int, tp_size: int, ep_size: int):
        args = ModelArgsGLM5(
            num_hidden_layers=layers,
            tp_size=tp_size,
            ep_size=ep_size,
        )
        stage = "decode" if tokens == 1 else "prefill"
        base_ptr = tensor_meta._NEXT_PTR

        with patch.object(tensor_meta, "_NEXT_PTR", base_ptr):
            ref_builder, ref_logits = build_glm5_2_graph(
                args, tokens=tokens, hardware="950", prune=True, run_attention=True,
            )
            self.addCleanup(ref_builder.finalize)
            ref_bytes = ref_builder.build_opgraph()

        with patch.object(tensor_meta, "_NEXT_PTR", base_ptr):
            tier_l, ir_builder, ir_outputs = build_glm5_2_hf_ir_graph(
                args, stage=stage, tokens=tokens, hardware="950", prune=True,
            )
            self.addCleanup(ir_builder.finalize)
            ir_bytes = ir_builder.build_opgraph()

        self.assertEqual(tier_l.sharding_state, "rank_local")
        self.assertEqual(tier_l.quant_state, "quantized_abi")
        self.assertEqual(ir_outputs["logits"].shape, ref_logits.shape)
        self.assertEqual(ir_outputs["logits"].dtype, ref_logits.dtype)

        # 1. Exact _op_table operator sequence parity
        ref_ops = [(op_id, task.op_type) for op_id, task in sorted(ref_builder._op_table.items())]
        ir_ops = [(op_id, task.op_type) for op_id, task in sorted(ir_builder._op_table.items())]
        self.assertGreater(len(ref_ops), 0)
        self.assertEqual(ir_ops, ref_ops)

        # 2. Exact tiling_report_json parity (packed_args, tilecnt, tile_geometry)
        ref_tiling = tiling_report_json(ref_builder)
        ir_tiling = tiling_report_json(ir_builder)
        self.assertEqual(ir_tiling["op_count"], ref_tiling["op_count"])
        self.assertEqual(len(ir_tiling["decisions"]), len(ref_tiling["decisions"]))
        for ir_dec, ref_dec in zip(ir_tiling["decisions"], ref_tiling["decisions"], strict=True):
            self.assertEqual(ir_dec["op_id"], ref_dec["op_id"])
            self.assertEqual(ir_dec["op_type"], ref_dec["op_type"])
            self.assertEqual(ir_dec["packed_args"], ref_dec["packed_args"])
            self.assertEqual(ir_dec["tilecnt"], ref_dec["tilecnt"])
            self.assertEqual(ir_dec["tile_geometry"], ref_dec["tile_geometry"])

        # 3. 100% byte-for-byte OpGraph serialization parity
        self.assertGreater(len(ref_bytes), 0)
        self.assertEqual(ir_bytes, ref_bytes)

        # 4. Exact semantic diagnostic boundary record set parity
        self.assertEqual(
            set(ir_builder.model_context.outputs.keys()),
            set(ref_builder.model_context.outputs.keys()),
        )

    def test_byte_parity_l4_t1_tp1_ep1(self):
        self._assert_byte_for_byte_parity(layers=4, tokens=1, tp_size=1, ep_size=1)

    def test_byte_parity_l4_t8_tp1_ep1(self):
        self._assert_byte_for_byte_parity(layers=4, tokens=8, tp_size=1, ep_size=1)

    def test_byte_parity_l4_t8_tp8_ep1(self):
        self._assert_byte_for_byte_parity(layers=4, tokens=8, tp_size=8, ep_size=1)

    def test_byte_parity_l4_t8_tp1_ep8(self):
        self._assert_byte_for_byte_parity(layers=4, tokens=8, tp_size=1, ep_size=8)


if __name__ == "__main__":
    unittest.main()
