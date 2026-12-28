# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Run: TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_RT_VISIBLE_DEVICES= python3 -m unittest python/triton_dist/mega_kernel_ascend/test/host/test_hf_fx_graph_ir_parity.py -v
"""Host-side verification for HF FX -> StageGraphIR -> Passes -> BladeIREmitter parity."""
from __future__ import annotations

from pathlib import Path
import json
import struct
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
from triton_dist.mega_kernel_ascend.models_blade.backend import BladeIREmitter
from triton_dist.mega_kernel_ascend.models_blade.engine.visualize import tiling_report_json
from triton_dist.mega_kernel_ascend.models_blade.frontend import (
    CheckpointFormatError,
    CheckpointManifest,
    LeafModuleFXTracer,
    UnsupportedCheckpointQuantError,
    WeightQuantInfo,
    export_hf_stage_graph,
    get_hf_architecture,
)
from triton_dist.mega_kernel_ascend.models_blade.ir import (
    IR_EMBEDDING,
    IR_LINEAR,
    IR_PAGED_SPARSE_LATENT_ATTN,
    IR_RESHAPE,
    IR_RMS_NORM,
    IR_ROUTED_MOE,
    IR_SWIGLU_MLP,
    IR_VIEW,
    SYM_ACTIVE_BLOCKS,
    SYM_CAPACITY_BLOCKS,
    SYM_TOKENS,
    ExecutionSpec,
    IRVerificationError,
    IRVerifier,
    StageGraphIR,
    align_up,
    sym_equal,
)
from triton_dist.mega_kernel_ascend.models_blade.ir.ops import (
    BLADE_ADD_RMS_NORM,
    BLADE_ALLREDUCE,
    BLADE_ALL_GATHER,
    BLADE_GATHER_V2,
    BLADE_GROUPED_MATMUL_FINALIZE_UB,
    BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_UB,
    BLADE_MATMUL_LMHEAD,
    BLADE_MATMUL_MXFP8_COLMAJOR,
    BLADE_MOE_GATING_TOPK,
    BLADE_RMS_NORM,
    BLADE_ROUTER_PROJECTION,
    BLADE_SWIGLU,
)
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
from triton_dist.mega_kernel_ascend.models_blade.providers import BladeGraphBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions
from triton_dist.mega_kernel_ascend.models_blade.weights import ShapeOnlyContext


def _write_header_only_safetensors(path: Path, specs: dict[str, tuple[str, list[int]]]) -> None:
    """Write a minimal valid safetensors file containing exact tensor header metadata."""
    header: dict[str, dict] = {}
    offset = 0
    for name, (dtype_str, shape) in specs.items():
        header[name] = {
            "dtype": dtype_str,
            "shape": shape,
            "data_offsets": [offset, offset],
        }
    raw = json.dumps(header).encode("utf-8")
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(raw)))
        stream.write(raw)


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

    def test_generic_quant_specialization_on_synthetic_virtual_architecture(self):
        """QuantSpecializationPass lowers generic Tier-H ops with zero model-specific code."""
        spec = ExecutionSpec(tp_size=2, tp_rank=0, op_backends={"*": "td"})
        g = StageGraphIR(
            stage="prefill",
            model_type="synthetic_virtual_arch_no_plugin",
            sharding_state="unsharded",
            quant_state="logical_fp",
            execution_spec=spec,
        )
        g.add_input("input_ids", (SYM_TOKENS,), torch.int32)
        g.add_tensor("h0", (SYM_TOKENS, 256), torch.bfloat16)
        g.add_node(
            IR_EMBEDDING,
            ("input_ids",),
            ("h0",),
            attrs={"prefix": "model.embed_tokens", "vocab_size": 512, "hidden_size": 256, "ctor_order": 0},
        )
        g.add_tensor("n0", (SYM_TOKENS, 256), torch.bfloat16)
        g.add_node(
            IR_RMS_NORM,
            ("h0",),
            ("n0",),
            attrs={"prefix": "model.layers.0.input_layernorm", "hidden_size": 256, "eps": 1e-5, "fused_residual": False, "ctor_order": 1},
        )
        g.add_tensor("m0", (SYM_TOKENS, 256), torch.bfloat16)
        g.add_node(
            IR_SWIGLU_MLP,
            ("n0",),
            ("m0",),
            attrs={"prefix": "model.layers.0.mlp", "layer_id": 0, "hidden_size": 256, "intermediate_size": 512, "ctor_order": 2},
        )
        g.add_tensor("n1", (SYM_TOKENS, 256), torch.bfloat16)
        g.add_tensor("r1", (SYM_TOKENS, 256), torch.bfloat16)
        g.add_node(
            IR_RMS_NORM,
            ("m0", "h0"),
            ("n1", "r1"),
            attrs={"prefix": "model.layers.1.input_layernorm", "hidden_size": 256, "eps": 1e-5, "fused_residual": True, "ctor_order": 3},
        )
        g.add_tensor("m1", (SYM_TOKENS, 256), torch.bfloat16)
        g.add_node(
            IR_ROUTED_MOE,
            ("n1",),
            ("m1",),
            attrs={
                "prefix": "model.layers.1.mlp",
                "layer_id": 1,
                "hidden_size": 256,
                "moe_intermediate_size": 256,
                "n_routed_experts": 16,
                "n_shared_experts": 1,
                "num_experts_per_tok": 2,
                "routed_scaling_factor": 1.0,
                "ctor_order": 4,
            },
        )
        g.add_tensor("final_h", (SYM_TOKENS, 256), torch.bfloat16)
        g.add_tensor("final_r", (SYM_TOKENS, 256), torch.bfloat16)
        g.add_node(
            IR_RMS_NORM,
            ("m1", "r1"),
            ("final_h", "final_r"),
            attrs={"prefix": "model.norm", "hidden_size": 256, "eps": 1e-5, "fused_residual": True, "ctor_order": 5},
        )
        g.add_tensor("logits", (SYM_TOKENS, 512), torch.bfloat16)
        g.add_node(
            IR_LINEAR,
            ("final_h",),
            ("logits",),
            attrs={"prefix": "lm_head", "in_features": 256, "out_features": 512, "parallel": "colwise_gather", "kind": "lm_head", "ctor_order": 6},
        )
        g.mark_output("final_hidden", "final_h")
        g.mark_output("logits", "logits")
        IRVerifier.verify(g)
        self.assertTrue(g.is_symbolic)

        lowered_sym = run_pass_pipeline(g)
        self.assertTrue(lowered_sym.is_symbolic)
        self.assertEqual(lowered_sym.sharding_state, "rank_local")
        self.assertEqual(lowered_sym.quant_state, "quantized_abi")

        concrete = lowered_sym.specialize_shapes({"num_tokens": 4})
        self.assertFalse(concrete.is_symbolic)
        ops = [n.op for n in concrete.nodes]
        for expected_op in (
            BLADE_GATHER_V2,
            BLADE_RMS_NORM,
            BLADE_ADD_RMS_NORM,
            BLADE_MATMUL_MXFP8_COLMAJOR,
            BLADE_SWIGLU,
            BLADE_ROUTER_PROJECTION,
            BLADE_MOE_GATING_TOPK,
            BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_UB,
            BLADE_GROUPED_MATMUL_FINALIZE_UB,
            BLADE_ALLREDUCE,
            BLADE_MATMUL_LMHEAD,
            BLADE_ALL_GATHER,
        ):
            self.assertIn(expected_op, ops)
        self.assertEqual(concrete.tensors[concrete.outputs["logits"]].shape, (4, 512))

    def test_symbolic_export_single_trace_and_specialize_byte_parity(self):
        # Verify symbolic algebra identities first.
        self.assertTrue(sym_equal((SYM_CAPACITY_BLOCKS * 128) * 128, SYM_CAPACITY_BLOCKS * 16384))
        self.assertTrue(sym_equal((SYM_CAPACITY_BLOCKS * 128) // 128, SYM_CAPACITY_BLOCKS))
        self.assertTrue(sym_equal(align_up(SYM_TOKENS * 8, 8), SYM_TOKENS * 8))

        args = ModelArgsGLM5(num_hidden_layers=4)
        cfg = _hf_config_from_model_args(args)
        spec = ExecutionSpec(tp_size=1, tp_rank=0, ep_size=1, ep_rank=0, hardware="950", prune=True)

        trace_calls = 0
        orig_trace = LeafModuleFXTracer.trace

        def _counting_trace(tracer_self, root, concrete_args=None):
            nonlocal trace_calls
            trace_calls += 1
            return orig_trace(tracer_self, root, concrete_args=concrete_args)

        with patch.object(LeafModuleFXTracer, "trace", _counting_trace):
            sym_tier_h = export_hf_stage_graph(cfg, stage="prefill", execution_spec=spec, symbolic=True)
            self.assertTrue(sym_tier_h.is_symbolic)
            sym_tier_l = run_pass_pipeline(sym_tier_h)
            self.assertTrue(sym_tier_l.is_symbolic)
            self.assertEqual(trace_calls, 1)

            # 1 & 2. Specialize single symbolic mother graph to T=1 and T=8 and verify byte-exact parity.
            for tokens in (1, 8):
                stage = "decode" if tokens == 1 else "prefill"
                base_ptr = tensor_meta._NEXT_PTR

                with patch.object(tensor_meta, "_NEXT_PTR", base_ptr):
                    ref_builder, _ = build_glm5_2_graph(
                        args, tokens=tokens, hardware="950", prune=True, run_attention=True,
                    )
                    self.addCleanup(ref_builder.finalize)
                    ref_bytes = ref_builder.build_opgraph()

                concrete_ir = sym_tier_l.specialize_shapes(
                    {"num_tokens": tokens, "active_blocks": 16, "capacity_blocks": 16},
                    stage=stage,
                    prune_unused_inputs=False,
                )
                self.assertFalse(concrete_ir.is_symbolic)
                with patch.object(tensor_meta, "_NEXT_PTR", base_ptr):
                    ctx = ShapeOnlyContext()
                    ir_builder = BladeGraphBuilder(
                        auto_declare=False,
                        hardware=HardwareProfile.pinned("950"),
                        tiling_options=TilingOptions(prune=True),
                        context=ctx,
                    )
                    self.addCleanup(ir_builder.finalize)
                    BladeIREmitter().emit(concrete_ir, ir_builder, ctx)
                    ir_bytes = ir_builder.build_opgraph()

                self.assertEqual(ir_bytes, ref_bytes)
                self.assertEqual(tiling_report_json(ir_builder), tiling_report_json(ref_builder))

            # 3. Specialize with decoupled active_blocks=1 vs capacity_blocks=32 and prune unused NextN ports.
            decoupled = sym_tier_l.specialize_shapes(
                {"num_tokens": 8, "active_blocks": 1, "capacity_blocks": 32},
                stage="prefill",
                prune_unused_inputs=True,
            )
            self.assertFalse(decoupled.is_symbolic)
            self.assertEqual(decoupled.tensors[decoupled.inputs["block_tables"]].shape, (1, 1))
            self.assertEqual(decoupled.tensors[decoupled.inputs["k_cache.0"]].shape, (32, 128, 1, 656))
            self.assertNotIn("k_cache.4", decoupled.inputs)
            idx_k_reshapes = [
                decoupled.tensors[n.outputs[0]].shape
                for n in decoupled.nodes
                if n.op == IR_RESHAPE and "idx_k_4d" in n.name
            ]
            self.assertEqual(len(idx_k_reshapes), 3)  # layers 0, 1, 2 (layer 3 shares topk)
            for shape in idx_k_reshapes:
                self.assertEqual(shape, (32, 128, 1, 128))
            # Zero additional FX traces across all 3 specializations!
            self.assertEqual(trace_calls, 1)

    def test_checkpoint_manifest_joint_weight_scale_formats_and_errors(self):
        with tempfile.TemporaryDirectory(prefix="manifest_joint_") as tmpdir:
            root = Path(tmpdir)
            (root / "config.json").write_text(json.dumps({"model_type": "synthetic"}), encoding="utf-8")
            _write_header_only_safetensors(
                root / "model.safetensors",
                {
                    # 1. Valid BF16
                    "m_bf16.weight": ("BF16", [64, 128]),
                    # 2. Valid Ascend MXFP8
                    "m_mxfp8.weight": ("F8_E4M3", [64, 128]),
                    "m_mxfp8.weight_scale": ("U8", [64, 4]),
                    # 3. Valid Ascend W4A8 (packed 2 FP4 per byte -> logical K=128, scale K/32=4)
                    "m_w4a8.weight": ("U8", [64, 64]),
                    "m_w4a8.weight_scale": ("U8", [64, 4]),
                    # 4. GPU Blockwise FP8 (F8_E4M3 + F32 [N/128, K/128] weight_scale_inv)
                    "m_gpu_fp8.weight": ("F8_E4M3", [256, 512]),
                    "m_gpu_fp8.weight_scale_inv": ("F32", [2, 4]),
                    # 5. Per-channel INT8 (I8 + F32 [N, 1])
                    "m_int8_pc.weight": ("I8", [256, 512]),
                    "m_int8_pc.weight_scale": ("F32", [256, 1]),
                    # 6. Corrupted FP8 & U8 missing companion scale
                    "m_bad_fp8_noscale.weight": ("F8_E4M3", [64, 128]),
                    "m_bad_u8_noscale.weight": ("U8", [64, 64]),
                    # 7. Ambiguous BF16 carrying stray scale
                    "m_bad_bf16_scale.weight": ("BF16", [64, 128]),
                    "m_bad_bf16_scale.weight_scale": ("F32", [64, 1]),
                },
            )
            manifest = CheckpointManifest.from_dir(root)

            bf16_info = manifest.inspect_weight_quant("m_bf16.weight")
            self.assertEqual(bf16_info, WeightQuantInfo("bf16", "BF16", None, None, None))

            mxfp8_info = manifest.inspect_weight_quant("m_mxfp8.weight")
            self.assertEqual(
                mxfp8_info,
                WeightQuantInfo("w8a8_mxfp8", "F8_E4M3", "m_mxfp8.weight_scale", "U8", (1, 32)),
            )

            w4_info = manifest.inspect_weight_quant("m_w4a8.weight")
            self.assertEqual(
                w4_info,
                WeightQuantInfo("w4a8_mxfp", "U8", "m_w4a8.weight_scale", "U8", (1, 32)),
            )

            gpu_fp8_info = manifest.inspect_weight_quant("m_gpu_fp8.weight")
            self.assertEqual(
                gpu_fp8_info,
                WeightQuantInfo(
                    "fp8_blockwise", "F8_E4M3", "m_gpu_fp8.weight_scale_inv", "F32", (128, 128),
                ),
            )

            int8_pc_info = manifest.inspect_weight_quant("m_int8_pc.weight")
            self.assertEqual(
                int8_pc_info,
                WeightQuantInfo(
                    "int8_per_channel", "I8", "m_int8_pc.weight_scale", "F32", (1, 512),
                ),
            )

            with self.assertRaises(CheckpointFormatError):
                manifest.inspect_weight_quant("m_bad_fp8_noscale.weight")
            with self.assertRaises(CheckpointFormatError):
                manifest.inspect_weight_quant("m_bad_u8_noscale.weight")
            with self.assertRaises(CheckpointFormatError):
                manifest.inspect_weight_quant("m_bad_bf16_scale.weight")

            # Verify QuantSpecializationPass rejects GPU fp8_blockwise and int8_per_channel cleanly.
            for bad_prefix, expected_substr in (
                ("m_gpu_fp8", "blockwise FP8"),
                ("m_int8_pc", "int8_per_channel"),
            ):
                g = StageGraphIR(
                    stage="decode",
                    model_type="synthetic_virtual_arch_no_plugin",
                    sharding_state="rank_local",
                    quant_state="logical_fp",
                )
                g.add_input("x", (1, 512), torch.bfloat16)
                g.add_tensor("y", (1, 256), torch.bfloat16)
                g.add_node(
                    IR_LINEAR,
                    ("x",),
                    ("y",),
                    attrs={"prefix": bad_prefix, "in_features": 512, "out_features": 256},
                )
                g.mark_output("out", "y")
                with self.assertRaises(UnsupportedCheckpointQuantError) as ctx_err:
                    QuantSpecializationPass(manifest=manifest).run(g)
                self.assertIn(expected_substr, str(ctx_err.exception))


if __name__ == "__main__":
    unittest.main()
