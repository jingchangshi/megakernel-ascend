# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host unit tests for TileFootprints, MTP index_3d, bounds checks, per-shape replay, and quant parity."""
from __future__ import annotations

from dataclasses import replace
import inspect
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.model_args import (
    ForwardBatchInfo,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.modules.glm5_2_mtp import (
    Glm52MTPProposer,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.modules.glm5_2_mtp_graph import (
    Glm52MTPGraphRunner,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._footprints import (
    bounding_box,
    catlass_window,
    flat_window,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.types import TileFootprint
from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import tiling_specs


class TileFootprintUnitTests(unittest.TestCase):
    def test_from_flat_interval_and_contiguous_byte_interval(self):
        fp = TileFootprint.from_flat_interval((4, 8), 2, 6)
        self.assertEqual(fp, TileFootprint((0, 2), (1, 4)))
        tensor = torch.empty((4, 8), dtype=torch.bfloat16)
        self.assertEqual(fp.contiguous_byte_interval(tensor), (4, 12))

        span = TileFootprint.from_flat_interval((4, 8), 5, 19)
        self.assertEqual(span, TileFootprint((0, 0), (3, 8)))
        self.assertEqual(span.contiguous_byte_interval(tensor), (0, 48))

        empty = flat_window((4, 8), 5, 5)
        self.assertEqual(empty, TileFootprint((0, 0), (0, 0)))
        self.assertEqual(empty.contiguous_byte_interval(tensor), (0, 0))
        self.assertIsNone(fp.contiguous_byte_interval(tensor.T))

    def test_bounding_box_and_catlass_window(self):
        box = bounding_box(
            [TileFootprint((0, 0), (0, 0)), TileFootprint((2, 4), (2, 3)), TileFootprint((1, 6), (1, 4))],
            2,
        )
        self.assertEqual(box, TileFootprint((1, 4), (3, 6)))
        win = catlass_window(128, 256, 64, 128, 2, 0, 1)
        self.assertEqual(win.start_indices[0], 0)
        self.assertEqual(win.sizes[0], 1)

    def test_selected_ascendc_and_rmsnorm_footprints(self):
        specs = tiling_specs()
        # SwiGLU 2D splits rows per tile and ignores group_list input[1].
        swiglu_spec = specs["ascendc_swiglu_forward_2d.rows"]
        resolved_swiglu = SimpleNamespace(
            runtime=SimpleNamespace(args={"rowLen": 5, "TILE_ROWS": 2}),
            tilecnt=3,
        )
        self.assertEqual(
            swiglu_spec.tile_footprint(resolved_swiglu, 2, torch.empty((5, 64)), role="output", index=0),
            TileFootprint((4, 0), (1, 64)),
        )
        self.assertIsNone(
            swiglu_spec.tile_footprint(resolved_swiglu, 0, torch.empty((1,)), role="input", index=1)
        )

        # RMSNorm Triton primitive uses STRIDE/OFFSET/HEADS exact row slices.
        rms_spec = specs["rms_norm.rows"]
        resolved_rms = SimpleNamespace(
            runtime=SimpleNamespace(args={"M": 4, "N": 16, "TILE_ROWS": 2, "STRIDE": 64, "OFFSET": 0, "HEADS": 2}),
            tilecnt=2,
        )
        in_fp = rms_spec.tile_footprint(resolved_rms, 1, torch.empty((2, 64)), role="input", index=0)
        self.assertEqual(in_fp, TileFootprint((1, 0), (1, 32)))

        # Matmul MXFP8 slices [N/32, K/16, 16, 32] NZ weights accurately.
        mm_spec = specs["ascendc_matmul_mxfp8.rows"]
        resolved_mm = SimpleNamespace(
            runtime=SimpleNamespace(args={"M": 32, "N": 128, "K": 64, "TM": 16, "TN": 64}),
            tilecnt=4,
        )
        w_fp = mm_spec.tile_footprint(resolved_mm, 1, torch.empty((4, 4, 16, 32)), role="input", index=1)
        self.assertEqual(w_fp, TileFootprint((2, 0, 0, 0), (2, 4, 16, 32)))

    def test_columnmajor_m32_and_gating_topk_last_tile_footprints(self):
        specs = tiling_specs()
        # matmul_lmheadA5 (columnmajor) uses RowMajorBlockScheduler (no swizzle).
        # For M=32, N=64, TN=16 -> 2x4 grid; tile 3 is row-major (m=0, n=3 -> col=48).
        lm_spec = specs["ascendc_matmul_lmheadA5.rows"]
        resolved_lm = SimpleNamespace(
            runtime=SimpleNamespace(args={"M": 32, "N": 64, "K": 32, "TM": 16, "TN": 16}),
            tilecnt=8,
        )
        out_fp_3 = lm_spec.tile_footprint(resolved_lm, 3, torch.empty((32, 64)), role="output", index=0)
        self.assertEqual(out_fp_3, TileFootprint((0, 48), (16, 16)))
        out_fp_4 = lm_spec.tile_footprint(resolved_lm, 4, torch.empty((32, 64)), role="output", index=0)
        self.assertEqual(out_fp_4, TileFootprint((16, 0), (16, 16)))

        # matmulA5_fp8_transB uses bm=32 when TM=32 (M=32, 1 M-tile), bm=16 when TM=16.
        fp8_spec = specs["ascendc_matmulA5_fp8_transB.rows"]
        resolved_fp8_m32 = SimpleNamespace(
            runtime=SimpleNamespace(args={"M": 32, "N": 6144, "K": 8192, "TM": 32, "TN": 256}),
            tilecnt=24,
        )
        self.assertEqual(
            fp8_spec.tile_footprint(resolved_fp8_m32, 23, torch.empty((32, 6144)), role="output", index=0),
            TileFootprint((0, 5888), (32, 256)),
        )

        # moe_gating_topk uses lastCoreRowCount on final tile.
        topk_spec = specs["ascendc_moe_gating_topk.rows"]
        resolved_topk = SimpleNamespace(
            runtime=SimpleNamespace(
                args={"needCoreNum": 4, "rowCount": 10, "TILE_ROWS": 3, "lastCoreRowCount": 1}
            ),
            tilecnt=4,
        )
        last_fp = topk_spec.tile_footprint(resolved_topk, 3, torch.empty((10, 8)), role="output", index=0)
        self.assertEqual(last_fp, TileFootprint((9, 0), (1, 8)))

    def test_router_f32_bf16_uses_28_core_budget_and_gating_uses_aiv_count(self):
        from triton_dist.mega_kernel_ascend.models_blade.tiling import (
            HardwareProfile,
            TilingProblem,
            TilingSelection,
        )

        hw950 = HardwareProfile.pinned("950")
        specs = tiling_specs()
        router_spec = specs["ascendc_matmulA5_f32_bf16.rows"]
        problem = TilingProblem(
            op_type="ascendc_matmulA5_f32_bf16",
            inputs=(
                torch.empty((32, 6144), dtype=torch.bfloat16),
                torch.empty((256, 6144), dtype=torch.bfloat16),
            ),
            outputs=(torch.empty((32, 256), dtype=torch.float32),),
            semantic_attrs={},
            hardware=hw950,
            intended_block_dim=28,
        )
        resolved = router_spec.resolve(
            problem, TilingSelection({}, {}),
        )
        self.assertEqual(int(resolved.args["TN"]), 32)
        self.assertEqual(int(resolved.tilecnt), 16)

        topk_spec = specs["ascendc_moe_gating_topk.rows"]
        topk_prob = TilingProblem(
            op_type="ascendc_moe_gating_topk",
            inputs=(
                torch.empty((32, 256), dtype=torch.float32),
                torch.empty((256,), dtype=torch.float32),
                torch.empty((32, 256), dtype=torch.float32),
            ),
            outputs=(
                torch.empty((32, 8), dtype=torch.float32),
                torch.empty((32, 8), dtype=torch.int32),
                torch.empty((32, 256), dtype=torch.float32),
            ),
            semantic_attrs={"k": 8},
            hardware=hw950,
            intended_block_dim=56,
        )
        topk_resolved = topk_spec.resolve(
            topk_prob, TilingSelection({}, {}),
        )
        self.assertEqual(int(topk_resolved.tilecnt), 32)
        self.assertEqual(int(topk_resolved.args["TILE_ROWS"]), 1)

    def test_infer_mlp_quantization_merges_partial_layer_ids(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.weight_loader import (
            infer_mlp_quantization,
        )
        args = SimpleNamespace(
            num_hidden_layers=2,
            num_nextn_predict_layers=1,
            first_k_dense_replace=1,
            hidden_size=64,
            intermediate_size=128,
            n_shared_experts=1,
            moe_intermediate_size=32,
            tp_size=1,
            mlp_quantization_plan={"model.layers.0.mlp": "w8a8_mxfp8", "model.layers.1.mlp.shared_experts": "w8a8_mxfp8"},
        )
        weights = {
            "model.layers.2.mlp.shared_experts.gate_up_proj.weight": torch.zeros((64, 64), dtype=torch.float8_e4m3fn),
            "model.layers.2.mlp.shared_experts.down_proj.weight": torch.zeros((64, 32), dtype=torch.float8_e4m3fn),
        }
        plan = infer_mlp_quantization(weights, args, rank_local=True, layer_ids=[2])
        self.assertEqual(plan["model.layers.0.mlp"], "w8a8_mxfp8")
        self.assertEqual(plan["model.layers.1.mlp.shared_experts"], "w8a8_mxfp8")
        self.assertEqual(plan["model.layers.2.mlp.shared_experts"], "w8a8_mxfp8")


class MtpCorrectnessAndReplayTests(unittest.TestCase):
    def test_step0_topk_uses_make_index_3d(self):
        builder = SimpleNamespace(
            context=SimpleNamespace(workspace=lambda *_a: None),
            make_select_rows=Mock(side_effect=lambda x, idx: x[: idx.numel()]),
            make_index_rows=Mock(return_value=("next_pos", "sel_pos")),
            make_index_3d=Mock(return_value=("inc_topk", "sel_topk")),
            make_arg_max_v2=Mock(),
            make_scatter_update_scalar=Mock(),
        )
        # Verify shape preservation via make_index_3d: ShapeTensor-like dummy.
        sel_topk = torch.zeros((2, 1, 2048), dtype=torch.int32)
        builder.make_index_3d.return_value = (sel_topk, sel_topk)
        next_pos = torch.zeros((2, 1), dtype=torch.int32)
        builder.make_index_rows.return_value = (next_pos, next_pos)

        class _StepModel:
            index_share_for_mtp_iteration = True
            def __init__(self, b):
                self.builder = b
            def forward(self, info, pos, token_hidden, hidden, **_kw):
                del info, pos, hidden
                return token_hidden, token_hidden, torch.zeros((2, 2048), dtype=torch.int32)
            def compute_logits(self, sampled, step):
                del sampled, step
                return torch.zeros((2, 16), dtype=torch.float32)

        proposer = Glm52MTPProposer(
            _StepModel(builder), lambda ids: torch.zeros((ids.numel(), 4), dtype=torch.bfloat16)
        )
        with patch("triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.modules.glm5_2_mtp.retain_output"), \
             patch("triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.modules.glm5_2_mtp.tensor",
                   side_effect=lambda shape, dtype: torch.zeros(shape, dtype=dtype)):
            info = ForwardBatchInfo(num_tokens=2, num_blocks=1, index_rope_positions=torch.tensor([1, 2]))
            out = proposer(
                info,
                torch.tensor([1, 2], dtype=torch.int32),
                torch.tensor([1, 2], dtype=torch.int32),
                torch.zeros((2, 4), dtype=torch.bfloat16),
                torch.tensor([0, 1], dtype=torch.int64),
                num_spec_steps=2,
                next_batch_infos=[info],
                draft_token_ids_tensor=torch.zeros((2, 2), dtype=torch.int32),
                later_sample_indices=torch.tensor([0, 1], dtype=torch.int64),
            )
        builder.make_index_3d.assert_called_once()
        self.assertEqual(tuple(builder.make_index_3d.call_args.args[0].shape), (2, 1, 2048))
        self.assertEqual(tuple(out.first_topk_indices.shape), (2, 1, 2048))

    def test_draft_buffer_zero_init_bounds_check_and_per_shape_replay(self):
        rt = SimpleNamespace(
            context=SimpleNamespace(device=torch.device("cpu"), outputs={}),
            args=SimpleNamespace(tp_size=1),
            mtp_args=SimpleNamespace(num_nextn_predict_layers=1, vocab_size=1024),
        )
        captures = []

        def fake_builder():
            b = Mock(resolve=lambda value: value)
            b.run_pipeline = Mock()
            return b

        def fake_capture(builder, infos, ids, positions, hidden, sample, steps, **kwargs):
            del kwargs
            draft = torch.zeros((steps, sample.numel()), dtype=torch.int32)
            later = torch.arange(sample.numel(), dtype=torch.int64)
            captures.append((ids.numel(), draft, ids))
            result = SimpleNamespace(
                final_hidden_states=hidden.clone(),
                final_positions=positions.clone(),
                first_topk_indices=None,
                step_logits=None,
            )
            return object(), object(), result, draft, later

        rt._builder = fake_builder
        runner = Glm52MTPGraphRunner(runtime=rt)
        runner._capture = fake_capture

        def make_inputs(bs, kv_len=8, block_id=0):
            info = ForwardBatchInfo(
                batch_size=bs,
                num_tokens=bs,
                num_blocks=1,
                kv_seq_len=torch.full((bs,), kv_len, dtype=torch.int32),
                block_tables=torch.full((bs, 1), block_id, dtype=torch.int32),
                index_rope_positions=torch.arange(bs, dtype=torch.int32),
            )
            ids = torch.arange(bs, dtype=torch.int32)
            pos = torch.arange(bs, dtype=torch.int32)
            hidden = torch.ones((bs, 4), dtype=torch.bfloat16)
            sample = torch.arange(bs, dtype=torch.int64)
            return info, ids, pos, hidden, sample

        # Out-of-range token / block / kv_seq_len must fail before capture.
        bad_info, bad_ids, bad_pos, bad_h, bad_s = make_inputs(2)
        with self.assertRaisesRegex(ValueError, "MTP input_ids"):
            runner(bad_info, torch.tensor([0, 1024], dtype=torch.int32), bad_pos, bad_h, bad_s, 1)
        bad_blk_info, ids2, pos2, h2, s2 = make_inputs(2, block_id=1)
        with self.assertRaisesRegex(ValueError, "block_tables"):
            runner(bad_blk_info, ids2, pos2, h2, s2, 1)
        bad_kv_info, ids2, pos2, h2, s2 = make_inputs(2, kv_len=129)
        with self.assertRaisesRegex(ValueError, "kv_seq_len"):
            runner(bad_kv_info, ids2, pos2, h2, s2, 1)

        # 2 -> 4 -> 2 shape switch keeps distinct buffers alive and hits cache cleanly.
        i2_a, id2_a, p2_a, h2_a, s2_a = make_inputs(2)
        i4, id4, p4, h4, s4 = make_inputs(4)
        i2_b, id2_b, p2_b, h2_b, s2_b = make_inputs(2)
        id2_b = id2_b + 10
        out2_a = runner(i2_a, id2_a, p2_a, h2_a, s2_a, 1)
        _ = runner(i4, id4, p4, h4, s4, 1)
        out2_b = runner(i2_b, id2_b, p2_b, h2_b, s2_b, 1)
        self.assertIs(out2_a, out2_b)
        self.assertEqual([c[0] for c in captures], [2, 4])
        self.assertTrue(torch.equal(captures[0][1], torch.zeros((1, 2), dtype=torch.int32)))
        self.assertTrue(torch.equal(captures[0][2], id2_b))

        # Direct-bound storage drift triggers clean recapture rather than reading freed/resized storage.
        id2_a.resize_(4)
        _ = runner(i2_b, id2_b, p2_b, h2_b, s2_b, 1)
        self.assertEqual(len(captures), 3)

        cap_src = inspect.getsource(Glm52MTPGraphRunner._capture)
        self.assertIn("torch.zeros(", cap_src)
        self.assertNotIn("torch.empty(", cap_src)

    def test_tiling_ext_loader_validates_abi_version(self):
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc import _ext_loader

        mod = _ext_loader._load_module()
        self.assertEqual(getattr(mod, "_TD_TILING_ABI_VERSION", None), _ext_loader._EXPECTED_TILING_ABI_VERSION)
        with patch.dict(_ext_loader._module_cache, {}, clear=True), \
             patch("importlib.util.module_from_spec", return_value=SimpleNamespace()):
            with patch("importlib.util.spec_from_file_location") as spec_fn:
                spec_fn.return_value = SimpleNamespace(
                    loader=SimpleNamespace(exec_module=lambda _m: None)
                )
                with self.assertRaisesRegex(RuntimeError, "ABI version"):
                    _ext_loader._load_module()


class WholeExpertGateUpSwigluTilingTests(unittest.TestCase):
    @staticmethod
    def _gateup_tiling(ext, m_rows: int, half_n: int, k: int = 256, num_groups: int = 8):
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._ext_loader import make_ctx

        n2 = half_n * 2
        inputs = [
            torch.empty((m_rows, k), dtype=torch.float8_e4m3fn),
            torch.empty((num_groups, k // 32, n2 // 16, 16, 32), dtype=torch.uint8),
            torch.empty((num_groups,), dtype=torch.int64),
            torch.empty((m_rows, k // 64, 2), dtype=torch.uint8),
            torch.empty((num_groups, n2, k // 64, 2), dtype=torch.uint8),
            torch.empty((num_groups + 1,), dtype=torch.int32),
            torch.empty((num_groups,), dtype=torch.int64),
        ]
        outputs = [
            torch.empty((m_rows, n2), dtype=torch.bfloat16),
            torch.empty((m_rows, half_n), dtype=torch.float8_e4m3fn),
            torch.empty((m_rows, half_n // 64, 2), dtype=torch.uint8),
            torch.empty((m_rows, half_n), dtype=torch.bfloat16),
            torch.empty((num_groups,), dtype=torch.int64),
        ]
        ctx = make_ctx("tiled_grouped_matmul_gateup_swiglu_w4a8", inputs, outputs, attrs={})
        return ext.tiled_grouped_matmul_gateup_swiglu_w4a8_tiling(ctx)

    def test_whole_expert_alignment_and_ub_budget(self):
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._ext_loader import load_op_tiling_ext

        ext = load_op_tiling_ext("tiled_grouped_matmul_gateup_swiglu_w4a8")

        # Narrow aligned half_n in {64, 128} and full 16384 split cleanly within UB.
        for half_n in (64, 128, 256, 16384):
            td, _ = self._gateup_tiling(ext, m_rows=8, half_n=half_n)
            self.assertGreater(int(td.dFactor), 0)
            self.assertGreater(int(td.rowFactor), 0)
            ub_bytes = ext.gateup_swiglu_selected_ub_bytes(
                int(td.rowFactor), int(td.dFactor), int(td.outputOrigin),
            )
            self.assertLessEqual(ub_bytes, 253952, f"half_n={half_n} exceeded UB: {ub_bytes}")
            if half_n == 16384:
                self.assertLess(int(td.dFactor), int(td.splitD))

        # Unaligned half_n (not in {64, 128} and not multiple of 256) fails closed.
        with self.assertRaisesRegex(Exception, "safe MXFP8 UB alignment"):
            self._gateup_tiling(ext, m_rows=8, half_n=320)

        # Direct padded UB helper includes aligned OCP scratch and flags > 253952.
        self.assertGreater(ext.gateup_swiglu_selected_ub_bytes(1, 16384, 1), 253952)


if __name__ == "__main__":
    unittest.main()
