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

    def test_dynamic_quant_v2_runtime_adapter_uses_asymmetric_default(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import (
            RuntimeProviderBuilder,
        )

        builder = RuntimeProviderBuilder(
            tensor_allocator=None,
            op_backends={"dynamic_quant_v2": "td"},
        )
        self.addCleanup(builder.finalize)
        with patch(
            "triton_dist.mega_kernel_ascend.models_blade.model_builder.ModelBuilder.make_dynamic_quant_v2",
            return_value=0,
        ) as td_dq:
            x = torch.empty((2, 16), dtype=torch.bfloat16)
            builder.make_dynamic_quant_v2(x)
        td_dq.assert_called_once()
        self.assertIs(td_dq.call_args.kwargs["is_symmetrical"], False)


if __name__ == "__main__":
    unittest.main()
