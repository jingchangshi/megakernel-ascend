# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host unit tests for MoE GateUp+SwiGLU paired N-tile workdomain contracts."""
from __future__ import annotations

import struct
import unittest
from unittest.mock import Mock, patch

import torch

from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import (
    ReferenceModelBuilder,
    ShapeTensor,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.moe import (
    Glm52MoEExpert,
    MoeInitRouting,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import (
    RuntimeModelBuilder,
    RuntimePlan,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import (
    RuntimeProviderBuilder,
)
from triton_dist.mega_kernel_ascend.models_blade.tile_optimizer import VIRTUAL_OP_ID
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions


class MoeGateupNTilesTests(unittest.TestCase):
    def test_runtime_plan_validation_and_cache_key(self):
        default_plan = RuntimePlan()
        self.assertEqual(default_plan.moe_gateup_work_domain, "whole_expert")
        self.assertIsNone(default_plan.moe_gateup_block_n)

        cb_default_plan = RuntimePlan(callback="libdefault_callback.so")
        self.assertEqual(cb_default_plan.moe_gateup_work_domain, "expert_n_tiles")
        self.assertEqual(cb_default_plan.moe_down_work_domain, "expert_n_tiles")
        cb_whole_override = RuntimePlan(
            callback="libdefault_callback.so",
            moe_gateup_work_domain="whole_expert",
        )
        self.assertEqual(cb_whole_override.moe_gateup_work_domain, "whole_expert")
        self.assertNotEqual(cb_default_plan.cache_key(), cb_whole_override.cache_key())

        gu_default = RuntimePlan(
            callback="libdefault_callback.so",
            moe_gateup_work_domain="expert_n_tiles",
        )
        gu_256 = RuntimePlan(
            callback="libdefault_callback.so",
            moe_gateup_work_domain="expert_n_tiles",
            moe_gateup_block_n=256,
        )
        gu_128 = RuntimePlan(
            callback="libdefault_callback.so",
            moe_gateup_work_domain="expert_n_tiles",
            moe_gateup_block_n=128,
        )
        paired = RuntimePlan(
            callback="libdefault_callback.so",
            moe_down_work_domain="expert_n_tiles",
            moe_down_block_n=256,
            moe_gateup_work_domain="expert_n_tiles",
            moe_gateup_block_n=256,
        )
        self.assertNotEqual(default_plan.cache_key(), gu_default.cache_key())
        self.assertNotEqual(gu_default.cache_key(), gu_256.cache_key())
        self.assertNotEqual(gu_256.cache_key(), gu_128.cache_key())
        self.assertNotEqual(gu_256.cache_key(), paired.cache_key())

        with self.assertRaises(ValueError):
            RuntimePlan(moe_gateup_work_domain="invalid")
        with self.assertRaises(ValueError):
            RuntimePlan(moe_gateup_work_domain="whole_expert", moe_gateup_block_n=256)
        for bad_bn in (0, -64, 64, 96, 160, True, "256"):
            with self.assertRaises((TypeError, ValueError)):
                RuntimePlan(moe_gateup_work_domain="expert_n_tiles", moe_gateup_block_n=bad_bn)
        with self.assertRaises(ValueError):
            RuntimePlan(moe_gateup_work_domain="expert_n_tiles").for_graph(has_moe=True)
        with self.assertRaises(ValueError):
            RuntimePlan(
                callback="libskip_inactive_callback.so",
                moe_gateup_work_domain="expert_n_tiles",
            ).for_graph(has_moe=True)

    def test_dispatch_workers_and_tiling_contract(self):
        for hw, intended, expected in (
            (HardwareProfile.pinned("950"), None, 28),
            (HardwareProfile.pinned("950"), 16, 16),
            (HardwareProfile.pinned("950"), 56, 28),
            (HardwareProfile.pinned("910B"), None, 24),
        ):
            builder = ReferenceModelBuilder(
                hardware=hw,
                intended_block_dim=intended,
                tiling_options=TilingOptions(prune=False),
                moe_gateup_work_domain="expert_n_tiles",
                moe_gateup_block_n=128,
            )
            self.addCleanup(builder.finalize)
            x = ShapeTensor((8, 6144), torch.float8_e4m3fn)
            w = ShapeTensor((8, 96, 128, 16, 32), torch.uint8)
            ends = ShapeTensor((8,), torch.int64)
            xs = ShapeTensor((8, 96, 2), torch.uint8)
            ws = ShapeTensor((8, 2048, 96, 2), torch.uint8)
            act = ShapeTensor((9,), torch.int32)
            dep = ShapeTensor((8,), torch.int64)
            builder.make_grouped_matmul_gateup_swiglu_quant(
                x, w, ends, xs, ws, act, dep, token_count=1,
            )
            self.assertEqual(int(builder._tiling[0].tilecnt), expected)
            self.assertEqual(int(builder._tiling[0].runtime.args["dispatchWorkers"]), expected)
            self.assertEqual(int(builder._tiling[0].runtime.args["blockN"]), 128)
            self.assertEqual(int(builder._tiling[0].runtime.args["expertTileCount"]), expected)
            self.assertEqual(len(builder._tiling[0].packed_args), 256)
            self.assertEqual(
                struct.unpack("<7Q", builder._tiling[0].packed_args[:56]),
                (8, 2048, 6144, 8, expected, 128, 1),
            )

    def test_hardware_aware_default_gateup_block_n(self):
        hw = HardwareProfile.pinned("950")
        for inter_dim, expected_bn in ((1024, 128), (2048, 256)):
            builder = ReferenceModelBuilder(
                hardware=hw,
                tiling_options=TilingOptions(prune=False),
                moe_gateup_work_domain="expert_n_tiles",
            )
            self.addCleanup(builder.finalize)
            n_gu = 2 * inter_dim
            x = ShapeTensor((8, 6144), torch.float8_e4m3fn)
            w = ShapeTensor((256, 96, n_gu // 16, 16, 32), torch.uint8)
            ends = ShapeTensor((256,), torch.int64)
            xs = ShapeTensor((8, 96, 2), torch.uint8)
            ws = ShapeTensor((256, n_gu, 96, 2), torch.uint8)
            act = ShapeTensor((257,), torch.int32)
            dep = ShapeTensor((256,), torch.int64)
            builder.make_grouped_matmul_gateup_swiglu_quant(
                x, w, ends, xs, ws, act, dep, token_count=1,
            )
            self.assertEqual(int(builder._tiling[0].runtime.args["blockN"]), expected_bn)
            self.assertEqual(builder._moe_gateup_selected_domains[-1]["block_n"], expected_bn)

    def test_routed_gateup_t1_vs_prefill(self):
        hw = HardwareProfile.pinned("950")
        for token_count, expected_op in (
            (1, "ascendc_grouped_matmul_gateup_swiglu_n_tiles"),
            (2, "ascendc_grouped_matmul_gateup_swiglu_n_tiles"),
            (4, "ascendc_grouped_matmul_gateup_swiglu_n_tiles"),
            (8, "ascendc_grouped_matmul_gateup_swiglu_n_tiles"),
            (32, "ascendc_grouped_matmul_gateup_swiglu_n_tiles"),
            (120, "ascendc_grouped_matmul_gateup_swiglu_n_tiles"),
            (513, "ascendc_grouped_matmul_gateup_swiglu"),
        ):
            builder = ReferenceModelBuilder(
                hardware=hw,
                tiling_options=TilingOptions(prune=False),
                moe_gateup_work_domain="expert_n_tiles",
                moe_gateup_block_n=256,
            )
            self.addCleanup(builder.finalize)
            args = Mock(
                n_routed_experts=256,
                hidden_size=6144,
                moe_intermediate_size=1024,
                tp_size=1,
                ep_size=1,
                ep_rank=0,
                num_experts_per_tok=8,
                routed_scaling_factor=1.0,
                scoring_func="sigmoid",
                norm_topk_prob=True,
            )
            expert = Glm52MoEExpert(builder, args, prefix="layer0.mlp")
            x = ShapeTensor((token_count, 6144), torch.bfloat16)
            topk = ShapeTensor((token_count, 8), torch.float32)
            ids = ShapeTensor((token_count, 8), torch.int32)
            expert(x, topk, ids)

            op_types = [builder._op_types[idx] for idx in sorted(builder._op_types)]
            self.assertIn(expected_op, op_types)
            if token_count <= 512:
                self.assertNotIn("ascendc_grouped_matmul_gateup_swiglu", op_types)
            self.assertEqual(
                builder._moe_gateup_selected_domains[-1]["domain"],
                "expert_n_tiles" if token_count <= 512 else "whole_expert",
            )

    def test_strict_unsupported_and_td_rejection(self):
        hw = HardwareProfile.pinned("950")
        builder = ReferenceModelBuilder(
            hardware=hw,
            tiling_options=TilingOptions(prune=False),
            moe_gateup_work_domain="expert_n_tiles",
        )
        self.addCleanup(builder.finalize)
        w = ShapeTensor((256, 96, 128, 16, 32), torch.uint8)
        ends = ShapeTensor((256,), torch.int64)
        ws = ShapeTensor((256, 2048, 96, 2), torch.uint8)
        act = ShapeTensor((257,), torch.int32)
        dep = ShapeTensor((256,), torch.int64)

        with self.assertRaises(ValueError):
            builder.make_grouped_matmul_gateup_swiglu_quant(
                ShapeTensor((64, 6144), torch.float8_e4m3fn), w, ends,
                ShapeTensor((64, 96, 2), torch.uint8), ws, act, dep,
                token_count=0, strict=True,
            )
        with self.assertRaises(ValueError):
            builder.make_grouped_matmul_gateup_swiglu_quant(
                ShapeTensor((4097, 6144), torch.float8_e4m3fn), w, ends,
                ShapeTensor((4097, 96, 2), torch.uint8), ws, act, dep,
                token_count=1, strict=True,
            )
        for bad_bn in (64, 160, 16384):
            with self.assertRaises(ValueError):
                builder.make_grouped_matmul_gateup_swiglu_quant(
                    ShapeTensor((8, 6144), torch.float8_e4m3fn), w, ends,
                    ShapeTensor((8, 96, 2), torch.uint8), ws, act, dep,
                    token_count=1, block_n=bad_bn, strict=True,
                )

        # Fail closed when single-row UB footprint exceeds ubSize even with valid block_n multiple (16384).
        w_big = ShapeTensor((256, 96, 2048, 16, 32), torch.uint8)
        ws_big = ShapeTensor((256, 32768, 96, 2), torch.uint8)
        ok_big, reason_big = builder._supports_gateup_expert_n_tiles(
            ShapeTensor((8, 6144), torch.float8_e4m3fn), w_big,
            ShapeTensor((8, 96, 2), torch.uint8), ws_big, 16384,
        )
        self.assertFalse(ok_big)
        self.assertIn("invalid_block_n", reason_big)

        # N-tiles SwiGLU MXFP8 quantizer fails closed on half_n=320 for all block_n values.
        w_320 = ShapeTensor((256, 96, 40, 16, 32), torch.uint8)
        ws_320 = ShapeTensor((256, 640, 96, 2), torch.uint8)
        for unaligned_bn in (128, 256, 512):
            with self.assertRaises(ValueError):
                builder.make_grouped_matmul_gateup_swiglu_quant(
                    ShapeTensor((960, 6144), torch.float8_e4m3fn), w_320, ends,
                    ShapeTensor((960, 96, 2), torch.uint8), ws_320, act, dep,
                    token_count=120, block_n=unaligned_bn, strict=True,
                )
            ok_320, reason_320 = builder._supports_gateup_expert_n_tiles(
                ShapeTensor((960, 6144), torch.float8_e4m3fn), w_320,
                ShapeTensor((960, 96, 2), torch.uint8), ws_320, unaligned_bn,
            )
            self.assertFalse(ok_320)
            self.assertIn("unaligned_shape", reason_320)

        # Valid whole_expert fallback: half_n=128 with block_n=256 falls back with even rowFactor.
        w_128 = ShapeTensor((256, 96, 16, 16, 32), torch.uint8)
        ws_128 = ShapeTensor((256, 256, 96, 2), torch.uint8)
        with self.assertRaises(ValueError):
            builder.make_grouped_matmul_gateup_swiglu_quant(
                ShapeTensor((960, 6144), torch.float8_e4m3fn), w_128, ends,
                ShapeTensor((960, 96, 2), torch.uint8), ws_128, act, dep,
                token_count=120, block_n=256, strict=True,
            )
        builder.make_grouped_matmul_gateup_swiglu_quant(
            ShapeTensor((960, 6144), torch.float8_e4m3fn), w_128, ends,
            ShapeTensor((960, 96, 2), torch.uint8), ws_128, act, dep,
            token_count=120, block_n=256, strict=False,
        )
        self.assertEqual(builder._moe_gateup_selected_domains[-1]["domain"], "whole_expert")
        self.assertIn("unaligned_shape", builder._moe_gateup_selected_domains[-1]["reason"])
        last_td = builder._tiling[max(builder._tiling)].runtime.args
        self.assertGreater(int(last_td["rowFactor"]), 0)
        self.assertGreater(int(last_td["dFactor"]), 0)

        td_builder = RuntimeProviderBuilder(
            tiling_options=TilingOptions(prune=False),
            op_backends={"grouped_matmul_gateup_swiglu_quant": "td"},
            moe_gateup_work_domain="expert_n_tiles",
        )
        self.addCleanup(td_builder.finalize)
        with self.assertRaises(NotImplementedError):
            td_builder.make_grouped_matmul_gateup_swiglu_quant(
                ShapeTensor((8, 6144), torch.float8_e4m3fn), w, ends,
                ShapeTensor((8, 96, 2), torch.uint8), ws, act, dep,
                token_count=1,
            )

    def test_paired_tilegraph_barriers_and_no_reuse(self):
        context = RuntimeContext({}, device="cpu")
        builder = RuntimeModelBuilder(
            context=context,
            communication=Mock(),
            prune=False,
            world_size=1,
            runtime_plan=RuntimePlan(
                callback="libdefault_callback.so",
                moe_down_work_domain="expert_n_tiles",
                moe_down_block_n=256,
                moe_gateup_work_domain="expert_n_tiles",
                moe_gateup_block_n=256,
            ),
        )
        self.addCleanup(builder.close)
        self.assertIn("ascendc_grouped_matmul_gateup_swiglu_n_tiles", builder._MOE_NO_REUSE_OP_TYPES)
        with patch(
            "triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"
        ), context.capture(builder):
            x = context.tensor((1, 6144), torch.bfloat16)
            ids = context.tensor((1, 8), torch.int32)
            expanded, row_idx, ends, xs, active, depend = MoeInitRouting(builder)(x, ids)
            init_op = len(builder._graph._nodes) - 1
            w_up = context.tensor((256, 96, 128, 16, 32), torch.uint8)
            ws_up = context.tensor((256, 2048, 96, 2), torch.uint8)
            _, y, scale, _, ready = builder.make_grouped_matmul_gateup_swiglu_quant(
                expanded, w_up, ends, xs, ws_up, active, depend, token_count=1,
            )
            up_op = len(builder._graph._nodes) - 1
            w_dn = context.tensor((256, 16, 384, 16, 32), torch.uint8)
            ws_dn = context.tensor((256, 6144, 16, 2), torch.uint8)
            down, _ = builder.make_grouped_matmul_w4a8(
                y, w_dn, ends, scale, ws_dn,
                active_experts=active, expert_depend=ready,
                is_routed_moe_down=True, token_count=1,
            )
            down_op = len(builder._graph._nodes) - 1
            topk_w = context.tensor((1, 8), torch.float32)
            out = builder.make_moe_finalize_routing_v2(down, row_idx, ids, topk_w)
            builder.register_inactive_expert_group(init_op, up_op, down_op)

        logical_prepare = builder.prepare

        def prepare(*, plan_only=False, **kwargs):
            if plan_only:
                return logical_prepare(plan_only=True)
            return builder.memory_report()

        with patch.object(builder, "_compile_exported"), \
             patch.object(builder, "prepare", side_effect=prepare), \
             patch.object(builder, "_prepare_session"), \
             patch.object(torch, "npu", Mock(), create=True):
            builder.compile_pipeline(outputs=(out,))

        self.assertFalse(builder._inactive_experts_enabled)
        self.assertEqual(builder._op_types[up_op], "ascendc_grouped_matmul_gateup_swiglu_n_tiles")
        self.assertEqual(builder._op_types[down_op], "ascendc_grouped_matmul_down_n_tiles")
        graph = builder._tilegraph()
        init_tiles = {idx for idx, node in enumerate(graph.nodes) if node.op_id == init_op}
        up_tiles = {idx for idx, node in enumerate(graph.nodes) if node.op_id == up_op}
        down_tiles = {idx for idx, node in enumerate(graph.nodes) if node.op_id == down_op}
        self.assertEqual(len(up_tiles), 28)
        self.assertEqual(len(down_tiles), 28)

        preds = [set() for _ in graph.nodes]
        for edge in graph.edges:
            preds[int(edge.dst)].add(int(edge.src))

        def real_preds(node_idx: int) -> set[int]:
            out_set = set()
            stack = list(preds[node_idx])
            visited = set()
            while stack:
                src = stack.pop()
                if src in visited:
                    continue
                visited.add(src)
                if graph.nodes[src].op_id == VIRTUAL_OP_ID:
                    stack.extend(preds[src])
                else:
                    out_set.add(src)
            return out_set

        for ut in up_tiles:
            self.assertTrue(init_tiles.issubset(real_preds(ut)))
        for dt in down_tiles:
            self.assertTrue(up_tiles.issubset(real_preds(dt)))

    def test_compact_fp4_gateup_n_tiles_encodes_activation_k(self):
        from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder

        builder = ModelBuilder(
            memory_policy="planned",
            hardware=HardwareProfile.pinned("950"),
            tiling_options=TilingOptions(prune=False),
        )
        self.addCleanup(builder.finalize)
        x = ShapeTensor((960, 6144), torch.float8_e4m3fn)
        w = ShapeTensor((256, 96, 128, 16, 32), torch.uint8)
        ends = ShapeTensor((256,), torch.int64)
        xs = ShapeTensor((960, 96, 2), torch.uint8)
        ws = ShapeTensor((256, 2048, 96, 2), torch.uint8)
        active = ShapeTensor((257,), torch.int32)
        dep = ShapeTensor((256,), torch.int64)
        gate_up = ShapeTensor((960, 2048), torch.bfloat16)
        y = ShapeTensor((960, 1024), torch.float8_e4m3fn)
        y_scale = ShapeTensor((960, 16, 2), torch.uint8)
        y_origin = ShapeTensor((960, 1024), torch.bfloat16)
        ready = ShapeTensor((256,), torch.int64)
        op_id = builder.make_ascendc_grouped_matmul_gateup_swiglu_quant_n_tiles(
            x, w, ends, xs, ws, active, dep, gate_up, y, y_scale, y_origin, ready,
            dispatch_workers=28, block_n=512,
        )
        m, gateup_n, k, num_groups, workers, block_n, num_parts = struct.unpack_from(
            "<7Q", builder._tiling[op_id].packed_args
        )
        self.assertEqual((m, gateup_n, k, num_groups, workers, block_n, num_parts), (960, 2048, 6144, 256, 28, 512, 1))

        if hasattr(torch, "float8_e8m0fnu"):
            e8m0_builder = ModelBuilder(
                memory_policy="planned",
                hardware=HardwareProfile.pinned("950"),
                tiling_options=TilingOptions(prune=False),
            )
            self.addCleanup(e8m0_builder.finalize)
            e8m0_op_id = e8m0_builder.make_ascendc_grouped_matmul_gateup_swiglu_quant_n_tiles(
                ShapeTensor((960, 6144), torch.float8_e4m3fn),
                ShapeTensor((256, 96, 128, 16, 32), torch.uint8),
                ShapeTensor((256,), torch.int64),
                ShapeTensor((960, 96, 2), torch.float8_e8m0fnu),
                ShapeTensor((256, 2048, 96, 2), torch.float8_e8m0fnu),
                ShapeTensor((257,), torch.int32),
                ShapeTensor((256,), torch.int64),
                ShapeTensor((960, 2048), torch.bfloat16),
                ShapeTensor((960, 1024), torch.float8_e4m3fn),
                ShapeTensor((960, 16, 2), torch.float8_e8m0fnu),
                ShapeTensor((960, 1024), torch.bfloat16),
                ShapeTensor((256,), torch.int64),
                dispatch_workers=28,
                block_n=512,
            )
            self.assertEqual(int(e8m0_builder._tiling[e8m0_op_id].tilecnt), int(builder._tiling[op_id].tilecnt))

        bad_w = ShapeTensor((256, 64, 128, 16, 32), torch.uint8)
        with self.assertRaises(ValueError):
            builder.make_ascendc_grouped_matmul_gateup_swiglu_quant_n_tiles(
                x, bad_w, ends, xs, ws, active, dep, gate_up, y, y_scale, y_origin, ready,
                dispatch_workers=28, block_n=512,
            )

    def test_gateup_n_tiles_rejects_bad_operands_before_tiling(self):
        from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder

        builder = ModelBuilder(
            memory_policy="planned",
            hardware=HardwareProfile.pinned("950"),
            tiling_options=TilingOptions(prune=False),
        )
        self.addCleanup(builder.finalize)
        x = ShapeTensor((960, 6144), torch.float8_e4m3fn)
        w = ShapeTensor((256, 96, 128, 16, 32), torch.uint8)
        ends = ShapeTensor((256,), torch.int64)
        xs = ShapeTensor((960, 96, 2), torch.uint8)
        ws = ShapeTensor((256, 2048, 96, 2), torch.uint8)
        active = ShapeTensor((257,), torch.int32)
        dep = ShapeTensor((256,), torch.int64)
        gate_up = ShapeTensor((960, 2048), torch.bfloat16)
        y = ShapeTensor((960, 1024), torch.float8_e4m3fn)
        y_scale = ShapeTensor((960, 16, 2), torch.uint8)
        y_origin = ShapeTensor((960, 1024), torch.bfloat16)
        ready = ShapeTensor((256,), torch.int64)
        with patch.object(builder, "_ascendc_tiling") as mock_tiling:
            with self.assertRaisesRegex(ValueError, "bfloat16|float8"):
                builder.make_ascendc_grouped_matmul_gateup_swiglu_quant_n_tiles(
                    x, w, ends, xs, ws, active, dep, gate_up,
                    ShapeTensor((960, 1024), torch.bfloat16),
                    y_scale, y_origin, ready, dispatch_workers=28, block_n=512,
                )
            with self.assertRaisesRegex(ValueError, "y_scale"):
                builder.make_ascendc_grouped_matmul_gateup_swiglu_quant_n_tiles(
                    x, w, ends, xs, ws, active, dep, gate_up, y,
                    ShapeTensor((960, 16, 2), torch.float16),
                    y_origin, ready, dispatch_workers=28, block_n=512,
                )
            with self.assertRaisesRegex(ValueError, "block_n"):
                builder.make_ascendc_grouped_matmul_gateup_swiglu_quant_n_tiles(
                    x, w, ends, xs, ws, active, dep, gate_up, y, y_scale, y_origin, ready,
                    dispatch_workers=28, block_n=192,
                )
            mock_tiling.assert_not_called()

    def test_explicit_default_callback_allows_expert_n_tiles_under_aicpu(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import (
            RuntimeModelBuilder,
            RuntimePlan,
        )

        # Rejection: skip-inactive callback is incompatible with expert_n_tiles.
        with self.assertRaisesRegex(ValueError, "libskip_inactive_callback.so"):
            RuntimePlan(
                callback="libskip_inactive_callback.so",
                moe_down_work_domain="expert_n_tiles",
                moe_gateup_work_domain="expert_n_tiles",
            )
        with self.assertRaisesRegex(ValueError, "libskip_inactive_callback.so"):
            RuntimePlan(
                moe_down_work_domain="expert_n_tiles",
                moe_gateup_work_domain="expert_n_tiles",
            ).for_graph(has_moe=True)

        # Acceptance: explicit default callback + expert_n_tiles under AICPU
        # clears skip-inactive dispatch without passing stale metadata.
        plan = RuntimePlan(
            callback="libdefault_callback.so",
            moe_down_work_domain="expert_n_tiles",
            moe_gateup_work_domain="expert_n_tiles",
        )
        self.assertEqual(plan.for_graph(has_moe=True), plan)

        stub = object.__new__(RuntimeModelBuilder)
        stub.runtime_plan = plan
        stub._op_table = {}
        stub._inactive_expert_groups = [(0, 2, 256, 8)]
        stub._inactive_experts_enabled = False
        stub.configure_inactive_expert_dispatch = (
            lambda enabled: {"enabled": bool(enabled), "num_experts": 0,
                             "skip_steps": 0, "moe_experts_per_tile": 1}
            if not enabled else {"enabled": True, "num_experts": 256,
                                 "skip_steps": 1, "moe_experts_per_tile": 1}
        )
        stub._configure_dispatch()
        self.assertEqual(stub.runtime_plan.callback, "libdefault_callback.so")
        self.assertFalse(stub._callback_metadata["enabled"])


if __name__ == "__main__":
    unittest.main()
