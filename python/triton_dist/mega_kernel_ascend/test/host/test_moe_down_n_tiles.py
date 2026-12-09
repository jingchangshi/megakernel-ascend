# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host unit tests for MoE Down output N-tile workdomain selection and contracts."""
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


class MoeDownNTilesTests(unittest.TestCase):
    def test_runtime_plan_validation_and_cache_key(self):
        default_plan = RuntimePlan()
        self.assertEqual(default_plan.moe_down_work_domain, "whole_expert")
        self.assertIsNone(default_plan.moe_down_block_n)

        dec_default_plan = RuntimePlan(execution_backend="decentralized")
        self.assertEqual(dec_default_plan.moe_down_work_domain, "expert_n_tiles")
        dec_whole_override = RuntimePlan(
            execution_backend="decentralized",
            moe_down_work_domain="whole_expert",
        )
        self.assertEqual(dec_whole_override.moe_down_work_domain, "whole_expert")
        self.assertNotEqual(dec_default_plan.cache_key(), dec_whole_override.cache_key())

        n_tiles_default = RuntimePlan(
            execution_backend="decentralized",
            moe_down_work_domain="expert_n_tiles",
        )
        self.assertEqual(dec_default_plan.cache_key(), n_tiles_default.cache_key())
        n_tiles_256 = RuntimePlan(
            execution_backend="decentralized",
            moe_down_work_domain="expert_n_tiles",
            moe_down_block_n=256,
        )
        n_tiles_128 = RuntimePlan(
            execution_backend="decentralized",
            moe_down_work_domain="expert_n_tiles",
            moe_down_block_n=128,
        )
        self.assertNotEqual(default_plan.cache_key(), n_tiles_default.cache_key())
        self.assertNotEqual(n_tiles_default.cache_key(), n_tiles_256.cache_key())
        self.assertNotEqual(n_tiles_256.cache_key(), n_tiles_128.cache_key())

        with self.assertRaises(ValueError):
            RuntimePlan(moe_down_work_domain="invalid")
        with self.assertRaises(ValueError):
            RuntimePlan(moe_down_work_domain="whole_expert", moe_down_block_n=256)
        for bad_bn in (0, -16, 200, True, "256"):
            with self.assertRaises((TypeError, ValueError)):
                RuntimePlan(moe_down_work_domain="expert_n_tiles", moe_down_block_n=bad_bn)
        with self.assertRaises(ValueError):
            RuntimePlan(
                execution_backend="aicpu",
                moe_down_work_domain="expert_n_tiles",
            ).for_graph(has_moe=True)
        with self.assertRaises(ValueError):
            RuntimePlan(
                callback="libskip_inactive_callback.so",
                execution_backend="aicpu",
                moe_down_work_domain="expert_n_tiles",
            ).for_graph(has_moe=True)

    def test_dispatch_workers_derived_from_hardware_not_num_experts(self):
        for hw, intended, expected in (
            (HardwareProfile.pinned("950"), None, 28),
            (HardwareProfile.pinned("950"), 16, 16),
            (HardwareProfile.pinned("950"), 56, 28),
            (HardwareProfile.pinned("910B"), None, 24),
            (None, None, 32),
        ):
            builder = ReferenceModelBuilder(
                hardware=hw,
                intended_block_dim=intended,
                tiling_options=TilingOptions(prune=False),
                execution_backend="decentralized",
                moe_down_work_domain="expert_n_tiles",
            )
            self.addCleanup(builder.finalize)
            self.assertEqual(builder._resolve_moe_dispatch_workers(), expected)
            # Even with 8 experts (<28), dispatch_workers keeps full hardware width.
            x = ShapeTensor((8, 128), torch.float8_e4m3fn)
            w = ShapeTensor((8, 2, 16, 16, 32), torch.uint8)
            ends = ShapeTensor((8,), torch.int64)
            xs = ShapeTensor((8, 2, 2), torch.uint8)
            ws = ShapeTensor((8, 256, 2, 2), torch.uint8)
            act = ShapeTensor((9,), torch.int32)
            dep = ShapeTensor((8,), torch.int64)
            builder.make_grouped_matmul_w4a8(
                x, w, ends, xs, ws,
                active_experts=act, expert_depend=dep,
                is_routed_moe_down=True, token_count=1,
            )
            self.assertEqual(int(builder._tiling[0].tilecnt), expected)
            self.assertEqual(int(builder._tiling[0].runtime.args["dispatchWorkers"]), expected)
            self.assertEqual(int(builder._tiling[0].runtime.args["blockN"]), 256)
            self.assertEqual(len(builder._tiling[0].packed_args), 56)
            self.assertEqual(
                struct.unpack("<7Q", builder._tiling[0].packed_args),
                (8, 256, 128, 8, expected, 256, 1),
            )

    def test_routed_down_t1_vs_prefill_vs_dense_w4a8(self):
        hw = HardwareProfile.pinned("950")
        for token_count, expected_op in (
            (1, "ascendc_grouped_matmul_down_n_tiles"),
            (2, "ascendc_grouped_matmul_down_n_tiles"),
            (4, "ascendc_grouped_matmul_down_n_tiles"),
            (8, "ascendc_grouped_matmul_down_n_tiles"),
            (32, "ascendc_grouped_matmul_down_n_tiles"),
            (120, "ascendc_grouped_matmul_down_n_tiles"),
            (513, "ascendc_grouped_matmul_down"),
        ):
            builder = ReferenceModelBuilder(
                hardware=hw,
                tiling_options=TilingOptions(prune=False),
                moe_down_work_domain="expert_n_tiles",
                moe_down_block_n=256,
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
                self.assertNotIn("ascendc_grouped_matmul_down", op_types)
            self.assertEqual(
                builder._moe_down_selected_domains[-1]["domain"],
                "expert_n_tiles" if token_count <= 512 else "whole_expert",
            )

        # Dense make_matmul_w4a8 must stay whole_expert (expertTileCount=1) even when M=1.
        dense_builder = ReferenceModelBuilder(
            hardware=hw,
            tiling_options=TilingOptions(prune=False),
            moe_down_work_domain="expert_n_tiles",
        )
        self.addCleanup(dense_builder.finalize)
        dense_builder.make_matmul_w4a8(
            ShapeTensor((1, 128), torch.float8_e4m3fn),
            ShapeTensor((1, 2, 16, 16, 32), torch.uint8),
            ShapeTensor((1, 4), torch.uint8),
            ShapeTensor((1, 256, 2, 2), torch.uint8),
        )
        self.assertEqual(dense_builder._op_types[0], "ascendc_grouped_matmul_down")
        self.assertEqual(int(dense_builder._tiling[0].tilecnt), 1)
        self.assertEqual(int(dense_builder._tiling[0].runtime.args["expertTileCount"]), 1)

    def test_strict_unsupported_and_td_rejection(self):
        hw = HardwareProfile.pinned("950")
        builder = ReferenceModelBuilder(
            hardware=hw,
            tiling_options=TilingOptions(prune=False),
            moe_down_work_domain="expert_n_tiles",
        )
        self.addCleanup(builder.finalize)
        x_t8 = ShapeTensor((64, 128), torch.float8_e4m3fn)
        w = ShapeTensor((256, 2, 16, 16, 32), torch.uint8)
        ends = ShapeTensor((256,), torch.int64)
        xs = ShapeTensor((64, 2, 2), torch.uint8)
        ws = ShapeTensor((256, 256, 2, 2), torch.uint8)
        act = ShapeTensor((257,), torch.int32)
        dep = ShapeTensor((256,), torch.int64)
        # non-positive token_count raises when strict=True
        with self.assertRaises(ValueError):
            builder.make_grouped_matmul_w4a8(
                x_t8, w, ends, xs, ws,
                active_experts=act, expert_depend=dep,
                is_routed_moe_down=True, token_count=0, strict=True,
            )
        # M > 4096 raises when strict=True even with token_count=1
        with self.assertRaises(ValueError):
            builder.make_grouped_matmul_w4a8(
                ShapeTensor((4097, 128), torch.float8_e4m3fn), w, ends,
                ShapeTensor((4097, 2, 2), torch.uint8), ws,
                active_experts=act, expert_depend=dep,
                is_routed_moe_down=True, token_count=1, strict=True,
            )
        # Invalid block_n % 16 != 0 always raises
        with self.assertRaises(ValueError):
            builder.make_grouped_matmul_w4a8(
                ShapeTensor((8, 128), torch.float8_e4m3fn), w, ends,
                ShapeTensor((8, 2, 2), torch.uint8), ws,
                active_experts=act, expert_depend=dep,
                is_routed_moe_down=True, token_count=1, block_n=200, strict=True,
            )
        # TD provider rejects expert_n_tiles rather than silently falling back
        td_builder = RuntimeProviderBuilder(
            tiling_options=TilingOptions(prune=False),
            op_backends={"grouped_matmul_w4a8": "td"},
            moe_down_work_domain="expert_n_tiles",
        )
        self.addCleanup(td_builder.finalize)
        with self.assertRaises(NotImplementedError):
            td_builder.make_grouped_matmul_w4a8(
                ShapeTensor((8, 128), torch.float8_e4m3fn), w, ends,
                ShapeTensor((8, 2, 2), torch.uint8), ws,
                active_experts=act, expert_depend=dep,
                is_routed_moe_down=True, token_count=1,
            )

    def test_decentralized_tilegraph_barriers_and_no_reuse(self):
        context = RuntimeContext({}, device="cpu")
        builder = RuntimeModelBuilder(
            context=context,
            communication=Mock(),
            prune=False,
            world_size=1,
            runtime_plan=RuntimePlan(
                execution_backend="decentralized",
                moe_down_work_domain="expert_n_tiles",
                moe_down_block_n=256,
            ),
        )
        self.addCleanup(builder.close)
        self.assertIn("ascendc_grouped_matmul_down_n_tiles", builder._MOE_NO_REUSE_OP_TYPES)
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
                expanded, w_up, ends, xs, ws_up, active, depend,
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
            fin_op = len(builder._graph._nodes) - 1
            builder.register_inactive_expert_group(init_op, up_op, down_op)

        logical_prepare = builder.prepare

        def prepare(*, plan_only=False, **kwargs):
            if plan_only:
                return logical_prepare(plan_only=True)
            return builder.memory_report()

        with patch.object(builder, "_compile_exported"), \
             patch.object(builder, "prepare", side_effect=prepare):
            builder.compile_pipeline(outputs=(out,))

        self.assertFalse(builder._inactive_experts_enabled)
        self.assertEqual(builder._op_types[down_op], "ascendc_grouped_matmul_down_n_tiles")
        graph = builder._tilegraph()
        up_tiles = {idx for idx, node in enumerate(graph.nodes) if node.op_id == up_op}
        down_tiles = {idx for idx, node in enumerate(graph.nodes) if node.op_id == down_op}
        fin_tiles = {idx for idx, node in enumerate(graph.nodes) if node.op_id == fin_op}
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

        for dt in down_tiles:
            self.assertTrue(up_tiles.issubset(real_preds(dt)))
        for ft in fin_tiles:
            self.assertTrue(down_tiles.issubset(real_preds(ft)))

    def test_compact_fp4_down_n_tiles_encodes_activation_k(self):
        from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder

        builder = ModelBuilder(
            memory_policy="planned",
            hardware=HardwareProfile.pinned("950"),
            tiling_options=TilingOptions(prune=False),
        )
        self.addCleanup(builder.finalize)
        x = ShapeTensor((32, 1024), torch.float8_e4m3fn)
        w = ShapeTensor((256, 16, 384, 16, 32), torch.uint8)
        ends = ShapeTensor((256,), torch.int64)
        xs = ShapeTensor((32, 16, 2), torch.uint8)
        ws = ShapeTensor((256, 6144, 16, 2), torch.uint8)
        active = ShapeTensor((257,), torch.int32)
        dep = ShapeTensor((256,), torch.int64)
        out = ShapeTensor((32, 6144), torch.bfloat16)
        ready = ShapeTensor((256,), torch.int64)
        op_id = builder.make_ascendc_grouped_matmul_down_n_tiles(
            x, w, ends, xs, ws, active, dep, out, ready, dispatch_workers=28, block_n=256,
        )
        m, n, k, num_groups, workers, block_n, num_parts = struct.unpack(
            "<7Q", builder._tiling[op_id].packed_args
        )
        self.assertEqual((m, n, k, num_groups, workers, block_n, num_parts), (32, 6144, 1024, 256, 28, 256, 1))

        bad_w = ShapeTensor((256, 12, 384, 16, 32), torch.uint8)
        with self.assertRaises(ValueError):
            builder.make_ascendc_grouped_matmul_down_n_tiles(
                x, bad_w, ends, xs, ws, active, dep, out, ready, dispatch_workers=28, block_n=256,
            )

    def test_down_n_tiles_rejects_bad_operands_before_tiling(self):
        from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder

        builder = ModelBuilder(
            memory_policy="planned",
            hardware=HardwareProfile.pinned("950"),
            tiling_options=TilingOptions(prune=False),
        )
        self.addCleanup(builder.finalize)
        x = ShapeTensor((32, 1024), torch.float8_e4m3fn)
        w = ShapeTensor((256, 16, 384, 16, 32), torch.uint8)
        ends = ShapeTensor((256,), torch.int64)
        xs = ShapeTensor((32, 16, 2), torch.uint8)
        ws = ShapeTensor((256, 6144, 16, 2), torch.uint8)
        active = ShapeTensor((257,), torch.int32)
        dep = ShapeTensor((256,), torch.int64)
        out = ShapeTensor((32, 6144), torch.bfloat16)
        ready = ShapeTensor((256,), torch.int64)
        with patch.object(builder, "_ascendc_tiling") as mock_tiling:
            with self.assertRaisesRegex(ValueError, "dtype|bfloat16|float8"):
                builder.make_ascendc_grouped_matmul_down_n_tiles(
                    x.to(torch.bfloat16) if hasattr(x, "to") else ShapeTensor((32, 1024), torch.bfloat16),
                    w, ends, xs, ws, active, dep, out, ready, dispatch_workers=28, block_n=256,
                )
            with self.assertRaisesRegex(ValueError, "block_n"):
                builder.make_ascendc_grouped_matmul_down_n_tiles(
                    x, w, ends, xs, ws, active, dep, out, ready, dispatch_workers=28, block_n=100,
                )
            with self.assertRaisesRegex(ValueError, "num_partitions"):
                builder.make_ascendc_grouped_matmul_down_n_tiles(
                    x, w, ends, xs, ws, active, dep, out, ready,
                    dispatch_workers=28, block_n=256, num_partitions=3,
                )
            mock_tiling.assert_not_called()


if __name__ == "__main__":
    unittest.main()
