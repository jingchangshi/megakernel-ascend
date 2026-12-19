# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host unit tests for parameterized MoE expert lane configuration."""
from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

import torch

from triton_dist.mega_kernel_ascend.models_blade.inactive_experts import (
    build_inactive_tilegraph,
    callback_metadata,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import (
    ReferenceModelBuilder,
    ShapeTensor,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.moe import MoeInitRouting
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import (
    RuntimeModelBuilder,
    RuntimePlan,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import (
    RuntimeProviderBuilder,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions


def _make_moe_chain(builder, *, num_experts=256, tokens=8, topk=8, unfused=False):
    x = ShapeTensor((tokens, 128), torch.bfloat16)
    ids = ShapeTensor((tokens, topk), torch.int32)
    expanded, _, ends, xs, active, depend = MoeInitRouting(builder)(x, ids)
    init_op = len(builder._graph._nodes) - 1
    up_weight = ShapeTensor((num_experts, 2, 16, 16, 32), torch.uint8)
    up_ws = ShapeTensor((num_experts, 256, 2, 2), torch.uint8)
    if unfused:
        gate_up, up_ready = builder.make_grouped_matmul_w4a8(
            expanded, up_weight, ends, xs, up_ws,
            active_experts=active, expert_depend=depend,
        )
        up_op = len(builder._graph._nodes) - 1
        y, scale, _, ready = builder.make_swiglu_group_quant(
            gate_up, group_list=ends, expert_depend=up_ready,
        )
    else:
        _, y, scale, _, ready = builder.make_grouped_matmul_gateup_swiglu_quant(
            expanded, up_weight, ends, xs, up_ws, active, depend,
        )
        up_op = len(builder._graph._nodes) - 1
    down_weight = ShapeTensor((num_experts, 2, 8, 16, 32), torch.uint8)
    down_ws = ShapeTensor((num_experts, 128, 2, 2), torch.uint8)
    down, _ = builder.make_grouped_matmul_w4a8(
        y, down_weight, ends, scale, down_ws,
        active_experts=active, expert_depend=ready,
    )
    down_op = len(builder._graph._nodes) - 1
    builder.register_inactive_expert_group(init_op, up_op, down_op)
    return init_op, up_op, down_op, down


class MoeExpertLanesTests(unittest.TestCase):
    def test_runtime_plan_validation_and_cache_key(self):
        self.assertIsNone(RuntimePlan().moe_expert_lanes)
        self.assertEqual(RuntimePlan(moe_expert_lanes=28).moe_expert_lanes, 28)
        self.assertNotEqual(
            RuntimePlan(moe_expert_lanes=28).cache_key(),
            RuntimePlan(moe_expert_lanes=32).cache_key(),
        )
        self.assertNotEqual(
            RuntimePlan(moe_expert_lanes=None).cache_key(),
            RuntimePlan(moe_expert_lanes=28).cache_key(),
        )
        for bad in (0, -4, True, "28", 28.0):
            with self.assertRaises((TypeError, ValueError)):
                RuntimePlan(moe_expert_lanes=bad)

    def test_reference_builder_lane_resolution_across_providers_and_dense_w4a8(self):
        hw950 = HardwareProfile.pinned("950")
        hw910 = HardwareProfile.pinned("910B")
        for hw, intended, configured_lanes, expected in (
            (hw950, None, None, 28),
            (hw950, 16, None, 16),
            (hw910, None, None, 24),
            (None, None, None, 32),
            (hw950, None, 32, 32),
            (hw950, None, 28, 28),
            (hw950, None, 16, 16),
        ):
            with self.subTest(
                hw=getattr(hw, "name", None),
                intended=intended,
                configured_lanes=configured_lanes,
            ):
                for unfused in (False, True):
                    builder = ReferenceModelBuilder(
                        hardware=hw,
                        intended_block_dim=intended,
                        tiling_options=TilingOptions(prune=False),
                        moe_expert_lanes=configured_lanes,
                    )
                    self.addCleanup(builder.finalize)
                    _, up_op, down_op, _ = _make_moe_chain(
                        builder, num_experts=256, unfused=unfused,
                    )
                    for op_id in range(up_op, down_op + 1):
                        self.assertEqual(int(builder._tiling[op_id].tilecnt), expected)
                    meta = callback_metadata(builder)
                    self.assertEqual(meta["moe_experts_per_tile"], expected)
                    graph = build_inactive_tilegraph(builder, builder._tilegraph())
                    step_edges = {
                        (graph.nodes[e.src].tile_id, graph.nodes[e.dst].tile_id)
                        for e in graph.edges
                        if graph.nodes[e.src].op_id == up_op
                        and graph.nodes[e.dst].op_id == up_op + 1
                    }
                    self.assertEqual(step_edges, {(lane, lane) for lane in range(expected)})

        # Fewer experts than configured lanes clamps to min(num_experts, configured_lanes).
        small_builder = ReferenceModelBuilder(
            hardware=hw950,
            tiling_options=TilingOptions(prune=False),
            moe_expert_lanes=28,
        )
        self.addCleanup(small_builder.finalize)
        expanded = ShapeTensor((16, 128), torch.float8_e4m3fn)
        ends = ShapeTensor((6,), torch.int64)
        xs = ShapeTensor((16, 2, 2), torch.uint8)
        active = ShapeTensor((7,), torch.int32)
        depend = ShapeTensor((6,), torch.int64)
        up_w = ShapeTensor((6, 2, 16, 16, 32), torch.uint8)
        up_ws = ShapeTensor((6, 256, 2, 2), torch.uint8)
        _, y, scale, _, ready = small_builder.make_grouped_matmul_gateup_swiglu_quant(
            expanded, up_w, ends, xs, up_ws, active, depend,
        )
        down_w = ShapeTensor((6, 2, 8, 16, 32), torch.uint8)
        down_ws = ShapeTensor((6, 128, 2, 2), torch.uint8)
        small_builder.make_grouped_matmul_w4a8(
            y, down_w, ends, scale, down_ws,
            active_experts=active, expert_depend=ready,
        )
        gate_up = ShapeTensor((16, 256), torch.bfloat16)
        small_builder.make_swiglu_group_quant(gate_up, group_list=ends, expert_depend=ready)
        for op_id in range(3):
            self.assertEqual(int(small_builder._tiling[op_id].tilecnt), 6)

        # Dense W4A8 always fixes explicit expert_tile_count=1 regardless of moe_expert_lanes.
        dense_builder = ReferenceModelBuilder(
            hardware=hw950,
            tiling_options=TilingOptions(prune=False),
            moe_expert_lanes=28,
        )
        self.addCleanup(dense_builder.finalize)
        x = ShapeTensor((8, 128), torch.float8_e4m3fn)
        w = ShapeTensor((1, 2, 8, 16, 32), torch.uint8)
        xs = ShapeTensor((8, 4), torch.uint8)
        ws = ShapeTensor((1, 128, 2, 2), torch.uint8)
        dense_builder.make_matmul_w4a8(x, w, xs, ws)
        self.assertEqual(int(dense_builder._tiling[0].tilecnt), 1)
        self.assertEqual(int(dense_builder._tiling[0].runtime.args["expertTileCount"]), 1)

    def test_runtime_model_builder_forwards_lanes_to_native_and_td_paths(self):
        for use_td in (False, True):
            for plan_lanes in (None, 28):
                with self.subTest(use_td=use_td, plan_lanes=plan_lanes):
                    context = RuntimeContext({}, device="cpu")
                    backend_name = "td" if use_td else "ascendc"
                    op_backends = {
                        "grouped_matmul_gateup_swiglu_quant": backend_name,
                        "grouped_matmul_w4a8": backend_name,
                        "moe_sort_expertidx_and_token_count": backend_name,
                        "moe_init_routing_v3": backend_name,
                    }
                    builder = RuntimeModelBuilder(
                        context=context,
                        communication=Mock(),
                        prune=False,
                        world_size=1,
                        runtime_plan=RuntimePlan(
                            static_fusion=False,
                            moe_expert_lanes=plan_lanes,
                        ),
                        op_backends=op_backends,
                    )
                    self.addCleanup(builder.close)
                    with patch(
                        "triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"
                    ), context.capture(builder):
                        x = context.tensor((8, 1024), torch.bfloat16)
                        ids = context.tensor((8, 8), torch.int32)
                        expanded, _, ends, xs, active, depend = MoeInitRouting(builder)(x, ids)
                        init_op = len(builder._graph._nodes) - 1
                        w_up = context.tensor((256, 16, 16, 16, 32), torch.uint8)
                        ws_up = context.tensor((256, 256, 16, 2), torch.uint8)
                        _, y, scale, _, ready = builder.make_grouped_matmul_gateup_swiglu_quant(
                            expanded, w_up, ends, xs, ws_up, active, depend,
                        )
                        up_op = len(builder._graph._nodes) - 1
                        w_dn = context.tensor((256, 2, 64, 16, 32), torch.uint8)
                        ws_dn = context.tensor((256, 1024, 2, 2), torch.uint8)
                        down, _ = builder.make_grouped_matmul_w4a8(
                            y, w_dn, ends, scale, ws_dn,
                            active_experts=active, expert_depend=ready,
                        )
                        down_op = len(builder._graph._nodes) - 1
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
                        builder.compile_pipeline(outputs=(down,))

                    self.assertEqual(int(builder._tiling[up_op].tilecnt), 28)
                    self.assertEqual(int(builder._tiling[down_op].tilecnt), 28)
                    if not use_td:
                        self.assertEqual(int(builder._tiling[up_op].runtime.args["expertTileCount"]), 28)
                    self.assertEqual(int(builder._tiling[down_op].runtime.args["expertTileCount"]), 28)

                    meta = callback_metadata(builder)
                    self.assertEqual(meta["moe_experts_per_tile"], 28)
                    graph = builder._tilegraph()
                    chain_edges = {
                        (graph.nodes[e.src].tile_id, graph.nodes[e.dst].tile_id)
                        for e in graph.edges
                        if graph.nodes[e.src].op_id == up_op
                        and graph.nodes[e.dst].op_id == down_op
                    }
                    self.assertEqual(chain_edges, {(lane, lane) for lane in range(28)})

    def test_td_adapter_direct_explicit_override(self):
        builder = RuntimeProviderBuilder(
            tiling_options=TilingOptions(prune=False),
            op_backends={"grouped_matmul_gateup_swiglu_quant": "td",
                         "grouped_matmul_w4a8": "td"},
            moe_expert_lanes=28,
        )
        self.addCleanup(builder.finalize)
        active = ShapeTensor((257,), torch.int32)
        dep = ShapeTensor((256,), torch.int64)
        _, y, scale, _, ready = builder.make_grouped_matmul_gateup_swiglu_quant(
            ShapeTensor((24, 128), torch.float8_e4m3fn),
            ShapeTensor((256, 2, 16, 16, 32), torch.uint8),
            ShapeTensor((256,), torch.int64),
            ShapeTensor((24, 2, 2), torch.uint8),
            ShapeTensor((256, 256, 2, 2), torch.uint8),
            active,
            dep,
        )
        down, _ = builder.make_grouped_matmul_w4a8(
            y,
            ShapeTensor((256, 2, 8, 16, 32), torch.uint8),
            ShapeTensor((256,), torch.int64),
            scale,
            ShapeTensor((256, 128, 2, 2), torch.uint8),
            active_experts=active,
            expert_depend=ready,
        )
        self.assertEqual(down.shape, (24, 128))
        self.assertEqual(int(builder._tiling[0].tilecnt), 28)
        self.assertEqual(int(builder._tiling[1].tilecnt), 28)
        self.assertEqual(int(builder._tiling[1].runtime.args["expertTileCount"]), 28)


if __name__ == "__main__":
    unittest.main()
