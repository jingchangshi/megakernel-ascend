# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Run: python -m triton_dist.mega_kernel_ascend.test.models.test_glm5_2_grouped_matmul
"""Host checks for the fused grouped-matmul GLM provider and callback policy."""
import unittest
from unittest.mock import patch

import torch

from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import ShapeTensor
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import (
    RuntimeModelBuilder,
    RuntimePlan,
)


class GroupedMatmulModelTests(unittest.TestCase):
    def builder(self):
        builder = RuntimeModelBuilder(
            context=None, communication=None, prune=False,
            op_backends={"grouped_matmul_gateup_swiglu_quant": "td"})
        self.addCleanup(builder.finalize)
        return builder

    def inputs(self):
        active = ShapeTensor((7,), torch.int32)
        return (
            ShapeTensor((21, 128), torch.float8_e4m3fn),
            ShapeTensor((6, 2, 16, 16, 32), torch.uint8),
            ShapeTensor((6,), torch.int64),
            ShapeTensor((21, 2, 2), torch.uint8),
            ShapeTensor((6, 256, 2, 2), torch.uint8),
            active, active,
        )

    def test_model_preserves_routing_storage_and_reference_outputs(self):
        builder = self.builder()
        inputs = self.inputs()
        outputs = builder.make_grouped_matmul_gateup_swiglu_quant(*inputs)
        task = builder._op_table[0]
        self.assertEqual(task.op_type, "grouped_matmul_w4a8_swiglu_quant")
        for actual, expected in zip(task.io_tensors[0], inputs):
            self.assertIs(actual, expected)
        for actual, expected in zip(task.io_tensors[1], outputs):
            self.assertIs(actual, expected)
        self.assertEqual(
            [(tuple(t.shape), t.dtype) for t in outputs],
            [((21, 256), torch.bfloat16), ((21, 128), torch.float8_e4m3fn),
             ((21, 2, 2), torch.uint8), ((21, 128), torch.bfloat16),
             ((6,), torch.int64)])
        self.assertEqual(builder.tiling_table()[0].tilecnt, 6)

    def test_downstream_waits_for_all_fused_workers(self):
        builder = self.builder()
        first = self.inputs()
        _, values, scales, _, ready = builder.make_grouped_matmul_gateup_swiglu_quant(*first)
        second = list(self.inputs())
        second[0], second[3], second[6] = values, scales, ready
        builder.make_grouped_matmul_gateup_swiglu_quant(*second)
        nodes = {(op, tile): op * 6 + tile for op in (0, 1) for tile in range(6)}
        edges = builder._tile_edges(nodes)
        self.assertEqual(
            {(edge.src, edge.dst) for edge in edges},
            {(p, 6 + c) for p in range(6) for c in range(6)})

    def test_compile_pipeline_selects_skip_callback_for_td_fused_expert_chain(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.moe import MoeInitRouting

        context = RuntimeContext({}, device="cpu")
        builder = RuntimeModelBuilder(
            context=context, communication=None, prune=False,
            op_backends={"grouped_matmul_gateup_swiglu_quant": "td",
                         "grouped_matmul_w4a8": "ascendc"})
        self.addCleanup(builder.close)
        with context.capture():
            x = context.tensor((2, 128), torch.bfloat16)
            ids = context.tensor((2, 8), torch.int32)
            expanded, _, ends, xs, active, depend = MoeInitRouting(builder)(x, ids)
            routing_op = len(builder._graph._nodes) - 1
            weight = context.tensor((256, 2, 16, 16, 32), torch.uint8)
            ws = context.tensor((256, 256, 2, 2), torch.uint8)
            _, y, scale, _, ready = builder.make_grouped_matmul_gateup_swiglu_quant(
                expanded, weight, ends, xs, ws, active, depend)
            up_op = len(builder._graph._nodes) - 1
            down_weight = context.tensor((256, 2, 8, 16, 32), torch.uint8)
            down_ws = context.tensor((256, 128, 2, 2), torch.uint8)
            down, _ = builder.make_grouped_matmul_w4a8(
                y, down_weight, ends, scale, down_ws,
                active_experts=active, expert_depend=ready)
            down_op = len(builder._graph._nodes) - 1
            builder.register_inactive_expert_group(routing_op, up_op, down_op)

        self.assertEqual(builder._op_table[up_op].op_type, "grouped_matmul_w4a8_swiglu_quant")
        self.assertEqual(builder._op_table[down_op].op_type, "ascendc_grouped_matmul_down")
        self.assertIs(builder._op_table[down_op].io_tensors[0][6], ready)
        self.assertEqual(builder._inactive_expert_groups, [(routing_op, up_op, down_op)])
        self.assertIsNone(builder.runtime_plan.callback)
        # Exercise graph planning without compiling device code.
        with patch.object(builder, "_compile_exported") as compile_kernel:
            builder.compile_pipeline(outputs=(down,))
        compile_kernel.assert_called_once_with()
        self.assertTrue(builder._compiled)
        self.assertEqual(builder.runtime_plan.callback, "libskip_inactive_callback.so")
        self.assertTrue(builder._inactive_experts_enabled)
        self.assertEqual(builder._callback_metadata, dict(
            num_experts=256, skip_steps=1, moe_experts_per_tile=32,
            inactive_expert_groups=((routing_op, up_op, down_op),)))
        graph = builder._tilegraph()
        chain_edges = {(graph.nodes[e.src].tile_id, graph.nodes[e.dst].tile_id)
                       for e in graph.edges
                       if graph.nodes[e.src].op_id == up_op
                       and graph.nodes[e.dst].op_id == down_op}
        self.assertEqual(chain_edges, {(lane, lane) for lane in range(32)})

    def test_callback_selection_uses_registered_moe_presence(self):
        self.assertEqual(RuntimePlan().for_graph(has_moe=True).callback,
                         "libskip_inactive_callback.so")
        self.assertEqual(RuntimePlan().for_graph(has_moe=False).callback,
                         "libdefault_callback.so")
        for has_moe in (False, True):
            plan = RuntimePlan(callback="libdefault_callback.so")
            self.assertIs(plan.for_graph(has_moe=has_moe), plan)

    def test_explicit_callback_is_preserved_for_contract_validation(self):
        plan = RuntimePlan(callback="libskip_inactive_callback.so")
        self.assertIs(plan.for_graph(has_moe=True), plan)


if __name__ == "__main__":
    unittest.main()
