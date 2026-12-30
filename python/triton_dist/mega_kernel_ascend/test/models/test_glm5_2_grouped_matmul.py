# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Run: python -m triton_dist.mega_kernel_ascend.test.models.test_glm5_2_grouped_matmul
# CONDITION: ASCEND
"""Host checks for the fused grouped-matmul GLM provider and callback policy."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import ShapeTensor
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import (
    RuntimeModelBuilder,
    RuntimePlan,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import RuntimeProviderBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingOptions


class GroupedMatmulModelTests(unittest.TestCase):
    def test_model_rejects_invalid_skip_operator_bindings_before_preparation(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import inactive_experts
        from triton_dist.mega_triton_kernel.core.op_graph import DType

        # Tensor ids model the captured graph, independent of recycled addresses.
        def graph(fused):
            ops = [
                NS(type="moe_sort_expertidx_and_token_count", inputs=[], outputs=[0, 1, 2, 3]),
                NS(type="moe_init_routing_v3", inputs=[], outputs=[4, 5]),
                NS(type="tiled_grouped_matmul_w4a8_swiglu_quant" if fused else
                   "tiled_grouped_matmul_gateup_w4a8",
                   inputs=[4, 6, 2, 5, 7, 3, 3], outputs=[8, 9]),
            ]
            if not fused:
                ops.append(NS(type="ascendc_swiglu_group_quant", inputs=[8], outputs=[9]))
            ops.append(NS(type="tiled_grouped_matmul_down_w4a8",
                          inputs=[9, 10, 2, 11, 12, 3, 3], outputs=[13]))
            return NS(ops=ops, tensors=[
                NS(id=6, desc=NS(shape=[256], dtype=DType.U8)),
                NS(id=3, desc=NS(shape=[257], dtype=DType.I32)),
            ])

        for fused in (False, True):
            with self.subTest(fused=fused):
                captured = graph(fused)
                builder = NS(_graph=NS(export=lambda: captured))
                metadata = dict(inactive_expert_groups=((1, 2, len(captured.ops) - 1),),
                                num_experts=256)
                inactive_experts.validate_inactive_expert_ops(builder, metadata)
                for mutate, message in (
                    (lambda: setattr(captured.ops[1], "type", "unrelated"), "unsupported"),
                    (lambda: setattr(captured.ops[2], "type", "tiled_grouped_matmul_gateup_swiglu_ub_w4a8"),
                     "unsupported"),
                    (lambda: setattr(captured.ops[-1], "type", "tiled_grouped_matmul_finalize_ub_w4a8"),
                     "unsupported"),
                    (lambda: captured.ops[2].inputs.__setitem__(3, 99), "routing/GMM"),
                    (lambda: captured.ops[0].outputs.__setitem__(3, 99), "sort/count"),
                    (lambda: setattr(captured.tensors[1].desc, "dtype", DType.I64), "descriptor"),
                    (lambda: captured.ops[-1].inputs.__setitem__(0, 99), "chain IO"),
                ):
                    # Reset each malformed graph to avoid masking later failures.
                    original = graph(fused)
                    captured.ops, captured.tensors = original.ops, original.tensors
                    mutate()
                    with self.assertRaisesRegex(ValueError, message):
                        inactive_experts.validate_inactive_expert_ops(builder, metadata)

    def builder(self):
        builder = RuntimeProviderBuilder(
            tiling_options=TilingOptions(prune=False),
            op_backends={"grouped_matmul_gateup_swiglu_quant": "td"})
        self.addCleanup(builder.finalize)
        return builder

    def test_td_swiglu_group_quant_uses_native_routed_and_shared_descriptors(self):
        x = ShapeTensor((8, 2176), torch.bfloat16)
        group_list = ShapeTensor((256,), torch.int64)
        expert_depend = ShapeTensor((256,), torch.int64)
        for inputs, lanes in (((x, group_list, expert_depend), 8), ((x,), 1)):
            with self.subTest(lanes=lanes):
                builder = RuntimeProviderBuilder(op_backends={"swiglu_group_quant": "td"})
                self.addCleanup(builder.finalize)
                outputs = builder.make_swiglu_group_quant(*inputs)
                task = builder._op_table[0]
                self.assertEqual(task.op_type, "swiglu_group_quant_grouped")
                self.assertEqual(builder.tiling_table()[0].tilecnt, lanes)
                self.assertEqual(outputs[1].shape, (8, 17, 2))
                self.assertEqual(outputs[1].dtype, torch.uint8)
                if len(inputs) == 1:
                    self.assertEqual([t.item() for t in task.io_tensors[0][1:]], [8, 1])
                else:
                    self.assertIs(task.io_tensors[0][1], group_list)
                    self.assertIs(task.io_tensors[0][2], expert_depend)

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
        self.check_td_expert_chain(fused=True)

    def test_compile_pipeline_selects_skip_callback_for_td_unfused_expert_chain(self):
        self.check_td_expert_chain(fused=False)

    def check_td_expert_chain(self, *, fused):
        from triton_dist.mega_kernel_ascend.models_blade.memory import TensorRef
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.moe import MoeInitRouting

        context = RuntimeContext({}, device="cpu")
        builder = RuntimeModelBuilder(
            context=context, communication=Mock(), prune=False, world_size=2,
            runtime_plan=RuntimePlan(static_fusion=False),
            op_backends={"grouped_matmul_gateup_swiglu_quant": "td",
                         "swiglu_group_quant": "td",
                         "grouped_matmul_w4a8": "td",
                         "moe_sort_expertidx_and_token_count": "td",
                         "moe_init_routing_v3": "td", "all_gather": "td"})
        self.addCleanup(builder.close)
        # Host capture uses TD tiling and CPU storage; device placement is
        # checked by operator tests, while this case validates planned routing.
        with patch("triton_dist.mega_kernel_ascend.models_blade.op_builders._checks._assert_same_npu"), \
             context.capture(builder):
            # Fusion before the expert chain must change execution IDs without
            # changing the registration IDs used by model contract validation.
            prefix = context.tensor((8, 128), torch.float32)
            intermediate = context.tensor((8, 128), torch.float32)
            result = context.tensor((8, 128), torch.float32)
            from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
            ModelBuilder.make_abs(builder, prefix, intermediate)
            ModelBuilder.make_abs(builder, intermediate, result)
            # Native TD routing uses 1024-column MXFP8 windows.
            x = context.tensor((8, 1024), torch.bfloat16)
            ids = context.tensor((8, 8), torch.int32)
            expanded, _, ends, xs, active, depend = MoeInitRouting(builder)(x, ids)
            routing_op = len(builder._graph._nodes) - 1
            weight = context.tensor((256, 16, 16, 16, 32), torch.uint8)
            ws = context.tensor((256, 256, 16, 2), torch.uint8)
            if fused:
                _, y, scale, _, ready = builder.make_grouped_matmul_gateup_swiglu_quant(
                    expanded, weight, ends, xs, ws, active, depend)
                up_op = len(builder._graph._nodes) - 1
            else:
                gate_up, ready = builder.make_grouped_matmul_w4a8(
                    expanded, weight, ends, xs, ws,
                    active_experts=active, expert_depend=depend)
                up_op = len(builder._graph._nodes) - 1
                y, scale, _, ready = builder.make_swiglu_group_quant(gate_up, ends, ready)
            down_weight = context.tensor((256, 2, 8, 16, 32), torch.uint8)
            down_ws = context.tensor((256, 128, 2, 2), torch.uint8)
            down, _ = builder.make_grouped_matmul_w4a8(
                y, down_weight, ends, scale, down_ws,
                active_experts=active, expert_depend=ready)
            down_op = len(builder._graph._nodes) - 1
            builder.register_inactive_expert_group(routing_op, up_op, down_op)
            gathered = builder.make_all_gather(down)
            stage, flags = builder._op_table[max(builder._op_table)].io_tensors[0][1:]
            self.assertIsInstance(stage, TensorRef)
            self.assertIsInstance(flags, TensorRef)

        builder.fuse_ops((0, 1))
        self.assertEqual(builder._op_table[up_op].op_type,
                         "grouped_matmul_w4a8_swiglu_quant" if fused else "grouped_matmul_w4a8")
        if not fused:
            self.assertIs(builder._op_table[up_op].io_tensors[0][6], ends)
            self.assertEqual(builder._op_table[up_op + 1].op_type, "swiglu_group_quant_grouped")
        self.assertEqual(builder._op_table[down_op].op_type, "grouped_matmul_w4a8")
        self.assertIs(builder._op_table[down_op].io_tensors[0][6], ready)
        self.assertEqual(builder._inactive_expert_groups, [(routing_op, up_op, down_op)])
        self.assertIsNone(builder.runtime_plan.callback)
        # Keep callback validation and logical planning real; device compilation
        # and native pool materialization are outside this Host check.
        logical_prepare = builder.prepare

        def prepare(*, plan_only=False, **kwargs):
            if plan_only:
                return logical_prepare(plan_only=True)
            return builder.memory_report()

        with patch.object(builder, "_compile_exported") as compile_kernel, \
             patch.object(builder, "prepare", side_effect=prepare), \
             patch.object(builder, "_prepare_session") as session, \
             patch.object(torch, "npu", Mock(), create=True):
            builder.compile_pipeline(outputs=(gathered,))
        compile_kernel.assert_called_once_with()
        session.assert_called_once_with()
        self.assertTrue(builder._compiled)
        builder.communication.bind.assert_called_once_with(builder)
        self.assertEqual(builder.runtime_plan.callback, "libskip_inactive_callback.so")
        self.assertTrue(builder._inactive_experts_enabled)
        from triton_dist.mega_kernel_ascend.models_blade.inactive_experts import callback_metadata
        program = builder._execution_program()
        self.assertEqual(len(program._op_table), len(builder._op_table) - 1)
        self.assertEqual(callback_metadata(program)["inactive_expert_groups"],
                         ((routing_op - 1, up_op - 1, down_op - 1),))
        expert_lanes = min(int(expanded.shape[0]), int(weight.shape[0]), 32)
        for op in range(up_op, down_op + 1):
            self.assertEqual(builder.tiling_table()[op].tilecnt, expert_lanes)
        self.assertEqual(builder._callback_metadata, dict(
            num_experts=256, skip_steps=down_op - up_op, moe_experts_per_tile=expert_lanes,
            inactive_expert_groups=((routing_op, up_op, down_op),)))
        graph = builder._tilegraph()
        for op in range(up_op - 1, down_op - 1):
            chain_edges = {(graph.nodes[e.src].tile_id, graph.nodes[e.dst].tile_id)
                           for e in graph.edges
                           if graph.nodes[e.src].op_id == op
                           and graph.nodes[e.dst].op_id == op + 1}
            self.assertEqual(chain_edges, {(lane, lane) for lane in range(expert_lanes)})

    def test_callback_selection_uses_registered_moe_presence(self):
        self.assertEqual(RuntimePlan().for_graph(has_moe=True).callback,
                         "libskip_inactive_callback.so")
        self.assertEqual(RuntimePlan().for_graph(has_moe=False).callback,
                         "libdefault_callback.so")
        for has_moe in (False, True):
            plan = RuntimePlan(callback="libdefault_callback.so")
            self.assertIs(plan.for_graph(has_moe=has_moe), plan)

    def test_separate_ub_provider_and_full_worker_dependencies(self):
        builder = RuntimeProviderBuilder(tiling_options=TilingOptions(prune=False),
            op_backends={"grouped_matmul_gateup_swiglu_ub": "td"})
        self.addCleanup(builder.finalize)
        inputs = list(self.inputs())
        self.assertIs(inputs[6], inputs[5])  # GLM EP1 routing aliases active metadata.
        outputs = builder.make_grouped_matmul_gateup_swiglu_ub(*inputs)
        self.assertEqual(builder._op_table[0].op_type, "grouped_matmul_gateup_swiglu_ub_w4a8")
        self.assertEqual(builder.provider("grouped_matmul_gateup_swiglu_quant"), "ascendc")
        self.assertEqual([tuple(t.shape) for t in outputs],
                         [(21, 256), (21, 128), (21, 2, 2), (21, 128), (6,)])
        inputs[0], inputs[3], inputs[6] = outputs[1], outputs[2], outputs[4]
        builder.make_grouped_matmul_gateup_swiglu_ub(*inputs)
        workers = builder.tiling_table()[0].tilecnt
        nodes = {(op, tile): op * workers + tile for op in (0, 1) for tile in range(workers)}
        self.assertEqual({(e.src, e.dst) for e in builder._tile_edges(nodes)},
                         {(p, workers + c) for p in range(workers) for c in range(workers)})

    def test_separate_ub_gateup_registration_and_codegen(self):
        from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
        from triton_dist.mega_kernel_ascend.test.ops.test_grouped_matmul_gateup_swiglu_ub_host import problem
        p = problem()
        builder = ModelBuilder(prune=False)
        try:
            op = builder.make_grouped_matmul_gateup_swiglu_ub_w4a8(
                *p.inputs, *p.outputs, dump_intermediates=True)
            self.assertEqual(builder._op_table[op].op_type,
                             "grouped_matmul_gateup_swiglu_ub_w4a8")
            self.assertEqual(len(builder.tiling_table()[op].packed_args), 80)
            source = builder._code_generator.generate_code(builder._op_table)
            self.assertIn("grouped_matmul_gateup_swiglu_ub_w4a8_compute(ios, args, tileid, tilecnt, ", source)
            self.assertNotIn("grouped_matmul_w4a8_swiglu_quant_compute(", source)
        finally:
            builder.finalize()

    def test_ub_expert_dispatch_preserves_all_token_column_workers(self):
        import os
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext, ShapeOnlyContext
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.moe import Glm52MoEExpert

        args = NS(n_routed_experts=256, num_experts_per_tok=8, hidden_size=6144,
                  moe_intermediate_size=2048, tp_size=8, routed_scaling_factor=2.5)
        gateup = {"td": "grouped_matmul_gateup_swiglu_ub_w4a8", "ascendc": "ascendc_grouped_matmul_w4a8_swiglu_ub"}
        finalize = {"td": "grouped_matmul_finalize_ub_w4a8", "ascendc": "ascendc_grouped_matmul_w4a8_finalize_ub"}
        for up, down in (("td", "td"), ("ascendc", "td"), ("td", "ascendc"), ("ascendc", "ascendc"),
                         ("td", None), ("ascendc", None), (None, "td"), (None, "ascendc")):
            with self.subTest(up=up, down=down), patch.dict(os.environ, {
                    "MK_GLM52_FUSED_GATEUP_SWIGLU": "1", "MK_GLM52_FUSED_GATEUP_UB": "1" if up else "0",
                    "MK_GLM52_FUSED_DOWN_FINALIZE": "1" if down else "0"}), ShapeOnlyContext().activate():
                builder = RuntimeModelBuilder(
                    context=RuntimeContext({}, device="cpu"), communication=Mock(), prune=False,
                    runtime_plan=RuntimePlan(static_fusion=False),
                    op_backends={"grouped_matmul_gateup_swiglu_ub": up or "td",
                                 "grouped_matmul_finalize_ub": down or "td"})
                self.addCleanup(builder.close)
                expert = Glm52MoEExpert(builder, args)
                expert(ShapeTensor((1, 6144), torch.bfloat16), ShapeTensor((1, 8), torch.float32),
                       ShapeTensor((1, 8), torch.int32))
                self.assertFalse(builder._inactive_expert_groups)
                # BlockRT receives the TP MoE skip request at capture, then
                # normalizes the entire session if either UB node is present.
                skip = RuntimePlan(callback="libskip_inactive_callback.so", num_experts=256,
                                   skip_steps=2, moe_experts_per_tile=8)
                for plan in (RuntimePlan(), skip):
                    for extend in (False, True):
                        with self.subTest(callback=plan.callback, fused_extend=extend):
                            builder.runtime_plan = plan
                            builder._configure_dispatch(fused_extend=extend)
                            self.assertEqual(builder.runtime_plan, RuntimePlan(callback="libdefault_callback.so"))
                            self.assertFalse(builder._inactive_experts_enabled)
                            self.assertEqual(builder._callback_metadata, {})

                tasks = [op.op_type for op in builder._op_table.values()]
                self.assertEqual([op for op in tasks if op in (*gateup.values(), *finalize.values())],
                                 [op for op in (gateup.get(up), finalize.get(down)) if op])
                if not (up and down):
                    continue

                # One decode token expands to eight expert rows. Every output
                # column worker consumes all eight routed rows.
                i, j = list(builder._op_table)[-2:]
                table = builder.tiling_table()
                self.assertEqual((table[i].tilecnt, table[j].tilecnt), (8, 24))
                nodes = {(op, t): (op, t) for op in table for t in range(table[op].tilecnt)}
                edges = {(e.src, e.dst) for e in builder._tile_edges(nodes) if e.src[0] == i and e.dst[0] == j}
                self.assertEqual(edges, {((i, p), (j, c)) for p in range(8) for c in range(24)})

    def test_independent_workers_override_the_session_callback_only_for_their_graph(self):
        custom = RuntimePlan(callback="libprint_callback.so", static_fusion=True)
        self.assertEqual(custom.for_graph(has_moe=True, independent_moe_tiles=True),
                         RuntimePlan(callback="libdefault_callback.so", static_fusion=True))
        self.assertIs(custom.for_graph(has_moe=True), custom)

    def test_explicit_callback_is_preserved_for_contract_validation(self):
        plan = RuntimePlan(callback="libskip_inactive_callback.so")
        self.assertIs(plan.for_graph(has_moe=True), plan)


if __name__ == "__main__":
    unittest.main()
