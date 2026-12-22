# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-only checks for the opt-in GLM5.2 expert-parallel graph."""
import os
import unittest
from collections import Counter
from unittest.mock import patch

from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.glm5_2_model import (
    build_glm5_2_graph,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.model_args import (
    ModelArgsGLM5,
)
from triton_dist.mega_kernel_ascend.core.code_generator import make_mega_kernel_src

EP_OPS = (
    "ascendc_moe_metadata_exchange",
    "ascendc_moe_dispatch",
    "ascendc_moe_combine",
)


class MoeEPGraphTest(unittest.TestCase):
    def _build(self, ep_size):
        args = ModelArgsGLM5(num_hidden_layers=4, ep_size=ep_size, ep_rank=0)
        builder, _ = build_glm5_2_graph(args, tokens=8)
        self.addCleanup(builder.finalize)
        return builder

    def test_ep_is_off_by_default(self):
        for gateup_ub in ("0", "1"):
            for finalize_ub in ("0", "1"):
                with self.subTest(gateup_ub=gateup_ub, finalize_ub=finalize_ub), patch.dict(os.environ, {
                    "MK_GLM52_FUSED_GATEUP_SWIGLU": "1",
                    "MK_GLM52_FUSED_GATEUP_UB": gateup_ub,
                    "MK_GLM52_FUSED_DOWN_FINALIZE": finalize_ub,
                }):
                    builder = self._build(ep_size=1)
                    types = Counter(task.op_type for task in builder._op_table.values())
                    for op in EP_OPS:
                        self.assertNotIn(op, types)
                    gateup = ("ascendc_grouped_matmul_w4a8_swiglu_ub" if gateup_ub == "1"
                              else "ascendc_grouped_matmul_gateup_swiglu")
                    down = ("ascendc_grouped_matmul_w4a8_finalize_ub" if finalize_ub == "1"
                            else "ascendc_grouped_matmul_down")
                    self.assertEqual(types[gateup], 1)
                    self.assertEqual(types[down], 1)
                    grouped = next(task for task in builder._op_table.values() if task.op_type == gateup)
                    self.assertEqual(grouped.io_tensors[0][1].shape[0], 256)
                    # Independent UB workers cannot use the expert-lane skip chain.
                    expected_groups = 1 if gateup_ub == finalize_ub == "0" else 0
                    self.assertEqual(len(builder._inactive_expert_groups), expected_groups)

    def test_ep_builds_local_expert_shard(self):
        builder = self._build(ep_size=2)
        types = Counter(task.op_type for task in builder._op_table.values())
        for op in EP_OPS:
            self.assertEqual(types[op], 1)
        grouped = next(task for task in builder._op_table.values()
                       if task.op_type in ("ascendc_grouped_matmul_gateup_swiglu",
                                           "ascendc_grouped_matmul_w4a8_swiglu_ub",
                                           "ascendc_grouped_matmul_w4a8",
                                           "ascendc_grouped_matmul_down"))
        self.assertEqual(grouped.io_tensors[0][1].shape[0], 128)
        # EP uses the ordinary callback; inactive-expert tile skipping is
        # intentionally not registered because Dispatch feeds the local GMM.
        self.assertEqual(len(builder._inactive_expert_groups), 0)
        source = make_mega_kernel_src(builder._op_table)
        for op in ("moe_metadata_exchange", "moe_dispatch", "moe_combine"):
            self.assertEqual(source.count(op), 1)

    def test_mtp_ep_builds_local_expert_shard(self):
        import torch
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import (
            ShapeOnlyContext,
        )
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import (
            ReferenceModelBuilder, tensor,
        )
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.glm5_2_model import (
            _make_batch,
        )
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.modules.glm5_2_mtp import (
            Glm52MTPModel,
        )
        from triton_dist.mega_kernel_ascend.models_blade.tiling import (
            HardwareProfile, TilingOptions,
        )

        args = ModelArgsGLM5(num_hidden_layers=4, ep_size=2, ep_rank=0)
        builder = ReferenceModelBuilder(
            auto_declare=False, hardware=HardwareProfile.pinned("950"),
            tiling_options=TilingOptions(prune=True))
        self.addCleanup(builder.finalize)
        context = ShapeOnlyContext()
        with context.activate():
            model = Glm52MTPModel(builder, args)
            info = _make_batch(args, 8)
            ids = tensor((8,), torch.int32, name="mtp_ids")
            positions = tensor((8,), torch.int32, name="mtp_positions")
            previous = tensor((8, args.hidden_size), torch.bfloat16, name="mtp_prev")
            model.forward(info, positions, model.embedding(ids), previous)
        builder.model_context = context
        types = Counter(task.op_type for task in builder._op_table.values())
        for op in EP_OPS:
            self.assertEqual(types[op], 1)
        grouped = next(task for task in builder._op_table.values()
                       if task.op_type in ("ascendc_grouped_matmul_gateup_swiglu",
                                           "ascendc_grouped_matmul_w4a8_swiglu_ub",
                                           "ascendc_grouped_matmul_w4a8",
                                           "ascendc_grouped_matmul_down"))
        self.assertEqual(grouped.io_tensors[0][1].shape[0], 128)
        self.assertEqual(len(builder._inactive_expert_groups), 0)

    def test_mtp_ep_loads_per_expert_shards_on_rank_one(self):
        import torch
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.mtp_weights import (
            prepare_mtp_weights,
        )

        args = ModelArgsGLM5(num_hidden_layers=4, n_routed_experts=4, ep_size=2, ep_rank=1)
        prefix = "model.layers.4.mlp.experts."

        def weight(expert, offset):
            return torch.full((1, 2), expert + offset, dtype=torch.uint8)

        expected_up = torch.stack([torch.cat((weight(e, 0), weight(e, 10))) for e in (2, 3)])
        expected_down = torch.stack([weight(e, 20) for e in (2, 3)])
        for numbering, experts in (
            ("full", {0: 0, 1: 1, 2: 2, 3: 3}),
            ("global shard", {2: 2, 3: 3}),
            ("local shard", {0: 2, 1: 3}),
        ):
            with self.subTest(numbering=numbering):
                weights = {
                    f"{prefix}{expert_id}.{projection}.{suffix}": weight(expert, offset)
                    for expert_id, expert in experts.items()
                    for projection, offset in (("gate_proj", 0), ("up_proj", 10), ("down_proj", 20))
                    for suffix in ("weight", "weight_scale")
                }
                mapped = prepare_mtp_weights(weights, args)
                for suffix in ("weight", "weight_scale"):
                    torch.testing.assert_close(mapped[f"{prefix}up_proj.{suffix}"], expected_up)
                    torch.testing.assert_close(mapped[f"{prefix}down_proj.{suffix}"], expected_down)
                if numbering == "local shard":
                    incomplete = {key: value for key, value in weights.items()
                                  if key.startswith(f"{prefix}0.")}
                    with self.assertRaisesRegex(KeyError, "missing MTP MoE expert"):
                        prepare_mtp_weights(incomplete, args)


if __name__ == "__main__":
    unittest.main()
