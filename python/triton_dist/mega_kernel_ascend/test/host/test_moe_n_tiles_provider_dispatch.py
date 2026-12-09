# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host regression tests for MoE N-tile provider dispatch (`auto` / `td` / `ascendc`)."""
from __future__ import annotations

from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from triton_dist.mega_kernel_ascend.models_blade.memory import LogicalGraph
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.model_args import ForwardBatchInfo
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.moe import Glm52MoEExpert
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import (
    RuntimeModelBuilder,
    RuntimePlan,
    graph_cache_key,
)
from triton_dist.mega_kernel_ascend.models_blade.runtime_artifacts import launch_plan_identity


_CACHED_FAKE_WEIGHTS: dict[tuple[tuple[int, ...], torch.dtype, str], torch.Tensor] = {}


def _cached_tensor(shape, dtype, *, device=None, name="tensor"):
    key = (tuple(int(d) for d in shape), dtype, str(device or "cpu"), name)
    buf = _CACHED_FAKE_WEIGHTS.get(key)
    if buf is None:
        buf = torch.empty(key[0], dtype=dtype, device=device)
        _CACHED_FAKE_WEIGHTS[key] = buf
    return buf


def _fake_convert_parameter(weights, spec, *, device=None):
    del weights
    return _cached_tensor(spec.shape, spec.dtype, device=device, name=spec.name), spec.name


def _small_moe_args():
    return NS(
        n_routed_experts=256,
        hidden_size=6144,
        moe_intermediate_size=1024,
        tp_size=1,
        num_experts_per_tok=8,
        routed_scaling_factor=1.0,
        scoring_func="sigmoid",
        norm_topk_prob=True,
    )


class MoeNTilesProviderDispatchTests(unittest.TestCase):
    def _capture_routed_moe(
        self,
        *,
        token_count: int,
        op_backends: dict[str, str] | None = None,
        runtime_plan: RuntimePlan | None = None,
    ):
        plan = runtime_plan or RuntimePlan(callback="libdefault_callback.so")
        context = RuntimeContext({}, device="cpu")
        builder = RuntimeModelBuilder(
            context=context,
            communication=Mock(),
            prune=False,
            op_backends=op_backends,
            world_size=1,
            runtime_plan=plan,
        )
        self.addCleanup(builder.close)
        args = _small_moe_args()
        with patch(
            "triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"
        ), patch(
            "triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context.convert_parameter",
            side_effect=_fake_convert_parameter,
        ), context.capture(builder):
            expert = Glm52MoEExpert(builder, args, prefix="layer0.mlp")
            x = context.tensor((token_count, args.hidden_size), torch.bfloat16)
            topk = context.tensor((token_count, args.num_experts_per_tok), torch.float32)
            ids = context.tensor((token_count, args.num_experts_per_tok), torch.int32)
            out = expert(x, topk, ids)
        op_types = [builder._op_types[idx] for idx in sorted(builder._op_types)]
        return builder, op_types, out

    def _capture_explicit_callsite(
        self,
        *,
        token_count: int,
        op_backends: dict[str, str] | None = None,
        runtime_plan: RuntimePlan | None = None,
        gateup_work_domain: str | None = None,
        down_work_domain: str | None = None,
    ):
        plan = runtime_plan or RuntimePlan(callback="libdefault_callback.so")
        context = RuntimeContext({}, device="cpu")
        builder = RuntimeModelBuilder(
            context=context,
            communication=Mock(),
            prune=False,
            op_backends=op_backends,
            world_size=1,
            runtime_plan=plan,
        )
        self.addCleanup(builder.close)
        m = token_count * 8
        with patch(
            "triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"
        ), context.capture(builder):
            expanded = context.tensor((m, 6144), torch.float8_e4m3fn)
            w_up = _cached_tensor((256, 96, 128, 16, 32), torch.uint8, name="callsite.w_up")
            ends = context.tensor((256,), torch.int64)
            xs = context.tensor((m, 96, 2), torch.uint8)
            ws_up = _cached_tensor((256, 2048, 96, 2), torch.uint8, name="callsite.ws_up")
            active = context.tensor((257,), torch.int32)
            depend = context.tensor((256,), torch.int64)
            _, y, scale, _, ready = builder.make_grouped_matmul_gateup_swiglu_quant(
                expanded,
                w_up,
                ends,
                xs,
                ws_up,
                active,
                depend,
                token_count=token_count,
                work_domain=gateup_work_domain,
            )
            w_dn = _cached_tensor((256, 16, 384, 16, 32), torch.uint8, name="callsite.w_dn")
            ws_dn = _cached_tensor((256, 6144, 16, 2), torch.uint8, name="callsite.ws_dn")
            down, _ = builder.make_grouped_matmul_w4a8(
                y,
                w_dn,
                ends,
                scale,
                ws_dn,
                active_experts=active,
                expert_depend=ready,
                is_routed_moe_down=True,
                token_count=token_count,
                work_domain=down_work_domain,
            )
        op_types = [builder._op_types[idx] for idx in sorted(builder._op_types)]
        return builder, op_types, down

    def test_t1_auto_down_and_gateup_capture_ascendc_n_tiles(self):
        cases = (
            ("auto_down_only", {"grouped_matmul_w4a8": "auto"}),
            ("auto_gateup_only", {"grouped_matmul_gateup_swiglu_quant": "auto"}),
            (
                "auto_both",
                {
                    "grouped_matmul_w4a8": "auto",
                    "grouped_matmul_gateup_swiglu_quant": "auto",
                },
            ),
            ("default_ascendc", None),
        )
        for token_count in (1, 2, 4, 8):
            for name, op_backends in cases:
                with self.subTest(token_count=token_count, case=name):
                    builder, op_types, _ = self._capture_routed_moe(
                        token_count=token_count, op_backends=op_backends
                    )
                    self.assertIn("ascendc_grouped_matmul_gateup_swiglu_n_tiles", op_types)
                    self.assertIn("ascendc_grouped_matmul_down_n_tiles", op_types)
                    self.assertNotIn("grouped_matmul_w4a8_swiglu_quant", op_types)
                    self.assertNotIn("grouped_matmul_w4a8", op_types)
                    self.assertEqual(
                        builder._moe_gateup_selected_domains[-1]["entry"],
                        "tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles",
                    )
                    self.assertEqual(
                        builder._moe_down_selected_domains[-1]["entry"],
                        "tiled_grouped_matmul_down_w4a8_n_tiles",
                    )

    def test_prefill_multi_token_preserves_auto_td_and_default_ascendc(self):
        both_auto = {
            "grouped_matmul_w4a8": "auto",
            "grouped_matmul_gateup_swiglu_quant": "auto",
        }
        # Within default MK_MOE_N_TILES_MAX_M=4096 (M = T * 8 <= 4096), prefill uses expert_n_tiles.
        for token_count in (16, 32, 120):
            for policy, op_backends in (("auto", both_auto), ("default_ascendc", None)):
                with self.subTest(token_count=token_count, policy=policy):
                    builder, op_types, _ = self._capture_routed_moe(
                        token_count=token_count, op_backends=op_backends
                    )
                    self.assertIn("ascendc_grouped_matmul_gateup_swiglu_n_tiles", op_types)
                    self.assertIn("ascendc_grouped_matmul_down_n_tiles", op_types)
                    self.assertNotIn("grouped_matmul_w4a8_swiglu_quant", op_types)
                    self.assertNotIn("grouped_matmul_w4a8", op_types)
                    self.assertEqual(
                        builder._moe_gateup_selected_domains[-1]["entry"],
                        "tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles",
                    )
                    self.assertEqual(
                        builder._moe_down_selected_domains[-1]["entry"],
                        "tiled_grouped_matmul_down_w4a8_n_tiles",
                    )

        # Above MK_MOE_N_TILES_MAX_M=4096 (T=513, M=4104), auto preserves TD and default preserves whole_expert AscendC.
        for token_count in (513,):
            with self.subTest(token_count=token_count, policy="auto"):
                builder, op_types, _ = self._capture_routed_moe(
                    token_count=token_count, op_backends=both_auto
                )
                self.assertIn("grouped_matmul_w4a8_swiglu_quant", op_types)
                self.assertIn("grouped_matmul_w4a8", op_types)
                self.assertNotIn("ascendc_grouped_matmul_gateup_swiglu_n_tiles", op_types)
                self.assertNotIn("ascendc_grouped_matmul_down_n_tiles", op_types)
                self.assertEqual(builder._moe_gateup_selected_domains, [])
                self.assertEqual(builder._moe_down_selected_domains, [])

            with self.subTest(token_count=token_count, policy="default_ascendc"):
                builder, op_types, _ = self._capture_routed_moe(
                    token_count=token_count, op_backends=None
                )
                self.assertIn("ascendc_grouped_matmul_gateup_swiglu", op_types)
                self.assertIn("ascendc_grouped_matmul_down", op_types)
                self.assertNotIn("grouped_matmul_w4a8_swiglu_quant", op_types)
                self.assertNotIn("grouped_matmul_w4a8", op_types)
                self.assertEqual(
                    builder._moe_gateup_selected_domains[-1]["entry"],
                    "tiled_grouped_matmul_gateup_swiglu_w4a8",
                )
                self.assertEqual(
                    builder._moe_down_selected_domains[-1]["entry"],
                    "tiled_grouped_matmul_down_w4a8",
                )

    def test_independent_and_whole_expert_overrides_under_auto(self):
        both_auto = {
            "grouped_matmul_w4a8": "auto",
            "grouped_matmul_gateup_swiglu_quant": "auto",
        }

        whole_plan = RuntimePlan(
            callback="libdefault_callback.so",
            moe_down_work_domain="whole_expert",
            moe_gateup_work_domain="whole_expert",
        )
        _, whole_ops, _ = self._capture_routed_moe(
            token_count=1, op_backends=both_auto, runtime_plan=whole_plan
        )
        self.assertIn("grouped_matmul_w4a8_swiglu_quant", whole_ops)
        self.assertIn("grouped_matmul_w4a8", whole_ops)

        down_only_plan = RuntimePlan(
            callback="libdefault_callback.so",
            moe_down_work_domain="expert_n_tiles",
            moe_gateup_work_domain="whole_expert",
        )
        b_dn, ops_dn, _ = self._capture_routed_moe(
            token_count=1, op_backends=both_auto, runtime_plan=down_only_plan
        )
        self.assertIn("grouped_matmul_w4a8_swiglu_quant", ops_dn)
        self.assertIn("ascendc_grouped_matmul_down_n_tiles", ops_dn)
        self.assertEqual(b_dn._moe_gateup_selected_domains, [])
        self.assertEqual(
            b_dn._moe_down_selected_domains[-1]["entry"],
            "tiled_grouped_matmul_down_w4a8_n_tiles",
        )

        gu_only_plan = RuntimePlan(
            callback="libdefault_callback.so",
            moe_down_work_domain="whole_expert",
            moe_gateup_work_domain="expert_n_tiles",
        )
        b_gu, ops_gu, _ = self._capture_routed_moe(
            token_count=1, op_backends=both_auto, runtime_plan=gu_only_plan
        )
        self.assertIn("ascendc_grouped_matmul_gateup_swiglu_n_tiles", ops_gu)
        self.assertIn("grouped_matmul_w4a8", ops_gu)
        self.assertEqual(
            b_gu._moe_gateup_selected_domains[-1]["entry"],
            "tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles",
        )
        self.assertEqual(b_gu._moe_down_selected_domains, [])

        _, mixed_dn_auto, _ = self._capture_routed_moe(
            token_count=513, op_backends={"grouped_matmul_w4a8": "auto"}
        )
        self.assertIn("ascendc_grouped_matmul_gateup_swiglu", mixed_dn_auto)
        self.assertIn("grouped_matmul_w4a8", mixed_dn_auto)

        _, mixed_gu_auto, _ = self._capture_routed_moe(
            token_count=513, op_backends={"grouped_matmul_gateup_swiglu_quant": "auto"}
        )
        self.assertIn("grouped_matmul_w4a8_swiglu_quant", mixed_gu_auto)
        self.assertIn("ascendc_grouped_matmul_down", mixed_gu_auto)

    def test_callsite_work_domain_overrides_and_invalid_validation(self):
        both_auto = {
            "grouped_matmul_w4a8": "auto",
            "grouped_matmul_gateup_swiglu_quant": "auto",
        }
        _, ops_to_td, _ = self._capture_explicit_callsite(
            token_count=1,
            op_backends=both_auto,
            runtime_plan=RuntimePlan(callback="libdefault_callback.so"),
            gateup_work_domain="whole_expert",
            down_work_domain="whole_expert",
        )
        self.assertEqual(
            ops_to_td, ["grouped_matmul_w4a8_swiglu_quant", "grouped_matmul_w4a8"]
        )

        _, ops_to_ascendc, _ = self._capture_explicit_callsite(
            token_count=1,
            op_backends=both_auto,
            runtime_plan=RuntimePlan(
                callback="libdefault_callback.so",
                moe_down_work_domain="whole_expert",
                moe_gateup_work_domain="whole_expert",
            ),
            gateup_work_domain="expert_n_tiles",
            down_work_domain="expert_n_tiles",
        )
        self.assertEqual(
            ops_to_ascendc,
            [
                "ascendc_grouped_matmul_gateup_swiglu_n_tiles",
                "ascendc_grouped_matmul_down_n_tiles",
            ],
        )

        for policy in ("auto", "td", "ascendc"):
            with self.subTest(policy=policy, op="gateup"):
                with self.assertRaises(ValueError):
                    self._capture_explicit_callsite(
                        token_count=1,
                        op_backends={"grouped_matmul_gateup_swiglu_quant": policy},
                        gateup_work_domain="invalid",
                    )
            with self.subTest(policy=policy, op="down"):
                with self.assertRaises(ValueError):
                    self._capture_explicit_callsite(
                        token_count=1,
                        op_backends={"grouped_matmul_w4a8": policy},
                        down_work_domain="invalid",
                    )

    def test_explicit_td_rejects_t1_n_tiles_and_allows_whole_or_prefill(self):
        with self.assertRaises(NotImplementedError):
            self._capture_routed_moe(
                token_count=1,
                op_backends={"grouped_matmul_w4a8": "td"},
            )
        with self.assertRaises(NotImplementedError):
            self._capture_routed_moe(
                token_count=1,
                op_backends={"grouped_matmul_gateup_swiglu_quant": "td"},
            )

        whole_plan = RuntimePlan(
            callback="libdefault_callback.so",
            moe_down_work_domain="whole_expert",
            moe_gateup_work_domain="whole_expert",
        )
        both_td = {
            "grouped_matmul_w4a8": "td",
            "grouped_matmul_gateup_swiglu_quant": "td",
        }
        _, ops_t1_whole, _ = self._capture_routed_moe(
            token_count=1, op_backends=both_td, runtime_plan=whole_plan
        )
        self.assertIn("grouped_matmul_w4a8_swiglu_quant", ops_t1_whole)
        self.assertIn("grouped_matmul_w4a8", ops_t1_whole)

        _, ops_t32_whole_td, _ = self._capture_routed_moe(
            token_count=32, op_backends=both_td, runtime_plan=whole_plan
        )
        self.assertIn("grouped_matmul_w4a8_swiglu_quant", ops_t32_whole_td)
        self.assertIn("grouped_matmul_w4a8", ops_t32_whole_td)

        _, ops_t513_td, _ = self._capture_routed_moe(token_count=513, op_backends=both_td)
        self.assertIn("grouped_matmul_w4a8_swiglu_quant", ops_t513_td)
        self.assertIn("grouped_matmul_w4a8", ops_t513_td)

    def test_graph_cache_key_and_launch_plan_identity_reflect_routing(self):
        info = ForwardBatchInfo(batch_size=1, num_blocks=1, mask_type=0)
        k_t1 = graph_cache_key(torch.zeros((1,), dtype=torch.int32), info)
        k_t8 = graph_cache_key(torch.zeros((8,), dtype=torch.int32), info)
        k_t32 = graph_cache_key(torch.zeros((32,), dtype=torch.int32), info)
        self.assertEqual(len({k_t1, k_t8, k_t32}), 3)

        both_auto = {
            "grouped_matmul_w4a8": "auto",
            "grouped_matmul_gateup_swiglu_quant": "auto",
        }

        def plan_id(builder):
            graph = builder._graph.export() if isinstance(builder._graph, LogicalGraph) else builder._graph
            return launch_plan_identity(graph, builder._tilegraph(), builder._pack_tiling_data())

        b_t1_auto, _, _ = self._capture_explicit_callsite(token_count=1, op_backends=both_auto)
        b_t1_default, _, _ = self._capture_explicit_callsite(token_count=1, op_backends=None)
        b_t1_whole, _, _ = self._capture_explicit_callsite(
            token_count=1,
            op_backends=both_auto,
            runtime_plan=RuntimePlan(
                callback="libdefault_callback.so",
                moe_down_work_domain="whole_expert",
                moe_gateup_work_domain="whole_expert",
            ),
        )
        b_t8_auto, _, _ = self._capture_explicit_callsite(token_count=8, op_backends=both_auto)

        id_t1_auto = plan_id(b_t1_auto)
        id_t1_default = plan_id(b_t1_default)
        id_t1_whole = plan_id(b_t1_whole)
        id_t8_auto = plan_id(b_t8_auto)

        self.assertEqual(id_t1_auto, id_t1_default)
        self.assertNotEqual(id_t1_auto, id_t1_whole)
        self.assertNotEqual(id_t1_auto, id_t8_auto)
        self.assertNotEqual(id_t1_whole, id_t8_auto)

    def test_auto_dispatch_keeps_td_for_n_tiles_unsupported_intermediate_width(self):
        context = RuntimeContext({}, device="cpu")
        builder = RuntimeModelBuilder(
            context=context,
            communication=Mock(),
            prune=False,
            op_backends={
                "grouped_matmul_w4a8": "auto",
                "grouped_matmul_gateup_swiglu_quant": "auto",
            },
            world_size=1,
            runtime_plan=RuntimePlan(callback="libdefault_callback.so"),
        )
        self.addCleanup(builder.close)
        args = NS(
            n_routed_experts=256,
            hidden_size=6144,
            moe_intermediate_size=320,
            tp_size=1,
            num_experts_per_tok=8,
            routed_scaling_factor=1.0,
            scoring_func="sigmoid",
            norm_topk_prob=True,
        )
        with patch(
            "triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"
        ), patch(
            "triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context.convert_parameter",
            side_effect=_fake_convert_parameter,
        ), context.capture(builder):
            expert = Glm52MoEExpert(builder, args, prefix="layer0.mlp")
            x = context.tensor((120, args.hidden_size), torch.bfloat16)
            topk = context.tensor((120, args.num_experts_per_tok), torch.float32)
            ids = context.tensor((120, args.num_experts_per_tok), torch.int32)
            expert(x, topk, ids)
        op_types = [builder._op_types[idx] for idx in sorted(builder._op_types)]
        self.assertIn("grouped_matmul_w4a8_swiglu_quant", op_types)


if __name__ == "__main__":
    unittest.main()
