# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host tests for MoE TileFootprint.partition pipeline, T=120 3D n_tiles, and routing provenance."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import struct
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from triton_dist.language.extra.ascend.device_export import DeviceFunction
from triton_dist.mega_kernel_ascend.models_blade.decentralized_graph import (
    collect_decentralized_ops,
    lower_tilegraph_to_tasks,
)
from triton_dist.mega_kernel_ascend.models_blade.decentralized_runner import (
    build_static_schedule,
    validate_static_schedule_invariants,
)

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import (
    ReferenceModelBuilder,
    ShapeTensor,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.model_args import (
    ForwardBatchInfo,
    ModelArgsGLM5,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.moe import (
    Glm52MoEExpert,
    Glm52MoESharedExpert,
    MoeInitRouting,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import (
    Glm52Runtime,
    RuntimeModelBuilder,
    RuntimePlan,
)
from triton_dist.mega_kernel_ascend.models_blade.tile_optimizer import VIRTUAL_OP_ID
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._moe_partition import (
    moe_partition_edges_enabled,
)
from triton_dist.mega_triton_kernel.core.tile_graph import EdgeOrigin


def _glm52_moe_args():
    return ModelArgsGLM5(moe_intermediate_size=1024, tp_size=1)


@dataclass(frozen=True)
class _FakePrebuiltCall:
    function: DeviceFunction


def _fake_device_fn(symbol: str, mode: str, content_hash: str) -> DeviceFunction:
    fn = object.__new__(DeviceFunction)
    object.__setattr__(fn, "library", NS(symbol=symbol))
    object.__setattr__(fn, "mode", mode)
    object.__setattr__(fn, "arch", "Ascend950PR_9579")
    object.__setattr__(fn, "content_hash", content_hash)
    return fn


def _fake_exported_calls(builder) -> dict[int, _FakePrebuiltCall]:
    calls = {}
    for op_id, task in builder._op_table.items():
        if not str(task.op_type).startswith(("ascendc_", "planned_ascendc_")):
            calls[int(op_id)] = _FakePrebuiltCall(
                _fake_device_fn(f"ta_{task.op_type}_{op_id}", "aiv", f"h_{task.op_type}_{op_id}")
            )
    return calls


def _real_preds_and_direct_edges(graph, src_op: int, dst_op: int):
    src_tiles = {idx for idx, n in enumerate(graph.nodes) if n.op_id == src_op}
    dst_tiles = {idx for idx, n in enumerate(graph.nodes) if n.op_id == dst_op}
    preds = [set() for _ in graph.nodes]
    edges_to_dst = []
    for edge in graph.edges:
        s, d = int(edge.src), int(edge.dst)
        preds[d].add(s)
        if s in src_tiles and d in dst_tiles:
            edges_to_dst.append(edge)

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

    return src_tiles, dst_tiles, edges_to_dst, real_preds


def _build_captured_routed_block(
    *,
    token_count: int,
    work_domain: str,
    block_n: int | None = None,
    with_shared: bool = False,
    callback: str | None = "libdefault_callback.so",
):
    context = RuntimeContext({}, device="cpu")
    plan = RuntimePlan(
        callback=callback,
        moe_down_work_domain=work_domain,
        moe_down_block_n=block_n,
        moe_gateup_work_domain=work_domain,
        moe_gateup_block_n=block_n,
    )
    builder = RuntimeModelBuilder(
        context=context,
        communication=Mock(),
        prune=False,
        world_size=1,
        runtime_plan=plan,
    )
    if with_shared:
        with patch(
            "triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"
        ), patch(
            "triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context.convert_parameter",
            side_effect=lambda weights, spec, device=None: (
                torch.empty(tuple(int(d) for d in spec.shape), dtype=spec.dtype, device=device or "cpu"),
                spec.name,
            ),
        ), context.capture(builder):
            x = context.tensor((token_count, 6144), torch.bfloat16)
            args = _glm52_moe_args()
            experts = Glm52MoEExpert(builder, args, prefix="layer0.mlp.experts")
            shared_experts = Glm52MoESharedExpert(builder, args, prefix="layer0.mlp.shared_experts")
            topk_w = context.tensor((token_count, 8), torch.float32)
            ids = context.tensor((token_count, 8), torch.int32)
            shared_out = shared_experts(x)
            out = experts(x, topk_w, ids, skip1=shared_out)
        ops_map = {
            "init_op": None,
            "up_op": None,
            "down_op": None,
            "fin_op": None,
        }
        for op_id, task in sorted(builder._op_table.items()):
            ot = str(task.op_type)
            if "init_routing" in ot:
                ops_map["init_op"] = int(op_id)
            elif "gateup" in ot:
                ops_map["up_op"] = int(op_id)
            elif "grouped_matmul_down" in ot or ot == "ascendc_grouped_matmul_w4a8":
                ops_map["down_op"] = int(op_id)
            elif "finalize_routing" in ot:
                ops_map["fin_op"] = int(op_id)
    else:
        with patch(
            "triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"
        ), context.capture(builder):
            x = context.tensor((token_count, 6144), torch.bfloat16)
            ids = context.tensor((token_count, 8), torch.int32)
            expanded, row_idx, ends, xs, active, depend = MoeInitRouting(builder)(x, ids)
            init_op = len(builder._graph._nodes) - 1
            w_up = context.tensor((256, 96, 128, 16, 32), torch.uint8)
            ws_up = context.tensor((256, 2048, 96, 2), torch.uint8)
            _, y, scale, _, ready = builder.make_grouped_matmul_gateup_swiglu_quant(
                expanded, w_up, ends, xs, ws_up, active, depend, token_count=token_count,
            )
            up_op = len(builder._graph._nodes) - 1
            w_dn = context.tensor((256, 16, 384, 16, 32), torch.uint8)
            ws_dn = context.tensor((256, 6144, 16, 2), torch.uint8)
            down, _ = builder.make_grouped_matmul_w4a8(
                y, w_dn, ends, scale, ws_dn,
                active_experts=active, expert_depend=ready,
                is_routed_moe_down=True, token_count=token_count,
            )
            down_op = len(builder._graph._nodes) - 1
            topk_w = context.tensor((token_count, 8), torch.float32)
            out = builder.make_moe_finalize_routing_v2(down, row_idx, ids, topk_w)
            fin_op = len(builder._graph._nodes) - 1
            builder.register_inactive_expert_group(init_op, up_op, down_op)
        ops_map = {
            "init_op": init_op,
            "up_op": up_op,
            "down_op": down_op,
            "fin_op": fin_op,
        }

    logical_prepare = builder.prepare

    def prepare(*, plan_only=False, **kwargs):
        if plan_only:
            return logical_prepare(plan_only=True)
        return builder.memory_report()

    with patch.object(builder, "_compile_exported"), \
         patch.object(builder, "prepare", side_effect=prepare):
        builder.compile_pipeline(outputs=(out,))

    return builder, ops_map


class MoePartitionPipelineTests(unittest.TestCase):
    def test_partition_edge_counts_barriers_and_coarse_exclusions(self):
        # 1) whole_expert @ T=120 with MK_MOE_PARTITION_EDGES=1 -> 28 Exact edges (1-to-1)
        with patch.dict(os.environ, {"MK_MOE_PARTITION_EDGES": "1", "MK_MOE_N_TILES_MAX_M": "64"}):
            builder, ops_map = _build_captured_routed_block(token_count=120, work_domain="whole_expert")
            self.addCleanup(builder.close)
            graph = builder._tilegraph()
            init_tiles, up_tiles, _, real_preds_up = _real_preds_and_direct_edges(
                graph, ops_map["init_op"], ops_map["up_op"]
            )
            _, down_tiles, up_to_dn, real_preds_fin = _real_preds_and_direct_edges(
                graph, ops_map["up_op"], ops_map["down_op"]
            )
            fin_tiles = {idx for idx, n in enumerate(graph.nodes) if n.op_id == ops_map["fin_op"]}
            self.assertEqual(len(up_tiles), 28)
            self.assertEqual(len(down_tiles), 28)
            self.assertEqual(len(up_to_dn), 28)
            self.assertTrue(all(e.origin == EdgeOrigin.Exact for e in up_to_dn))
            coarse_pairs = {(int(src), int(dst)) for src, dst in graph.coarse_bindings}
            self.assertNotIn((ops_map["up_op"], ops_map["down_op"]), coarse_pairs)
            for ut in up_tiles:
                self.assertTrue(init_tiles.issubset(real_preds_up(ut)))
            for ft in fin_tiles:
                self.assertTrue(down_tiles.issubset(real_preds_fin(ft)))

        # 2) MK_MOE_PARTITION_EDGES=0 falls back to all-to-all
        with patch.dict(os.environ, {"MK_MOE_PARTITION_EDGES": "0", "MK_MOE_N_TILES_MAX_M": "64"}):
            builder_off, ops_off = _build_captured_routed_block(token_count=120, work_domain="whole_expert")
            self.addCleanup(builder_off.close)
            graph_off = builder_off._tilegraph()
            _, _, up_to_dn_off, real_preds_off = _real_preds_and_direct_edges(
                graph_off, ops_off["up_op"], ops_off["down_op"]
            )
            down_tiles_off = {idx for idx, n in enumerate(graph_off.nodes) if n.op_id == ops_off["down_op"]}
            up_tiles_off = {idx for idx, n in enumerate(graph_off.nodes) if n.op_id == ops_off["up_op"]}
            for dt in down_tiles_off:
                self.assertEqual(up_tiles_off & real_preds_off(dt), up_tiles_off)
            self.assertLessEqual(len(up_to_dn_off), 784)

        # 3) expert_n_tiles @ T=120 with MK_MOE_N_TILES_MAX_M=4096 and P=1 (784), P=4 (196), P=7 (112)
        for p, expected_edges, expected_origin in (
            (1, 784, EdgeOrigin.Conservative),
            (4, 196, EdgeOrigin.Exact),
            (7, 112, EdgeOrigin.Exact),
        ):
            with self.subTest(num_partitions=p), patch.dict(
                os.environ,
                {
                    "MK_MOE_PARTITION_EDGES": "1",
                    "MK_MOE_N_TILES_MAX_M": "4096",
                    "MK_MOE_N_TILES_PARTITIONS": str(p),
                },
            ):
                b_p, o_p = _build_captured_routed_block(
                    token_count=120, work_domain="expert_n_tiles", block_n=512
                )
                self.addCleanup(b_p.close)
                g_p = b_p._tilegraph()
                up_p, dn_p, edges_p, real_preds_p = _real_preds_and_direct_edges(
                    g_p, o_p["up_op"], o_p["down_op"]
                )
                if p == 1:
                    for dt in dn_p:
                        self.assertEqual(up_p & real_preds_p(dt), up_p)
                else:
                    self.assertEqual(len(edges_p), expected_edges)
                    self.assertTrue(all(e.origin == expected_origin for e in edges_p))
                    coarse_pairs_p = {(int(src), int(dst)) for src, dst in g_p.coarse_bindings}
                    self.assertNotIn((o_p["up_op"], o_p["down_op"]), coarse_pairs_p)

    def test_partition_edges_default_gating_and_env_override(self):
        env_clean = {k: v for k, v in os.environ.items() if k != "MK_MOE_PARTITION_EDGES"}
        with patch.dict(os.environ, env_clean, clear=True):
            self.assertFalse(moe_partition_edges_enabled("aicpu"))
            self.assertTrue(moe_partition_edges_enabled("decentralized"))

            # AICPU defaults to conservative whole-expert barrier (partition edges OFF).
            b_aicpu, o_aicpu = _build_captured_routed_block(
                token_count=120,
                work_domain="whole_expert",
                callback="libdefault_callback.so",
            )
            self.addCleanup(b_aicpu.close)
            g_aicpu = b_aicpu._tilegraph()
            up_ai, dn_ai, _, real_preds_ai = _real_preds_and_direct_edges(
                g_aicpu, o_aicpu["up_op"], o_aicpu["down_op"]
            )
            for dt in dn_ai:
                self.assertEqual(up_ai & real_preds_ai(dt), up_ai)
            self.assertIn(
                (o_aicpu["up_op"], o_aicpu["down_op"]),
                {(int(src), int(dst)) for src, dst in g_aicpu.coarse_bindings},
            )

            # Explicit MK_MOE_PARTITION_EDGES=1 still overrides AICPU default.
            with patch.dict(os.environ, {"MK_MOE_PARTITION_EDGES": "1"}):
                self.assertTrue(moe_partition_edges_enabled("aicpu"))
                b_ovr, o_ovr = _build_captured_routed_block(
                    token_count=120,
                    work_domain="whole_expert",
                    callback="libdefault_callback.so",
                )
                self.addCleanup(b_ovr.close)
                g_ovr = b_ovr._tilegraph()
                _, _, edges_ovr, _ = _real_preds_and_direct_edges(
                    g_ovr, o_ovr["up_op"], o_ovr["down_op"]
                )
                self.assertEqual(len(edges_ovr), 28)
                self.assertTrue(all(e.origin == EdgeOrigin.Exact for e in edges_ovr))

    def test_partition_edges_fallback_when_routing_tensors_differ(self):
        with patch.dict(
            os.environ,
            {
                "MK_MOE_PARTITION_EDGES": "1",
                "MK_MOE_N_TILES_MAX_M": "4096",
                "MK_MOE_N_TILES_PARTITIONS": "4",
            },
        ):
            context = RuntimeContext({}, device="cpu")
            plan = RuntimePlan(
                callback="libdefault_callback.so",
                moe_down_work_domain="expert_n_tiles",
                moe_down_block_n=512,
                moe_gateup_work_domain="expert_n_tiles",
                moe_gateup_block_n=512,
            )
            builder = RuntimeModelBuilder(
                context=context,
                communication=Mock(),
                prune=False,
                world_size=1,
                runtime_plan=plan,
            )
            self.addCleanup(builder.close)
            with patch(
                "triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"
            ), context.capture(builder):
                ends_up = context.tensor((256,), torch.int64)
                ends_dn = context.tensor((256,), torch.int64)
                active = context.tensor((257,), torch.int32)
                dep_up = context.tensor((256,), torch.int64)
                x = context.tensor((960, 6144), torch.float8_e4m3fn)
                xs = context.tensor((960, 96, 2), torch.uint8)
                w_up = context.tensor((256, 96, 128, 16, 32), torch.uint8)
                ws_up = context.tensor((256, 2048, 96, 2), torch.uint8)
                _, y, scale, _, ready = builder.make_grouped_matmul_gateup_swiglu_quant(
                    x, w_up, ends_up, xs, ws_up, active, dep_up, token_count=120,
                )
                up_op = len(builder._graph._nodes) - 1
                w_dn = context.tensor((256, 16, 384, 16, 32), torch.uint8)
                ws_dn = context.tensor((256, 6144, 16, 2), torch.uint8)
                down = builder.make_grouped_matmul_w4a8(
                    y, w_dn, ends_dn, scale, ws_dn,
                    active_experts=active, expert_depend=ready,
                    is_routed_moe_down=True, token_count=120,
                )[0]
                down_op = len(builder._graph._nodes) - 1

            logical_prepare = builder.prepare

            def prepare(*, plan_only=False, **kwargs):
                return logical_prepare(plan_only=True) if plan_only else builder.memory_report()

            with patch.object(builder, "_compile_exported"), \
                 patch.object(builder, "prepare", side_effect=prepare):
                builder.compile_pipeline(outputs=(down,))

            graph = builder._tilegraph()
            up_tiles, down_tiles, up_to_dn, real_preds = _real_preds_and_direct_edges(
                graph, up_op, down_op
            )
            self.assertLessEqual(len(up_to_dn), 28 * 28)
            for dt in down_tiles:
                self.assertEqual(up_tiles & real_preds(dt), up_tiles)
            self.assertIn(
                (up_op, down_op),
                {(int(src), int(dst)) for src, dst in graph.coarse_bindings},
            )

    def test_t120_m960_n_tiles_tiling_and_blockn_validation(self):
        hw = HardwareProfile.pinned("950")
        with patch.dict(
            os.environ,
            {
                "MK_MOE_N_TILES_MAX_M": "4096",
                "MK_MOE_N_TILES_PARTITIONS": "4",
            },
        ):
            builder = ReferenceModelBuilder(
                hardware=hw,
                tiling_options=TilingOptions(prune=False),
                moe_gateup_work_domain="expert_n_tiles",
                moe_down_work_domain="expert_n_tiles",
            )
            self.addCleanup(builder.finalize)
            args = _glm52_moe_args()
            expert = Glm52MoEExpert(builder, args, prefix="layer0.mlp")
            x = ShapeTensor((120, 6144), torch.bfloat16)
            topk = ShapeTensor((120, 8), torch.float32)
            ids = ShapeTensor((120, 8), torch.int32)
            expert(x, topk, ids)

            op_types = [builder._op_types[idx] for idx in sorted(builder._op_types)]
            self.assertIn("ascendc_grouped_matmul_gateup_swiglu_n_tiles", op_types)
            self.assertIn("ascendc_grouped_matmul_down_n_tiles", op_types)
            gu_op = op_types.index("ascendc_grouped_matmul_gateup_swiglu_n_tiles")
            dn_op = op_types.index("ascendc_grouped_matmul_down_n_tiles")

            self.assertEqual(builder._moe_gateup_selected_domains[-1]["block_n"], 512)
            self.assertEqual(builder._moe_down_selected_domains[-1]["block_n"], 1024)
            self.assertEqual(
                struct.unpack("<7Q", builder._tiling[gu_op].packed_args[:56]),
                (960, 2048, 6144, 256, 28, 512, 4),
            )
            self.assertEqual(
                struct.unpack("<7Q", builder._tiling[dn_op].packed_args[:56]),
                (960, 6144, 1024, 256, 28, 1024, 4),
            )

            w = ShapeTensor((256, 96, 128, 16, 32), torch.uint8)
            ends = ShapeTensor((256,), torch.int64)
            ws = ShapeTensor((256, 2048, 96, 2), torch.uint8)
            act = ShapeTensor((257,), torch.int32)
            dep = ShapeTensor((256,), torch.int64)
            with self.assertRaises(ValueError):
                builder.make_grouped_matmul_gateup_swiglu_quant(
                    ShapeTensor((960, 6144), torch.float8_e4m3fn),
                    w,
                    ends,
                    ShapeTensor((960, 96, 2), torch.uint8),
                    ws,
                    act,
                    dep,
                    token_count=120,
                    block_n=192,
                    strict=True,
                )

    def test_partition_edges_fallback_on_external_partial_slice_mutation(self):
        hw = HardwareProfile.pinned("950")
        with patch.dict(
            os.environ,
            {
                "MK_MOE_N_TILES_MAX_M": "4096",
                "MK_MOE_N_TILES_PARTITIONS": "4",
                "MK_MOE_PARTITION_EDGES": "1",
            },
        ):
            builder = ModelBuilder(
                memory_policy="external",
                hardware=hw,
                tiling_options=TilingOptions(prune=False),
            )
            self.addCleanup(builder.finalize)
            with patch(
                "triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"
            ):
                x = torch.empty((960, 6144), dtype=torch.float8_e4m3fn)
                w_up = torch.empty((256, 96, 128, 16, 32), dtype=torch.uint8)
                xs = torch.empty((960, 96, 2), dtype=torch.uint8)
                ws_up = torch.empty((256, 2048, 96, 2), dtype=torch.uint8)
                ends = torch.zeros((256,), dtype=torch.int64)
                active = torch.zeros((257,), dtype=torch.int32)
                dep_up = torch.zeros((256,), dtype=torch.int64)
                gate_up = torch.empty((960, 2048), dtype=torch.bfloat16)
                y = torch.empty((960, 1024), dtype=torch.float8_e4m3fn)
                y_scale = torch.empty((960, 16, 2), dtype=torch.uint8)
                y_origin = torch.empty((960, 1024), dtype=torch.bfloat16)
                ready_up = torch.zeros((256,), dtype=torch.int64)
                up_op = builder.make_ascendc_grouped_matmul_gateup_swiglu_quant_n_tiles(
                    x, w_up, ends, xs, ws_up, active, dep_up,
                    gate_up, y, y_scale, y_origin, ready_up,
                    dispatch_workers=28, block_n=512, num_partitions=4,
                )
                # Intermediate partial slice write mutates ends[:1] while leaving full ends data_ptr unchanged.
                ends_prefix_src = torch.zeros((1, 2), dtype=torch.float32)
                builder.make_ascendc_abs(ends_prefix_src, ends[:1].view(torch.float32).reshape(1, 2))
                w_dn = torch.empty((256, 16, 384, 16, 32), dtype=torch.uint8)
                ws_dn = torch.empty((256, 6144, 16, 2), dtype=torch.uint8)
                dn_out = torch.empty((960, 6144), dtype=torch.bfloat16)
                ready_dn = torch.zeros((256,), dtype=torch.int64)
                down_op = builder.make_ascendc_grouped_matmul_down_n_tiles(
                    y, w_dn, ends, y_scale, ws_dn, active, ready_up,
                    dn_out, ready_dn,
                    dispatch_workers=28, block_n=512, num_partitions=4,
                )
            graph = builder._tilegraph()
            up_tiles, down_tiles, up_to_dn, real_preds = _real_preds_and_direct_edges(
                graph, up_op, down_op
            )
            self.assertEqual(len(up_to_dn), 28 * 28)
            for dt in down_tiles:
                self.assertEqual(up_tiles & real_preds(dt), up_tiles)

    def test_partition_edges_fallback_on_planned_disjoint_producer_slices(self):
        with patch.dict(
            os.environ,
            {
                "MK_MOE_N_TILES_MAX_M": "4096",
                "MK_MOE_N_TILES_PARTITIONS": "4",
                "MK_MOE_PARTITION_EDGES": "1",
            },
        ):
            context = RuntimeContext({}, device="cpu")
            plan = RuntimePlan(
                callback="libdefault_callback.so",
                moe_down_work_domain="expert_n_tiles",
                moe_down_block_n=512,
                moe_gateup_work_domain="expert_n_tiles",
                moe_gateup_block_n=512,
            )
            builder = RuntimeModelBuilder(
                context=context,
                communication=Mock(),
                prune=False,
                world_size=1,
                runtime_plan=plan,
            )
            self.addCleanup(builder.close)
            with patch(
                "triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"
            ), context.capture(builder):
                big_in = context.tensor((1024,), torch.int32)
                big_ends = context.tensor((1024,), torch.int32)
                ModelBuilder.make_abs(builder, big_in, big_ends)
                ends_all = big_ends.view(torch.int64)
                ends_up = ends_all[:256]
                ends_dn = ends_all[256:]
                active = context.tensor((257,), torch.int32)
                dep_up = context.tensor((256,), torch.int64)
                x = context.tensor((960, 6144), torch.float8_e4m3fn)
                xs = context.tensor((960, 96, 2), torch.uint8)
                w_up = context.tensor((256, 96, 128, 16, 32), torch.uint8)
                ws_up = context.tensor((256, 2048, 96, 2), torch.uint8)
                _, y, scale, _, ready = builder.make_grouped_matmul_gateup_swiglu_quant(
                    x, w_up, ends_up, xs, ws_up, active, dep_up, token_count=120,
                )
                up_op = len(builder._graph._nodes) - 1
                w_dn = context.tensor((256, 16, 384, 16, 32), torch.uint8)
                ws_dn = context.tensor((256, 6144, 16, 2), torch.uint8)
                down = builder.make_grouped_matmul_w4a8(
                    y, w_dn, ends_dn, scale, ws_dn,
                    active_experts=active, expert_depend=ready,
                    is_routed_moe_down=True, token_count=120,
                )[0]
                down_op = len(builder._graph._nodes) - 1

            logical_prepare = builder.prepare

            def prepare(*, plan_only=False, **kwargs):
                return logical_prepare(plan_only=True) if plan_only else builder.memory_report()

            with patch.object(builder, "_compile_exported"), \
                 patch.object(builder, "prepare", side_effect=prepare):
                builder.compile_pipeline(outputs=(down,))

            graph = builder._tilegraph()
            up_tiles, down_tiles, up_to_dn, real_preds = _real_preds_and_direct_edges(
                graph, up_op, down_op
            )
            self.assertLessEqual(len(up_to_dn), 28 * 28)
            for dt in down_tiles:
                self.assertEqual(up_tiles & real_preds(dt), up_tiles)
            self.assertIn(
                (up_op, down_op),
                {(int(src), int(dst)) for src, dst in graph.coarse_bindings},
            )

    def test_partition_edges_planned_managed_tensorref_routing(self):
        hw = HardwareProfile.pinned("950")
        with patch.dict(
            os.environ,
            {
                "MK_MOE_N_TILES_MAX_M": "4096",
                "MK_MOE_N_TILES_PARTITIONS": "4",
                "MK_MOE_PARTITION_EDGES": "1",
            },
        ):
            for shared_refs in (True, False):
                with self.subTest(shared_refs=shared_refs):
                    builder = ModelBuilder(
                        memory_policy="planned",
                        hardware=hw,
                        tiling_options=TilingOptions(prune=False),
                    )
                    self.addCleanup(builder.finalize)
                    with patch(
                        "triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"
                    ):
                        x = builder.managed_input("x", shape=(960, 6144), dtype=torch.float8_e4m3fn, device="cpu")
                        w_up = builder.managed_input("w_up", shape=(256, 96, 128, 16, 32), dtype=torch.uint8, device="cpu")
                        xs = builder.managed_input("xs", shape=(960, 96, 2), dtype=torch.uint8, device="cpu")
                        ws_up = builder.managed_input("ws_up", shape=(256, 2048, 96, 2), dtype=torch.uint8, device="cpu")
                        ends_up = builder.managed_input("ends_up", shape=(256,), dtype=torch.int64, device="cpu")
                        ends_dn = ends_up if shared_refs else builder.managed_input("ends_dn", shape=(256,), dtype=torch.int64, device="cpu")
                        active = builder.managed_input("active", shape=(257,), dtype=torch.int32, device="cpu")
                        dep_up = builder.managed_input("dep_up", shape=(256,), dtype=torch.int64, device="cpu")
                        gate_up = builder.intermediate("gate_up", shape=(960, 2048), dtype=torch.bfloat16, device="cpu")
                        y = builder.intermediate("y", shape=(960, 1024), dtype=torch.float8_e4m3fn, device="cpu")
                        y_scale = builder.intermediate("y_scale", shape=(960, 16, 2), dtype=torch.uint8, device="cpu")
                        y_origin = builder.intermediate("y_origin", shape=(960, 1024), dtype=torch.bfloat16, device="cpu")
                        ready_up = builder.intermediate("ready_up", shape=(256,), dtype=torch.int64, device="cpu")
                        up_op = builder.make_ascendc_grouped_matmul_gateup_swiglu_quant_n_tiles(
                            x, w_up, ends_up, xs, ws_up, active, dep_up,
                            gate_up, y, y_scale, y_origin, ready_up,
                            dispatch_workers=28, block_n=512, num_partitions=4,
                        )
                        w_dn = builder.managed_input("w_dn", shape=(256, 16, 384, 16, 32), dtype=torch.uint8, device="cpu")
                        ws_dn = builder.managed_input("ws_dn", shape=(256, 6144, 16, 2), dtype=torch.uint8, device="cpu")
                        dn_out = builder.intermediate("dn_out", shape=(960, 6144), dtype=torch.bfloat16, device="cpu")
                        ready_dn = builder.intermediate("ready_dn", shape=(256,), dtype=torch.int64, device="cpu")
                        down_op = builder.make_ascendc_grouped_matmul_down_n_tiles(
                            y, w_dn, ends_dn, y_scale, ws_dn, active, ready_up,
                            dn_out, ready_dn,
                            dispatch_workers=28, block_n=512, num_partitions=4,
                        )
                    graph = builder._tilegraph()
                    up_tiles, down_tiles, up_to_dn, real_preds = _real_preds_and_direct_edges(
                        graph, up_op, down_op
                    )
                    if shared_refs:
                        self.assertEqual(len(up_to_dn), 28 * 7)
                    else:
                        self.assertLessEqual(len(up_to_dn), 28 * 28)
                        for dt in down_tiles:
                            self.assertEqual(up_tiles & real_preds(dt), up_tiles)
                        self.assertIn(
                            (up_op, down_op),
                            {(int(src), int(dst)) for src, dst in graph.coarse_bindings},
                        )

    def test_runtime_graph_cache_key_tracks_partition_and_affinity_env(self):
        rt = object.__new__(Glm52Runtime)
        rt.ep_size = 1
        rt.ep_rank = 0
        rt.runtime_plan = RuntimePlan(execution_backend="decentralized")
        ids = torch.zeros((120,), dtype=torch.int32)
        info = ForwardBatchInfo(batch_size=1, num_blocks=1, mask_type=0)

        with patch.dict(
            os.environ,
            {
                "MK_MOE_PARTITION_EDGES": "0",
                "MK_MOE_N_TILES_PARTITIONS": "1",
                "MK_DEC_MOE_AFFINITY": "0",
            },
        ):
            k_base = rt._graph_cache_key(ids, info)
            json.dumps(k_base[:-1])

        with patch.dict(
            os.environ,
            {
                "MK_MOE_PARTITION_EDGES": "1",
                "MK_MOE_N_TILES_PARTITIONS": "4",
                "MK_DEC_MOE_AFFINITY": "1",
            },
        ):
            k_opt = rt._graph_cache_key(ids, info)
            json.dumps(k_opt[:-1])

        self.assertNotEqual(k_base[:-1], k_opt[:-1])
        self.assertEqual(k_base[-1], k_opt[-1])

    def test_partition_edges_preserve_cross_edges_for_shifted_views_and_custom_abs(self):
        hw = HardwareProfile.pinned("950")
        with patch.dict(
            os.environ,
            {
                "MK_MOE_N_TILES_MAX_M": "4096",
                "MK_MOE_N_TILES_PARTITIONS": "2",
                "MK_MOE_PARTITION_EDGES": "1",
            },
        ):
            # Case A: Shifted activation views across GateUp -> Down must retain full cross-partition edges.
            b_shift = ModelBuilder(
                memory_policy="external",
                hardware=hw,
                tiling_options=TilingOptions(prune=False),
            )
            self.addCleanup(b_shift.finalize)
            with patch(
                "triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"
            ):
                x = torch.empty((960, 6144), dtype=torch.float8_e4m3fn)
                w_up = torch.empty((256, 96, 128, 16, 32), dtype=torch.uint8)
                xs = torch.empty((960, 96, 2), dtype=torch.uint8)
                ws_up = torch.empty((256, 2048, 96, 2), dtype=torch.uint8)
                ends = torch.zeros((256,), dtype=torch.int64)
                active = torch.zeros((257,), dtype=torch.int32)
                dep_up = torch.zeros((256,), dtype=torch.int64)
                gate_up = torch.empty((960, 2048), dtype=torch.bfloat16)
                y_arena = torch.empty((961, 1024), dtype=torch.float8_e4m3fn)
                y_up = y_arena[:960]
                y_dn = y_arena[1:961]
                ys_arena = torch.empty((961, 16, 2), dtype=torch.uint8)
                ys_up = ys_arena[:960]
                ys_dn = ys_arena[1:961]
                y_origin = torch.empty((960, 1024), dtype=torch.bfloat16)
                ready_up = torch.zeros((256,), dtype=torch.int64)
                up_op = b_shift.make_ascendc_grouped_matmul_gateup_swiglu_quant_n_tiles(
                    x, w_up, ends, xs, ws_up, active, dep_up,
                    gate_up, y_up, ys_up, y_origin, ready_up,
                    dispatch_workers=28, block_n=512, num_partitions=2,
                )
                w_dn = torch.empty((256, 16, 384, 16, 32), dtype=torch.uint8)
                ws_dn = torch.empty((256, 6144, 16, 2), dtype=torch.uint8)
                dn_out = torch.empty((960, 6144), dtype=torch.bfloat16)
                ready_dn = torch.zeros((256,), dtype=torch.int64)
                down_op = b_shift.make_ascendc_grouped_matmul_down_n_tiles(
                    y_dn, w_dn, ends, ys_dn, ws_dn, active, ready_up,
                    dn_out, ready_dn,
                    dispatch_workers=28, block_n=512, num_partitions=2,
                )
            g_shift = b_shift._tilegraph()
            up_t, dn_t, up_to_dn, real_preds = _real_preds_and_direct_edges(
                g_shift, up_op, down_op
            )
            self.assertEqual(len(up_to_dn), 28 * 28)
            for dt in dn_t:
                self.assertEqual(up_t & real_preds(dt), up_t)

            # Case B: Intervening custom_abs wire op_name must resolve op_type cleanly during partition scan.
            b_abs = ModelBuilder(
                memory_policy="external",
                hardware=hw,
                tiling_options=TilingOptions(prune=False),
            )
            self.addCleanup(b_abs.finalize)
            with patch(
                "triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"
            ):
                y_same = torch.empty((960, 1024), dtype=torch.float8_e4m3fn)
                ys_same = torch.empty((960, 16, 2), dtype=torch.uint8)
                up_op2 = b_abs.make_ascendc_grouped_matmul_gateup_swiglu_quant_n_tiles(
                    x, w_up, ends, xs, ws_up, active, dep_up,
                    gate_up, y_same, ys_same, y_origin, ready_up,
                    dispatch_workers=28, block_n=512, num_partitions=2,
                )
                abs_in = torch.zeros((1, 2), dtype=torch.float32)
                abs_out = torch.zeros((1, 2), dtype=torch.float32)
                b_abs.make_ascendc_abs(abs_in, abs_out, op_name="custom_abs")
                down_op2 = b_abs.make_ascendc_grouped_matmul_down_n_tiles(
                    y_same, w_dn, ends, ys_same, ws_dn, active, ready_up,
                    dn_out, ready_dn,
                    dispatch_workers=28, block_n=512, num_partitions=2,
                )
            g_abs = b_abs._tilegraph()
            _, _, up_to_dn2, _ = _real_preds_and_direct_edges(g_abs, up_op2, down_op2)
            self.assertEqual(len(up_to_dn2), 28 * 14)

    def test_decentralized_mix_affinity_and_anti_wedging(self):
        with patch.dict(
            os.environ,
            {
                "MK_MOE_PARTITION_EDGES": "1",
                "MK_DEC_MOE_AFFINITY": "1",
                "MK_MOE_N_TILES_MAX_M": "64",
            },
        ):
            b_opt, o_opt = _build_captured_routed_block(
                token_count=120,
                work_domain="whole_expert",
                with_shared=True,
                callback="libdefault_callback.so",
            )
            self.addCleanup(b_opt.close)
            tg_opt = b_opt._tilegraph()
            opgraph_opt = b_opt._graph.export()
            cat_opt = collect_decentralized_ops(b_opt, _fake_exported_calls(b_opt))
            tasks_opt, _ = lower_tilegraph_to_tasks(
                b_opt,
                opgraph_opt,
                tg_opt,
                cat_opt,
                resolve_ptr=lambda tid: 0x100000 + int(tid) * 4096,
                num_core_groups=28,
            )
            sched_opt = build_static_schedule(
                tasks_opt,
                cat_opt.ops,
                num_core_groups=28,
                launch_mode=cat_opt.launch_mode,
                completion_mode="per_role",
                slot_stride=16,
                device="cpu",
            )
            validate_static_schedule_invariants(sched_opt, tasks_opt, cat_opt.ops)

            up_name = cat_opt.model_op_to_spec_name[o_opt["up_op"]]
            dn_name = cat_opt.model_op_to_spec_name[o_opt["down_op"]]
            up_by_id = {t.task_id: t for t in tasks_opt if t.op_name == up_name}
            dn_tasks = [t for t in tasks_opt if t.op_name == dn_name]
            self.assertEqual(len(up_by_id), 28)
            self.assertEqual(len(dn_tasks), 28)
            for dt in dn_tasks:
                gu_deps = [d for d in dt.deps if d in up_by_id]
                self.assertEqual(len(gu_deps), 1)
                up_task = up_by_id[gu_deps[0]]
                self.assertEqual(dt.core_group, up_task.core_group)

            task_by_id = {t.task_id: t for t in tasks_opt}
            up_cgs = {t.core_group: t.task_id for t in up_by_id.values()}
            dn_cgs = {t.core_group: t.task_id for t in dn_tasks}
            self.assertEqual(set(up_cgs.keys()), set(range(28)))
            self.assertEqual(set(dn_cgs.keys()), set(range(28)))
            for cg in range(28):
                q_ids = [
                    t.task_id for t in tasks_opt
                    if t.core_group == cg and t.role == "mix"
                ]
                up_idx = q_ids.index(up_cgs[cg])
                dn_idx = q_ids.index(dn_cgs[cg])
                self.assertLess(up_idx, dn_idx)
                between_ops = [task_by_id[tid].op_name for tid in q_ids[up_idx + 1 : dn_idx]]
                self.assertEqual(between_ops, [])

        for p, max_deps in ((4, 7), (7, 4)):
            with self.subTest(num_partitions=p), patch.dict(
                os.environ,
                {
                    "MK_MOE_PARTITION_EDGES": "1",
                    "MK_DEC_MOE_AFFINITY": "1",
                    "MK_MOE_N_TILES_MAX_M": "4096",
                    "MK_MOE_N_TILES_PARTITIONS": str(p),
                },
            ):
                b_p, o_p = _build_captured_routed_block(
                    token_count=120,
                    work_domain="expert_n_tiles",
                    block_n=512,
                    callback="libdefault_callback.so",
                )
                self.addCleanup(b_p.close)
                tg_p = b_p._tilegraph()
                og_p = b_p._graph.export()
                cat_p = collect_decentralized_ops(b_p, _fake_exported_calls(b_p))
                tasks_p, _ = lower_tilegraph_to_tasks(
                    b_p, og_p, tg_p, cat_p,
                    resolve_ptr=lambda tid: 0x100000 + int(tid) * 4096,
                    num_core_groups=28,
                )
                sched_p = build_static_schedule(
                    tasks_p, cat_p.ops, num_core_groups=28,
                    launch_mode=cat_p.launch_mode, completion_mode="per_role",
                    slot_stride=16, device="cpu",
                )
                validate_static_schedule_invariants(sched_p, tasks_p, cat_p.ops)
                up_name_p = cat_p.model_op_to_spec_name[o_p["up_op"]]
                dn_name_p = cat_p.model_op_to_spec_name[o_p["down_op"]]
                up_ids_p = {t.task_id for t in tasks_p if t.op_name == up_name_p}
                dn_tasks_p = [t for t in tasks_p if t.op_name == dn_name_p]
                for dt in dn_tasks_p:
                    gu_deps = [d for d in dt.deps if d in up_ids_p]
                    self.assertEqual(len(gu_deps), max_deps)


if __name__ == "__main__":
    unittest.main()
