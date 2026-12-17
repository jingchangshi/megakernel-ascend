# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Fused worker ABI, provider capture and device regression cases."""
import struct
import unittest

import torch

from triton_dist.mega_kernel_ascend.models_blade.exports import _make_export_definition
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import ShapeTensor
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import RuntimePlan
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import RuntimeProviderBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions


def tensors(tokens, topk, n, k, skip):
    g = 5
    m = tokens * topk
    return [
        torch.empty(m, k, dtype=torch.float8_e4m3fn),
        torch.empty(g, k // 64, n // 16, 16, 32, dtype=torch.uint8),
        torch.empty(g, dtype=torch.int64),
        torch.empty(m, k // 64, 2, dtype=torch.uint8),
        torch.empty(g, n, k // 32, dtype=torch.uint8),
        torch.empty(g + 1, dtype=torch.int32),
        torch.empty(g, dtype=torch.int64),
        torch.empty(m, dtype=torch.int32),
        torch.empty(tokens, topk, dtype=torch.int32),
        torch.empty(tokens, topk),
        torch.empty(tokens if skip else 0, n, dtype=torch.bfloat16),
        torch.empty(m, n, dtype=torch.bfloat16),
        torch.empty(tokens, n, dtype=torch.bfloat16),
    ]


class FinalizeTests(unittest.TestCase):
    def builder(self, prune=False):
        b = ModelBuilder(prune=prune, hardware=HardwareProfile.pinned("950"))
        self.addCleanup(b.finalize)
        return b

    def test_worker_abi_and_export(self):
        b = self.builder(prune=True)
        for t, n, k, expected_bn, lanes in ((8, 6144, 256, 512, 32), (1, 6144, 256, 256, 24),
                                             (3, 272, 320, 256, 6), (8, 6144, 512, 256, 32)):
            with self.subTest(t=t, n=n, k=k):
                ts = tensors(t, 8, n, k, skip=False)
                ts[10] = None
                op = b.make_grouped_matmul_finalize_ub_w4a8(*ts, routed_scale=2.5)
                tile = b.tiling_table()[op]
                self.assertEqual(tile.packed_args, struct.pack("<8QfII4x", t * 8, n, k, 5, lanes, 8, 0, 0,
                                                              2.5, 2, expected_bn))
                self.assertEqual(tile.tilecnt, lanes)
                self.assertEqual(tile.inner_block["BLOCK_SIZE_K"], 128 if expected_bn == 512 else 256)
                self.assertIsNone(b.tiling_report()[op].fallback_reason)
                self.assertEqual(_make_export_definition(b._op_table[op]).source,
                                 "grouped_matmul_finalize_ub_w4a8_compute(ios, args, tileid, tilecnt)")

    def test_one_device_entry_for_all_launch_geometries(self):
        b = self.builder()
        symbols = set()
        arguments = set()
        for t, topk, n, k, skip, attrs in (
            (8, 8, 6144, 256, True, {}),
            (120, 8, 6144, 256, True, {}),
            (1, 8, 6144, 256, False, {}),
            (3, 3, 272, 320, False, {"fused_tile_n": 128, "pipeline_depth": 1, "dump_intermediates": True}),
        ):
            op = b.make_grouped_matmul_finalize_ub_w4a8(*tensors(t, topk, n, k, skip), **attrs)
            symbols.add(_make_export_definition(b._op_table[op]).symbol)
            arguments.add(b.tiling_table()[op].packed_args)
        self.assertEqual(len(symbols), 1)
        self.assertEqual(len(arguments), 4)

    def test_explicit_controls_and_rejection(self):
        b = self.builder()
        ts = tensors(1, 1, 16, 64, skip=True)
        for kw in ({"fused_tile_n": 64}, {"fused_tile_count": 33}, {"pipeline_depth": 3}):
            with self.assertRaises(ValueError):
                b.make_grouped_matmul_finalize_ub_w4a8(*ts, **kw)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            b.make_grouped_matmul_finalize_ub_w4a8(*ts[:-1], ts[-2])
        op = b.make_grouped_matmul_finalize_ub_w4a8(*ts, fused_tile_n=128, fused_tile_count=3,
                                                    pipeline_depth=1, dump_intermediates=True)
        self.assertEqual(b.tiling_table()[op].packed_args, struct.pack("<8QfII4x", 1, 16, 64, 5, 3, 1, 1, 1,
                                                                     1.0, 1, 128))

    def test_model_providers_and_dependency_edges(self):
        for provider in ("auto", "td", "ascendc"):
            with self.subTest(provider=provider):
                b = RuntimeProviderBuilder(op_backends={"grouped_matmul_finalize_ub": provider,
                                                        "grouped_matmul_gateup_swiglu_quant": "td"},
                                           tiling_options=TilingOptions(prune=False))
                self.addCleanup(b.finalize)
                ts = [ShapeTensor(t.shape, t.dtype) for t in tensors(3, 3, 272, 128, skip=False)]
                up = list(ts[:7])
                up[1] = ShapeTensor((5, 2, 16, 16, 32), torch.uint8)
                up[4] = ShapeTensor((5, 256, 2, 2), torch.uint8)
                _, ts[0], ts[3], _, ts[6] = b.make_grouped_matmul_gateup_swiglu_quant(*up)
                down, y = b.make_grouped_matmul_finalize_ub(*ts[:10], routed_scale=2.5,
                                                            dump_intermediates=True)
                self.assertEqual((down.shape, y.shape), ((9, 272), (3, 272)))
                op = b._op_table[1]
                self.assertIs(op.io_tensors[0][1], ts[1])
                self.assertIs(op.io_tensors[0][6], ts[6])
                expected = ("ascendc_grouped_matmul_w4a8_finalize_ub" if provider == "ascendc"
                            else "grouped_matmul_finalize_ub_w4a8")
                self.assertEqual(op.op_type, expected)
                self.assertEqual(b.tiling_table()[1].packed_args,
                                 struct.pack("<8QfII4x", 9, 272, 128, 5, 6, 3, 0, 1, 2.5, 2, 256))
                workers = b.tiling_table()[0].tilecnt
                nodes = {(0, t): t for t in range(workers)}
                nodes.update({(1, t): workers + t for t in range(6)})
                self.assertEqual({(e.src, e.dst) for e in b._tile_edges(nodes)},
                                 {(p, workers + c) for p in range(workers) for c in range(6)})

    def test_glm_fusion_respects_explicit_and_component_providers(self):
        key = "grouped_matmul_finalize_ub"
        for policy, fused, provider in (
            ({}, True, "ascendc"),
            ({"grouped_matmul_w4a8": "td"}, False, "ascendc"),
            ({"moe_finalize_routing_v2": "td"}, False, "ascendc"),
            ({"grouped_matmul_w4a8": "td", key: "td"}, True, "td"),
            ({key: "auto"}, True, "td"),
        ):
            with self.subTest(policy=policy):
                b = RuntimeProviderBuilder(op_backends=policy)
                self.addCleanup(b.finalize)
                self.assertEqual(b.use_moe_ub(key), fused)
                self.assertEqual(b.provider(key), provider)

    def test_independent_workers_use_ordinary_dispatch(self):
        plan = RuntimePlan(callback="libskip_inactive_callback.so", num_experts=256, skip_steps=1)
        self.assertEqual(plan.for_graph(has_moe=True, independent_moe_tiles=True),
                         RuntimePlan(callback="libdefault_callback.so"))


class FinalizeDeviceTests(unittest.TestCase):
    def test_ordered_routing_and_store_bounds(self):
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            self.skipTest("requires an Ascend 950 NPU")
        for n, k, depth, dump, has_skip in ((272, 320, 1, False, False),
                                            (272, 320, 2, True, True),
                                            (80, 2432, 2, True, False)):
            with self.subTest(n=n, k=k, depth=depth):
                self.check_projection(n, k, depth, dump, has_skip)

    def check_projection(self, n, k, depth, dump, has_skip):
        from triton_dist.mega_kernel_ascend.models_blade.compile_utils import compile_exported
        from triton_dist.mega_kernel_ascend.test.ops.test_grouped_matmul_w4a8_blade import make_inputs, reference

        torch.manual_seed(225)
        device = torch.device("npu", torch.npu.current_device())
        # One worker cycles through the result slots and the final pipeline drain.
        tokens, topk = 3, 3
        ids = torch.tensor([[3, 0, 2], [1, 2, 3], [2, 3, 1]], dtype=torch.int32)
        counts = ids.flatten().bincount(minlength=5).tolist()
        cpu = make_inputs(counts, n, k)
        cpu[3].clamp_(125, 128)
        cpu[4].clamp_(125, 128)
        down_ref = reference(*cpu)
        token_rows = ids.flatten().argsort(stable=True).argsort().reshape(tokens, topk)
        rows = token_rows.T.contiguous().flatten().int()
        weights = torch.randn(tokens, topk)
        weighted = down_ref[token_rows].float() * weights.unsqueeze(-1)
        total = weighted[:, 0]
        for route in range(1, topk):
            total = total + weighted[:, route]
        scaled = (total.bfloat16().float() * 2.5).bfloat16()
        residual = torch.randn(tokens, n).bfloat16()
        inputs = [t.to(device) for t in (*cpu, rows, ids, weights)]
        skip = residual if has_skip else None
        guards = [torch.full((m + 2, n), 17.0, dtype=torch.bfloat16, device=device)
                  for m in (tokens * topk, tokens)]
        down, y = (out[1:-1] for out in guards)
        b = ModelBuilder(hardware=HardwareProfile.pinned("950"), prune=False)
        try:
            b.make_grouped_matmul_finalize_ub_w4a8(
                *inputs, None if skip is None else skip.to(device), down, y,
                routed_scale=2.5, dump_intermediates=dump, pipeline_depth=depth, fused_tile_count=1)
            compile_exported(b)
            b.run(device_id=device.index, callback_path="libdefault_callback.so")
            expected = scaled if skip is None else (scaled.float() + skip.float()).bfloat16()
            self.assertTrue(torch.equal(y.cpu().view(torch.int16), expected.view(torch.int16)))
            diagnostic = down_ref if dump else torch.full_like(down_ref, 17.0)
            self.assertTrue(torch.equal(down.cpu().view(torch.int16), diagnostic.view(torch.int16)))
            for out in guards:
                self.assertTrue((out[[0, -1]].cpu() == 17.0).all())
        finally:
            b.finalize()


if __name__ == "__main__":
    unittest.main()
