# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host unit tests for hardware-aware strided-matmul dispatch tile budgets."""
from __future__ import annotations

import os
import threading
import unittest
from unittest.mock import patch

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import RuntimePlan
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingProblem
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._ext_loader import (
    load_op_tiling_ext,
    make_ctx,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._matmul_budget import (
    resolve_matmul_tile_budget,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc.ascendc_matmulA5_fp8_transB import (
    MatmulA5Fp8TransBSpec,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc.ascendc_matmul_lmheadA5 import (
    MatmulLmheadA5Spec,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.types import TilingSelection


def _fp8_problem(
    M: int,
    N: int,
    K: int,
    *,
    hardware=None,
    intended_block_dim: int = 28,
    semantic_attrs=None,
) -> TilingProblem:
    a = torch.empty((M, K), dtype=torch.float8_e4m3fn)
    b = torch.empty((N, K), dtype=torch.float8_e4m3fn)
    sa = torch.empty((M, K // 32), dtype=torch.uint8)
    sb = torch.empty((N, K // 32), dtype=torch.uint8)
    c = torch.empty((M, N), dtype=torch.bfloat16)
    return TilingProblem(
        op_type="ascendc_matmulA5_fp8_transB",
        inputs=(a, b, sa, sb),
        outputs=(c,),
        hardware=hardware,
        intended_block_dim=intended_block_dim,
        semantic_attrs=semantic_attrs,
    )


def _lmhead_problem(
    M: int,
    N: int,
    K: int,
    *,
    hardware=None,
    intended_block_dim: int = 28,
    semantic_attrs=None,
) -> TilingProblem:
    a = torch.empty((M, K), dtype=torch.bfloat16)
    b = torch.empty((N, K), dtype=torch.bfloat16)
    c = torch.empty((M, N), dtype=torch.bfloat16)
    return TilingProblem(
        op_type="ascendc_matmul_lmheadA5",
        inputs=(a, b),
        outputs=(c,),
        hardware=hardware,
        intended_block_dim=intended_block_dim,
        semantic_attrs=semantic_attrs,
    )


class MatmulTileBudgetTests(unittest.TestCase):
    def test_budget_precedence_hardware_widths_and_fallback(self):
        hw950 = HardwareProfile.pinned("950")
        hw910 = HardwareProfile.pinned("910B")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MK_MATMUL_MAX_TILES", None)
            self.assertEqual(resolve_matmul_tile_budget(hw950, 28), 28)
            self.assertEqual(resolve_matmul_tile_budget(hw950, 16), 16)
            self.assertEqual(resolve_matmul_tile_budget(hw950, 56), 28)
            self.assertEqual(resolve_matmul_tile_budget(hw910, 24), 24)
            self.assertEqual(resolve_matmul_tile_budget(hw910, 12), 12)
            self.assertIsNone(resolve_matmul_tile_budget(None, 24))
            self.assertEqual(resolve_matmul_tile_budget(hw950, 28, {"max_tiles": 56}), 56)
            self.assertEqual(resolve_matmul_tile_budget(hw950, 28, {"max_tiles": 0}), 0)

        with patch.dict(os.environ, {"MK_MATMUL_MAX_TILES": "24"}):
            # Env var defers to C++ when no explicit semantic_attrs override is set.
            self.assertIsNone(resolve_matmul_tile_budget(hw950, 28))
            self.assertEqual(resolve_matmul_tile_budget(hw950, 28, {"max_tiles": 28}), 28)

        for bad in (-1, 65536, "28", True):
            with self.assertRaises((TypeError, ValueError)):
                resolve_matmul_tile_budget(hw950, 28, {"max_tiles": bad})

    def test_specs_apply_hardware_budget_without_mutating_env(self):
        fp8_spec = MatmulA5Fp8TransBSpec()
        lm_spec = MatmulLmheadA5Spec()
        hw950 = HardwareProfile.pinned("950")
        hw910 = HardwareProfile.pinned("910B")
        sel = TilingSelection({}, {})

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MK_MATMUL_MAX_TILES", None)
            # Small-tile shapes (<28) stay unpadded (N=2048, tile_count=28 -> TN=96 -> 22 tiles).
            rt_small = fp8_spec.resolve(_fp8_problem(8, 2048, 2048, hardware=hw950, intended_block_dim=28), sel)
            self.assertEqual(rt_small.tilecnt, 22)

            # Large-tile shapes: 950 adapts N-tile to <=28 (TN=256 -> 24 tiles),
            # partial launch width 16 -> 16, 910B -> 24, unknown -> 32.
            self.assertEqual(fp8_spec.resolve(_fp8_problem(8, 6144, 8192, hardware=hw950, intended_block_dim=28), sel).tilecnt, 24)
            self.assertEqual(fp8_spec.resolve(_fp8_problem(8, 6144, 8192, hardware=hw950, intended_block_dim=16), sel).tilecnt, 16)
            self.assertEqual(fp8_spec.resolve(_fp8_problem(8, 6144, 8192, hardware=hw910, intended_block_dim=24), sel).tilecnt, 24)
            self.assertEqual(fp8_spec.resolve(_fp8_problem(8, 6144, 8192, hardware=None, intended_block_dim=28), sel).tilecnt, 32)
            self.assertEqual(fp8_spec.resolve(_fp8_problem(8, 6144, 8192, hardware=hw950, intended_block_dim=28, semantic_attrs={"max_tiles": 48}), sel).tilecnt, 48)
            self.assertEqual(fp8_spec.resolve(_fp8_problem(8, 6144, 8192, hardware=hw950, intended_block_dim=28, semantic_attrs={"max_tiles": 0}), sel).tilecnt, 48)

            # Op-2 cost-minimizing TN + L1_TILE_M=32 checks (T=32, T=120, and N=12288):
            rt_m32 = fp8_spec.resolve(_fp8_problem(32, 6144, 8192, hardware=hw950, intended_block_dim=28), sel)
            self.assertEqual(int(rt_m32.args["TM"]), 32)
            self.assertEqual(int(rt_m32.args["TN"]), 256)
            self.assertEqual(int(rt_m32.tilecnt), 24)
            rt_m120 = fp8_spec.resolve(_fp8_problem(120, 6144, 8192, hardware=hw950, intended_block_dim=28), sel)
            self.assertEqual(int(rt_m120.args["TM"]), 32)
            self.assertEqual(int(rt_m120.args["TN"]), 256)
            self.assertEqual(int(rt_m120.tilecnt), 28)
            rt_gateup = fp8_spec.resolve(_fp8_problem(8, 12288, 6144, hardware=hw950, intended_block_dim=28), sel)
            self.assertEqual(int(rt_gateup.args["TN"]), 256)
            self.assertEqual(int(rt_gateup.tilecnt), 28)

            self.assertEqual(lm_spec.resolve(_lmhead_problem(8, 77440, 6144, hardware=hw950, intended_block_dim=28), sel).tilecnt, 28)
            self.assertEqual(lm_spec.resolve(_lmhead_problem(8, 77440, 6144, hardware=hw950, intended_block_dim=16), sel).tilecnt, 16)
            self.assertEqual(lm_spec.resolve(_lmhead_problem(8, 77440, 6144, hardware=hw910, intended_block_dim=24), sel).tilecnt, 24)
            self.assertEqual(lm_spec.resolve(_lmhead_problem(8, 77440, 6144, hardware=None, intended_block_dim=28), sel).tilecnt, 32)
            self.assertEqual(lm_spec.resolve(_lmhead_problem(8, 77440, 6144, hardware=hw950, intended_block_dim=28, semantic_attrs={"max_tiles": 56}), sel).tilecnt, 56)
            self.assertNotIn("MK_MATMUL_MAX_TILES", os.environ)

    def test_cpp_attr_is_thread_local_and_validates_bounds(self):
        ext = load_op_tiling_ext("matmulA5_fp8_transB")
        a = torch.empty((8, 8192), dtype=torch.float8_e4m3fn)
        b = torch.empty((6144, 8192), dtype=torch.float8_e4m3fn)
        sa = torch.empty((8, 256), dtype=torch.uint8)
        sb = torch.empty((6144, 256), dtype=torch.uint8)
        c = torch.empty((8, 6144), dtype=torch.bfloat16)

        ctx_bad = make_ctx("matmulA5_fp8_transB", [a, b, sa, sb], [c], attrs={"max_tiles": 70000})
        with self.assertRaises(Exception):
            ext.matmulA5_fp8_transB_tiling(ctx_bad)

        # Ensure failure restored thread-local state and concurrent calls do not leak limits.
        results = {}

        def worker(key: str, limit: int | None):
            attrs = None if limit is None else {"max_tiles": limit}
            ctx = make_ctx("matmulA5_fp8_transB", [a, b, sa, sb], [c], attrs=attrs)
            vals = []
            for _ in range(10):
                _, tiles = ext.matmulA5_fp8_transB_tiling(ctx)
                vals.append(int(tiles[0]["repeat"]))
            results[key] = vals

        t1 = threading.Thread(target=worker, args=("t16", 16))
        t2 = threading.Thread(target=worker, args=("t28", 28))
        t3 = threading.Thread(target=worker, args=("tdef", None))
        t1.start(); t2.start(); t3.start()
        t1.join(); t2.join(); t3.join()
        self.assertEqual(results["t16"], [16] * 10)
        self.assertEqual(results["t28"], [24] * 10)
        if os.environ.get("MK_MATMUL_MAX_TILES") is None:
            self.assertEqual(results["tdef"], [32] * 10)

    def test_runtime_plan_cache_key_and_model_builder_budget(self):
        p_auto = RuntimePlan()
        p_28 = RuntimePlan(matmul_max_tiles=28)
        p_32 = RuntimePlan(matmul_max_tiles=32)
        self.assertNotEqual(p_auto.cache_key(), p_28.cache_key())
        self.assertNotEqual(p_28.cache_key(), p_32.cache_key())
        with self.assertRaises(ValueError):
            RuntimePlan(matmul_max_tiles=70000)

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MK_MATMUL_MAX_TILES", None)
            with patch(
                "triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu",
                return_value=None,
            ):
                b950 = ModelBuilder(
                    memory_policy="planned",
                    auto_declare=True,
                    hardware=HardwareProfile.pinned("950"),
                )
                a_lm = torch.empty((8, 6144), dtype=torch.bfloat16)
                w_lm = torch.empty((77440, 6144), dtype=torch.bfloat16)
                c_lm = torch.empty((8, 77440), dtype=torch.bfloat16)
                op_lm = b950.make_ascendc_matmul_lmhead(a_lm, w_lm, c_lm)
                self.assertEqual(b950._tiling[op_lm].tilecnt, 28)

                b_explicit = ModelBuilder(
                    memory_policy="planned",
                    auto_declare=True,
                    hardware=HardwareProfile.pinned("950"),
                    matmul_max_tiles=24,
                )
                op_lm_24 = b_explicit.make_ascendc_matmul_lmhead(a_lm, w_lm, c_lm)
                self.assertEqual(b_explicit._tiling[op_lm_24].tilecnt, 24)
                b950.finalize()
                b_explicit.finalize()

    def test_matmulA5_fp8_honors_env_tile_budget(self):
        ext = load_op_tiling_ext("matmulA5_fp8")
        a = torch.empty((32, 6144), dtype=torch.float8_e4m3fn)
        b = torch.empty((32, 192, 32, 64), dtype=torch.float8_e4m3fn)
        sa = torch.empty((32, 192), dtype=torch.uint8)
        sb = torch.empty((2048, 192), dtype=torch.uint8)
        c = torch.empty((32, 2048), dtype=torch.float32)
        ctx = make_ctx("matmulA5_fp8", [a, b, sa, sb], [c])
        with patch.dict(os.environ, {"MK_MATMUL_MAX_TILES": "2"}):
            _, tiles = ext.matmulA5_fp8_tiling(ctx)
        self.assertEqual(int(tiles[0]["repeat"]), 2)

    def test_matmulA5_fp8_transB_honors_env_when_attr_absent(self):
        ext = load_op_tiling_ext("matmulA5_fp8_transB")
        a = torch.empty((32, 6144), dtype=torch.float8_e4m3fn)
        b = torch.empty((2048, 6144), dtype=torch.float8_e4m3fn)
        sa = torch.empty((32, 192), dtype=torch.uint8)
        sb = torch.empty((2048, 192), dtype=torch.uint8)
        c = torch.empty((32, 2048), dtype=torch.bfloat16)
        ctx = make_ctx("matmulA5_fp8_transB", [a, b, sa, sb], [c])
        with patch.dict(os.environ, {"MK_MATMUL_MAX_TILES": "3"}):
            _, tiles = ext.matmulA5_fp8_transB_tiling(ctx)
        self.assertEqual(int(tiles[0]["repeat"]), 3)

    def test_runtime_plan_cache_key_tracks_mk_matmul_max_tiles_env(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MK_MATMUL_MAX_TILES", None)
            k_unset = RuntimePlan().cache_key()
            os.environ["MK_MATMUL_MAX_TILES"] = "8"
            k_8 = RuntimePlan().cache_key()
            os.environ["MK_MATMUL_MAX_TILES"] = "16"
            k_16 = RuntimePlan().cache_key()
        self.assertNotEqual(k_unset, k_8)
        self.assertNotEqual(k_8, k_16)

    def test_mk_use_matmula5_fp8_respects_td_provider_override(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import ShapeTensor
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.linear import MxFp8Linear
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import (
            RuntimeProviderBuilder,
        )

        with patch.dict(os.environ, {"MK_USE_MATMULA5_FP8": "1"}):
            td_b = RuntimeProviderBuilder(tensor_allocator=None, op_backends={"matmul_mxfp8": "td"})
            self.addCleanup(td_b.finalize)
            x = ShapeTensor((8, 128), torch.float8_e4m3fn)
            xs = ShapeTensor((8, 2, 2), torch.uint8)
            with patch.object(ModelBuilder, "make_matmul_mxfp8", return_value=0) as td_mm, \
                 patch.object(ModelBuilder, "make_ascendc_matmulA5_fp8") as a5_fp8:
                proj = MxFp8Linear(td_b, 128, 64, prefix="p", trans_b=False)
                proj.weight = ShapeTensor((2, 8, 16, 32), torch.float8_e4m3fn)
                proj.weight_scale = ShapeTensor((64, 2, 2), torch.uint8)
                proj(x, xs)
            td_mm.assert_called_once()
            a5_fp8.assert_not_called()

            ref_b = RuntimeProviderBuilder(tensor_allocator=None, op_backends={"matmul_mxfp8": "ascendc"})
            self.addCleanup(ref_b.finalize)
            with patch.object(ModelBuilder, "make_ascendc_matmulA5_fp8", return_value=0) as ref_fp8:
                proj_ref = MxFp8Linear(ref_b, 128, 64, prefix="q", trans_b=False)
                proj_ref.weight = ShapeTensor((2, 8, 16, 32), torch.float8_e4m3fn)
                proj_ref.weight_scale = ShapeTensor((64, 2, 2), torch.uint8)
                proj_ref(x, xs)
            ref_fp8.assert_called_once()

    def test_make_ascendc_matmulA5_fp8_rejects_invalid_operands_before_tiling(self):
        with patch("triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"):
            b950 = ModelBuilder(memory_policy="planned", auto_declare=True, hardware=HardwareProfile.pinned("950"))
            self.addCleanup(b950.finalize)
            a = torch.empty((32, 64), dtype=torch.float8_e4m3fn)
            b = torch.empty((2, 4, 16, 32), dtype=torch.float8_e4m3fn)
            sa = torch.empty((32, 2), dtype=torch.uint8)
            sb = torch.empty((64, 2), dtype=torch.uint8)
            c_bad_dtype = torch.empty((32, 64), dtype=torch.bfloat16)
            with patch.object(b950, "_ascendc_tiling") as mock_tiling:
                with self.assertRaisesRegex(ValueError, "float32"):
                    b950.make_ascendc_matmulA5_fp8(a, b, sa, sb, c_bad_dtype)
                with self.assertRaisesRegex(ValueError, "uint8/e8m0"):
                    b950.make_ascendc_matmulA5_fp8(
                        a, b, torch.empty((32, 2), dtype=torch.float16), sb,
                        torch.empty((32, 64), dtype=torch.float32),
                    )
                with self.assertRaisesRegex(ValueError, "shape mismatch"):
                    b950.make_ascendc_matmulA5_fp8(
                        a, b, sa, sb, torch.empty((32, 128), dtype=torch.float32)
                    )
                mock_tiling.assert_not_called()
            if hasattr(torch, "float8_e8m0fnu"):
                b_e8m0 = ModelBuilder(memory_policy="planned", auto_declare=True, hardware=HardwareProfile.pinned("950"))
                self.addCleanup(b_e8m0.finalize)
                op_id = b_e8m0.make_ascendc_matmulA5_fp8(
                    a,
                    b,
                    sa.view(torch.float8_e8m0fnu),
                    sb.view(torch.float8_e8m0fnu),
                    torch.empty((32, 64), dtype=torch.float32),
                )
                self.assertIn(op_id, b_e8m0._tiling)

    def test_fp8_transB_n512_and_small_n_stay_32_aligned_under_budget(self):
        fp8_spec = MatmulA5Fp8TransBSpec()
        hw950 = HardwareProfile.pinned("950")
        hw910 = HardwareProfile.pinned("910B")
        sel = TilingSelection({}, {})

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MK_MATMUL_MAX_TILES", None)
            # TP=8 shared expert up_proj shape (N=512, K=6144): max_tiles=28/24 must
            # keep 32-aligned TN=32 (16 tiles) and never select non-16-aligned TN=24.
            for M in (1, 8, 16):
                rt950 = fp8_spec.resolve(_fp8_problem(M, 512, 6144, hardware=hw950, intended_block_dim=28), sel)
                self.assertEqual(int(rt950.args["TN"]), 32)
                self.assertEqual(int(rt950.tilecnt), 16)

                rt910 = fp8_spec.resolve(_fp8_problem(M, 512, 6144, hardware=hw910, intended_block_dim=24), sel)
                self.assertEqual(int(rt910.args["TN"]), 32)
                self.assertEqual(int(rt910.tilecnt), 16)

                # Explicit tile_count=4 (shared expert up_proj) stays TN=128, 4 tiles.
                rt_tc4 = fp8_spec.resolve(
                    _fp8_problem(M, 512, 6144, hardware=hw950, intended_block_dim=28, semantic_attrs={"tile_count": 4}),
                    sel,
                )
                self.assertEqual(int(rt_tc4.args["TN"]), 128)
                self.assertEqual(int(rt_tc4.tilecnt), 4)

                # Even explicit tile_count=28 must never emit non-32-aligned TN=24.
                rt_tc28 = fp8_spec.resolve(
                    _fp8_problem(M, 512, 6144, hardware=hw950, intended_block_dim=28, semantic_attrs={"tile_count": 28}),
                    sel,
                )
                self.assertEqual(int(rt_tc28.args["TN"]) % 32, 0)
                self.assertNotEqual(int(rt_tc28.args["TN"]), 24)
                self.assertEqual(int(rt_tc28.tilecnt), 16)

                # Budgets below natural 16 tiles shrink cleanly with 64/128-aligned TN.
                rt_8 = fp8_spec.resolve(
                    _fp8_problem(M, 512, 6144, hardware=hw950, intended_block_dim=28, semantic_attrs={"max_tiles": 8}),
                    sel,
                )
                self.assertEqual(int(rt_8.args["TN"]), 64)
                self.assertEqual(int(rt_8.tilecnt), 8)

                rt_4 = fp8_spec.resolve(
                    _fp8_problem(M, 512, 6144, hardware=hw950, intended_block_dim=28, semantic_attrs={"max_tiles": 4}),
                    sel,
                )
                self.assertEqual(int(rt_4.args["TN"]), 128)
                self.assertEqual(int(rt_4.tilecnt), 4)

            rt_m32 = fp8_spec.resolve(_fp8_problem(32, 512, 6144, hardware=hw950, intended_block_dim=28), sel)
            self.assertEqual(int(rt_m32.args["TM"]), 32)
            self.assertEqual(int(rt_m32.args["TN"]), 96)
            self.assertEqual(int(rt_m32.tilecnt), 6)

            # Other small-N shapes that previously triggered vendor TN=24:
            for M, N, K, hw, bdim, attrs in (
                (8, 384, 6144, hw950, 16, None),
                (8, 768, 6144, None, 28, None),
                (8, 768, 6144, hw950, 28, None),
                (8, 1024, 6144, hw950, 28, None),
                (8, 1024, 6144, hw950, 28, {"max_tiles": 48}),
                (8, 1024, 6144, hw950, 28, {"max_tiles": 56}),
                (120, 64, 256, hw950, 28, None),
            ):
                rt = fp8_spec.resolve(
                    _fp8_problem(M, N, K, hardware=hw, intended_block_dim=bdim, semantic_attrs=attrs),
                    sel,
                )
                tn = int(rt.args["TN"])
                self.assertEqual(tn % 32, 0, f"M={M} N={N} attrs={attrs}: got TN={tn}")
                self.assertNotEqual(tn, 24)
                if attrs and attrs.get("max_tiles", 0) > 0:
                    self.assertLessEqual(int(rt.tilecnt), attrs["max_tiles"])
                elif hw is not None:
                    self.assertLessEqual(int(rt.tilecnt), min(bdim, hw.aic_count))

    def test_router_f32_bf16_uses_28_core_budget_and_gating_injects_aiv_count(self):
        from triton_dist.mega_kernel_ascend.models_blade.tiling import (
            HardwareProfile,
            TilingProblem,
            TilingSelection,
            tiling_specs,
        )
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._contracts import (
            inject_aiv_lane_attr,
        )

        hw950 = HardwareProfile.pinned("950")
        specs = tiling_specs()
        router_spec = specs["ascendc_matmulA5_f32_bf16.rows"]
        problem = TilingProblem(
            op_type="ascendc_matmulA5_f32_bf16",
            inputs=(
                torch.empty((32, 6144), dtype=torch.bfloat16),
                torch.empty((256, 6144), dtype=torch.bfloat16),
            ),
            outputs=(torch.empty((32, 256), dtype=torch.float32),),
            semantic_attrs={},
            hardware=hw950,
            intended_block_dim=28,
        )
        resolved = router_spec.resolve(problem, TilingSelection({}, {}))
        self.assertEqual(int(resolved.args["TN"]), 32)
        self.assertEqual(int(resolved.tilecnt), 16)

        topk_spec = specs["ascendc_moe_gating_topk.rows"]
        topk_prob = TilingProblem(
            op_type="ascendc_moe_gating_topk",
            inputs=(
                torch.empty((32, 256), dtype=torch.float32),
                torch.empty((256,), dtype=torch.float32),
                torch.empty((32, 256), dtype=torch.float32),
            ),
            outputs=(
                torch.empty((32, 8), dtype=torch.float32),
                torch.empty((32, 8), dtype=torch.int32),
                torch.empty((32, 256), dtype=torch.float32),
            ),
            semantic_attrs={"k": 8},
            hardware=hw950,
            intended_block_dim=56,
        )
        injected = inject_aiv_lane_attr({}, topk_prob, attr_name="coreNum")
        self.assertEqual(injected["coreNum"], 56)
        topk_resolved = topk_spec.resolve(topk_prob, TilingSelection({}, {}))
        self.assertGreaterEqual(int(topk_resolved.tilecnt), 1)
        self.assertLessEqual(int(topk_resolved.tilecnt), 32)
        self.assertGreaterEqual(int(topk_resolved.args["TILE_ROWS"]), 1)


if __name__ == "__main__":
    unittest.main()
