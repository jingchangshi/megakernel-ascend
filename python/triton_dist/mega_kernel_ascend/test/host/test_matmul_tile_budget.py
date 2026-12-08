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
        p_auto = RuntimePlan(execution_backend="decentralized")
        p_28 = RuntimePlan(execution_backend="decentralized", matmul_max_tiles=28)
        p_32 = RuntimePlan(execution_backend="decentralized", matmul_max_tiles=32)
        self.assertNotEqual(p_auto.cache_key(), p_28.cache_key())
        self.assertNotEqual(p_28.cache_key(), p_32.cache_key())
        with self.assertRaises(ValueError):
            RuntimePlan(execution_backend="decentralized", matmul_max_tiles=70000)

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
                    execution_backend="decentralized",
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
                    execution_backend="decentralized",
                    matmul_max_tiles=24,
                )
                op_lm_24 = b_explicit.make_ascendc_matmul_lmhead(a_lm, w_lm, c_lm)
                self.assertEqual(b_explicit._tiling[op_lm_24].tilecnt, 24)
                b950.finalize()
                b_explicit.finalize()


if __name__ == "__main__":
    unittest.main()
