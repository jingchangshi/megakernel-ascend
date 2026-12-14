# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host parity against the actual AscendC provider, including MTP boundaries."""
import unittest
from types import SimpleNamespace

import torch

from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingRequest
from triton_dist.mega_kernel_ascend.models_blade.tiling.types import TilingProblem, TilingSelection
from triton_dist.mega_kernel_ascend.models_blade.tiling.hardware import fits_hardware
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.matmul_mxfp8 import (
    MATMUL_MXFP8, MATMUL_MXFP8_COLMAJOR,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc.ascendc_matmul_mxfp8 import ROWS as NZ_GOLDEN
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc.ascendc_matmulA5_fp8_transB import ROWS as NK_GOLDEN
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._footprints import swizzle_coord

TOKEN_COUNTS = (1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48,
                50, 63, 64, 65, 80, 95, 96, 97, 112, 119, 120, 121,
                127, 128, 129, 255, 256, 257, 511, 512, 513, 1023,
                1024, 1025, 2047, 2048, 2049, 4096)
SHAPES = ((512, 6144), (2048, 6144), (4096, 2048),
          (6144, 2048), (6144, 256), (576, 320),
          (3072, 6144), (6144, 1536), (576, 6144), (2048, 2048))
BUDGETS = (4, 16, 24, 32, 96)


class ProviderParityTest(unittest.TestCase):
    def test_cached_a_budget_and_export_choice(self):
        from triton_dist.mega_kernel_ascend.models_blade.tasks.matmul_mxfp8 import codegen_matmul_mxfp8_colmajor
        for m, n, k, cached in ((96, 3072, 6144, True), (8, 3072, 6144, True),
                                (96, 512, 6144, True), (96, 3072, 16384, False),
                                (120, 6144, 2048, True), (1, 6144, 256, False)):
            with self.subTest(m=m, n=n, k=k):
                empty = lambda shape, dtype: torch.empty(shape, dtype=dtype, device="meta")
                inputs = (empty((m, k), torch.float8_e4m3fn), empty((n, k), torch.float8_e4m3fn),
                          empty((m, k // 32), torch.uint8), empty((n, k // 32), torch.uint8))
                output = empty((m, n), torch.bfloat16)
                p = TilingProblem(MATMUL_MXFP8_COLMAJOR.key, inputs, (output,),
                                  HardwareProfile.pinned("950"), 28, {"tile_count": 32})
                selection = MATMUL_MXFP8_COLMAJOR.baseline(p, TilingRequest())
                block = selection.inner_block
                task = SimpleNamespace(inner_block=block, io_tensors=(inputs, (output,)))
                self.assertIn(f"CACHE_A={cached}", codegen_matmul_mxfp8_colmajor(task))
                estimate = MATMUL_MXFP8_COLMAJOR.estimate_resources(p, block)
                if cached:
                    padded_k = ((k + block["L1_BLOCK_SIZE_K"] - 1) // block["L1_BLOCK_SIZE_K"]) * block["L1_BLOCK_SIZE_K"]
                    expected = (16 * padded_k + 2 * block["BLOCK_SIZE_N"] * block["L1_BLOCK_SIZE_K"]) * 33 // 32
                    self.assertEqual(estimate.l1_bytes, expected)
                    self.assertLessEqual(expected + 2048, 512 * 1024)
                self.assertTrue(fits_hardware(p.hardware, estimate)[0])

    def test_td_replacement_keeps_budget_and_tla_dispatch(self):
        from triton_dist.mega_kernel_ascend import kernels
        from triton_dist.mega_kernel_ascend.core.registry import registry
        from triton_dist.mega_kernel_ascend.kernels.matmul_mxfp8 import mxfp8_pipeline
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import tensor
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import RuntimeProviderBuilder
        from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingOptions
        for name in ("matmul_mxfp8", "matmul_mxfp8_colmajor"):
            self.assertIn(f"{name}_compute", kernels.__all__)
            self.assertIs(getattr(kernels, f"{name}_compute"), mxfp8_pipeline)
            self.assertIs(registry.get_compute(name), mxfp8_pipeline)
        for options in (TilingOptions(), TilingOptions(prune=True), TilingOptions(autotune=False)):
            for m in (1, 7, 16, 17, 96, 120, 129, 255, 512, 513, 1024, 1025, 4096):
                for budget in (None, 4, 24, 32, 96):
                    counts = []
                    for provider in ("ascendc", "td"):
                        b = RuntimeProviderBuilder(hardware=HardwareProfile.pinned("950"),
                            tiling_options=options, auto_declare=True,
                            op_backends={"matmul_mxfp8_colmajor": provider})
                        try:
                            b.make_matmul_mxfp8_colmajor(
                                tensor((m, 256), torch.float8_e4m3fn),
                                tensor((512, 256), torch.float8_e4m3fn),
                                tensor((m, 8), torch.uint8), tensor((512, 8), torch.uint8),
                                tensor((m, 512), torch.bfloat16), tile_count=budget)
                            counts.append(b.tiling_table()[0].tilecnt)
                            if provider == "td":
                                self.assertIs(registry.get_compute("matmul_mxfp8_colmajor"), mxfp8_pipeline)
                        finally:
                            b.finalize()
                    self.assertEqual(*counts)

    def test_nz_replacement_across_token_boundaries(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import tensor
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import RuntimeProviderBuilder
        from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingOptions
        for options in (TilingOptions(), TilingOptions(prune=True), TilingOptions(autotune=False)):
            for m in (1, 7, 16, 17, 96, 120, 129, 255, 512, 513, 1024, 1025, 4096):
                counts = []
                for provider in ("ascendc", "td"):
                    b = RuntimeProviderBuilder(hardware=HardwareProfile.pinned("950"),
                        tiling_options=options, auto_declare=True,
                        op_backends={"matmul_mxfp8": provider})
                    try:
                        b.make_matmul_mxfp8(
                            tensor((m, 256), torch.float8_e4m3fn),
                            tensor((64, 16, 16, 32), torch.float8_e4m3fn),
                            tensor((m, 8), torch.uint8), tensor((2048, 8), torch.uint8),
                            tensor((m, 2048), torch.float32))
                        counts.append(b.tiling_table()[0].tilecnt)
                    finally:
                        b.finalize()
                self.assertEqual(*counts)

    def test_shape_matrix(self):
        for spec, golden, nz in ((MATMUL_MXFP8, NZ_GOLDEN, True),
                                 (MATMUL_MXFP8_COLMAJOR, NK_GOLDEN, False)):
            for m in TOKEN_COUNTS:
                for n, k in SHAPES:
                    for budget in BUDGETS:
                        with self.subTest(nz=nz, m=m, n=n, k=k, budget=budget):
                            empty = lambda shape, dtype: torch.empty(shape, dtype=dtype, device="meta")
                            inputs = (empty((m, k), torch.float8_e4m3fn),
                                      empty((n // 32, k // 16, 16, 32) if nz else (n, k), torch.float8_e4m3fn),
                                      empty((m, k // 32), torch.uint8), empty((n, k // 32), torch.uint8))
                            output = empty((m, n), torch.float32 if nz else torch.bfloat16)
                            p = TilingProblem(spec.key, inputs, (output,), HardwareProfile.pinned("950"),
                                              28, {"tile_count": budget})
                            selected = spec.baseline(p, TilingRequest())
                            fits, errors = fits_hardware(p.hardware, spec.estimate_resources(p, selected.inner_block))
                            self.assertTrue(fits, errors)
                            actual = spec.resolve(p, selected)
                            expected = golden.resolve(p, TilingSelection({}, {}))
                            self.assertEqual(actual.tilecnt, expected.tilecnt)
                            self.assertEqual(actual.args["TILE_M"], expected.args["TM"])
                            self.assertEqual(actual.args["TILE_N"], expected.args["TN"])
                            # Native repeated workers have conservative bounding boxes:
                            # compare every operand footprint, then count exact blocks.
                            resolved = SimpleNamespace(runtime=actual, tilecnt=actual.tilecnt)
                            native = SimpleNamespace(runtime=expected, tilecnt=expected.tilecnt)
                            area = 0
                            windows = set()
                            for tile in range(actual.tilecnt):
                                for role, tensors in (("input", inputs), ("output", (output,))):
                                    for index, tensor in enumerate(tensors):
                                        self.assertEqual(
                                            spec.tile_footprint(resolved, tile, tensor, role=role, index=index),
                                            golden.tile_footprint(native, tile, tensor, role=role, index=index))
                                tm, tn = (expected.args[key] for key in ("TM", "TN"))
                                rows, cols = (m + (tm if nz else 16) - 1) // (tm if nz else 16), (n + tn - 1) // tn
                                for work in range(tile, actual.tilecnt if nz else rows * cols, actual.tilecnt):
                                    mi, ni = divmod(work, cols) if nz else swizzle_coord(work, rows, cols, 0 if m > n else 1)
                                    row, col = mi * (tm if nz else 16), ni * tn
                                    self.assertNotIn((row, col), windows)
                                    windows.add((row, col))
                                    area += min(tm if nz else 16, m - row) * min(tn, n - col)
                            self.assertEqual(area, m * n)


if __name__ == "__main__":
    unittest.main()
