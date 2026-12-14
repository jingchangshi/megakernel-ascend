# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_glm_tiling_candidates
# CONDITION: ASCEND
"""Host regression checks for native task windows and caller block pins."""
import unittest
from unittest.mock import patch

import torch

from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingRequest
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.matmul import MATMUL_F32_BF16, MATMUL_MN_NK, MATMUL_N
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.matmul_rope import MATMUL_ROPE
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.matmul_mxfp8 import MATMUL_MXFP8_COLMAJOR
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.scatter_update import SCATTER_UPDATE
from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import generate_candidates
from triton_dist.mega_kernel_ascend.models_blade.tiling.types import (
    TilingProblem,
    cdiv,
    resolve_tiling,
    validate_resolved_tiling,
)


def empty(shape, dtype=torch.bfloat16):
    return torch.empty(shape, dtype=dtype)


def problem(spec, inputs, outputs):
    return TilingProblem(op_type=spec.key, inputs=inputs, outputs=outputs,
                         hardware=HardwareProfile.pinned('950'), intended_block_dim=28)


class GlmTilingCandidateTests(unittest.TestCase):
    def test_colmajor_streams_only_large_single_block_weights(self):
        from types import SimpleNamespace
        from triton_dist.mega_kernel_ascend.models_blade.tasks.linear import codegen_matmul_colmajor

        block = dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=192, BLOCK_SIZE_K=512)
        for name, m, n, k, stream in (
            ("matmul_colmajor", 1, 6144, 12288, True),
            ("matmul_colmajor", 16, 8192, 8192, True),
            ("matmul_colmajor", 17, 6144, 12288, False),
            ("matmul_colmajor", 1, 128, 6144, False),
            ("mlp_fc1", 1, 6144, 12288, False),
        ):
            inputs = [SimpleNamespace(shape=(m, k)), SimpleNamespace(shape=(n, k))]
            task = SimpleNamespace(op_type=name, io_tensors=[inputs], inner_block=block)
            self.assertIn(f"STREAM_WEIGHT={stream}", codegen_matmul_colmajor(task))

    def test_scatter_keeps_row_windows_and_scales_the_inner_block(self):
        spec = SCATTER_UPDATE
        data = empty((256, 128))
        for rows, native_rows, pin, expected_rows, block_rows in (
            (8, 128, 2, 2, 8),
            (120, 3, None, 3, 8),
            (120, 120, None, 120, 128),
            (8, None, None, 1, 8),
        ):
            with self.subTest(rows=rows, native_rows=native_rows, pin=pin):
                p = problem(spec, (data, empty((rows, 1), torch.int32), empty((rows, 128))), (data,))
                request = TilingRequest(tile_geometry={"TILE_ROWS": pin}) if pin else TilingRequest()
                with patch.object(type(spec), "_ascendc_tile_rows", return_value=native_rows) as native:
                    selection = spec.baseline(p, request)
                    self.assertEqual(selection.tile_geometry["TILE_ROWS"], expected_rows)
                    self.assertEqual(selection.inner_block["BLOCK_M"], block_rows)
                    self.assertEqual(spec.resolve(p, selection).tilecnt, (rows + expected_rows - 1) // expected_rows)
                    candidates = generate_candidates(spec, request, 64, p)
                    self.assertTrue(candidates)
                    if pin or native_rows is not None:
                        self.assertEqual(candidates, (selection,))
                    if pin:
                        native.assert_not_called()

    def test_router_uses_masked_blocks_for_ascendc_windows_and_falls_back(self):
        spec = MATMUL_F32_BF16
        p = problem(spec, (empty((120, 6144)), empty((256, 6144))), (empty((120, 256), torch.float32),))
        for native_rows, native_cols, expected_m, expected_n in (
            (64, 16, 64, 16), (72, 16, 128, 16), (16, 88, 16, 128), (136, 16, 64, 128),
        ):
            with self.subTest(native_rows=native_rows, native_cols=native_cols):
                geometry = {"TILE_M": native_rows, "TILE_N": native_cols}
                with patch.object(type(spec), "_ascendc_geometry", return_value=geometry):
                    request = TilingRequest()
                    baseline = spec.baseline(p, request)
                    candidates = generate_candidates(spec, request, 128, p)
                    self.assertIn(baseline, candidates)
                    self.assertEqual(baseline.inner_block["BLOCK_SIZE_M"], expected_m)
                    self.assertEqual(baseline.inner_block["BLOCK_SIZE_N"], expected_n)
                    if native_rows == 136:
                        self.assertEqual(dict(baseline.tile_geometry), {"TILE_M": 64, "TILE_N": 128})
                    else:
                        self.assertTrue(all(candidate.tile_geometry == geometry for candidate in candidates))
                    for candidate in candidates:
                        self.assertGreater(spec.resolve(p, candidate).tilecnt, 0)

    def test_n_parallel_prefill_windows_are_public_candidates(self):
        for n,k,bm,bn,bk,tn,count in ((6144,2048,128,16,256,48,128),
                                     (512,6144,64,64,512,64,8)):
            p=problem(MATMUL_MXFP8_COLMAJOR,
                (empty((120,k),torch.float8_e4m3fn),empty((n,k),torch.float8_e4m3fn),
                 empty((120,k//32),torch.uint8),empty((n,k//32),torch.uint8)),
                (empty((120,n)),))
            block=dict(BLOCK_SIZE_M=bm,BLOCK_SIZE_N=bn,BLOCK_SIZE_K=bk,L1_BLOCK_SIZE_K=bk)
            geometry=dict(TILE_M=128,TILE_N=tn)
            self.assertIn(block,MATMUL_MXFP8_COLMAJOR.generate_inner_blocks(p,TilingRequest()))
            self.assertIn(geometry,MATMUL_MXFP8_COLMAJOR.generate_tile_geometries(p,block,TilingRequest(inner_block=block)))
            selection=MATMUL_MXFP8_COLMAJOR.baseline(p,TilingRequest(inner_block=block,tile_geometry=geometry))
            self.assertEqual(MATMUL_MXFP8_COLMAJOR.resolve(p,selection).tilecnt,count)

    def test_plain_mxfp8_nz_candidates_align_prefill_tasks(self):
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.matmul_mxfp8 import MATMUL_MXFP8
        for n, k, expected_tiles in ((2048, 6144, 16), (2048, 2048, 16), (576, 6144, 5)):
            m = 120
            p = problem(MATMUL_MXFP8,
                (empty((m, k), torch.float8_e4m3fn), empty((n//32, k//16, 16, 32), torch.float8_e4m3fn),
                 empty((m, k//32), torch.uint8), empty((n, k//32), torch.uint8)),
                (empty((m, n), torch.float32),))
            blocks = MATMUL_MXFP8.generate_inner_blocks(p, TilingRequest())
            self.assertGreater(len(blocks), 1)
            self.assertEqual(len(blocks), len({tuple(sorted(b.items())) for b in blocks}))
            self.assertEqual(dict(blocks[0]), MATMUL_MXFP8._inner_block(p))
            selection = MATMUL_MXFP8.baseline(p, TilingRequest())
            self.assertEqual(MATMUL_MXFP8.resolve(p, selection).tilecnt, expected_tiles)
            for block in blocks:
                pinned = MATMUL_MXFP8.baseline(p, TilingRequest(inner_block=block))
                MATMUL_MXFP8.resolve(p, pinned)
            self.assertEqual(MATMUL_MXFP8.output_dtype, 'float32')

    def test_plain_mxfp8_preserves_explicit_blocks_and_k_tail(self):
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.matmul_mxfp8 import MATMUL_MXFP8
        for m, n, k, block, geometry, expected in (
            (20, 2048, 6144,
             dict(BLOCK_SIZE_M=32, BLOCK_SIZE_N=128, BLOCK_SIZE_K=512, L1_BLOCK_SIZE_K=1536),
             dict(TILE_M=32, TILE_N=128), 16),
            (257, 288, 320,
             dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=128, BLOCK_SIZE_K=256, L1_BLOCK_SIZE_K=256),
             dict(TILE_M=16, TILE_N=128), 51),
            (120, 2048, 6144,
             dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=64, BLOCK_SIZE_K=512, L1_BLOCK_SIZE_K=2048),
             dict(TILE_M=16, TILE_N=64), 256),
        ):
            p = problem(MATMUL_MXFP8,
                (empty((m, k), torch.float8_e4m3fn), empty((n//32, k//16, 16, 32), torch.float8_e4m3fn),
                 empty((m, k//32), torch.uint8), empty((n, k//32), torch.uint8)),
                (empty((m, n), torch.float32),))
            request = TilingRequest(inner_block=block, tile_geometry=geometry)
            selected = MATMUL_MXFP8.baseline(p, request)
            self.assertEqual(dict(selected.inner_block), block)
            self.assertEqual(MATMUL_MXFP8.resolve(p, selected).tilecnt, expected)

    def test_plain_mxfp8_builder_paths_keep_native_prefill_tasks(self):
        from triton_dist.mega_kernel_ascend.models_blade import TilingOptions
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import RuntimeProviderBuilder
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import tensor
        from itertools import product
        for m, options in product((20, 120),
                (TilingOptions(), TilingOptions(prune=True), TilingOptions(autotune=False))):
            builder = RuntimeProviderBuilder(hardware=HardwareProfile.pinned('950'),
                tiling_options=options, auto_declare=True, op_backends={'matmul_mxfp8': 'td'})
            try:
                for n, k, count in ((2048, 6144, 16), (2048, 2048, 16), (576, 6144, 5)):
                    op = builder.make_matmul_mxfp8(
                        tensor((m, k), torch.float8_e4m3fn), tensor((n//32, k//16, 16, 32), torch.float8_e4m3fn),
                        tensor((m, k//32), torch.uint8), tensor((n, k//32), torch.uint8),
                        tensor((m, n), torch.float32))
                    selected = builder.tiling_table()[op]
                    self.assertEqual(selected.tilecnt, count)
                    self.assertEqual(selected.inner_block['BLOCK_SIZE_M'], 32 if m == 20 else 128)
                    # The pipeline reserves two panels within the 512 KiB L1 budget.
                    expected_k = {(20, 6144): 1536, (20, 2048): 1024,
                                  (120, 6144): 896, (120, 2048): 704}[m, k]
                    self.assertEqual(selected.inner_block['L1_BLOCK_SIZE_K'], expected_k)
            finally:
                builder.finalize()

    def test_colmajor_glm_provider_windows(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import tensor
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import RuntimeProviderBuilder
        from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingOptions

        # Both indexer budgets and the unhinted NextN projection use the
        # native provider's spatial windows, including its short last tile.
        for options in (TilingOptions(), TilingOptions(prune=True), TilingOptions(autotune=False)):
            for m in (1, 7, 16, 17, 50, 120, 129, 513):
                for n, k, budget in ((32, 6144, 4), (128, 6144, 8), (6144, 12288, None)):
                    windows = []
                    for provider in ("ascendc", "td"):
                        builder = RuntimeProviderBuilder(
                            hardware=HardwareProfile.pinned("950"), tiling_options=options,
                            auto_declare=True, op_backends={"matmul_colmajor": provider})
                        try:
                            builder.make_linear(tensor((m, k), torch.bfloat16),
                                                tensor((n, k), torch.bfloat16), tile_count=budget)
                            resolved = builder.tiling_table()[0]
                            args = resolved.runtime.args
                            windows.append((resolved.tilecnt, args.get("TM", args.get("TILE_M")),
                                            args.get("TN", args.get("TILE_N"))))
                        finally:
                            builder.finalize()
                    self.assertEqual(*windows, msg=(m, n, k, budget))

    def test_balanced_nz_panels_retain_explicit_divisor_pins(self):
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.matmul_mxfp8 import MATMUL_MXFP8
        for k, old, new in ((6144, 768, 896), (2048, 512, 704)):
            m, n = 120, 576
            p = problem(MATMUL_MXFP8, (
                empty((m, k), torch.float8_e4m3fn), empty((n//32, k//16, 16, 32), torch.float8_e4m3fn),
                empty((m, k//32), torch.uint8), empty((n, k//32), torch.uint8)),
                (empty((m, n), torch.float32),))
            default = MATMUL_MXFP8.baseline(p, TilingRequest())
            self.assertEqual(default.inner_block["L1_BLOCK_SIZE_K"], new)
            self.assertEqual(cdiv(k, new), cdiv(k, old) - 1)
            self.assertEqual((k % new) % 64, 0)
            self.assertLessEqual(MATMUL_MXFP8.estimate_resources(p, default.inner_block).l1_bytes,
                                 p.hardware.l1_bytes)
            pinned = dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=256, L1_BLOCK_SIZE_K=old)
            request = TilingRequest(inner_block=pinned, tile_geometry=default.tile_geometry)
            selected = MATMUL_MXFP8.baseline(p, request)
            self.assertEqual(dict(selected.inner_block), pinned)
            self.assertEqual(MATMUL_MXFP8.resolve(p, selected).tilecnt, 5)

    def test_plain_mxfp8_native_k_windows_fit_l1(self):
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.matmul_mxfp8 import MATMUL_MXFP8
        for k, l1_k, slots in ((6144, 1536, 2), (2048, 1024, 2), (320, 320, 1)):
            m, n = 20, 2048
            p = problem(MATMUL_MXFP8,
                (empty((m, k), torch.float8_e4m3fn), empty((n//32, k//16, 16, 32), torch.float8_e4m3fn),
                 empty((m, k//32), torch.uint8), empty((n, k//32), torch.uint8)),
                (empty((m, n), torch.float32),))
            selected = MATMUL_MXFP8.baseline(p, TilingRequest())
            resources = MATMUL_MXFP8.estimate_resources(p, selected.inner_block)
            self.assertEqual(selected.inner_block['L1_BLOCK_SIZE_K'], l1_k)
            self.assertEqual(resources.l1_bytes, (32 + 128) * (l1_k + l1_k//32) * slots)
            self.assertLessEqual(resources.l1_bytes, p.hardware.l1_bytes)
            self.assertEqual(MATMUL_MXFP8.resolve(p, selected).tilecnt, 16)

    def test_colmajor_wide_k_candidates_reserve_l0_storage(self):
        p = problem(MATMUL_MN_NK, (empty((120, 6144)), empty((128, 6144))), (empty((120, 128)),))
        for bk in (256, 512):
            block = {'BLOCK_SIZE_M':16, 'BLOCK_SIZE_N':128, 'BLOCK_SIZE_K':bk}
            self.assertIn(block, MATMUL_MN_NK.generate_inner_blocks(p, TilingRequest()))
            estimate = MATMUL_MN_NK.estimate_resources(p, block)
            self.assertEqual(estimate.l0a_bytes, 64*1024)
            self.assertEqual(estimate.l0b_bytes, 64*1024)

    def test_mxfp8_native_traversal_covers_output_once(self):
        from types import SimpleNamespace
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._footprints import swizzle_coord
        for m, n, tm, tn in ((120, 6144, 16, 384), (120, 4096, 16, 384),
                              (120, 512, 16, 512), (256, 32, 16, 16)):
            rows, cols = (m + tm - 1) // tm, (n + tn - 1) // tn
            resolved = SimpleNamespace(runtime=SimpleNamespace(args={
                'M': m, 'N': n, 'K': 6144, 'TILE_M': tm, 'TILE_N': tn,
                'NUM_TILES_N': cols}, tilecnt=rows * cols))
            covered = torch.zeros((m, n), dtype=torch.int32)
            for tile in range(rows * cols):
                footprint = MATMUL_MXFP8_COLMAJOR.tile_footprint(
                    resolved, tile, empty((m, n)), role='output')
                row, col = footprint.start_indices
                mi, ni = swizzle_coord(tile, rows, cols, 0 if m > n else 1)
                self.assertEqual((row, col), (mi * tm, ni * tn))
                covered[row:row + tm, col:col + tn] += 1
            self.assertTrue(bool((covered == 1).all()))

    def test_model_default_prefill_matches_golden_task_counts(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import tensor
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import RuntimeProviderBuilder
        from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingOptions
        providers = dict.fromkeys(('add_rms_norm', 'matmul_rope', 'matmul_colmajor',
                                   'matmul_mxfp8_colmajor'), 'td')
        from itertools import product
        for (m, norm_count, rope_count), options in product(
                ((50, 13, 25), (120, 15, 24)),
                (TilingOptions(), TilingOptions(prune=True), TilingOptions(autotune=False))):
            builder = RuntimeProviderBuilder(hardware=HardwareProfile.pinned('950'),
                tiling_options=options, auto_declare=True, op_backends=providers)
            try:
                x = tensor((m, 6144), torch.bfloat16)
                op = builder.make_add_rms_norm(x, x, tensor((6144,), torch.bfloat16),
                    tensor(x.shape, torch.bfloat16), tensor(x.shape, torch.bfloat16),
                    tensor((m, 1), torch.float32))
                self.assertEqual(builder.tiling_table()[op].tilecnt, norm_count)
                for n, count in ((32, 16 if m == 120 else 8), (128, 32)):
                    builder.make_matmul_colmajor(x, tensor((n, 6144), torch.bfloat16),
                        tensor((m, n), torch.bfloat16))
                    self.assertEqual(list(builder.tiling_table().values())[-1].tilecnt, count)
                for n, k, count in ((4096, 2048, 11), (6144, 2048, 16),
                        (3072, 6144, 8), (6144, 1536, 16),
                        (6144, 256, 16), (512, 6144, None)):
                    op = builder.make_matmul_mxfp8_colmajor(
                        tensor((m, k), torch.float8_e4m3fn), tensor((n, k), torch.float8_e4m3fn),
                        tensor((m, k//32), torch.uint8), tensor((n, k//32), torch.uint8),
                        tensor((m, n), torch.bfloat16))
                    self.assertEqual(builder.tiling_table()[op].tilecnt,
                                     32 if count is None else ((m+15)//16)*count)
                    if m == 120 and (n,k) in ((6144,2048),(512,6144)):
                        selected = builder.tiling_table()[op]
                        self.assertEqual(selected.tile_geometry['TILE_M'],16)
                        self.assertEqual(selected.tile_geometry['TILE_N'],384 if n==6144 else 128)
                builder.make_matmul_rope(tensor((m, 2048), torch.float32),
                    tensor((8, 192, 512), torch.bfloat16), tensor((m, 64), torch.bfloat16),
                    tensor((m, 64), torch.bfloat16))
                self.assertEqual(list(builder.tiling_table().values())[-1].tilecnt, rope_count)
                self.assertEqual(list(builder.tiling_table().values())[-1].inner_block['BLOCK_SIZE_M'],
                                 2 if m == 50 else 8)
            finally:
                builder.finalize()

    def test_indexer_prefill_and_decode_native_task_counts(self):
        for m in (1, 50, 120):
            for n in (32, 128):
                p = problem(MATMUL_MN_NK, (empty((m, 6144)), empty((n, 6144))), (empty((m, n)),))
                request = TilingRequest(inner_block={'BLOCK_SIZE_N': 16, 'BLOCK_SIZE_K': 2048},
                                        tile_geometry={'TILE_M': 16, 'TILE_N': 16})
                selection = MATMUL_MN_NK.baseline(p, request)
                self.assertEqual(MATMUL_MN_NK.resolve(p, selection).tilecnt, ((m+15)//16)*(n//16))
                self.assertIn(request.tile_geometry, MATMUL_MN_NK.generate_tile_geometries(
                    p, selection.inner_block, request))

    def test_rope_can_dispatch_partial_cube_rows_over_all_heads(self):
        for m, tm, th, count in ((1, 1, 1, 8), (50, 2, 8, 25), (120, 40, 1, 24)):
            p = problem(MATMUL_ROPE,
                        (empty((m, 2048), torch.float32), empty((8, 192, 512)),
                         empty((m, 64)), empty((m, 64))), (empty((m, 8, 576)),))
            request = TilingRequest(tile_geometry={'TILE_M': tm, 'TILE_HEADS': th})
            selection = MATMUL_ROPE.baseline(p, request)
            self.assertEqual(MATMUL_ROPE.resolve(p, selection).tilecnt, count)
            self.assertIn(selection.tile_geometry, MATMUL_ROPE.generate_tile_geometries(
                p, selection.inner_block, request))

    def test_mxfp8_native_windows_require_narrow_block_candidates(self):
        for m, tn, count in ((1, 192, 32), (50, 384, 64), (120, 384, 128)):
            n, k = 6144, 2048
            p = problem(MATMUL_MXFP8_COLMAJOR,
                        (empty((m, k), torch.float8_e4m3fn), empty((n, k), torch.float8_e4m3fn),
                         empty((m, k//32), torch.uint8), empty((n, k//32), torch.uint8)), (empty((m, n)),))
            request = TilingRequest(inner_block={'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 256},
                                    tile_geometry={'TILE_M': 16, 'TILE_N': tn})
            selection = MATMUL_MXFP8_COLMAJOR.baseline(p, request)
            self.assertEqual(MATMUL_MXFP8_COLMAJOR.resolve(p, selection).tilecnt, count)
            self.assertIn(selection.tile_geometry, MATMUL_MXFP8_COLMAJOR.generate_tile_geometries(
                p, selection.inner_block, request))

    def test_mxfp8_shared_expert_decode_supports_sixteen_column_tiles(self):
        m, n, k = 1, 512, 6144
        p = problem(MATMUL_MXFP8_COLMAJOR,
                    (empty((m, k), torch.float8_e4m3fn), empty((n, k), torch.float8_e4m3fn),
                     empty((m, k//32), torch.uint8), empty((n, k//32), torch.uint8)), (empty((m, n)),))
        selection = MATMUL_MXFP8_COLMAJOR.baseline(p, TilingRequest(
            inner_block={'BLOCK_SIZE_N': 16, 'BLOCK_SIZE_K': 512},
            tile_geometry={'TILE_M': 16, 'TILE_N': 16}))
        self.assertEqual(MATMUL_MXFP8_COLMAJOR.resolve(p, selection).tilecnt, 32)

    def test_candidates_are_unique_and_native_windows_are_reachable(self):
        p = problem(MATMUL_MN_NK, (empty((50, 6144)), empty((128, 6144))), (empty((50, 128)),))
        from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import generate_candidates
        candidates = generate_candidates(MATMUL_MN_NK, TilingRequest(), 8, p)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].tile_geometry['TILE_N'], 64)
        blocks = MATMUL_MN_NK.generate_inner_blocks(p, TilingRequest())
        self.assertEqual(len(blocks), len({tuple(sorted(b.items())) for b in blocks}))

    def test_explicit_operator_config_keeps_precedence(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import RuntimeProviderBuilder
        from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingOptions
        builder = RuntimeProviderBuilder(hardware=HardwareProfile.pinned('950'),
            tiling_options=TilingOptions(prune=True), auto_declare=True,
            op_backends={'add_rms_norm': 'td'})
        try:
            x, gamma = empty((120, 6144)), empty((6144,))
            op = builder.make_add_rms_norm(x, x, gamma, empty(x.shape), empty(x.shape),
                empty((120, 1), torch.float32),
                configs=[{'BLOCK_M': 4, 'BLOCK_N': 64, 'TILE_ROWS': 4}])
            self.assertEqual(builder.tiling_table()[op].tilecnt, 30)
            self.assertEqual(builder.tiling_table()[op].inner_block['BLOCK_M'], 4)
        finally:
            builder.finalize()

    def test_120_prefill_norm_and_indexer_match_native_windows(self):
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.add_rms_norm import ADD_RMS_NORM
        x = empty((120, 6144))
        p = problem(ADD_RMS_NORM, (x, x, empty((6144,))),
                    (empty((120, 6144)), empty((120, 6144)), empty((120, 1), torch.float32)))
        selection = ADD_RMS_NORM.baseline(p, TilingRequest(
            inner_block={'BLOCK_M': 8, 'BLOCK_N': 64}, tile_geometry={'TILE_ROWS': 8}))
        self.assertEqual(ADD_RMS_NORM.resolve(p, selection).tilecnt, 15)
        p = problem(MATMUL_MN_NK, (x, empty((128, 6144))), (empty((120, 128)),))
        selection = MATMUL_MN_NK.baseline(p, TilingRequest(
            inner_block={'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 1024},
            tile_geometry={'TILE_M': 16, 'TILE_N': 128}))
        self.assertEqual(MATMUL_MN_NK.resolve(p, selection).tilecnt, 8)
        self.assertIn(selection.tile_geometry, MATMUL_MN_NK.generate_tile_geometries(
            p, selection.inner_block, TilingRequest(inner_block=selection.inner_block)))

    def test_120_prefill_shared_expert_accepts_explicit_m_window(self):
        m, n, k = 120, 512, 6144
        p = problem(MATMUL_MXFP8_COLMAJOR,
                    (empty((m, k), torch.float8_e4m3fn), empty((n, k), torch.float8_e4m3fn),
                     empty((m, k//32), torch.uint8), empty((n, k//32), torch.uint8)), (empty((m, n)),))
        selection = MATMUL_MXFP8_COLMAJOR.baseline(p, TilingRequest(
            inner_block={'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 512},
            tile_geometry={'TILE_M': 16, 'TILE_N': 512}))
        self.assertEqual(MATMUL_MXFP8_COLMAJOR.resolve(p, selection).tilecnt, 8)

    def test_recorded_defaults_preserve_explicit_geometry_and_hardware_fallback(self):
        from dataclasses import replace
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.add_rms_norm import ADD_RMS_NORM
        x = empty((120, 6144))
        cases = [
            (ADD_RMS_NORM, problem(ADD_RMS_NORM, (x, x, empty((6144,))),
                (x, x, empty((120, 1), torch.float32))), {'TILE_ROWS': 4}),
            (MATMUL_MN_NK, problem(MATMUL_MN_NK,
                (x, empty((32, 6144))), (empty((120, 32)),)), {'TILE_M': 16, 'TILE_N': 16}),
            (MATMUL_ROPE, problem(MATMUL_ROPE,
                (empty((120, 2048), torch.float32), empty((8, 192, 512)),
                 empty((120, 64)), empty((120, 64))), (empty((120, 8, 576)),)),
                {'TILE_M': 16, 'TILE_HEADS': 2}),
            (MATMUL_MXFP8_COLMAJOR, problem(MATMUL_MXFP8_COLMAJOR,
                (empty((120, 2048), torch.float8_e4m3fn), empty((6144, 2048), torch.float8_e4m3fn),
                 empty((120, 64), torch.uint8), empty((6144, 64), torch.uint8)),
                (empty((120, 6144)),)), {'TILE_M': 16, 'TILE_N': 64}),
        ]
        for spec, p, geometry in cases:
            with self.subTest(spec=spec.key):
                selection = spec.baseline(p, TilingRequest(tile_geometry=geometry))
                self.assertEqual(dict(selection.tile_geometry), geometry)
                self.assertGreater(spec.resolve(p, selection).tilecnt, 0)
                for hardware in (None, HardwareProfile.pinned('910B')):
                    fallback = replace(p, hardware=hardware)
                    self.assertIsNone(spec._recorded_selection(fallback))
                    self.assertGreater(spec.resolve(fallback, spec.baseline(
                        fallback, TilingRequest())).tilecnt, 0)

    def test_lmhead_prefill_has_independent_native_mn_tasks(self):
        from types import SimpleNamespace
        for m, n, expected in ((8, 19360, 32), (120, 19360, 256), (18, 257, 18)):
            p = problem(MATMUL_N, (empty((m, 6144)), empty((n, 6144))), (empty((m, n)),))
            selection = MATMUL_N.baseline(p, TilingRequest())
            runtime = MATMUL_N.resolve(p, selection)
            self.assertEqual(runtime.tilecnt, expected)
            coverage = torch.zeros((m, n), dtype=torch.int32)
            resolved = SimpleNamespace(runtime=runtime)
            for tile in range(runtime.tilecnt):
                footprint = MATMUL_N.tile_footprint(resolved, tile, p.outputs[0], role='output')
                row, col = footprint.start_indices
                tm, tn = footprint.sizes
                coverage[row:row+tm, col:col+tn] += 1
                weight = MATMUL_N.tile_footprint(resolved, tile, p.inputs[1], index=1)
                self.assertEqual(weight.start_indices, (col, 0))
            self.assertTrue(bool((coverage == 1).all()))

    def test_lmhead_empty_m_uses_framework_zero_tile_rejection(self):
        p = problem(MATMUL_N, (empty((0, 6144)), empty((19360, 6144))),
                    (empty((0, 19360)),))
        request = TilingRequest()
        selection = MATMUL_N.baseline(p, request)
        geometries = MATMUL_N.generate_tile_geometries(
            p, MATMUL_N.fixed_inner_block, request)
        self.assertTrue(geometries)
        self.assertGreater(selection.tile_geometry["TILE_M"], 0)

        resolved = resolve_tiling(MATMUL_N, p, request)
        self.assertEqual(resolved.tilecnt, 0)
        with self.assertRaisesRegex(ValueError, r"tilecnt=0.*positive integer"):
            validate_resolved_tiling(
                "matmul_lmhead", MATMUL_N, resolved,
                MATMUL_N.contract,
            )

    def test_lmhead_explicit_n_pin_and_runtime_abi(self):
        p = problem(MATMUL_N, (empty((120, 6144)), empty((19360, 6144))), (empty((120, 19360)),))
        selection = MATMUL_N.baseline(p, TilingRequest(tile_geometry={'TILE_N': 128}))
        runtime = MATMUL_N.resolve(p, selection)
        self.assertEqual(runtime.tilecnt, 8 * 152)
        self.assertEqual(runtime.args['TILE_M'], 16)
        self.assertEqual(MATMUL_N.contract.packed_size, 24)

    def test_120_prefill_matches_ascendc_provider_for_each_projection(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import tensor
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import RuntimeProviderBuilder
        from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingOptions
        cases = (
            ('matmul_colmajor', 32, 6144, 16),
            ('matmul_colmajor', 128, 6144, 32),
            ('matmul_lmhead', 19360, 6144, 256),
            ('matmul_mxfp8_colmajor', 4096, 2048, 88),
            ('matmul_mxfp8_colmajor', 6144, 2048, 128),
            ('matmul_mxfp8_colmajor', 3072, 6144, 64),
            ('matmul_mxfp8_colmajor', 6144, 1536, 128),
            ('matmul_mxfp8_colmajor', 6144, 256, 128),
            ('matmul_mxfp8_colmajor', 512, 6144, 32),
        )
        for op, n, k, expected in cases:
            counts = []
            for route in ('ascendc', 'td'):
                builder = RuntimeProviderBuilder(hardware=HardwareProfile.pinned('950'),
                    tiling_options=TilingOptions(autotune=False), auto_declare=True,
                    op_backends={op: route})
                try:
                    dtype = torch.float8_e4m3fn if 'mxfp8' in op else torch.bfloat16
                    inputs = [tensor((120, k), dtype), tensor((n, k), dtype)]
                    if 'mxfp8' in op:
                        inputs += [tensor((120, k//32), torch.uint8), tensor((n, k//32), torch.uint8)]
                    getattr(builder, 'make_' + op)(*inputs, tensor((120, n), torch.bfloat16))
                    counts.append(builder.tiling_table()[0].tilecnt)
                finally:
                    builder.finalize()
            with self.subTest(op=op, n=n, k=k):
                self.assertEqual(counts, [expected, expected])


if __name__ == '__main__':
    unittest.main()
