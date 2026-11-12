# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host contract checks for W4A8 argument packing and graph integration."""

import struct
import unittest

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tasks.grouped_matmul_w4a8 import (
    codegen_grouped_matmul_w4a8,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TileFootprint,
    TilingRequest,
)


def tensors(m=21, n=80, k=96, g=6):
    pairs = (k + 63) // 64
    return (
        torch.empty(m, k, dtype=torch.float8_e4m3fn),
        torch.empty(g, k // 32, n // 16, 16, 16, dtype=torch.uint8),
        torch.empty(g, dtype=torch.int64),
        torch.empty(m, pairs, 2, dtype=torch.uint8),
        torch.empty(g, n, pairs, 2, dtype=torch.uint8),
        torch.empty(g + 1, dtype=torch.int32),
        torch.empty(g, dtype=torch.int64),
        torch.empty(m, n, dtype=torch.bfloat16),
        torch.empty(g, dtype=torch.int64),
    )


class GroupedMatmulW4A8Tests(unittest.TestCase):
    def builder(self, auto=False):
        b = ModelBuilder(prune=auto, hardware=HardwareProfile.pinned("950"))
        self.addCleanup(b.finalize)
        return b

    def test_native_abi_and_repeated_worker_footprints(self):
        inputs = tensors()
        b = self.builder()
        op = b.make_grouped_matmul_w4a8(*inputs)
        r = b.tiling_table()[op]
        self.assertEqual(struct.unpack("<5Q", r.packed_args), (21, 80, 96, 6, 6))
        self.assertEqual(r.tilecnt, 6)
        self.assertEqual(dict(r.tile_geometry), {})
        for tid in range(6):
            for i, tensor in enumerate(inputs[:-2]):
                self.assertEqual(
                    b._tile_footprint(op, tid, tensor, role="input", index=i),
                    TileFootprint.whole(tensor),
                )
            self.assertEqual(
                b._tile_footprint(op, tid, inputs[-2], role="output", index=0),
                TileFootprint.whole(inputs[-2]),
            )
        self.assertTrue(b.build_opgraph())
        self.assertTrue(b.build_tilegraph())

    def test_flattened_3d_rows(self):
        inputs = list(tensors(m=24))
        inputs[0] = inputs[0].reshape(6, 4, 96)
        b = self.builder()
        op = b.make_grouped_matmul_w4a8(*inputs)
        self.assertEqual(
            struct.unpack("<5Q", b.tiling_table()[op].packed_args), (24, 80, 96, 6, 6)
        )

    def test_auto_keeps_native_dispatch(self):
        b = self.builder(auto=True)
        op = b.make_grouped_matmul_w4a8(*tensors())
        report = b.tiling_report()[op]
        self.assertEqual(report.candidate_count, 1)
        self.assertIsNone(report.fallback_reason)
        other = b.make_grouped_matmul_w4a8(*tensors(m=1, n=272, k=288, g=2))
        resolved = b.tiling_table()[other]
        self.assertEqual(resolved.tilecnt, 1)
        self.assertEqual(struct.unpack("<5Q", resolved.packed_args), (1, 272, 288, 2, 1))
        self.assertEqual(
            codegen_grouped_matmul_w4a8(b._op_table[op]),
            codegen_grouped_matmul_w4a8(b._op_table[other]),
        )

    def test_invalid_metadata_and_removed_geometry(self):
        mutations = [
            (0, torch.empty(21, 96, dtype=torch.float16)),
            (1, torch.empty(6, 80, 48, dtype=torch.uint8)),
            (2, torch.empty(6, dtype=torch.int32)),
            (2, torch.empty(7, dtype=torch.int64)),
            (3, torch.empty(21, 3, dtype=torch.uint8)),
            (3, torch.empty(21, 2, 2, dtype=torch.float32)),
            (4, torch.empty(6, 80, 3, dtype=torch.uint8)),
            (7, torch.empty(21, 80, dtype=torch.float16)),
            (7, torch.empty(22, 80, dtype=torch.bfloat16)),
        ]
        for index, replacement in mutations:
            with self.subTest(index=index, shape=replacement.shape):
                b = self.builder()
                ts = list(tensors())
                ts[index] = replacement
                with self.assertRaises(ValueError):
                    b.make_op("grouped_matmul_w4a8", ts[:-2], ts[-2:])
                self.assertFalse(b._op_table)
        with self.assertRaises(ValueError):
            self.builder().make_grouped_matmul_w4a8(
                *tensors(), tiling=TilingRequest(tile_geometry={"TILE_N": 64})
            )
        with self.assertRaises(ValueError):
            self.builder().make_grouped_matmul_w4a8(
                *tensors(), tiling=TilingRequest(inner_block={"BLOCK_SIZE_K": 64})
            )

    def test_quantizer_producer_dependencies(self):
        x, w, endpoints, sa, sb, active, depend, y, expert = tensors(k=128)
        b = self.builder()
        # At K divisible by 64, the quantizer's [M,K/32] bytes have the
        # same physical row stride as the native paired scale layout.
        sa = sa.reshape(21, 4)
        producer = b.make_swiglu_group_quant(
            torch.empty(21, 256, dtype=torch.bfloat16),
            x,
            sa,
            torch.empty(21, 128, dtype=torch.bfloat16),
            TILE_ROWS=8,
        )
        gmm = b.make_grouped_matmul_w4a8(
            x, w, endpoints, sa, sb, active, depend, y, expert
        )
        table = b.tiling_table()
        nodes = {
            pair: i
            for i, pair in enumerate(
                (op, t) for op, r in table.items() for t in range(r.tilecnt)
            )
        }
        expected = {
            (nodes[producer, a], nodes[gmm, z])
            for a in range(table[producer].tilecnt)
            for z in range(table[gmm].tilecnt)
        }
        self.assertEqual({(e.src, e.dst) for e in b._tile_edges(nodes)}, expected)


if __name__ == "__main__":
    unittest.main()
