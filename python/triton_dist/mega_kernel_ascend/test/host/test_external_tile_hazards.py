# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host unit tests for byte-span RAW/WAR/WAW hazard ordering in external memory mode."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import torch
import torch.utils.dlpack

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions
from triton_dist.mega_triton_kernel.core.tile_graph import EdgeOrigin
import triton_dist.mega_kernel_ascend.models_blade.tasks  # noqa: F401


def _new_external_builder() -> ModelBuilder:
    return ModelBuilder(
        memory_policy="external",
        hardware=HardwareProfile.pinned("950"),
        tiling_options=TilingOptions(prune=False),
    )


def _op_pairs(tg) -> set[tuple[int, int]]:
    nodes = {n.id: n.op_id for n in tg.nodes}
    return {(nodes[e.src], nodes[e.dst]) for e in tg.edges}


def _edges_between(tg, src_op: int, dst_op: int):
    nodes = {n.id: n.op_id for n in tg.nodes}
    return [e for e in tg.edges if nodes[e.src] == src_op and nodes[e.dst] == dst_op]


class ExternalTileHazardTests(unittest.TestCase):
    def _register_abs(self, builder: ModelBuilder, x: torch.Tensor, y: torch.Tensor):
        with patch("triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"):
            return builder._register_op("abs", [[x], [y]], tiling_fields={"TILE_ROWS": 16})

    def test_exact_view_raw_preserves_exact_tile_edges(self):
        builder = _new_external_builder()
        self.addCleanup(builder.finalize)
        buf = torch.empty((32, 64), dtype=torch.float32)
        inp = torch.empty((32, 64), dtype=torch.float32)
        out = torch.empty((32, 64), dtype=torch.float32)
        self._register_abs(builder, inp, buf)
        self._register_abs(builder, buf, out)
        tg = builder._tilegraph()
        edges = _edges_between(tg, 0, 1)
        self.assertEqual(len(edges), 2)
        self.assertTrue(all(e.origin == EdgeOrigin.Exact for e in edges))

    def test_overlapping_slice_raw_war_waw_and_partial_overwrite(self):
        # 1) Partial overwrite retains prior overlapping writer while ordering WAW.
        b_raw = _new_external_builder()
        self.addCleanup(b_raw.finalize)
        buf = torch.empty((128, 64), dtype=torch.float32)
        src_full = torch.empty((128, 64), dtype=torch.float32)
        src_half = torch.empty((64, 64), dtype=torch.float32)
        dst_full = torch.empty((128, 64), dtype=torch.float32)
        self._register_abs(b_raw, src_full, buf)          # op 0 writes [0, 128)
        self._register_abs(b_raw, src_half, buf[:64])     # op 1 writes [0, 64) -> WAW(0->1)
        self._register_abs(b_raw, buf, dst_full)          # op 2 reads [0, 128) -> RAW(0->2) & RAW(1->2)
        tg = b_raw._tilegraph()
        pairs = _op_pairs(tg)
        self.assertIn((0, 1), pairs)
        self.assertIn((0, 2), pairs)
        self.assertIn((1, 2), pairs)
        self.assertTrue(all(e.origin == EdgeOrigin.Conservative for e in _edges_between(tg, 1, 2)))

        # 2) Full overwrite prunes completely covered prior writer/reader.
        b_full = _new_external_builder()
        self.addCleanup(b_full.finalize)
        buf2 = torch.empty((128, 64), dtype=torch.float32)
        self._register_abs(b_full, src_half, buf2[:64])   # op 0 writes [0, 64)
        self._register_abs(b_full, src_full, buf2)        # op 1 writes [0, 128) -> WAW(0->1), prunes 0
        self._register_abs(b_full, buf2, dst_full)        # op 2 reads [0, 128) -> RAW(1->2) only
        self.assertEqual(_op_pairs(b_full._tilegraph()), {(0, 1), (1, 2)})

        # 3) WAR: earlier reader of overlapping slice must precede later writer.
        b_war = _new_external_builder()
        self.addCleanup(b_war.finalize)
        buf3 = torch.empty((128, 64), dtype=torch.float32)
        out3 = torch.empty((64, 64), dtype=torch.float32)
        self._register_abs(b_war, buf3[32:96], out3)      # op 0 reads [32, 96)
        self._register_abs(b_war, src_half, buf3[:64])    # op 1 writes [0, 64) -> WAR(0->1)
        self.assertIn((0, 1), _op_pairs(b_war._tilegraph()))

    def test_disjoint_slices_noncontiguous_overlap_and_replay_determinism(self):
        # Disjoint slices produce zero edges.
        b_disj = _new_external_builder()
        self.addCleanup(b_disj.finalize)
        buf = torch.empty((128, 64), dtype=torch.float32)
        in0 = torch.empty((64, 64), dtype=torch.float32)
        out1 = torch.empty((64, 64), dtype=torch.float32)
        self._register_abs(b_disj, in0, buf[:64])
        self._register_abs(b_disj, buf[64:], out1)
        self.assertEqual(b_disj._tilegraph().edges, [])

        # Non-contiguous write does not prune prior writer in same buffer.
        b_nc = _new_external_builder()
        self.addCleanup(b_nc.finalize)
        mat = torch.empty((32, 128), dtype=torch.float32)
        full_in = torch.empty((32, 128), dtype=torch.float32)
        left_in = torch.empty((32, 64), dtype=torch.float32)
        full_out = torch.empty((32, 128), dtype=torch.float32)
        self._register_abs(b_nc, full_in, mat)            # op 0 writes [32, 128)
        self._register_abs(b_nc, left_in, mat[:, :64])    # op 1 writes non-contiguous left half
        self._register_abs(b_nc, mat, full_out)           # op 2 reads full -> needs 0 and 1
        tg1 = b_nc._tilegraph()
        b_nc._tilegraph_cache = None
        tg2 = b_nc._tilegraph()
        self.assertEqual(_op_pairs(tg1), {(0, 1), (0, 2), (1, 2)})
        self.assertEqual(tg1.edges, tg2.edges)

    def test_dlpack_shifted_origin_raw_and_large_war_star_hub(self):
        # 1) Two independent DLPack imports of shifted views both report storage_offset()==0;
        #    differing data_ptr() must fall back to full overlap so producer tile 1 orders consumer tile 0.
        b_dl = _new_external_builder()
        self.addCleanup(b_dl.finalize)
        backing = torch.empty((48, 64), dtype=torch.float32)
        src = torch.empty((32, 64), dtype=torch.float32)
        view_a = torch.utils.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(backing[:32]))
        view_b = torch.utils.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(backing[16:48]))
        out = torch.empty((32, 64), dtype=torch.float32)
        self._register_abs(b_dl, src, view_a)
        self._register_abs(b_dl, view_b, out)
        tg = b_dl._tilegraph()
        edges = _edges_between(tg, 0, 1)
        src_tiles = {n.id: n.tile_id for n in tg.nodes if n.op_id == 0}
        dst_tiles = {n.id: n.tile_id for n in tg.nodes if n.op_id == 1}
        self.assertIn((1, 0), {(src_tiles[e.src], dst_tiles[e.dst]) for e in edges})

        # 2) Large WAR (1-row reader -> 769-row overwrite) routes via VIRTUAL_OP_ID hub (<= 768 depCount).
        b_big = _new_external_builder()
        self.addCleanup(b_big.finalize)
        big = torch.empty((769, 64), dtype=torch.float32)
        small_out = torch.empty((1, 64), dtype=torch.float32)
        big_in = torch.empty((769, 64), dtype=torch.float32)
        with patch("triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"):
            b_big._register_op("abs", [[big[:1]], [small_out]], tiling_fields={"TILE_ROWS": 1})
            b_big._register_op("abs", [[big_in], [big]], tiling_fields={"TILE_ROWS": 1})
        tg_big = b_big._tilegraph()
        op0_node = next(n.id for n in tg_big.nodes if n.op_id == 0)
        op0_out_deg = sum(1 for e in tg_big.edges if e.src == op0_node)
        self.assertEqual(op0_out_deg, 1)
        self.assertTrue(any(n.op_id == 65535 for n in tg_big.nodes))

    def test_aggregate_fanout_hub_and_external_optimize_tile_graph(self):
        # Producer touching many <=64-tile consumers exceeds 512 aggregate edges and
        # switches later pairs onto VIRTUAL_OP_ID hubs cleanly under external optimize_tile_graph.
        builder = ModelBuilder(
            memory_policy="external",
            hardware=HardwareProfile.pinned("950"),
            tiling_options=TilingOptions(prune=False),
            optimize_tile_graph=True,
        )
        self.addCleanup(builder.finalize)
        buf = torch.empty((64, 64), dtype=torch.float32)
        src = torch.empty((64, 64), dtype=torch.float32)
        in_small = torch.empty((56, 64), dtype=torch.float32)
        with patch("triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"):
            builder._register_op("abs", [[src], [buf]], tiling_fields={"TILE_ROWS": 64})
            for _ in range(10):
                builder._register_op("abs", [[in_small], [buf[:56]]], tiling_fields={"TILE_ROWS": 1})
        tg = builder._tilegraph()
        op0_node = next(n.id for n in tg.nodes if n.op_id == 0)
        op0_out_deg = sum(1 for e in tg.edges if e.src == op0_node)
        self.assertLessEqual(op0_out_deg, 512)
        self.assertTrue(any(n.op_id == 65535 for n in tg.nodes))


if __name__ == "__main__":
    unittest.main()
