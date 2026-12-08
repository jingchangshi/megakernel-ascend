# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_memory_planning
# CONDITION: ASCEND
"""Core memory placement, reuse safety and graph descriptor regressions."""
if __name__ == "__main__":
    if __package__:
        from ._memory_test_runner import run_with_timeout
    else:
        from _memory_test_runner import run_with_timeout
    run_with_timeout(__file__, 120)

import os
import unittest
from unittest.mock import patch

from triton_dist.mega_kernel_ascend.models_blade.memory import (
    LogicalGraph, SHMEM_PREFIX_BYTES, _fully_ordered_ops, plan_memory, storage_key)
from triton_dist.mega_triton_kernel.core.op_graph import (
    DType, MemoryPool, OpGraph, OpNode, Tensor, TensorDesc,
    deserialize_opgraph, resolve_op_input_descs, serialize_opgraph,
)
from triton_dist.mega_triton_kernel.core.tile_graph import TileEdge, TileGraph, TileNode

# Frozen placement expectations: megakernel-mega_rebuild memory_planner.cpp
# SHA256: a0a24f2d1b626cc493dc478239f215d4f3be96f1ec39607e49501c9860bf7af1
# Frozen wire image; tests never read another source checkout.
WIRE_GRAPH = bytes.fromhex(
    "4f50475241504800000000000100000001000000000000000000000001007701"
    "0800000000000000010000000000000008000000000000000000000000000005"
    "00736861706502006f7001000000000000000000000000000000000100000002"
    "02000000000000000800000000000000000000000000000000000000"
)


def dag(edges, count=4):
    tensors = [Tensor(i, str(i), TensorDesc.make([16], DType.BF16, pool_hint=MemoryPool.Recyclable))
               for i in range(count)]
    ops = [OpNode(id=i, type="add", inputs=[s for s, d in edges if d == i], outputs=[i])
           for i in range(count)]
    tiles = TileGraph([TileNode(i, i, 0, 0) for i in range(count)], [TileEdge(s, d) for s, d in edges])
    return OpGraph(tensors, ops), tiles


def plan(graph, tiles=None, *, disable="0", dump=False):
    with patch.dict(os.environ, MK_DISABLE_MEMORY_REUSE=disable):
        return plan_memory(graph, tiles if tiles is not None else TileGraph([], []), tensor_dump_enabled=dump)


class MemoryPlanningTests(unittest.TestCase):
    def test_five_pools_alignment_and_shared_stage(self):
        for metadata, sizes, offsets in (
            (((4, DType.F32, MemoryPool.Persistent), (65, DType.BF16, MemoryPool.Recyclable),
              (7, DType.I8, MemoryPool.External)), (128, 256, 0, 0), (0, 0, 0)),
            (((1, DType.I32, MemoryPool.ShmemPersistent), (33, DType.I32, MemoryPool.ShmemPersistent),
              (129, DType.U8, MemoryPool.ShmemRecyclable), (257, DType.U8, MemoryPool.ShmemRecyclable)),
             (0, 0, SHMEM_PREFIX_BYTES, 384), (0, 128, 0, 0)),
        ):
            with self.subTest(metadata=metadata):
                graph = OpGraph([Tensor(i, str(i), TensorDesc.make([n], dtype, pool_hint=pool))
                                 for i, (n, dtype, pool) in enumerate(metadata)], [])
                report = plan(graph)
                self.assertEqual(tuple(report["pools"][name] for name in
                                       ("Persistent", "Recyclable", "ShmemPersistent", "ShmemRecyclable")), sizes)
                self.assertEqual(tuple(row["offset"] for row in report["tensors"]), offsets)
        graph.tensors = [Tensor(0, "flags", TensorDesc.make([SHMEM_PREFIX_BYTES + 1], DType.U8,
                                                         pool_hint=MemoryPool.ShmemPersistent))]
        with self.assertRaisesRegex(ValueError, "kShmemPersistentReserve"):
            plan(graph)

    def test_workspaces_do_not_alias_live_inputs_or_outputs(self):
        pools = (MemoryPool.External, MemoryPool.Persistent, *([MemoryPool.Recyclable] * 4))
        graph = OpGraph([Tensor(i, str(i), TensorDesc.make([16], DType.BF16, pool_hint=pool))
                         for i, pool in enumerate(pools)],
                        [OpNode(id=0, inputs=[0, 1], outputs=[2], workspaces=[3]),
                         OpNode(id=1, inputs=[2], outputs=[4], workspaces=[5])])
        tiles = TileGraph([TileNode(i, i, 0, 0) for i in range(2)], [TileEdge(0, 1)])
        report = plan(graph, tiles)
        # The all-to-all edge retires op0's scratch before op1 starts.
        # Live inputs and the current output still occupy separate blocks.
        self.assertEqual(report["pools"]["Recyclable"], 384)
        self.assertEqual([report["offsets"][i] for i in range(2, 6)], [0, 128, 256, 128])

    def test_reuse_switch_and_dump_preserve_separate_buffers(self):
        graph, tiles = dag([(0, 1), (1, 2), (2, 3)])
        for disable, dump, capacity in (("0", False, 384), ("1", False, 512), ("0", True, 512)):
            with self.subTest(disable=disable, dump=dump):
                self.assertEqual(plan(graph, tiles, disable=disable, dump=dump)["pool_bytes"], capacity)

    def test_greedy_size_priority_and_alignment(self):
        graph, tiles = dag([(0, 1), (1, 2), (2, 3)])
        for tensor, elements in zip(graph.tensors, [16, 160, 128, 8]):
            tensor.desc.shape = [elements]
        with patch.dict(os.environ, MK_DISABLE_MEMORY_REUSE="0"):
            report = plan_memory(graph, tiles)
        self.assertEqual((report["baseline_bytes"], report["pool_bytes"]), (896, 768))
        self.assertEqual([b["members"] for b in report["blocks"]], [[0], [1, 3], [2]])
        for block in report["blocks"]:
            self.assertEqual(block["offset"] % 128, 0)
            self.assertGreaterEqual(block["capacity"], max(graph.tensors[i].desc.bytes() for i in block["members"]))

    def test_partial_tile_edges_do_not_enable_whole_op_reuse(self):
        graph, _ = dag([(0, 1), (1, 2)], count=3)
        tiles = TileGraph([TileNode(2 * op + t, op, t, 0) for op in range(3) for t in range(2)],
                          [TileEdge(s, d) for s, d in [(0, 2), (1, 3), (2, 4), (3, 5)]])
        with patch.dict(os.environ, MK_DISABLE_MEMORY_REUSE="0"):
            self.assertEqual(plan_memory(graph, tiles)["saved_bytes"], 0)

    def test_workspace_order_only_records_pairs_from_owners(self):
        count = 512
        _, tiles = dag([(i, i + 1) for i in range(count - 1)], count=count)
        pairs = _fully_ordered_ops(tiles, [[i] for i in range(count)], {0})
        self.assertEqual(pairs, {(0, i) for i in range(1, count)})

    def test_workspace_reuse_requires_complete_ancestor_dependency(self):
        pools = (MemoryPool.Persistent, *([MemoryPool.Recyclable] * 4))
        graph = OpGraph(
            [Tensor(i, str(i), TensorDesc.make([16], DType.BF16, pool_hint=pool))
             for i, pool in enumerate(pools)],
            [
                OpNode(id=0, type="qsfa", inputs=[0], outputs=[1], workspaces=[2]),
                OpNode(id=1, type="add", inputs=[1], outputs=[3]),
                OpNode(id=2, type="add", inputs=[3], outputs=[4]),
            ],
        )
        tiles = TileGraph(
            [TileNode(2 * op + tile, op, tile, 0)
             for op in range(3) for tile in range(2)],
            [
                # QSFA -> Add only covers one query tile.
                TileEdge(0, 2),
                # Add -> Add covers the complete producer/consumer product.
                TileEdge(2, 4), TileEdge(2, 5),
                TileEdge(3, 4), TileEdge(3, 5),
            ],
        )
        report = plan_memory(graph, tiles)
        self.assertNotIn((0, 1), report["coarse_bindings"])
        self.assertIn((1, 2), report["coarse_bindings"])
        self.assertNotEqual(report["offsets"][2], report["offsets"][4])

    def test_workspace_reuse_after_owner_tiles_fully_complete(self):
        pools = (MemoryPool.Persistent, *([MemoryPool.Recyclable] * 4))
        graph = OpGraph(
            [Tensor(i, str(i), TensorDesc.make([16], DType.BF16, pool_hint=pool))
             for i, pool in enumerate(pools)],
            [
                OpNode(id=0, type="qsfa", inputs=[0], outputs=[1], workspaces=[2]),
                OpNode(id=1, type="add", inputs=[1], outputs=[3]),
            ],
        )
        tiles = TileGraph(
            [TileNode(2 * op + tile, op, tile, 0)
             for op in range(2) for tile in range(2)],
            [
                # The workspace owner fully retires before the later consumer.
                TileEdge(0, 2), TileEdge(0, 3),
                TileEdge(1, 2), TileEdge(1, 3),
            ],
        )
        report = plan_memory(graph, tiles)
        self.assertIn((0, 1), report["coarse_bindings"])
        self.assertEqual(report["offsets"][2], report["offsets"][3])

    def test_invalid_tensor_ids_and_cycles_are_rejected(self):
        graph, tiles = dag([(0, 1), (1, 2)], count=3)
        graph.ops[0].workspaces = [len(graph.tensors)]
        with self.assertRaisesRegex(ValueError, "invalid tensor ID"):
            plan_memory(graph, tiles)
        graph.ops[0].workspaces = []
        tiles.edges.append(TileEdge(2, 0))
        with self.assertRaisesRegex(ValueError, "cyclic"):
            plan_memory(graph, tiles)

    def test_wire_preserves_initializers_and_physical_capacity(self):
        graph = deserialize_opgraph(WIRE_GRAPH)
        physical = graph.tensors[0].desc
        self.assertEqual((physical.dtype, physical.shape, physical.bytes()), (DType.U8, [8], 8))
        logical, = resolve_op_input_descs(graph, graph.ops[0])
        self.assertEqual((logical.shape, logical.bytes()), ([2, 8], 16))
        self.assertEqual((physical.shape, physical.bytes()), ([8], 8))
        self.assertEqual(serialize_opgraph(graph), WIRE_GRAPH)

        graph = OpGraph([
            Tensor(0, "input", TensorDesc.make([4], DType.BF16, pool_hint=MemoryPool.Persistent)),
            Tensor(1, "output", TensorDesc.make([4], DType.BF16)),
        ], [OpNode(0, "add", inputs=[0], outputs=[1], input_shapes=[[2, 2]])],
            tensor_init_data={0: b"\x00" * 8})
        wire = serialize_opgraph(graph)
        self.assertEqual(wire[:24], b"OPGRAPH\x00" + b"\x00" * 4
                         + b"\x02\x00\x00\x00\x01\x00\x00\x00\x01\x00\x00\x00")
        self.assertEqual(deserialize_opgraph(wire), graph)
        self.assertEqual(len(serialize_opgraph(OpGraph([], []))), 24)
        with self.assertRaisesRegex(ValueError, "bad OpGraph magic"):
            deserialize_opgraph(b"NOTGRAPH" + wire[8:])


class CaptureValidationTests(unittest.TestCase):
    @staticmethod
    def append(graph, source, output, policy=None):
        graph.validate_op("test", [source], [output], policy=policy)
        for tensor in (source, output):
            graph.declare_tensor(tensor)
        return graph.new_node([], "test", [[source], [output]], {}, policy=policy)

    def test_capture_work_does_not_grow_with_unrelated_history(self):
        import torch

        for count in (0, 128):
            graph = LogicalGraph()
            # Historical weights must not be inspected again for each new op.
            for _ in range(count):
                graph.declare_tensor(torch.empty(8))
            source, output = torch.empty(8), torch.empty(8)
            with patch.object(graph, "_metadata", wraps=graph._metadata) as metadata:
                self.append(graph, source, output)
            self.assertLessEqual(metadata.call_count, 4)
            graph.validate_unchanged()

    def test_unrelated_mutation_is_rejected_at_export(self):
        import torch

        graph = LogicalGraph()
        historical = torch.empty(8)
        graph.declare_tensor(historical)
        historical.resize_(4)
        self.append(graph, torch.empty(8), torch.empty(8))
        with self.assertRaisesRegex(RuntimeError, "metadata/storage changed"):
            graph.export()

    def test_current_storage_alias_mutation_is_rejected_during_capture(self):
        import torch

        graph = LogicalGraph()
        source = torch.empty(8)
        alias = source.detach()
        graph.declare_tensor(source)
        graph.declare_tensor(alias)
        alias.resize_(4)
        with self.assertRaisesRegex(RuntimeError, "metadata/storage changed"):
            self.append(graph, source, torch.empty(8))

    def test_release_updates_only_related_alias_addresses(self):
        import torch

        graph = LogicalGraph()
        source, intermediate = torch.empty(8), torch.empty(8)
        self.append(graph, source, intermediate)
        alias = intermediate.detach()
        graph.declare_tensor(alias)
        unrelated = torch.empty(8)
        graph.declare_tensor(unrelated)
        unrelated_snapshot = graph.snapshots[id(unrelated)]
        # Consuming an owned intermediate releases every view of its storage.
        self.append(graph, intermediate, torch.empty(8))
        self.assertEqual(intermediate.untyped_storage().nbytes(), 0)
        self.assertIsNone(graph.snapshots[id(intermediate)][-1])
        self.assertIsNone(graph.snapshots[id(alias)][-1])
        self.assertIs(graph.snapshots[id(unrelated)], unrelated_snapshot)
        graph.validate_unchanged()
        intermediate.untyped_storage().resize_(32)
        with self.assertRaisesRegex(RuntimeError, "released tensor storage changed"):
            graph.validate_unchanged()

    def test_global_external_overlap_is_rejected_at_export(self):
        import torch

        buffer = bytearray(64)
        first = torch.frombuffer(buffer, dtype=torch.uint8, count=32)
        second = torch.frombuffer(buffer, dtype=torch.uint8, count=32, offset=16)
        self.assertNotEqual(storage_key(first), storage_key(second))
        graph = LogicalGraph()
        self.append(graph, first, torch.empty(8))
        self.append(graph, second, torch.empty(8))
        with self.assertRaisesRegex(ValueError, "overlapping external storage"):
            graph.export()

    def test_clone_keeps_independent_storage_index_and_pending_outputs(self):
        import torch

        graph = LogicalGraph()
        source, intermediate = torch.empty(8), torch.empty(8)
        self.append(graph, source, intermediate)
        clone = graph.clone()
        alias = source.detach()
        clone.declare_tensor(alias)
        self.assertNotIn(id(alias), graph._views_by_storage[storage_key(source)])
        self.assertIn(id(alias), clone._views_by_storage[storage_key(source)])
        self.append(clone, intermediate, torch.empty(8))
        self.assertIn(storage_key(intermediate), graph.capture._releasable_stores)
        self.assertNotIn(storage_key(intermediate), clone.capture._releasable_stores)
        clone.validate_unchanged()


if __name__ == "__main__":
    unittest.main()
