# Run: python -m triton_dist.mega_kernel_ascend.test.host.test_inactive_experts
# CONDITION: ASCEND
"""Host checks for the skip callback's dynamic completion contract."""
from collections import Counter, deque
from types import SimpleNamespace as NS
import unittest

from triton_dist.mega_kernel_ascend.models_blade.inactive_experts import (
    build_inactive_tilegraph, callback_metadata, skip_pre_dispatch_ops,
)
from triton_dist.mega_triton_kernel.core.tile_graph import EdgeOrigin, TileEdge, TileGraph, TileNode


def fixture(lanes=8, fused=True, td=False, *, td_matmuls=False):
    up, down = 3, 4 if fused else 5
    matmul = "grouped_matmul_w4a8" if td_matmuls else "ascendc_grouped_matmul_down"
    kinds = ["ascendc_moe_sort_expertidx_and_token_count", "ascendc_moe_init_routing_v3",
             "ascendc_abs", "ascendc_grouped_matmul_gateup_swiglu" if fused else
             matmul]
    if not fused:
        kinds.append("swiglu_group_quant_grouped" if td else "ascendc_swiglu_group_quant")
    elif td:
        kinds[up] = "grouped_matmul_w4a8_swiglu_quant"
    kinds += [matmul, "finalize", "reuse"]
    counts = [1, 3, 2] + [lanes] * (down - up + 1) + [2, 1]
    tasks = {i: NS(op_type=kind, io_tensors=([NS(shape=(64, 64)), NS(shape=(256,))], []))
             for i, kind in enumerate(kinds)}
    builder = NS(_op_table=tasks, _tiling={i: NS(tilecnt=n) for i, n in enumerate(counts)},
                 _inactive_expert_groups=[(1, up, down)])
    nodes, by_op = [], {}
    for op, count in enumerate(counts):
        by_op[op] = []
        for lane in range(count):
            by_op[op].append(len(nodes))
            nodes.append(TileNode(len(nodes), op, lane, 0))
    pairs = [(0, 1), (0, 2), (0, up), (0, down), (1, up),
             (2, down + 1), (down, down + 1), (up, down + 2), (down + 1, down + 2)]
    pairs += [(op, op + 1) for op in range(up, down)]
    edges = [TileEdge(src, dst) for a, b in pairs for src in by_op[a] for dst in by_op[b]]
    return builder, TileGraph(nodes, edges)


class InactiveExpertGraphTests(unittest.TestCase):
    def test_every_active_count_completes_without_dispatching_inactive_lanes(self):
        for fused, td, td_matmuls in (
                (False, False, False), (False, True, False), (False, True, True),
                (True, False, False), (True, True, False)):
            for lanes in (1, 8, 32):
                builder, raw = fixture(lanes, fused, td, td_matmuls=td_matmuls)
                graph = build_inactive_tilegraph(builder, raw)
                producer, up, down = builder._inactive_expert_groups[0]
                outgoing = {n.id: [] for n in graph.nodes}
                indegree = Counter(e.dst for e in graph.edges)
                for edge in graph.edges:
                    self.assertLess(edge.src, edge.dst)
                    outgoing[edge.src].append(edge.dst)
                for active_count in (*range(lanes + 1), lanes + 1, 256):
                    active = min(active_count, lanes)
                    progress, done = Counter(), set()
                    ready = deque(n.id for n in graph.nodes if not indegree[n.id])

                    def satisfy(target, count=1):
                        progress[target] += count
                        self.assertLessEqual(progress[target], indegree[target])
                        if progress[target] == indegree[target]:
                            ready.append(target)

                    while ready:
                        tile = graph.nodes[ready.popleft()]
                        self.assertNotIn(tile.id, done)
                        done.add(tile.id)
                        if tile.op_id == producer:
                            if sum(graph.nodes[i].op_id == producer for i in done) == 3:
                                ready.extend(n.id for n in graph.nodes
                                             if n.op_id == up and n.tile_id < active)
                                first_down = next(n.id for n in graph.nodes if n.op_id == down)
                                for target in outgoing[first_down]:
                                    if lanes > active:
                                        satisfy(target, lanes - active)
                            continue
                        for target in outgoing[tile.id]:
                            satisfy(target)
                    expected = {n.id for n in graph.nodes
                                if not (up <= n.op_id <= down and n.tile_id >= active)}
                    self.assertEqual(done, expected)

    def test_device_counter_boundaries(self):
        builder, raw = fixture()
        graph = build_inactive_tilegraph(builder, raw)
        self.assertEqual(skip_pre_dispatch_ops(graph, [(1, 3, 4)]), [3, 4, 5, 6])

    def test_dense_graph_has_no_expert_context(self):
        builder, graph = fixture()
        builder._inactive_expert_groups = []
        self.assertEqual(callback_metadata(builder), dict(num_experts=0, skip_steps=0,
                         moe_experts_per_tile=1, inactive_expert_groups=()))
        self.assertIs(build_inactive_tilegraph(builder, graph), graph)

    def test_multiple_layers_keep_distinct_groups(self):
        first, a = fixture()
        second, b = fixture()
        op_offset, tile_offset = len(first._op_table), len(a.nodes)
        first._op_table.update({op + op_offset: task for op, task in second._op_table.items()})
        first._tiling.update({op + op_offset: tiling for op, tiling in second._tiling.items()})
        first._inactive_expert_groups += [tuple(op + op_offset for op in group)
                                          for group in second._inactive_expert_groups]
        nodes = a.nodes + [TileNode(n.id + tile_offset, n.op_id + op_offset, n.tile_id, 0)
                           for n in b.nodes]
        edges = a.edges + [TileEdge(e.src + tile_offset, e.dst + tile_offset) for e in b.edges]
        edges.append(TileEdge(tile_offset - 1, tile_offset))
        graph = build_inactive_tilegraph(first, TileGraph(nodes, edges))
        self.assertEqual(callback_metadata(first)["inactive_expert_groups"],
                         ((1, 3, 4), (op_offset + 1, op_offset + 3, op_offset + 4)))
        self.assertTrue(all(edge.src < edge.dst for edge in graph.edges))

    def test_unsupported_provider_or_lane_count_fails(self):
        builder, _ = fixture(fused=False)
        builder._op_table[4].op_type = "swiglu_group_quant"
        with self.assertRaisesRegex(ValueError, "native"):
            callback_metadata(builder)
        builder, _ = fixture()
        builder._tiling[4].tilecnt = 7
        with self.assertRaisesRegex(ValueError, "uniform"):
            callback_metadata(builder)

    def test_early_consumer_is_rejected(self):
        builder, graph = fixture(fused=False)
        # A non-chain consumer between routing and up cannot wait for down.
        graph.edges.append(TileEdge(next(n.id for n in graph.nodes if n.op_id == 1),
                                    next(n.id for n in graph.nodes if n.op_id == 2)))
        with self.assertRaisesRegex(ValueError, "early consumer"):
            build_inactive_tilegraph(builder, graph)

    def test_inactive_tilegraph_emits_no_hidden_edges(self):
        for fused, td in ((False, False), (True, False), (True, True)):
            builder, raw = fixture(lanes=4, fused=fused, td=td)
            graph = build_inactive_tilegraph(builder, raw)
            self.assertTrue(all(e.origin != EdgeOrigin.Hidden for e in graph.edges))

    def test_virtual_hub_backward_edge_allowed_when_skip_active(self):
        builder, raw = fixture(lanes=4, fused=True)
        hub_id = len(raw.nodes)
        raw.nodes.append(TileNode(hub_id, 65535, 0, 0))
        aux_node = next(n.id for n in raw.nodes if n.op_id == 2)
        raw.edges.append(TileEdge(aux_node - 1, hub_id, EdgeOrigin.Conservative))
        raw.edges.append(TileEdge(hub_id, aux_node, EdgeOrigin.Conservative))
        graph = build_inactive_tilegraph(builder, raw)
        self.assertIn(TileEdge(hub_id, aux_node, EdgeOrigin.Conservative), graph.edges)


if __name__ == "__main__":
    unittest.main()
