# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host checks for conservative ordering when tile footprints are unknown."""
from types import SimpleNamespace
from unittest.mock import patch
import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder, _LOGGER
from triton_dist.mega_kernel_ascend.models_blade.tiling.types import TileFootprint
from triton_dist.mega_triton_kernel.core.tile_graph import (
    EdgeOrigin, TileEdge, TileGraph, TileNode, deserialize_tilegraph, serialize_tilegraph)


class _Footprints:
    """Supply known and unknown accesses per tile through the real spec boundary."""

    def __init__(self, ranges):
        """Retain the fixture ranges indexed by tile id."""
        self.ranges = ranges

    def tile_footprint(self, resolved, tile_id, tensor, *, role, index):
        """Return a fixture access without changing dependency generation."""
        return self.ranges[tile_id]


def _pair(writes, reads, *, limit=None, missing_spec=False):
    """Exercise production footprint lookup and pair construction on a shared tensor."""
    builder = ModelBuilder(auto_declare=False)
    builder._tiling = {0: SimpleNamespace(tilecnt=len(writes)),
                       1: SimpleNamespace(tilecnt=len(reads))}
    builder._tiling_specs = {0: _Footprints(writes), 1: _Footprints(reads)}
    if missing_spec:
        del builder._tiling_specs[0]
    builder._tile_edge_skipped = []
    if limit is not None:
        builder.TILE_EDGE_WARNING_THRESHOLD = limit
    node_id = {(0, tile): tile for tile in range(len(writes))}
    node_id.update({(1, tile): len(writes) + tile for tile in range(len(reads))})
    shared = torch.empty((4, 8), dtype=torch.bfloat16)
    edges = builder._pair_edges(node_id, 0, 0, 1, 0, shared, EdgeOrigin, TileEdge)
    return edges, builder._tile_edge_skipped


def test_unknown_either_side():
    """Unknown producer, consumer or both must connect every relevant tile pair."""
    row = TileFootprint((0, 0), (1, 8))
    for writes, reads in (([None, None], [row, row, row]),
                          ([row, row], [None, None, None]),
                          ([None, None], [None, None, None])):
        edges, skipped = _pair(writes, reads)
        assert not skipped
        assert {(e.src, e.dst) for e in edges} == {
            (src, 2 + dst) for src in range(2) for dst in range(3)}
        assert all(e.origin == EdgeOrigin.Conservative for e in edges)


def test_mixed_known_and_unknown():
    """Keep known intersections exact and avoid adding known disjoint dependencies."""
    row0 = TileFootprint((0, 0), (1, 8))
    row1 = TileFootprint((1, 0), (1, 8))
    edges, skipped = _pair([None, row1], [row0, row1])
    assert not skipped
    assert {(e.src, e.dst, e.origin) for e in edges} == {
        (0, 2, EdgeOrigin.Conservative), (0, 3, EdgeOrigin.Conservative),
        (1, 3, EdgeOrigin.Exact)}


def test_known_footprints_and_missing_spec():
    """Preserve precise graph behavior and apply fallback even without a spec."""
    rows = [TileFootprint((i, 0), (1, 8)) for i in range(2)]
    edges, skipped = _pair(rows, rows)
    assert not skipped
    assert [(e.src, e.dst, e.origin) for e in edges] == [
        (0, 2, EdgeOrigin.Exact), (1, 3, EdgeOrigin.Exact)]
    edges, skipped = _pair(rows, rows, missing_spec=True)
    assert not skipped and len(edges) == 4
    assert all(e.origin == EdgeOrigin.Conservative for e in edges)


def test_warning_and_serialization():
    """Warn once after the actual threshold, retaining every conservative edge."""
    with patch.object(_LOGGER, "warning") as warning:
        edges, skipped = _pair([None, None], [None, None], limit=3)
    warning.assert_called_once()
    assert warning.call_args.args[1:] == (3, 0, 1)
    assert "continuing without dropping dependencies" in warning.call_args.args[0]
    assert len(edges) == 4 and not skipped
    with patch.object(_LOGGER, "warning") as warning:
        edges, skipped = _pair([None, None], [None, None], limit=4)
    warning.assert_not_called()
    assert len(edges) == 4 and not skipped
    nodes = [TileNode(id=i, op_id=i // 2, tile_id=i % 2, output_index=0) for i in range(4)]
    graph = deserialize_tilegraph(serialize_tilegraph(TileGraph(nodes=nodes, edges=edges)))
    assert graph.edges == edges


def test_sparse_scan_and_dense_edge_warning():
    """Warnings count actual intersections; the row scan also handles small graphs."""
    rows = [TileFootprint((i, 0), (1, 8)) for i in range(4)]
    with patch.object(_LOGGER, "warning") as warning, patch.object(
        TileFootprint, "overlaps", side_effect=AssertionError("row windows must use the scan")
    ):
        edges, skipped = _pair(rows, rows, limit=4)
    warning.assert_not_called()
    assert not skipped and len(edges) == 4
    assert {(e.src, e.dst) for e in edges} == {(i, 4 + i) for i in range(4)}
    # A gather reads the whole table per tile. Warn once and keep all 16 edges.
    whole = TileFootprint((0, 0), (4, 8))
    with patch.object(_LOGGER, "warning") as warning:
        edges, skipped = _pair(rows, [whole] * 4, limit=4)
    warning.assert_called_once()
    assert not skipped and len(edges) == 16
    assert {(e.src, e.dst) for e in edges} == {(s, 4 + d) for s in range(4) for d in range(4)}


def test_interval_scan_matches_bruteforce():
    """Compare the optimized scan to full intersection for unsorted/nested intervals."""
    # Include a clipped negative start; its end must use the original start.
    writes = [TileFootprint((s, 0), (n, 8)) for s, n in ((2, 1), (-1, 2), (0, 4), (1, 2))]
    reads = [TileFootprint((s, 0), (n, 8)) for s, n in ((3, 1), (0, 1), (1, 1), (2, 2))]
    expected = {(s, len(writes) + d) for s, w in enumerate(writes)
                for d, r in enumerate(reads) if r.overlaps(w, (4, 8))}
    scanned, _ = _pair(writes, reads)
    assert expected == {(e.src, e.dst) for e in scanned}


def test_non_row_layout_retains_exact_intersections_and_warns_once():
    """Column slices cannot use row-only coordinates; keep full footprint checks."""
    columns = [TileFootprint((0, c), (4, 4)) for c in (0, 4)]
    with patch.object(_LOGGER, "warning") as warning:
        edges, skipped = _pair(columns, columns, limit=1)
    warning.assert_called_once()
    assert not skipped
    assert {(e.src, e.dst, e.origin) for e in edges} == {
        (0, 2, EdgeOrigin.Exact), (1, 3, EdgeOrigin.Exact)}


def test_default_threshold_accepts_dense_gather_example():
    """The review's 650x650 gather relation remains complete below the warning threshold."""
    assert ModelBuilder.TILE_EDGE_WARNING_THRESHOLD == 40_000_000
    whole = TileFootprint((0, 0), (4, 8))
    with patch.object(_LOGGER, "warning") as warning:
        edges, skipped = _pair([whole] * 650, [whole] * 650)
    warning.assert_not_called()
    assert not skipped and len(edges) == 422_500


def test_aliased_views_preserve_all_producer_tiles():
    """Contiguous aliases compare bytes; transposes retain conservative ordering."""
    from triton_dist.mega_kernel_ascend.models_blade.model_builder import _same_tensor_view

    source = torch.empty((4, 8), dtype=torch.bfloat16)
    offset_source = torch.empty((5, 8), dtype=torch.bfloat16)[1:]
    square = torch.empty((4, 4))
    row0 = TileFootprint((0, 0), (1, 8))
    row1 = TileFootprint((1, 0), (1, 8))
    for registered, target, expected in (
            (source, source.reshape(8, 4), {(0, 2), (0, 3)}),
            (source, source.view(torch.int16), {(0, 2), (1, 3)}),
            (offset_source, offset_source.view(torch.uint8).reshape(8, 8), {(0, 2), (0, 3)}),
            (square, square.T, {(0, 2), (0, 3), (1, 2), (1, 3)})):
        assert not _same_tensor_view(registered, target)
        builder = ModelBuilder(auto_declare=False)
        builder._tiling = {0: SimpleNamespace(tilecnt=2), 1: SimpleNamespace(tilecnt=2)}
        builder._tiling_specs = {0: _Footprints([row0, row1]),
                                1: _Footprints([row0, row1])}
        builder._tile_edge_skipped = []
        nodes = {(0, 0): 0, (0, 1): 1, (1, 0): 2, (1, 1): 3}
        edges = builder._pair_edges(nodes, 0, 0, 1, 0, target, EdgeOrigin, TileEdge,
                                    source_tensor=registered)
        assert {(edge.src, edge.dst) for edge in edges} == expected
        origin = EdgeOrigin.Exact if target.is_contiguous() else EdgeOrigin.Conservative
        assert all(edge.origin == origin for edge in edges)
    assert _same_tensor_view(source, source.view_as(source))


def test_graph_reshape_uses_registered_producer_view():
    """The full graph path recognizes shared storage and passes the producer's own view."""
    source = torch.empty((4, 8))
    target = source.reshape(8, 4)
    builder = ModelBuilder(auto_declare=False)
    builder._graph._nodes = [SimpleNamespace(io_tensors=([], [source])),
                             SimpleNamespace(io_tensors=([target], []))]
    builder._tiling = {0: SimpleNamespace(tilecnt=2), 1: SimpleNamespace(tilecnt=2)}
    builder._tiling_specs = {0: _Footprints([TileFootprint((0, 0), (1, 8))] * 2),
                            1: _Footprints([TileFootprint((7, 0), (1, 4))] * 2)}
    graph = builder._tilegraph()
    # The producer writes row 0; consumer row 7 aliases elements 28..31.
    assert not graph.edges


def test_graph_construction_keeps_transitive_edge():
    """Build A->B->C while retaining every dataflow dependency edge."""
    a = torch.empty((2, 8))
    b = torch.empty((2, 8))
    c = torch.empty((2, 8))
    builder = ModelBuilder(auto_declare=False)
    builder._graph._nodes = [
        SimpleNamespace(io_tensors=([], [a])),
        SimpleNamespace(io_tensors=([a], [b])),
        SimpleNamespace(io_tensors=([a, b], [c])),
    ]
    builder._op_original_order = [0, 1, 2]
    builder._tiling = {
        0: SimpleNamespace(tilecnt=1),
        1: SimpleNamespace(tilecnt=1),
        2: SimpleNamespace(tilecnt=1),
    }
    builder._tiling_specs = {}
    graph = builder._tilegraph()
    assert {(edge.src, edge.dst) for edge in graph.edges} == {
        (0, 1), (0, 2), (1, 2),
    }


def main():
    """Run dependency and wire checks without compiling or launching device kernels."""
    for check in (test_unknown_either_side, test_mixed_known_and_unknown,
                  test_known_footprints_and_missing_spec, test_warning_and_serialization,
                  test_sparse_scan_and_dense_edge_warning, test_interval_scan_matches_bruteforce,
                  test_non_row_layout_retains_exact_intersections_and_warns_once,
                  test_default_threshold_accepts_dense_gather_example,
                  test_aliased_views_preserve_all_producer_tiles,
                  test_graph_reshape_uses_registered_producer_view,
                  test_graph_construction_keeps_transitive_edge):
        check()
        print(f"[PASS] {check.__name__} (host only)", flush=True)


if __name__ == "__main__":
    main()
