# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Native coarse bindings and Blade's EdgePruner / StarTopologyReducer.

Bindings belong to graph construction, before these passes. Hidden edges are
kept in the intermediate pass result for inspection and removed from the wire
graph: TD also uses EdgeOrigin.Hidden for live callback ordering edges.
"""
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from itertools import product

from triton_dist.mega_triton_kernel.core.tile_graph import EdgeOrigin, TileEdge, TileGraph, TileNode

VIRTUAL_OP_ID = 65535


def row_major_runs(shape, footprint):
    """Source lowerRowMajorRegion: exact linear runs for a clipped box."""
    if footprint is None or len(footprint.start_indices) != len(shape) or len(footprint.sizes) != len(shape):
        return None
    if not shape:
        return [(0, 1)]
    bounds = [(max(0, int(start)), min(int(size), int(start) + int(extent)))
              for size, start, extent in zip(shape, footprint.start_indices, footprint.sizes)]
    if any(end <= start for start, end in bounds):
        return []
    strides = [1] * len(shape)
    for axis in range(len(shape) - 2, -1, -1):
        strides[axis] = strides[axis + 1] * int(shape[axis + 1])
    axis = len(shape) - 1
    while axis > 0 and bounds[axis] == (0, shape[axis]):
        axis -= 1
    runs = []
    for indices in product(*(range(*bounds[i]) for i in range(axis))):
        base = sum(index * strides[i] for i, index in enumerate(indices))
        start, end = (base + bound * strides[axis] for bound in bounds[axis])
        if runs and start <= runs[-1][1]:
            runs[-1] = (runs[-1][0], max(runs[-1][1], end))
        else:
            runs.append((start, end))
    return runs


def runs_overlap(lhs, rhs):
    i = j = 0
    while i < len(lhs) and j < len(rhs):
        if lhs[i][1] <= rhs[j][0]:
            i += 1
        elif rhs[j][1] <= lhs[i][0]:
            j += 1
        else:
            return True
    return False


@dataclass
class PlannedTileGraph(TileGraph):
    # Host planning metadata, deliberately separate from the runtime tile ABI.
    coarse_bindings: tuple = field(default_factory=tuple)


def ordered_coarse_bindings(graph, full_pairs):
    """Source buildOpEdges order: final op order, then first shared input."""
    producers = {t: op.id for op in graph.ops for t in op.outputs}
    result, seen = [], set()
    for op in graph.ops:
        for tid in op.inputs:
            src = producers.get(tid)
            pair = (src, op.id)
            if src is None or src == op.id or pair in seen:
                continue
            seen.add(pair)
            if pair in full_pairs:
                result.append(pair)
    return tuple(result)


def _tables(graph, tiles):
    producers = {t: op.id for op in graph.ops for t in op.outputs}
    pairs = defaultdict(list)
    for i, edge in enumerate(tiles.edges):
        pairs[tiles.nodes[edge.src].op_id, tiles.nodes[edge.dst].op_id].append(i)
    return producers, pairs


def prune_edges(graph, tiles, *, protected_ops=()):
    """Port of EdgePruner, including its ordered life-table propagation."""
    producers, pairs = _tables(graph, tiles)
    num_ops = len(graph.ops)
    # Build direct op-level producer adjacency once and propagate transitive
    # ancestry bitmasks in topological order so coarse-binding life tables
    # avoid O(N^2) Python set materialization.
    direct_preds = [
        tuple({producers[t] for t in op.inputs if t in producers and producers[t] != op.id})
        for op in graph.ops
    ]
    anc_mask = [0] * num_ops
    indeg = [len(preds) for preds in direct_preds]
    succs = [[] for _ in range(num_ops)]
    for dst_id, preds in enumerate(direct_preds):
        for src_id in preds:
            succs[src_id].append(dst_id)
    topo_q = deque(op_id for op_id in range(num_ops) if indeg[op_id] == 0)
    topo_order = []
    while topo_q:
        cur = topo_q.popleft()
        topo_order.append(cur)
        bits = anc_mask[cur] | (1 << cur)
        anc_mask[cur] = bits
        for nxt in succs[cur]:
            anc_mask[nxt] |= bits
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                topo_q.append(nxt)
    if len(topo_order) != num_ops:
        # Fallback for any non-topological/cyclic synthetic graph.
        for op_id in range(num_ops):
            seen_bits = 0
            q = deque([op_id])
            while q:
                cur = q.popleft()
                bit = 1 << cur
                if seen_bits & bit:
                    continue
                seen_bits |= bit
                q.extend(direct_preds[cur])
            anc_mask[op_id] = seen_bits

    lives_mask = [0] * num_ops
    has_live = [False] * num_ops
    for src, dst in tiles.coarse_bindings:
        lives_mask[dst] |= anc_mask[src]
        has_live[dst] = True

    # Keep the source's behavior; this is not a general transitive reduction.
    for op in range(num_ops):
        if not has_live[op]:
            continue
        queue, seen = deque([op]), {op}
        while queue:
            cur = queue.popleft()
            for pred in direct_preds[cur]:
                if pred in seen:
                    continue
                seen.add(pred)
                if has_live[pred]:
                    lives_mask[op] |= lives_mask[pred]
                else:
                    queue.append(pred)

    edges = [replace(e) for e in tiles.edges]
    protected = set(protected_ops)
    for op in graph.ops:
        predecessors = sorted(direct_preds[op.id])
        for pred in predecessors:
            pred_lives = lives_mask[pred]
            if not pred_lives:
                continue
            for redundant in predecessors:
                if pred == redundant or not ((pred_lives >> redundant) & 1):
                    continue
                if op.id in protected or redundant in protected:
                    continue
                for index in pairs[redundant, op.id]:
                    edges[index].origin = EdgeOrigin.Hidden
    return replace(tiles, edges=edges)


def reduce_stars(graph, tiles, *, protected_ops=()):
    """Port of StarTopologyReducer's op-pair pass (tile pass is a source TODO)."""
    producers, pairs = _tables(graph, tiles)
    nodes, edges = list(tiles.nodes), list(tiles.edges)
    live_incoming_by_dst = defaultdict(set)
    for (p, d), incoming in pairs.items():
        if incoming and edges[incoming[0]].origin != EdgeOrigin.Hidden:
            live_incoming_by_dst[d].add(p)
    erased, protected = set(), set(protected_ops)
    for src, dst in tiles.coarse_bindings:
        if src in protected or dst in protected:
            continue
        indices = pairs[src, dst]
        sources, targets = set(), set()
        for index in indices:
            edge = edges[index]
            if edge.origin == EdgeOrigin.Hidden:
                break
            sources.add(edge.src)
            targets.add(edge.dst)
        if not sources:
            continue
        predecessors = set()
        for tid in graph.ops[dst].inputs:
            pred = producers.get(tid)
            if pred is None or pred == dst:
                continue
            incoming = pairs[pred, dst]
            if incoming and edges[incoming[0]].origin == EdgeOrigin.Hidden:
                continue
            predecessors.add(pred)
        if not predecessors:
            continue
        # TD's borrowed cache aliases can also have WAR/WAW dependencies that
        # are not tensor inputs. They require the normal scoreboard join.
        predecessors.update(live_incoming_by_dst.get(dst, ()))
        single = len(predecessors) == 1
        ns, nd = len(sources), len(targets)
        fuse = ns < ns * nd if single else (ns == 1 and nd > 1) or ns + nd < ns * nd
        if not fuse:
            continue
        erased.update(indices)
        virtual = len(nodes)
        nodes.append(TileNode(virtual, VIRTUAL_OP_ID, int(single), 0))
        origin = edges[indices[0]].origin
        edges.extend(TileEdge(s, virtual, origin) for s in sorted(sources))
        edges.extend(TileEdge(virtual, d, origin) for d in sorted(targets))
    return replace(tiles, nodes=nodes, edges=[e for i, e in enumerate(edges) if i not in erased])


def factor_shared_dependencies(tiles, *, protected_ops=()):
    """Share identical producer sets without ordering unrelated real tiles.

    Precise footprints can leave repeated partial joins after the op-level
    star pass. Each replacement has exactly the same real predecessors. Keep
    callback-protected ops intact and respect CounterSyncInfo.myCounter[8].
    """
    nodes, edges = list(tiles.nodes), tiles.edges
    protected = set(protected_ops)
    by_pair = defaultdict(lambda: defaultdict(list))
    predecessors, real_inputs, virtual_inputs = defaultdict(set), defaultdict(int), defaultdict(int)
    for index, edge in enumerate(edges):
        src, dst = nodes[edge.src].op_id, nodes[edge.dst].op_id
        predecessors[edge.dst].add(src)
        if src == VIRTUAL_OP_ID:
            virtual_inputs[edge.dst] += 1
        else:
            real_inputs[edge.dst] += 1
        if VIRTUAL_OP_ID not in (src, dst) and src not in protected and dst not in protected:
            by_pair[src, dst][edge.dst].append(index)
    erased, added = set(), []
    for (src_op, _), destinations in by_pair.items():
        groups = defaultdict(list)
        for dst, indices in destinations.items():
            groups[tuple(sorted({edges[i].src for i in indices}))].append(dst)
        for sources, targets in groups.items():
            ns, nd = len(sources), len(targets)
            if not ((ns == 1 and nd > 1) or ns * nd > ns + nd):
                continue
            if any(virtual_inputs[dst] + 1 +
                   int(real_inputs[dst] > len(destinations[dst])) > 8 for dst in targets):
                continue
            indices = [i for dst in targets for i in destinations[dst]]
            single = all(predecessors[dst] == {src_op} for dst in targets)
            virtual = len(nodes)
            nodes.append(TileNode(virtual, VIRTUAL_OP_ID, int(single), 0))
            origin = edges[indices[0]].origin
            added.extend(TileEdge(src, virtual, origin) for src in sources)
            added.extend(TileEdge(virtual, dst, origin) for dst in sorted(targets))
            for dst in targets:
                real_inputs[dst] -= len(destinations[dst])
                virtual_inputs[dst] += 1
            erased.update(indices)
    if not added:
        return tiles
    return replace(tiles, nodes=nodes, edges=[e for i, e in enumerate(edges) if i not in erased] + added)


def optimize_tile_graph(graph, tiles, *, protected_ops=()):
    """Preserve bindings and emit only live runtime edges after both passes."""
    # Existing callback barriers are live. Hidden below is only the source
    # pruner's removed-edge annotation, never a callback barrier.
    tiles = replace(tiles, edges=[replace(e, origin=EdgeOrigin.Conservative)
                                 if e.origin == EdgeOrigin.Hidden else e for e in tiles.edges])
    tiles = prune_edges(graph, tiles, protected_ops=protected_ops)
    tiles = reduce_stars(graph, tiles, protected_ops=protected_ops)
    tiles = replace(tiles, edges=[e for e in tiles.edges if e.origin != EdgeOrigin.Hidden])
    return factor_shared_dependencies(tiles, protected_ops=protected_ops)
