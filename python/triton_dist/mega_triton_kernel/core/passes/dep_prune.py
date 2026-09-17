# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# dep_prune pass: remove transitively redundant producer links from
# ``Node.input_producers`` so that ``Graph.to_tasks()`` does not emit
# redundant tile-level ``TaskDependency`` entries.
#
# Background: ``Graph.new_node`` records port-level ``input_producers``
# by matching ``(data_ptr, nbytes)``. When a direct edge ``A -> B`` exists
# AND a longer path ``A -> C -> ... -> B`` exists, the direct edge is
# redundant: B reaches A through C regardless, and the direct edge only
# forces the scheduler to wait on A in addition to C, needlessly
# serializing.
#
# This pass runs on the in-memory Graph. It computes the transitive
# closure of the producer/consumer graph, identifies redundant producer
# ports, and **deletes** them from ``Node.input_producers``. Because
# ``to_tasks()`` iterates ``input_producers.items()``, deleted entries
# are naturally skipped.
#
# Algorithm (transitive reduction via single-pass reachability):
#   For each op A, compute the set of ops reachable from A via a path of
#   length >= 2. A direct producer link A -> B (via port p on B) is
#   redundant iff B is in that set.
#
#   reachable_indirect[A] = union over each direct successor C of A of
#                           closure(C), where closure(C) is the set of ops
#   reachable from C via a path of length >= 1 (strict descendants).
#
#   closure is computed via iterative post-order DFS + DP: every node's
#   closure is filled exactly once. The traversal is O(V + E); the closure
#   sets are worst-case O(V^2) total, inherent to transitive closure.
#
# Safety: only producer links with an alternative path are removed;
# reachability is preserved. Idempotent. Handles length-3+ witnesses.
from __future__ import annotations

from typing import Dict, List, Set, Tuple, TYPE_CHECKING

from .base import Pass

if TYPE_CHECKING:
    from ..graph import Graph


def _dedup_preserve_order(xs):
    """Return ``xs`` with duplicates removed, preserving first-seen order."""
    seen = set()
    out = []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _compute_closures(successors: Dict[int, List[int]],
                      cache: Dict[int, Set[int]]) -> None:
    """Fill ``cache[v]`` with the strict descendants of every node.

    Iterative post-order DFS + DP: children finish before parents, so each
    node's closure is ``{c for c in children} | cache[c]``. Every node's
    closure is computed exactly once. Cycle-safe.
    """
    for start in list(successors.keys()):
        if start in cache:
            continue
        order: List[int] = []
        visited: Set[int] = {start}
        stack: List[Tuple[int, object]] = [
            (start, iter(successors.get(start, [])))
        ]
        while stack:
            node, it = stack[-1]
            advanced = False
            for c in it:
                if c not in visited:
                    visited.add(c)
                    stack.append((c, iter(successors.get(c, []))))
                    advanced = True
                    break
            if not advanced:
                order.append(stack.pop()[0])
        for v in order:
            if v not in cache:
                cache[v] = set()
        for v in order:
            cl: Set[int] = set()
            for c in successors.get(v, []):
                cl.add(c)
                cl |= cache[c]
            cache[v] = cl


class DepPrunePass(Pass):

    def __init__(self, graph: "Graph"):
        self._graph = graph

    def run(self) -> bool:
        """Delete transitively redundant producer links. Returns whether
        any link was removed."""
        nodes = list(self._graph._nodes)
        n = len(nodes)
        if n <= 1:
            return False

        # Map Node object identity -> list index for adjacency.
        node_to_idx: Dict[int, int] = {id(node): i for i, node in enumerate(nodes)}

        # Build successor adjacency from input_producers.
        # successors[a] = list of op indices b such that a is a producer of b.
        successors: Dict[int, List[int]] = {i: [] for i in range(n)}
        for b_idx, node in enumerate(nodes):
            for _port, (src_node, _) in (node.input_producers or {}).items():
                a_idx = node_to_idx.get(id(src_node))
                if a_idx is not None and a_idx != b_idx:
                    successors[a_idx].append(b_idx)
        for i in range(n):
            if len(successors[i]) != len(set(successors[i])):
                successors[i] = _dedup_preserve_order(successors[i])

        # Compute closure(C) = strict descendants of C for every node.
        closure_cache: Dict[int, Set[int]] = {}
        _compute_closures(successors, closure_cache)

        # For each op B, check each input port's producer A.
        # If B is in reachable_indirect[A] (reachable via length >= 2),
        # delete that port from B.input_producers so to_tasks() skips it.
        changed = False
        for b_idx, node in enumerate(nodes):
            to_delete: List[int] = []
            for port, (src_node, _) in list(node.input_producers.items()):
                a_idx = node_to_idx.get(id(src_node))
                if a_idx is None or a_idx == b_idx:
                    continue
                reachable_indirect: Set[int] = set()
                for c in successors.get(a_idx, []):
                    if c == b_idx:
                        continue
                    reachable_indirect |= closure_cache.get(c, set())
                if b_idx in reachable_indirect:
                    to_delete.append(port)
            for port in to_delete:
                del node.input_producers[port]
                changed = True
        return changed
