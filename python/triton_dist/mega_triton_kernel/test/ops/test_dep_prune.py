################################################################################
#
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
# CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#
################################################################################
#
# dep_prune pass test: verify transitive reduction on Graph.input_producers.
#
# No GPU/torch needed for the core logic. Uses a lightweight FakeNode stub
# that mimics mega_triton_kernel.core.graph.Node (has input_producers dict).
# Loads passes/base.py + passes/dep_prune.py directly, bypassing the heavy
# package __init__ chain (which imports torch + nvshmem).
#
# Topology: diamond with redundant edge
#                op0
#               /    \
#              v      v  <-- (op0 -> op2) is the redundant direct edge
#             op1 --> op2
#
# Before dep_prune: op2.input_producers = {0: (op1, 0), 1: (op0, 0)}
# After  dep_prune: op2.input_producers = {0: (op1, 0)}  -- port 1 deleted
#
# Run:
#   python -m triton_dist.mega_triton_kernel.test.ops.test_dep_prune
import importlib.util
import os
import sys
import types


def _load(name, path, pkg=None):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    if pkg:
        mod.__package__ = pkg
    spec.loader.exec_module(mod)
    return mod


def _load_passes():
    """Load passes/base.py + passes/dep_prune.py without triggering the
    mega_triton_kernel __init__ chain (which imports torch + nvshmem)."""
    here = os.path.dirname(os.path.abspath(__file__))
    # test/ops/ -> ../../core/passes/
    passes_dir = os.path.normpath(os.path.join(
        here, "..", "..", "core", "passes"))
    pkg_name = "_test_dep_prune_passes"
    prune_mod_name = pkg_name + ".dep_prune"
    if prune_mod_name in sys.modules:
        return sys.modules[prune_mod_name]

    parent = types.ModuleType(pkg_name)
    parent.__path__ = [passes_dir]
    sys.modules[pkg_name] = parent

    _load(pkg_name + ".base", os.path.join(passes_dir, "base.py"), pkg=pkg_name)
    prune = _load(prune_mod_name, os.path.join(passes_dir, "dep_prune.py"),
                  pkg=pkg_name)
    return prune


class FakeNode:
    """Mimics mega_triton_kernel.core.graph.Node."""
    def __init__(self, op_type="A"):
        self.tasks = []
        self.op_type = op_type
        self.io_tensors = ([], [])
        self.extra_params = {}
        self.input_producers = {}


class FakeGraph:
    """Mimics mega_triton_kernel.core.graph.Graph."""
    def __init__(self, nodes):
        self._nodes = nodes


def _edges(graph):
    """Return set of (producer_idx, consumer_idx) from input_producers."""
    nodes = graph._nodes
    idx = {id(n): i for i, n in enumerate(nodes)}
    edges = set()
    for b_i, node in enumerate(nodes):
        for _port, (src, _) in node.input_producers.items():
            a_i = idx.get(id(src))
            if a_i is not None and a_i != b_i:
                edges.add((a_i, b_i))
    return edges


def _reachability(graph):
    """Transitive closure from input_producers (safety invariant)."""
    nodes = graph._nodes
    idx = {id(n): i for i, n in enumerate(nodes)}
    successors = {i: [] for i in range(len(nodes))}
    for b_i, node in enumerate(nodes):
        for _port, (src, _) in node.input_producers.items():
            a_i = idx.get(id(src))
            if a_i is not None and a_i != b_i:
                successors[a_i].append(b_i)
    reachable = set()
    for start in range(len(nodes)):
        visited = set()
        stack = list(successors[start])
        while stack:
            c = stack.pop()
            if c in visited:
                continue
            visited.add(c)
            reachable.add((start, c))
            stack.extend(successors[c])
    return reachable


def main():
    prune_mod = _load_passes()
    DepPrunePass = prune_mod.DepPrunePass

    # ---- Test 1: diamond with redundant op0->op2 ----
    print("--- Test 1: diamond with redundant edge ---")
    n0 = FakeNode("A")
    n1 = FakeNode("B")
    n2 = FakeNode("C")
    # op1: port 0 <- op0
    n1.input_producers[0] = (n0, 0)
    # op2: port 0 <- op1, port 1 <- op0 (redundant: path op0->op1->op2 exists)
    n2.input_producers[0] = (n1, 0)
    n2.input_producers[1] = (n0, 0)

    graph = FakeGraph([n0, n1, n2])
    before = _edges(graph)
    reach_before = _reachability(graph)
    print(f"  before: edges={sorted(before)}, reachable={len(reach_before)} pairs")
    assert (0, 2) in before, "fixture must have redundant (0,2) edge"

    changed = DepPrunePass(graph).run()

    after = _edges(graph)
    reach_after = _reachability(graph)
    print(f"  after:  edges={sorted(after)}, reachable={len(reach_after)} pairs")
    assert changed is True, "run() must report the graph was modified"
    assert (0, 2) not in after, "redundant (0,2) must be pruned"
    assert (0, 1) in after and (1, 2) in after, "chain (0,1),(1,2) must survive"
    assert reach_before == reach_after, "reachability must be preserved"
    print("  [OK] redundant edge removed, chain preserved, reachability intact")

    # ---- Test 2: idempotency ----
    print("--- Test 2: idempotency ---")
    changed2 = DepPrunePass(graph).run()
    after2 = _edges(graph)
    assert after2 == after, "second run must be no-op"
    assert changed2 is False, "second run must report no change"
    print("  [OK] idempotent")

    # ---- Test 3: pure chain (no redundancy) ----
    print("--- Test 3: pure chain (no redundancy) ---")
    c0 = FakeNode("A")
    c1 = FakeNode("B")
    c1.input_producers[0] = (c0, 0)
    c2 = FakeNode("C")
    c2.input_producers[0] = (c1, 0)
    graph3 = FakeGraph([c0, c1, c2])
    before3 = _edges(graph3)
    changed3 = DepPrunePass(graph3).run()
    after3 = _edges(graph3)
    print(f"  before={sorted(before3)}  after={sorted(after3)}")
    assert before3 == after3, "no redundancy: must be unchanged"
    assert changed3 is False, "no redundancy: must report no change"
    print("  [OK] chain unchanged")

    # ---- Test 4: length-3-only witness (the case length-2-only misses) ----
    # op0->op1->op2->op3 (chain) + op0->op3 (skip, redundant via length-3 path)
    # NO op0->op2, NO op1->op3 (so no length-2 witness for op0->op3)
    print("--- Test 4: length-3-only witness ---")
    d0 = FakeNode("A")
    d1 = FakeNode("B")
    d2 = FakeNode("C")
    d3 = FakeNode("D")
    d1.input_producers[0] = (d0, 0)
    d2.input_producers[0] = (d1, 0)
    # op3: port 0 <- op2 (chain), port 1 <- op0 (skip, redundant via 0->1->2->3)
    d3.input_producers[0] = (d2, 0)
    d3.input_producers[1] = (d0, 0)
    graph4 = FakeGraph([d0, d1, d2, d3])
    before4 = _edges(graph4)
    reach_before4 = _reachability(graph4)
    print(f"  before: edges={sorted(before4)}")
    assert (0, 3) in before4, "fixture must have skip (0,3)"

    DepPrunePass(graph4).run()
    after4 = _edges(graph4)
    reach_after4 = _reachability(graph4)
    print(f"  after:  edges={sorted(after4)}")
    assert (0, 3) not in after4, "skip (0,3) must be pruned (length-3 path exists)"
    assert (0, 1) in after4 and (1, 2) in after4 and (2, 3) in after4, "chain must survive"
    assert reach_before4 == reach_after4, "reachability must be preserved"
    print("  [OK] length-3 skip pruned, chain preserved, reachability intact")

    # ---- Test 5: complete DAG (all transitive edges present) ----
    # op0->op1, op0->op2, op0->op3, op1->op2, op1->op3, op2->op3
    # All of (0,2), (0,3), (1,3) are redundant; chain is (0,1),(1,2),(2,3)
    print("--- Test 5: complete DAG ---")
    nodes5 = [FakeNode(f"op{i}") for i in range(4)]
    nodes5[1].input_producers[0] = (nodes5[0], 0)
    nodes5[2].input_producers[0] = (nodes5[0], 0)
    nodes5[2].input_producers[1] = (nodes5[1], 0)
    nodes5[3].input_producers[0] = (nodes5[0], 0)
    nodes5[3].input_producers[1] = (nodes5[1], 0)
    nodes5[3].input_producers[2] = (nodes5[2], 0)
    graph5 = FakeGraph(nodes5)
    reach_before5 = _reachability(graph5)
    before5 = _edges(graph5)
    print(f"  before: edges={sorted(before5)}")
    DepPrunePass(graph5).run()
    after5 = _edges(graph5)
    reach_after5 = _reachability(graph5)
    print(f"  after:  edges={sorted(after5)}")
    assert (0, 2) not in after5, "(0,2) redundant via 0->1->2"
    assert (0, 3) not in after5, "(0,3) redundant via 0->1->3 or 0->2->3"
    assert (1, 3) not in after5, "(1,3) redundant via 1->2->3"
    assert (0, 1) in after5 and (1, 2) in after5 and (2, 3) in after5
    assert reach_before5 == reach_after5, "reachability must be preserved"
    print("  [OK] complete DAG reduced to chain, reachability intact")

    print("\nALL dep_prune TESTS PASSED")


if __name__ == "__main__":
    main()
