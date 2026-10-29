# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_comm_workspace_host
# CONDITION: ASCEND

"""Workspace and graph metadata checks in the Ascend test environment."""
from types import SimpleNamespace
from unittest.mock import patch

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile
from triton_dist.mega_triton_kernel.core.tile_graph import deserialize_tilegraph, serialize_tilegraph


class _Buffer:
    def __init__(self, address, size, width=2, device="npu:0"):
        self.address, self.size, self.width, self.device = address, size, width, device

    def data_ptr(self): return self.address
    def numel(self): return self.size
    def element_size(self): return self.width


def test_comm_workspace_ranges():
    builder = ModelBuilder.__new__(ModelBuilder)
    builder._comm_workspace_ranges = []
    builder._claim_comm_workspace(_Buffer(1024, 128), "stage")
    for buffer in (_Buffer(1024, 1), _Buffer(1152, 64, 4), _Buffer(1000, 64)):
        try:
            builder._claim_comm_workspace(buffer, "sync")
        except ValueError:
            pass
        else:
            raise AssertionError("overlapping workspace view was accepted")
    # Adjacent ranges and equal numeric addresses on another device are safe.
    builder._claim_comm_workspace(_Buffer(1280, 128), "adjacent")
    builder._claim_comm_workspace(_Buffer(1024, 128, device="npu:1"), "other device")
    assert len(builder._comm_workspace_ranges) == 3


def test_tile_dependencies_preserve_distinct_predecessors():
    # Two outputs of the same producer must not double-count completion,
    # while different producer tiles and ops must still be waited for.
    builder = ModelBuilder(auto_declare=False)
    stage, sync, other = (torch.empty(4) for _ in range(3))
    builder._graph._nodes = [
        SimpleNamespace(io_tensors=([], [stage, sync])),
        SimpleNamespace(io_tensors=([], [other])),
        SimpleNamespace(io_tensors=([stage, sync, other], [])),
    ]
    builder._tiling = {op: SimpleNamespace(tilecnt=count)
                       for op, count in enumerate((2, 1, 1))}
    graph = deserialize_tilegraph(serialize_tilegraph(builder._tilegraph()))
    assert [(edge.src, edge.dst) for edge in graph.edges] == [(0, 3), (1, 3), (2, 3)]
    builder.finalize()


def test_allreduce_publish_dependencies():
    # Exercise the real wrapper, registry and graph at the runtime fan-out
    # limit, including a tail and more reduction tiles than resident cores.
    for prune in (False, True):
        builder = ModelBuilder(world_size=2, prune=prune,
                               hardware=HardwareProfile.pinned("950"))
        x = torch.empty(768 * 1024 - 1, dtype=torch.bfloat16)
        output = torch.empty_like(x)
        stage = torch.empty(2 * x.numel(), dtype=torch.bfloat16)
        sync = torch.empty((2 + 768) * 16, dtype=torch.int32)
        with patch("triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"):
            reduce_id = builder.make_allreduce(x, output, stage, sync)
        published, reduced = builder.tiling_table().values()
        assert published.tilecnt == 1 and reduced.tilecnt == 768
        assert published.packed_args == reduced.packed_args
        graph = builder._tilegraph()
        reducers = {node.id for node in graph.nodes if node.op_id == reduce_id}
        assert len(graph.edges) == 768
        assert {edge.src for edge in graph.edges} == {0}
        assert {edge.dst for edge in graph.edges} == reducers
        assert builder.tile_dependency_gap() is None
        builder.finalize()

    builder = ModelBuilder(world_size=2)
    too_large = torch.empty(768 * 1024 + 1, dtype=torch.bfloat16)
    try:
        builder.make_allreduce(too_large, too_large, None, None)
    except ValueError as error:
        assert "increase block_size" in str(error)
    else:
        raise AssertionError("AllReduce exceeded the runtime successor limit")
    assert not builder._op_table and not builder._comm_workspace_ranges
    builder.finalize()


def main():
    """Run the checks through testFramework's direct Python entry point."""
    for test in (test_comm_workspace_ranges, test_tile_dependencies_preserve_distinct_predecessors,
                 test_allreduce_publish_dependencies):
        test()
        print(f"[PASS] {test.__name__}")


if __name__ == "__main__":
    main()
