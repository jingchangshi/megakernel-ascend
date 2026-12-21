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
    builder._memory_policy = "external"
    pending = builder._validate_comm_workspaces([(_Buffer(1024, 128), "stage")])
    builder._commit_comm_workspaces(pending)
    for buffer in (_Buffer(1024, 1), _Buffer(1152, 64, 4), _Buffer(1000, 64)):
        try:
            builder._validate_comm_workspaces([(buffer, "sync")])
        except ValueError:
            pass
        else:
            raise AssertionError("overlapping workspace view was accepted")
    # Intra-call overlap between stage and sync is rejected with zero state mutation.
    try:
        builder._validate_comm_workspaces([
            (_Buffer(2048, 128), "stage"),
            (_Buffer(2100, 16, 4), "sync"),
        ])
    except ValueError:
        pass
    else:
        raise AssertionError("intra-call overlapping stage/sync pair was accepted")
    assert len(builder._comm_workspace_ranges) == 1
    # Adjacent ranges and equal numeric addresses on another device are safe.
    builder._commit_comm_workspaces(builder._validate_comm_workspaces([
        (_Buffer(1280, 128), "adjacent"),
        (_Buffer(1024, 128, device="npu:1"), "other device"),
    ]))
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


def test_allreduce_fused_tiles_stay_resident():
    # Fused one-shot: one rank chunk per tile, and workspace inputs create no
    # internal producer edges.
    for prune in (False, True):
        builder = ModelBuilder(world_size=2, prune=prune,
                               hardware=HardwareProfile(
                                   name="950", ub_bytes=2 * 1024 * 1024,
                                   aiv_count=56),
                               intended_block_dim=8)
        budget = builder._intended_block_dim
        n = budget * 8192 - 1
        x = torch.empty(n, dtype=torch.bfloat16)
        output = torch.empty_like(x)
        stage = torch.empty(2 * n, dtype=torch.bfloat16)
        sync = torch.empty((2 + 2 * (2 + 1)) * 16, dtype=torch.int32)
        with patch("triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"):
            op_id = builder.make_allreduce(x, output, stage, sync, block_size=8192)
        entries = list(builder.tiling_table().values())
        assert len(entries) == 1
        assert entries[0].tilecnt == 2
        graph = builder._tilegraph()
        assert {node.id for node in graph.nodes if node.op_id == op_id}
        assert not graph.edges  # stage/sync workspaces have no producer
        assert builder.tile_dependency_gap() is None
        builder.finalize()

    # Rank tiles must fit the resident launch width.
    builder = ModelBuilder(world_size=8, intended_block_dim=4)
    n = 4 * 8192 * 8
    x = torch.empty(n, dtype=torch.bfloat16)
    output = torch.empty_like(x)
    stage = torch.empty(8 * n, dtype=torch.bfloat16)
    sync = torch.empty((8 + 8 * (8 + 1)) * 16, dtype=torch.int32)
    with patch("triton_dist.mega_kernel_ascend.models_blade.model_builder._assert_same_npu"):
        try:
            builder.make_allreduce(x, output, stage, sync, block_size=8192)
        except ValueError as error:
            assert "budget" in str(error)
        else:
            raise AssertionError("over-budget rank tiles were accepted")
    builder.finalize()


def main():
    """Run the checks through testFramework's direct Python entry point."""
    for test in (test_comm_workspace_ranges, test_tile_dependencies_preserve_distinct_predecessors,
                 test_allreduce_fused_tiles_stay_resident):
        test()
        print(f"[PASS] {test.__name__}")


if __name__ == "__main__":
    main()
