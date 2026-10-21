"""Host-only checks for KV sparse-attention dependency footprints."""

from types import SimpleNamespace

import pytest
import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TileFootprint,
    TilingOptions,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.kv_quant_sparse_flash_attention import (
    KV_QUANT_SPARSE_PREPARE,
    KV_QUANT_SPARSE_PV_CUBE,
    KV_QUANT_SPARSE_QK_CUBE,
    KV_QUANT_SPARSE_SOFTMAX,
)


class _Tensor:
    def __init__(self, shape):
        self.shape = shape


def _resolved(args, geometry):
    return SimpleNamespace(
        runtime=SimpleNamespace(args=args),
        tile_geometry=geometry,
    )


def test_prepare_footprint_decodes_grouped_sparse_records():
    resolved = _resolved(
        {"B": 2, "S1": 3, "KV_CAPACITY": 64, "SPARSE_COUNT": 16},
        {"TILE_RECORDS": 8},
    )
    output = _Tensor((2, 3, 16, 576))
    footprint = KV_QUANT_SPARSE_PREPARE.tile_footprint(
        resolved, 11, output, role="output", index=0
    )
    assert footprint == TileFootprint((1, 2, 8, 0), (1, 1, 8, 576))


def test_qk_footprint_is_limited_to_one_query_head_and_sparse_block():
    resolved = _resolved(
        {
            "B": 2,
            "S1": 2,
            "N1": 20,
            "SPARSE_COUNT": 20,
            "HEAD_BLOCKS": 2,
            "SPARSE_BLOCKS": 2,
        },
        {"TILE_HEADS": 16, "TILE_SPARSE": 16},
    )
    scores = _Tensor((2, 2, 20, 20))
    footprint = KV_QUANT_SPARSE_QK_CUBE.tile_footprint(
        resolved, 15, scores, role="output", index=0
    )
    assert footprint == TileFootprint((1, 1, 16, 16), (1, 1, 16, 16))


def test_softmax_footprint_covers_one_complete_sparse_row():
    resolved = _resolved(
        {"B": 2, "S1": 2, "N1": 20, "SPARSE_COUNT": 20},
        {"TILE_ROWS": 1},
    )
    scores = _Tensor((2, 2, 20, 20))
    footprint = KV_QUANT_SPARSE_SOFTMAX.tile_footprint(
        resolved, 77, scores, role="input", index=0
    )
    assert footprint == TileFootprint((1, 1, 17, 0), (1, 1, 1, 20))


def test_softmax_length_footprint_covers_current_batch_scalar():
    resolved = _resolved(
        {"B": 2, "S1": 2, "N1": 20, "SPARSE_COUNT": 20},
        {"TILE_ROWS": 1},
    )
    lengths = _Tensor((2,))
    footprint = KV_QUANT_SPARSE_SOFTMAX.tile_footprint(
        resolved, 77, lengths, role="input", index=1
    )
    assert footprint == TileFootprint((1,), (1,))


def _staged_inputs(actual_query_lengths=None):
    batch, q_seq, heads, capacity, sparse_count = 2, 3, 1, 8, 4
    if actual_query_lengths is None:
        actual_query_lengths = torch.full((batch,), q_seq, dtype=torch.int32)
    return (
        torch.empty((batch, q_seq, heads, 576), dtype=torch.float16),
        torch.empty((batch, capacity, 1, 656), dtype=torch.int8),
        torch.empty((batch, q_seq, 1, sparse_count), dtype=torch.int32),
        torch.zeros((batch, 1), dtype=torch.int32),
        actual_query_lengths,
        torch.empty((batch,), dtype=torch.int32),
        torch.empty((batch, q_seq, heads, 512), dtype=torch.float16),
    )


def _builder():
    return ModelBuilder(
        hardware=HardwareProfile.pinned("950"),
        tiling_options=TilingOptions(prune=True),
        mix_mode="mix",
    )


def test_length_producer_connects_to_softmax_consumer():
    query, key, sparse, block_table, actual_q, actual_kv, output = _staged_inputs()
    builder = _builder()
    producer = builder.make_add(
        torch.ones_like(actual_kv), torch.zeros_like(actual_kv), actual_kv
    )
    builder.make_kv_quant_sparse_flash_attention_cube(
        query, key, key, sparse, block_table, actual_q, actual_kv, output
    )
    softmax = next(
        op_id
        for op_id, task in builder._op_table.items()
        if task.op_type == "kv_quant_sparse_softmax"
    )
    graph = builder._tilegraph()
    producer_nodes = {
        node_id for node_id, node in enumerate(graph.nodes) if node.op_id == producer
    }
    softmax_nodes = {
        node_id for node_id, node in enumerate(graph.nodes) if node.op_id == softmax
    }
    assert any(
        edge.src in producer_nodes and edge.dst in softmax_nodes
        for edge in graph.edges
    )


def test_staged_entry_rejects_short_query_lengths():
    tensors = _staged_inputs(torch.tensor([3, 1], dtype=torch.int32))
    builder = _builder()
    with pytest.raises(AssertionError, match="full padded length"):
        builder.make_kv_quant_sparse_flash_attention_cube(
            tensors[0], tensors[1], tensors[1], *tensors[2:]
        )
    assert not builder._op_table


def test_pv_footprint_is_limited_to_one_query_head_and_output_block():
    resolved = _resolved(
        {
            "B": 2,
            "S1": 2,
            "N1": 20,
            "SPARSE_COUNT": 20,
            "HEAD_BLOCKS": 2,
            "OUTPUT_BLOCKS": 4,
        },
        {"TILE_HEADS": 16, "TILE_OUTPUT": 128},
    )
    output = _Tensor((2, 2, 20, 512))
    footprint = KV_QUANT_SPARSE_PV_CUBE.tile_footprint(
        resolved, 30, output, role="output", index=0
    )
    assert footprint == TileFootprint((1, 1, 16, 256), (1, 1, 16, 128))


def test_2048_sparse_geometry_coarsens_prepare_and_qk_tasks():
    prepare_problem = SimpleNamespace(
        inputs=(_Tensor((1, 2048, 1, 656)), _Tensor((1, 1, 1, 2048)))
    )
    qk_problem = SimpleNamespace(
        inputs=(_Tensor((1, 1, 1, 576)), _Tensor((1, 1, 2048, 576)))
    )

    assert KV_QUANT_SPARSE_PREPARE._default_geometry(prepare_problem) == {
        "TILE_RECORDS": 64
    }
    assert KV_QUANT_SPARSE_QK_CUBE._default_geometry(qk_problem) == {
        "TILE_HEADS": 16,
        "TILE_SPARSE": 64,
    }


def test_qk_2048_footprint_covers_four_internal_cube_blocks():
    resolved = _resolved(
        {
            "B": 1,
            "S1": 1,
            "N1": 1,
            "SPARSE_COUNT": 2048,
            "HEAD_BLOCKS": 1,
            "SPARSE_BLOCKS": 32,
            "TILE_SPARSE": 64,
        },
        {"TILE_HEADS": 16, "TILE_SPARSE": 64},
    )
    scores = _Tensor((1, 1, 1, 2048))
    footprint = KV_QUANT_SPARSE_QK_CUBE.tile_footprint(
        resolved, 7, scores, role="output", index=0
    )
    assert footprint == TileFootprint((0, 0, 0, 448), (1, 1, 16, 64))
