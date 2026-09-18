# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel test: two chained matmuls with the tiling given, not derived,
# checked against the Ascend-side reference tile graph.
#
# The counterpart of test_two_matmul.py, which leaves tiling to the spec
# default and compares the *Op*Graph against a byte-for-byte golden.  This file
# installs the reference-compatible fixed InnerBlock, pins TILE_M/TILE_N, and
# compares the *Tile*Graph. The OpGraph says which ops exist; the TileGraph says
# how each was split.
#
# The reference does not match byte-for-byte, and is not expected to -- see
# check_tilegraph for exactly where the two agree and where they do not.
#
# Needs no device: nothing here compiles or launches.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_two_matmul_tiled

import collections
import os
import struct
from dataclasses import replace

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.matmul import MATMUL_MN
from triton_dist.mega_triton_kernel.core.op_graph import MemoryPool


_OPS_DIR = os.path.dirname(__file__)
# Not a golden: the Ascend side's own tile graph for this model, kept to check
# the tiling against an implementation that is not this one.  ".reference"
# rather than ".expected" because we deliberately do not reproduce its bytes.
_REFERENCE_TILEGRAPH = os.path.join(_OPS_DIR, "two_matmul_tilegraph.reference.bin")

M, K, N1, N2 = 128, 256, 128, 256
# The split the reference was produced with: 4x2 tiles for the first matmul and
# 4x4 for the second. Both roles are explicit so the checked-in reference is
# independent of changes to the production spec's fixed InnerBlock.
BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K = 32, 64, 64
TILE_M, TILE_N = 32, 64


_REFERENCE_MATMUL_MN = replace(
    MATMUL_MN,
    fixed_inner_block={
        "BLOCK_SIZE_M": BLOCK_SIZE_M,
        "BLOCK_SIZE_N": BLOCK_SIZE_N,
        "BLOCK_SIZE_K": BLOCK_SIZE_K,
    },
)

_WEIGHT_EXTERNAL_ADDR = 0x12C0C0013000

_HEADER = struct.Struct("<8sBBBBIII")
_NODE = struct.Struct("<IIIHH")
_EDGE = struct.Struct("<IIBBBB")


def parse_tilegraph(data: bytes):
    """Decode the TileGraph.h wire format into (version, nodes, edges).

    Hand-decoded rather than routed through deserialize_tilegraph so that a
    change to the wire layout fails here as a decode error, instead of being
    absorbed by the same reader that wrote it.
    """
    magic, endian, _r0, _r1, _r2, version, num_nodes, num_edges = \
        _HEADER.unpack_from(data, 0)
    assert magic == b"TILEGRPH", magic
    assert endian == 0, f"reference is little-endian on the wire, got {endian}"
    off = _HEADER.size
    nodes = []
    for _ in range(num_nodes):
        nid, op_id, tile_id, output_index, _res = _NODE.unpack_from(data, off)
        nodes.append((nid, op_id, tile_id, output_index))
        off += _NODE.size
    edges = []
    for _ in range(num_edges):
        src, dst, origin, _a, _b, _c = _EDGE.unpack_from(data, off)
        edges.append((src, dst, origin))
        off += _EDGE.size
    assert off == len(data), f"trailing bytes: consumed {off} of {len(data)}"
    return version, nodes, edges


def build(device: str = "cpu") -> ModelBuilder:
    """Build two chained matmuls with the reference's exact tiling pair.

    Declaration order remains equal to the Ascend wire tensor ids.
    """
    dtype = torch.bfloat16
    zeros = lambda *shape: torch.zeros(shape, dtype=dtype, device=device)  # noqa: E731

    a = zeros(M, K)
    b = zeros(K, N1)
    weight = zeros(N1, N2)
    mid = zeros(M, N1)
    out = zeros(M, N2)

    builder = ModelBuilder(auto_declare=False)
    builder.set_tiling_spec("Matmul", _REFERENCE_MATMUL_MN)
    builder.declare_tensor(a, "A", pool_hint=int(MemoryPool.Recyclable), external_addr=0)
    builder.declare_tensor(b, "B", pool_hint=int(MemoryPool.Persistent), external_addr=0)
    builder.declare_tensor(weight, "weight", pool_hint=int(MemoryPool.External),
                           external_addr=_WEIGHT_EXTERNAL_ADDR)
    builder.declare_tensor(mid, "Matmul0.out", pool_hint=int(MemoryPool.Recyclable),
                           external_addr=0)
    builder.declare_tensor(out, "Matmul1.out", pool_hint=int(MemoryPool.Recyclable),
                           external_addr=0)

    pins = dict(BLOCK_SIZE_M=BLOCK_SIZE_M, BLOCK_SIZE_N=BLOCK_SIZE_N,
                BLOCK_SIZE_K=BLOCK_SIZE_K, TILE_M=TILE_M, TILE_N=TILE_N)
    id0 = builder.make_matmul(a, b, mid, layer_id=0, op_name="Matmul", **pins)
    id1 = builder.make_matmul(mid, weight, out, layer_id=1, op_name="Matmul", **pins)
    assert (id0, id1) == (0, 1), f"op_id should be Graph node indices, got {id0}, {id1}"
    return builder


def check_tiling(builder: ModelBuilder) -> None:
    """The pins reached the table, and the tile counts follow from them."""
    table = builder.tiling_table()
    for op_id in (0, 1):
        assert table[op_id].contract == _REFERENCE_MATMUL_MN.contract
        assert dict(table[op_id].inner_block) == {
            "BLOCK_SIZE_M": BLOCK_SIZE_M,
            "BLOCK_SIZE_N": BLOCK_SIZE_N,
            "BLOCK_SIZE_K": BLOCK_SIZE_K,
        }, dict(table[op_id].inner_block)
        assert dict(table[op_id].tile_geometry) == {
            "TILE_M": TILE_M,
            "TILE_N": TILE_N,
        }

    # A matmul tiles its output, so tilecnt is the M x N tile grid; K is the
    # reduction step and does not multiply the tile space.
    assert table[0].tilecnt == cdiv(M, TILE_M) * cdiv(N1, TILE_N) == 8
    assert table[1].tilecnt == cdiv(M, TILE_M) * cdiv(N2, TILE_N) == 16

    # Pinned every contract dimension, so nothing was searched.
    for op_id in (0, 1):
        decision = builder.tiling_report()[op_id]
        assert decision.candidate_count == 1, decision.candidate_count


def check_tilegraph(builder: ModelBuilder) -> None:
    """Compare against the Ascend reference: same tiles, different edge set.

    The two agree on *what was split*: header through the node section is
    byte-identical, 24 nodes, 8 tiles for op 0 and 16 for op 1.  Matching there
    is what makes this reference worth keeping -- it says the pinned tiling
    reproduces the decomposition the other implementation tiled with.

    They disagree on *what depends on what*, and the file cannot match
    byte-for-byte because of it:

      reference   128 edges, all EdgeOrigin.Conservative -- the full 8x16
                  product, i.e. every consumer tile assumed to need every
                  producer tile
      here         32 edges, all EdgeOrigin.Exact -- derived by intersecting
                  tile footprints, so consumer tile (m, n) depends only on the
                  producer tiles that wrote the rows it reads

    Both describe the same model; the reference over-approximates.  Its edges
    are a strict superset of these, which is the only relationship worth
    asserting: an exact edge missing from the conservative set would mean one of
    the two decodes tileid differently, and that is the failure this catches.

    Blade will not grow the conservative form to match.  TileEdge is per tile
    pair with no interval encoding, so all-pairs for two 1024-tile ops is a
    million edges; where a footprint genuinely cannot be derived the pair is
    recorded as unmodelled instead (see ModelBuilder._tile_edge_skipped).
    """
    with open(_REFERENCE_TILEGRAPH, "rb") as handle:
        reference = handle.read()
    actual = builder.build_tilegraph()

    ref_version, ref_nodes, ref_edges = parse_tilegraph(reference)
    version, nodes, edges = parse_tilegraph(actual)
    assert version == ref_version, (version, ref_version)

    # Same tiles, in the same order, with the same ids.
    assert nodes == ref_nodes, "tile decomposition differs from the reference"
    per_op = collections.Counter(op_id for _, op_id, _, _ in nodes)
    assert per_op == {0: 8, 1: 16}, dict(per_op)

    # ...which makes everything up to the edge count byte-identical.  Bytes
    # 20..23 are num_edges and are where the two files first differ.
    node_end = _HEADER.size + len(nodes) * _NODE.size
    assert actual[:20] == reference[:20]
    assert actual[24:node_end] == reference[24:node_end]
    assert actual[20:24] != reference[20:24], (
        "num_edges now agrees with the reference: if blade started emitting the "
        "conservative edge set, this file's premise needs revisiting")

    # Exact here, conservative there.
    assert {origin for *_, origin in edges} == {0}, "expected EdgeOrigin.Exact"
    assert {origin for *_, origin in ref_edges} == {1}, "reference should be Conservative"

    pairs = {(src, dst) for src, dst, _ in edges}
    ref_pairs = {(src, dst) for src, dst, _ in ref_edges}
    assert pairs <= ref_pairs, sorted(pairs - ref_pairs)[:8]
    assert len(ref_pairs) == 8 * 16, len(ref_pairs)

    # Each consumer tile reads a row band of `mid` spanning all of its columns,
    # so it depends on the producer tiles covering that band: cdiv(N1, BLOCK_N)
    # of them, and no others.
    fan_in = collections.Counter(dst for _, dst, _ in edges)
    expected_fan_in = cdiv(N1, BLOCK_SIZE_N)
    assert set(fan_in.values()) == {expected_fan_in}, sorted(set(fan_in.values()))
    assert len(pairs) == 16 * expected_fan_in == 32, len(pairs)


def main():
    builder = build("cpu")
    check_tiling(builder)
    check_tilegraph(builder)

    table = builder.tiling_table()
    print(f"[OK] two_matmul pinned tiling: "
          f"BLOCK_SIZE_M={BLOCK_SIZE_M} BLOCK_SIZE_N={BLOCK_SIZE_N} "
          f"BLOCK_SIZE_K={BLOCK_SIZE_K} TILE_M={TILE_M} TILE_N={TILE_N} -> "
          f"{table[0].tilecnt} + {table[1].tilecnt} tiles")
    print(f"[OK] tile graph matches {os.path.basename(_REFERENCE_TILEGRAPH)} on "
          f"nodes; edges are the exact 32-edge subset of its conservative 128")


if __name__ == "__main__":
    main()
