# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Contract factories for tiling plugins that share a runtime ABI."""
from __future__ import annotations

from ..types import PackedLayout, TilingContract


def row_contract() -> TilingContract:
    """Create the common row-window parameter-role and runtime ABI contract."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("M", "N", "TILE_ROWS"),
        ),
        # Values compiled into the kernel's inner row/column loops.
        inner_block_fields=frozenset({"BLOCK_M", "BLOCK_N"}),
        # Runtime number of complete rows covered by one dispatched tile.
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def all_gather_contract() -> TilingContract:
    """Create the peer-major all_gather ABI (shape only, no row window).

    Peer-major tiling gives every tile one peer's full ``[M, N]`` shard, so
    the dispatch geometry carries no row-window choice and the packed runtime
    ABI is just the shape.
    """
    return TilingContract(
        packed_layout=PackedLayout(fields=("M", "N")),
        inner_block_fields=frozenset({"BLOCK_M", "BLOCK_N"}),
        tile_geometry_fields=frozenset(),
    )


def matmul_contract(*, n_only: bool = False) -> TilingContract:
    """Create a matmul parameter-role and packed runtime ABI contract."""
    return TilingContract(
        packed_layout=PackedLayout(
            # All current matmul kernels read the same six int32 arguments.
            fields=("M", "N", "K", "TILE_M", "TILE_N", "NUM_TILES_N"),
        ),
        # L0/L1 inner blocks baked into the generated compute call.
        inner_block_fields=frozenset(
            {"BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K"}),
        # LM-head dispatch derives TILE_M=M and only selects the N window;
        # the compiled inner M block may be smaller than the runtime M.
        tile_geometry_fields=(
            frozenset({"TILE_N"}) if n_only
            else frozenset({"TILE_M", "TILE_N"})
        ),
        # Accept common external spellings without changing canonical names.
        config_aliases={
            "BLOCK_M": "BLOCK_SIZE_M",
            "BLOCK_N": "BLOCK_SIZE_N",
            "BLOCK_K": "BLOCK_SIZE_K",
        },
    )


def mxfp8_matmul_contract() -> TilingContract:
    """Create the MXFP8 two-level K tiling contract.

    ``L1_BLOCK_SIZE_K`` is the GM-to-L1 resident K window, while
    ``BLOCK_SIZE_K`` remains the L1-to-L0/dot K step.  Both are compile-time
    values; the packed runtime ABI intentionally stays identical to matmul.
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("M", "N", "K", "TILE_M", "TILE_N", "NUM_TILES_N"),
        ),
        inner_block_fields=frozenset({
            "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K",
            "L1_BLOCK_SIZE_K",
        }),
        tile_geometry_fields=frozenset({"TILE_M", "TILE_N"}),
        config_aliases={
            "BLOCK_M": "BLOCK_SIZE_M",
            "BLOCK_N": "BLOCK_SIZE_N",
            "BLOCK_K": "BLOCK_SIZE_K",
            "L1_BLOCK_K": "L1_BLOCK_SIZE_K",
        },
    )
