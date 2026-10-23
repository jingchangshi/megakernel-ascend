# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route all_gather (bitcode entry).

Transparent-forward design (see ascendc_add_rms_norm): the vendor
tiling logic lives ONLY in the C++ tiling func; resolve() calls
the prebuilt ext and forwards its field values verbatim.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ...types import (
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingProblem,
    TilingSelection,
)
from .._base import RowTilingSpec
from ._contracts import ascendc_all_gather_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_ALL_GATHER_V1 = ascendc_all_gather_contract()

@dataclass(frozen=True)
class AscendCAllGatherRowsSpec(RowTilingSpec):
    """Rank-per-tile scheduling whose packed args are
    AllGatherTilingData (vendor-tiling passthrough)."""

    key = "ascendc_all_gather.rows"
    policy_version = "v1"
    contract = ASCENDC_ALL_GATHER_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    # No compiled inner block: the AscendC entry is vendor bitcode and the
    # codegen ignores inner_block entirely (contract declares none).
    fixed_inner_block = MappingProxyType({})
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Forward the ext's tiling fields verbatim; geometry is
        vendor-owned (see the add_rms_norm spec for the pattern)."""
        del selection
        attrs = {
            "rank": int((problem.semantic_attrs or {}).get("rank", 0)),
            "rank_size": int((problem.semantic_attrs or {}).get(
                "rank_size", 1)),
        }
        ctx = make_ctx("all_gather", list(problem.inputs),
                       list(problem.outputs), attrs=attrs)
        ext = load_op_tiling_ext("all_gather")
        td, _ = ext.all_gather_tiling(ctx)
        return RuntimeTiling(
            args={
                "len": int(td.len),
                "rank": int(td.rank),
                "rankSize": int(td.rankSize),
                "numTokens": int(td.numTokens),
            },
            tilecnt=int(td.rankSize),
        )

    def estimate_resources(self, problem, inner_block):
        """Conservative UB bound; vendor modes vary."""
        del inner_block, problem
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=192 * 1024,
            aiv_parallelism_limit=None,
        )

    def tile_footprint(
        self, resolved, tile_id, tensor, *, role="input", index=0
    ):
        """Tile i (rank i) writes y's rank-i column slice; everything else
        conservative whole (the shmem staging side is untrackable)."""
        args = resolved.runtime.args
        if role == "output" and index == 0 and tensor.ndim == 2:
            rank_size = int(args["rankSize"])
            dim1 = int(tensor.shape[1]) // rank_size
            return TileFootprint(
                (0, int(tile_id) * dim1),
                (int(tensor.shape[0]), dim1),
            )
        return TileFootprint.whole(tensor)


ASCENDC_ALL_GATHER_ROWS = AscendCAllGatherRowsSpec()
TILING_SPECS = (ASCENDC_ALL_GATHER_ROWS,)
