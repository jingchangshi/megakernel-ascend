# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route indexer_rope (bitcode entry).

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
    cdiv,
)
from .._base import RowTilingSpec
from ._contracts import ascendc_indexer_rope_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_INDEXER_ROPE_V1 = ascendc_indexer_rope_contract()

@dataclass(frozen=True)
class AscendCIndexerRopeRowsSpec(RowTilingSpec):
    """Per-token scheduling (one tile per token) whose packed args
    are IndexerRopeTilingData (vendor-tiling passthrough)."""

    key = "ascendc_indexer_rope.rows"
    policy_version = "v1"
    contract = ASCENDC_INDEXER_ROPE_V1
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
        ctx = make_ctx("indexer_rope", list(problem.inputs), list(problem.outputs))
        ext = load_op_tiling_ext("indexer_rope")
        td, _ = ext.indexer_rope_tiling(ctx)
        return RuntimeTiling(
            args={
                "numTokens": int(td.numTokens),
                "numQHeads": int(td.numQHeads),
                "numKHeads": int(td.numKHeads),
                "headDim": int(td.headDim),
                "ropeDim": int(td.ropeDim),
                "queryStride": int(td.queryStride),
                "keyStride": int(td.keyStride),
                "cacheStride": int(td.cacheStride),
            },
            tilecnt=int(td.numTokens),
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
        """One token row per tile; the cos/sin cache is addressed by the
        token's runtime position value (cacheGm_[position * cacheStride_]), 
        so only whole-tensor is sound for it."""
        if role == "input" and index == 3:
            return TileFootprint.whole(tensor)
        args = resolved.runtime.args
        shape = tuple(int(x) for x in tensor.shape)
        if not shape or shape[0] != int(args["numTokens"]):
            return None
        return TileFootprint(
            (int(tile_id),) + (0,) * (len(shape) - 1),
            (1,) + shape[1:],
        )


ASCENDC_INDEXER_ROPE_ROWS = AscendCIndexerRopeRowsSpec()
TILING_SPECS = (ASCENDC_INDEXER_ROPE_ROWS,)

