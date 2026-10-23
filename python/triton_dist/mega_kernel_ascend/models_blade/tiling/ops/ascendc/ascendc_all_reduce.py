# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route all_reduce (bitcode entry).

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
from ._contracts import ascendc_all_reduce_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_ALL_REDUCE_V1 = ascendc_all_reduce_contract()

@dataclass(frozen=True)
class AscendCAllReduceRowsSpec(RowTilingSpec):
    """Chunk-per-tile scheduling whose packed args are
    AllReduceTilingData (vendor-tiling passthrough)."""

    key = "ascendc_all_reduce.rows"
    policy_version = "v1"
    contract = ASCENDC_ALL_REDUCE_V1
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
        ctx = make_ctx("all_reduce", list(problem.inputs),
                       list(problem.outputs), attrs=attrs)
        ext = load_op_tiling_ext("all_reduce")
        td, _ = ext.all_reduce_tiling(ctx)
        return RuntimeTiling(
            args={
                "len": int(td.len),
                "rowSize": int(td.rowSize),
                "rank": int(td.rank),
                "rankSize": int(td.rankSize),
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
        """Whole-tensor footprints: the chunk boundaries come from the
        device-side GetOneShotChunkInfo split, which the host cannot
        reproduce faithfully -- conservative whole per the audit rule."""
        del role, index, resolved, tile_id
        return TileFootprint.whole(tensor)


ASCENDC_ALL_REDUCE_ROWS = AscendCAllReduceRowsSpec()
TILING_SPECS = (ASCENDC_ALL_REDUCE_ROWS,)
