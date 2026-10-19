# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route swiglu_forward_2d (bitcode entry).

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
from ._contracts import ascendc_swiglu_forward_2d_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_SWIGLU_FORWARD_2D_V1 = ascendc_swiglu_forward_2d_contract()

@dataclass(frozen=True)
class AscendCSwigluForward2dRowsSpec(RowTilingSpec):
    """Row-window scheduling whose packed args are
    SwiGluForwardTilingData (vendor-tiling passthrough)."""

    key = "ascendc_swiglu_forward_2d.rows"
    policy_version = "v1"
    contract = ASCENDC_SWIGLU_FORWARD_2D_V1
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
        vendor-owned (see the add_rms_norm spec for the pattern).

        Single tile: the vendor leaves rowLenPerTile = 0 (the row split
        lives in the kernel) and returns one TileSize, so tile 0's
        "last core" branch processes every row.
        """
        del selection
        ctx = make_ctx("swiglu_forward_2d", list(problem.inputs), list(problem.outputs))
        ext = load_op_tiling_ext("swiglu_forward_2d")
        td, _ = ext.swiglu_forward_2d_tiling(ctx)
        return RuntimeTiling(
            args={
                "rowLen": int(td.rowLen),
                "colLen": int(td.colLen),
                "TILE_ROWS": int(td.rowLenPerTile),
                "colLenPerTile": int(td.colLenPerTile),
                "tileNumPerLine": int(td.tileNumPerLine),
                "basicRowLen": int(td.basicRowLen),
                "basicColLen": int(td.basicColLen),
                "dataType": int(td.dataType),
            },
            tilecnt=1,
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
        """Single tile covers the whole tensor (kernel loops internally)."""
        del resolved, tile_id, role, index
        return TileFootprint.whole(tensor)


ASCENDC_SWIGLU_FORWARD_2D_ROWS = AscendCSwigluForward2dRowsSpec()
TILING_SPECS = (ASCENDC_SWIGLU_FORWARD_2D_ROWS,)

