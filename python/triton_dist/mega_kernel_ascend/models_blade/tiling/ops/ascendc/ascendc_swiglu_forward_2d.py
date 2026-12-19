# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route swiglu_forward_2d.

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
    policy_version = "v2"
    contract = ASCENDC_SWIGLU_FORWARD_2D_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    # No compiled inner block: the AscendC helper is compiled separately and the
    # codegen ignores inner_block entirely (contract declares none).
    fixed_inner_block = MappingProxyType({})
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)

    @staticmethod
    def _vendor_tiling(problem):
        ctx = make_ctx("swiglu_forward_2d", list(problem.inputs), list(problem.outputs))
        ext = load_op_tiling_ext("swiglu_forward_2d")
        td, _ = ext.swiglu_forward_2d_tiling(ctx)
        if int(td.rowLenPerTile) <= 0:
            raise ValueError("swiglu_forward_2d requires positive vendor rowLenPerTile")
        return td

    def _default_geometry(self, problem):
        return {"TILE_ROWS": int(self._vendor_tiling(problem).rowLenPerTile)}

    def _geometry_candidates(self, problem, inner_block):
        del inner_block
        return (self._default_geometry(problem),)

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Use the vendor's row split for both dispatch and packed args."""
        td = self._vendor_tiling(problem)
        tile_rows = int(td.rowLenPerTile)
        if int(selection.tile_geometry["TILE_ROWS"]) != tile_rows:
            raise ValueError("swiglu_forward_2d TILE_ROWS must match the vendor tiling")
        return RuntimeTiling(
            args={
                "rowLen": int(td.rowLen),
                "colLen": int(td.colLen),
                "TILE_ROWS": tile_rows,
                "colLenPerTile": int(td.colLenPerTile),
                "tileNumPerLine": int(td.tileNumPerLine),
                "basicRowLen": int(td.basicRowLen),
                "basicColLen": int(td.basicColLen),
                "dataType": int(td.dataType),
            },
            tilecnt=cdiv(int(td.rowLen), tile_rows),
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
        """One row window covers both gate/up halves and the output."""
        if role == "input" and index != 0:
            return None  # The 2D kernel does not read group_list.
        args = resolved.runtime.args
        rows = int(args["TILE_ROWS"])
        start = int(tile_id) * rows
        return TileFootprint(
            (start, 0),
            (min(rows, int(args["rowLen"]) - start), int(tensor.shape[1])),
        )


ASCENDC_SWIGLU_FORWARD_2D_ROWS = AscendCSwigluForward2dRowsSpec()
TILING_SPECS = (ASCENDC_SWIGLU_FORWARD_2D_ROWS,)

