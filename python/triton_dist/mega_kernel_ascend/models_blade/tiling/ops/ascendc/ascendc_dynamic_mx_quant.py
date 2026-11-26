# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route dynamic_mx_quant (bitcode entry).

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
from ._contracts import ascendc_dynamic_mx_quant_contract, _f32_bits
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_DYNAMIC_MX_QUANT_V1 = ascendc_dynamic_mx_quant_contract()

@dataclass(frozen=True)
class AscendCDynamicMxQuantRowsSpec(RowTilingSpec):
    """Row-window scheduling whose packed args are
    DynamicMxQuantTilingData (vendor-tiling passthrough)."""

    key = "ascendc_dynamic_mx_quant.rows"
    policy_version = "v1"
    contract = ASCENDC_DYNAMIC_MX_QUANT_V1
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
        ctx = make_ctx("dynamic_mx_quant", list(problem.inputs), list(problem.outputs))
        ext = load_op_tiling_ext("dynamic_mx_quant")
        td, _ = ext.dynamic_mx_quant_tiling(ctx)
        return RuntimeTiling(
            args={
                "totalTiles": int(td.totalTiles),
                "tilingKey": int(td.tilingKey),
                "ubSize": int(td.ubSize),
                "roundMode": int(td.roundMode),
                "blockSize": int(td.blockSize),
                "totalCoreNum": int(td.totalCoreNum),
                "usedCoreNum": int(td.usedCoreNum),
                "rowTileNum": int(td.rowTileNum),
                "colTileNum": int(td.colTileNum),
                "rowNum": int(td.rowNum),
                "colNum": int(td.colNum),
                "colNormalBlockNum": int(td.colNormalBlockNum),
                "colTailLen": int(td.colTailLen),
                "TILE_ROWS": int(td.rowNormalBlockNum),
                "rowTailLen": int(td.rowTailLen),
                "maxUbBlockNum": int(td.maxUbBlockNum),
                "dstTypeMax": _f32_bits(td.dstTypeMax),
                "invDstTypeMax": _f32_bits(td.invDstTypeMax),
            },
            tilecnt=int(td.usedCoreNum),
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
        """Source 2-D tiling splits rows only, including the scale output."""
        del role, index
        args = resolved.runtime.args
        shape = tuple(int(dim) for dim in tensor.shape)
        rows = int(args["TILE_ROWS"])
        if (len(shape) < 2 or shape[0] != int(args["rowNum"]) or rows <= 0 or
                int(args["colTileNum"]) != 1 or
                any(int(args[name]) != resolved.tilecnt for name in ("totalTiles", "rowTileNum", "usedCoreNum")) or
                not 0 <= tile_id < resolved.tilecnt):
            return TileFootprint.whole(tensor)
        start = int(tile_id) * rows
        return TileFootprint((start,) + (0,) * (len(shape) - 1),
                             (max(0, min(rows, shape[0] - start)),) + shape[1:])


ASCENDC_DYNAMIC_MX_QUANT_ROWS = AscendCDynamicMxQuantRowsSpec()
TILING_SPECS = (ASCENDC_DYNAMIC_MX_QUANT_ROWS,)

