# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route dynamic_mx_quant.

Transparent-forward design (see ascendc_add_rms_norm): the vendor
tiling logic lives ONLY in the C++ tiling func; resolve() calls
the prebuilt ext and forwards its field values verbatim.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import prod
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
from ._footprints import bounding_box, flat_window

ASCENDC_DYNAMIC_MX_QUANT_V1 = ascendc_dynamic_mx_quant_contract()

@dataclass(frozen=True)
class AscendCDynamicMxQuantRowsSpec(RowTilingSpec):
    """Row-window scheduling whose packed args are
    DynamicMxQuantTilingData (vendor-tiling passthrough)."""

    key = "ascendc_dynamic_mx_quant.rows"
    policy_version = "v2"
    contract = ASCENDC_DYNAMIC_MX_QUANT_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    # No compiled inner block: the AscendC helper is compiled separately and the
    # codegen ignores inner_block entirely (contract declares none).
    fixed_inner_block = MappingProxyType({})
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Forward the ext's tiling fields verbatim; geometry is
        vendor-owned (see the add_rms_norm spec for the pattern)."""
        del selection
        attrs = {}
        if "lane_count" in problem.semantic_attrs:
            attrs["lane_count"] = int(problem.semantic_attrs["lane_count"])
        elif problem.hardware is not None:
            aiv_count = getattr(problem.hardware, "aiv_count", None)
            if aiv_count is not None and int(aiv_count) > 0:
                attrs["lane_count"] = int(aiv_count)
        ctx = make_ctx("dynamic_mx_quant", list(problem.inputs), list(problem.outputs), attrs=attrs)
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
        """Decode mk_impl's contiguous grid assignment and paired E8M0 scales."""
        a = resolved.runtime.args
        shape = tuple(int(v) for v in tensor.shape)
        is_scale = role == "output" and index == 1
        if is_scale:
            scale_cols = cdiv(cdiv(int(a["colNum"]), int(a["blockSize"])), 2)
            if len(shape) < 3 or shape[-2:] != (scale_cols, 2):
                return None
            prefix = shape[:-2]
        else:
            if len(shape) < 2 or shape[-1] != int(a["colNum"]):
                return None
            prefix = shape[:-1]
        if prod(prefix) != int(a["rowNum"]):
            return None
        per_core = cdiv(int(a["totalTiles"]), int(resolved.tilecnt))
        windows = []
        for tid in range(int(tile_id) * per_core,
                         min((int(tile_id) + 1) * per_core, int(a["totalTiles"]))):
            ri, ci = divmod(tid, int(a["colTileNum"]))
            row = ri * int(a["TILE_ROWS"])
            nr = int(a["rowTailLen"] if ri == int(a["rowTileNum"]) - 1 else a["TILE_ROWS"])
            col = ci * int(a["colNormalBlockNum"]) * 8 * int(a["blockSize"])
            nc = int(a["colTailLen"]) if ci == int(a["colTileNum"]) - 1 else int(a["colNormalBlockNum"]) * 8 * int(a["blockSize"])
            leading = flat_window(prefix, row, row + nr)
            if is_scale:
                first = col // int(a["blockSize"]) // 2
                last = cdiv(cdiv(col + nc, int(a["blockSize"])), 2)
                windows.append(TileFootprint(leading.start_indices + (first, 0),
                                             leading.sizes + (last - first, 2)))
            else:
                windows.append(TileFootprint(leading.start_indices + (col,),
                                             leading.sizes + (nc,)))
        return bounding_box(windows, len(shape))


ASCENDC_DYNAMIC_MX_QUANT_ROWS = AscendCDynamicMxQuantRowsSpec()
TILING_SPECS = (ASCENDC_DYNAMIC_MX_QUANT_ROWS,)

