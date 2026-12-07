# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route moe_gating_topk.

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
from ._contracts import ascendc_moe_gating_topk_contract, _f32_bits
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_MOE_GATING_TOPK_V1 = ascendc_moe_gating_topk_contract()

_INT_ATTR_DEFAULTS = {"k": 8, "coreNum": 8, "addBias": 1,
                 "kGroup": 1, "groupCount": 1,
                 "groupSelectMode": 1, "renorm": 0,
                 "normType": 1, "outFlag": 0,
                 "hashFlag": 0}
@dataclass(frozen=True)
class AscendCMoeGatingTopkRowsSpec(RowTilingSpec):
    """Row-window scheduling whose packed args are
    MoeGatingTopKRegbaseTilingData (vendor-tiling passthrough)."""

    key = "ascendc_moe_gating_topk.rows"
    policy_version = "v1"
    contract = ASCENDC_MOE_GATING_TOPK_V1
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
        for key, default in _INT_ATTR_DEFAULTS.items():
            if problem.semantic_attrs and key in problem.semantic_attrs:
                attrs[key] = int(problem.semantic_attrs[key])
        if "coreNum" not in attrs and problem.hardware is not None:
            aiv = getattr(problem.hardware, "aiv_count", None)
            if aiv is not None and int(aiv) > 0:
                attrs["coreNum"] = int(aiv)
        ctx = make_ctx("moe_gating_topk", list(problem.inputs), list(problem.outputs), attrs=attrs)
        ext = load_op_tiling_ext("moe_gating_topk")
        td, _ = ext.moe_gating_topk_tiling(ctx)
        return RuntimeTiling(
            args={
                "needCoreNum": int(td.needCoreNum),
                "rowCount": int(td.rowCount),
                "TILE_ROWS": int(td.perCoreRowCount),
                "lastCoreRowCount": int(td.lastCoreRowCount),
                "expertCount": int(td.expertCount),
                "addBias": int(td.addBias),
                "k": int(td.k),
                "kGroup": int(td.kGroup),
                "groupCount": int(td.groupCount),
                "perGroupExpertCount": int(td.perGroupExpertCount),
                "perGroupExpertCountAlign": int(td.perGroupExpertCountAlign),
                "groupSelectMode": int(td.groupSelectMode),
                "renorm": int(td.renorm),
                "normType": int(td.normType),
                "outFlag": int(td.outFlag),
                "vmsCount": int(td.vmsCount),
                "routedScalingFactor": _f32_bits(td.routedScalingFactor),
                "eps": _f32_bits(td.eps),
                "hashFlag": int(td.hashFlag),
            },
            tilecnt=int(td.needCoreNum),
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
        """Per-core row window (perCoreRowCount, lastCoreRowCount on final tile)."""
        del role, index
        args = resolved.runtime.args
        shape = tuple(int(x) for x in tensor.shape)
        if not shape or shape[0] != int(args["rowCount"]):
            return None
        tid = int(tile_id)
        per_core = int(args["TILE_ROWS"])
        need_cores = int(args["needCoreNum"])
        rows = int(args["lastCoreRowCount"]) if tid == need_cores - 1 else per_core
        return TileFootprint(
            (tid * per_core,) + (0,) * (len(shape) - 1),
            (rows,) + shape[1:],
        )


ASCENDC_MOE_GATING_TOPK_ROWS = AscendCMoeGatingTopkRowsSpec()
TILING_SPECS = (ASCENDC_MOE_GATING_TOPK_ROWS,)

