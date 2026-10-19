# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route moe_finalize_routing_v2 (bitcode entry).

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
from ._contracts import ascendc_moe_finalize_routing_v2_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_MOE_FINALIZE_ROUTING_V2_V1 = ascendc_moe_finalize_routing_v2_contract()

# Positional roles of the expanded (total-row) inputs that follow the
# per-core row window; every other io tensor is token-axis or a leaf.
_EXPANDED_X_INPUT = 0
_EXPANDED_ROW_IDX_INPUT = 1

@dataclass(frozen=True)
class AscendCMoeFinalizeRoutingV2RowsSpec(RowTilingSpec):
    """Row-window scheduling whose packed args are
    MoeFinalizeRoutingV2TilingData (vendor-tiling passthrough)."""

    key = "ascendc_moe_finalize_routing_v2.rows"
    policy_version = "v1"
    contract = ASCENDC_MOE_FINALIZE_ROUTING_V2_V1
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
        attrs = {}
        for key in ("skip2_is_null", "bias_is_null",
                    "round_routed_before_skip"):
            if key in problem.semantic_attrs:
                attrs[key] = int(problem.semantic_attrs[key])
        ctx = make_ctx("moe_finalize_routing_v2", list(problem.inputs), list(problem.outputs), attrs=attrs)
        ext = load_op_tiling_ext("moe_finalize_routing_v2")
        td, _ = ext.moe_finalize_routing_v2_tiling(ctx)
        return RuntimeTiling(
            args={
                "totalCoreNum": int(td.totalCoreNum),
                "usedCoreNum": int(td.usedCoreNum),
                "skip2IsNull": int(td.skip2IsNull),
                "biasRowNum": int(td.biasRowNum),
                "totalRowNum": int(td.totalRowNum),
                "H": int(td.H),
                "normalH": int(td.normalH),
                "unnormalH": int(td.unnormalH),
                "hSliceNum": int(td.hSliceNum),
                "normalK": int(td.normalK),
                "unnormalK": int(td.unnormalK),
                "kSliceNum": int(td.kSliceNum),
                "K": int(td.K),
                "TILE_ROWS": int(td.normalCoreHandleNum),
                "normalCoreLoopNum": int(td.normalCoreLoopNum),
                "normalCoreHandleNumPerLoop": int(td.normalCoreHandleNumPerLoop),
                "normalCoreHandleNumTailLoop": int(td.normalCoreHandleNumTailLoop),
                "tailCoreHandleNum": int(td.tailCoreHandleNum),
                "tailCoreLoopNum": int(td.tailCoreLoopNum),
                "tailCoreHandleNumPerLoop": int(td.tailCoreHandleNumPerLoop),
                "tailCoreHandleNumTailLoop": int(td.tailCoreHandleNumTailLoop),
                "tilingKey": int(td.tilingKey),
                "skip1IsNull": int(td.skip1IsNull),
                "dropPadMode": int(td.dropPadMode),
                "scalesIsNull": int(td.scalesIsNull),
                "workSpaceSize": int(td.workSpaceSize),
                "nHParallelMode": int(td.nHParallelMode),
                "scalesDataType": int(td.scalesDataType),
                "roundRoutedBeforeSkip": int(td.roundRoutedBeforeSkip),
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
        """Per-core row window over the expanded (total-row) inputs
        (expanded_x, expanded_row_idx). Every other tensor is token-axis
        or a leaf (skip1/shared, skip2, bias, scales, expert_idx, user_ws,
        output y -- the y rows a tile writes are named by row_idx values,
        not by position), so whole is the honest answer there. The
        nHParallel (CutH) mode flattens (token, H-slice) across cores,
        which a row window cannot decode -- whole for everything there."""
        if int(resolved.runtime.args.get("nHParallelMode", 0)) != 0:
            return TileFootprint.whole(tensor)
        if role == "input" and index in (_EXPANDED_X_INPUT,
                                         _EXPANDED_ROW_IDX_INPUT):
            rows = int(resolved.runtime.args["TILE_ROWS"])
            shape = tuple(int(x) for x in tensor.shape)
            return TileFootprint(
                (int(tile_id) * rows,) + (0,) * (len(shape) - 1),
                (rows,) + shape[1:],
            )
        return TileFootprint.whole(tensor)


ASCENDC_MOE_FINALIZE_ROUTING_V2_ROWS = AscendCMoeFinalizeRoutingV2RowsSpec()
TILING_SPECS = (ASCENDC_MOE_FINALIZE_ROUTING_V2_ROWS,)

