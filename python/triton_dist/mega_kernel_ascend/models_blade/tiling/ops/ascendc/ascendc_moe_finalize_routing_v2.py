# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route moe_finalize_routing_v2.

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

@dataclass(frozen=True)
class AscendCMoeFinalizeRoutingV2RowsSpec(RowTilingSpec):
    """Row-window scheduling whose packed args are
    MoeFinalizeRoutingV2TilingData (vendor-tiling passthrough)."""

    key = "ascendc_moe_finalize_routing_v2.rows"
    policy_version = "v2"
    contract = ASCENDC_MOE_FINALIZE_ROUTING_V2_V1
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
        for key in ("skip2_is_null", "bias_is_null",
                    "round_routed_before_skip", "lane_count"):
            if key in problem.semantic_attrs:
                attrs[key] = int(problem.semantic_attrs[key])
        if "lane_count" not in attrs and problem.hardware is not None:
            aiv_count = getattr(problem.hardware, "aiv_count", None)
            if aiv_count is not None and int(aiv_count) > 0:
                attrs["lane_count"] = int(aiv_count)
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
        """DB kernels write token rows but gather expanded_x by runtime index.

        CutH/CutK have different worker axes and retain whole coverage.
        expanded_row_idx can be top-k-major, so it is not a token-row slice.
        """
        a = resolved.runtime.args
        if (int(a["nHParallelMode"]) != 0 or int(a["tilingKey"]) not in
                (20003, 20004, 20005, 20022, 20023, 20024)):
            return TileFootprint.whole(tensor)
        shape = tuple(int(v) for v in tensor.shape)
        # expanded_x is gathered and bias is indexed by expert ID. Both
        # must retain all possible sources regardless of output token rows.
        token_axis = role == "output" and index == 0
        token_axis |= role == "input" and index in (2, 3, 5, 6)
        if token_axis and shape and shape[0] == int(a["totalRowNum"]):
            rows = int(a["TILE_ROWS"])
            count = int(a["tailCoreHandleNum"]) if int(tile_id) == int(a["usedCoreNum"]) - 1 else rows
            return TileFootprint((int(tile_id) * rows,) + (0,) * (len(shape) - 1),
                                 (count,) + shape[1:])
        return TileFootprint.whole(tensor)


ASCENDC_MOE_FINALIZE_ROUTING_V2_ROWS = AscendCMoeFinalizeRoutingV2RowsSpec()
TILING_SPECS = (ASCENDC_MOE_FINALIZE_ROUTING_V2_ROWS,)

