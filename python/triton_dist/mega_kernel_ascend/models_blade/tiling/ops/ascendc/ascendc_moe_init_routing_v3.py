# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route moe_init_routing_v3.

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
from ._contracts import ascendc_moe_init_routing_v3_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_MOE_INIT_ROUTING_V3_V1 = ascendc_moe_init_routing_v3_contract()

@dataclass(frozen=True)
class AscendCMoeInitRoutingV3RowsSpec(RowTilingSpec):
    """Row-window scheduling (expandedX rows) whose packed args are
    MoeInitRoutingV3TilingData (vendor-tiling passthrough)."""

    key = "ascendc_moe_init_routing_v3.rows"
    policy_version = "v1"
    contract = ASCENDC_MOE_INIT_ROUTING_V3_V1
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
        attrs = {"num_experts": int(
            (problem.semantic_attrs or {}).get("num_experts", 0))}
        if problem.semantic_attrs and "lane_count" in problem.semantic_attrs:
            attrs["lane_count"] = int(problem.semantic_attrs["lane_count"])
        elif problem.hardware is not None:
            aiv = getattr(problem.hardware, "aiv_count", None)
            if aiv is not None and int(aiv) > 0:
                attrs["lane_count"] = int(aiv)
        ctx = make_ctx(
            "moe_init_routing_v3", list(problem.inputs),
            list(problem.outputs),
            attrs=attrs)
        ext = load_op_tiling_ext("moe_init_routing_v3")
        td, _ = ext.moe_init_routing_v3_tiling(ctx)
        return RuntimeTiling(
            args={
                "x": 0,
                "rowIdx": 0,
                "expertIdx": 0,
                "expandedX": 0,
                "expandedRowIdx": 0,
                "expandedExpertIdx": 0,
                "workspace": 0,
                "assist": 0,
                "expertTokensCount": 0,
                "coreNum": int(td.coreNum),
                "n": int(td.n),
                "cols": int(td.cols),
                "k": int(td.k),
                "expertEnd": int(td.expertEnd),
                "expertStart": int(td.expertStart),
                "actualExpertNum": int(td.actualExpertNum),
                "expertNum": int(td.expertNum),
                "expertTokensNumType": int(td.expertTokensNumType),
                "expertTokensNumFlag": int(td.expertTokensNumFlag),
                "dropPadMode": int(td.dropPadMode),
                "rowIdxType": int(td.rowIdxType),
                "quantMode": int(td.quantMode),
                "isInputScale": int(td.isInputScale),
                "isInputOffset": int(td.isInputOffset),
                "gatherFirstFullload": int(td.gatherFirstFullload),
                "activeNum": int(td.activeNum),
                "expertCapacity": int(td.expertCapacity),
                "gor_needCoreNum": int(td.gor_needCoreNum),
                "gor_perCoreIndicesElements": int(td.gor_perCoreIndicesElements),
                "gor_lastCoreIndicesElements": int(td.gor_lastCoreIndicesElements),
                "gor_perCoreIndicesLoops": int(td.gor_perCoreIndicesLoops),
                "gor_perCorePerLoopIndicesElements": int(td.gor_perCorePerLoopIndicesElements),
                "gor_perCoreLastLoopIndicesElements": int(td.gor_perCoreLastLoopIndicesElements),
                "gor_lastCoreIndicesLoops": int(td.gor_lastCoreIndicesLoops),
                "gor_lastCorePerLoopIndicesElements": int(td.gor_lastCorePerLoopIndicesElements),
                "gor_lastCoreLastLoopIndicesElements": int(td.gor_lastCoreLastLoopIndicesElements),
                "gor_colsLoops": int(td.gor_colsLoops),
                "gor_perLoopCols": int(td.gor_perLoopCols),
                "gor_lastLoopCols": int(td.gor_lastLoopCols),
                "gor_activeNum": int(td.gor_activeNum),
                "gor_xCopyInQueueBufferNum": int(td.gor_xCopyInQueueBufferNum),
                "gor_useCompactGatherOutDropPad": int(td.gor_useCompactGatherOutDropPad),
                "tilingkey": int(td.tilingkey),
            },
            tilecnt=int(td.gor_needCoreNum),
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
        """Whole-tensor for every io tensor: x rows are gathered by
        runtime index values (each expanded row's source is named by
        expert_idx), expert_idx's read pattern is not row-decodable,
        expanded_row_idx is the inverse permutation, sort_out carries
        the expert counts, and the outputs' per-core row blocking
        (dstIdx = perCoreRow_ * blockIdx_) does not follow the tile
        axis. The vendor schema agrees on the read side: every input
        is declared reads(..., {axismap::all(), ...}), i.e.
        whole-tensor per tile."""
        del resolved, tile_id, role, index
        return TileFootprint.whole(tensor)


ASCENDC_MOE_INIT_ROUTING_V3_ROWS = AscendCMoeInitRoutingV3RowsSpec()
TILING_SPECS = (ASCENDC_MOE_INIT_ROUTING_V3_ROWS,)

