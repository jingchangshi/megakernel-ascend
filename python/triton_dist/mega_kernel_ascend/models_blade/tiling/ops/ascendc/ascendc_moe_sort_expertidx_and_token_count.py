# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route moe_sort_expertidx_and_token_count.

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
from ._contracts import ascendc_moe_sort_expertidx_and_token_count_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_MOE_SORT_V1 = ascendc_moe_sort_expertidx_and_token_count_contract()

@dataclass(frozen=True)
class AscendCMoeSortRowsSpec(RowTilingSpec):
    """Single-tile scheduling (vendor coreNum=1) whose packed args
    are MoeSortExpertIdxAndTokenCountTilingData."""

    key = "ascendc_moe_sort_expertidx_and_token_count.rows"
    policy_version = "v1"
    contract = ASCENDC_MOE_SORT_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    # No compiled inner block: the AscendC helper is compiled separately and the
    # codegen ignores inner_block entirely (contract declares none).
    fixed_inner_block = MappingProxyType({})
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)

    def _shape(self, problem: TilingProblem) -> tuple[int, int]:
        """1-D outputs: use the index element count as the row extent."""
        total = 1
        for dim in problem.inputs[0].shape:
            total *= int(dim)
        return total, 1

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Forward the ext's tiling fields verbatim; geometry is
        vendor-owned (see the add_rms_norm spec for the pattern)."""
        del selection
        # num_experts is a mandatory vendor tiling attr (register cpp reads
        # it with a 0 default and throws): thread it from the op's semantic
        # attrs the same way the gating_topk spec does.
        ctx = make_ctx(
            "moe_sort_expertidx_and_token_count", list(problem.inputs),
            list(problem.outputs),
            attrs={"num_experts": int(
                (problem.semantic_attrs or {}).get("num_experts", 0))})
        ext = load_op_tiling_ext("moe_sort_expertidx_and_token_count")
        td, _ = ext.moe_sort_expertidx_and_token_count_tiling(ctx)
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
                "TILE_ROWS": int(td.activeNum),
                "expertCapacity": int(td.expertCapacity),
                "vbs_needCoreNum": int(td.vbs_needCoreNum),
                "vbs_perCoreElements": int(td.vbs_perCoreElements),
                "vbs_perCoreLoops": int(td.vbs_perCoreLoops),
                "vbs_perCorePerLoopElements": int(td.vbs_perCorePerLoopElements),
                "vbs_perCoreLastLoopElements": int(td.vbs_perCoreLastLoopElements),
                "vbs_lastCoreElements": int(td.vbs_lastCoreElements),
                "vbs_lastCoreLoops": int(td.vbs_lastCoreLoops),
                "vbs_lastCorePerLoopElements": int(td.vbs_lastCorePerLoopElements),
                "vbs_lastCoreLastLoopElements": int(td.vbs_lastCoreLastLoopElements),
                "vbs_oneLoopMaxElements": int(td.vbs_oneLoopMaxElements),
                "vms_needCoreNum": int(td.vms_needCoreNum),
                "sortOut_oneLoopMaxElements": int(td.sortOut_oneLoopMaxElements),
                "etc_needCoreNum": int(td.etc_needCoreNum),
                "etc_perCoreElements": int(td.etc_perCoreElements),
                "etc_lastCoreElements": int(td.etc_lastCoreElements),
                "etc_perCoreLoops": int(td.etc_perCoreLoops),
                "etc_perCorePerLoopElements": int(td.etc_perCorePerLoopElements),
                "etc_perCoreLastLoopElements": int(td.etc_perCoreLastLoopElements),
                "etc_lastCoreLoops": int(td.etc_lastCoreLoops),
                "etc_lastCorePerLoopElements": int(td.etc_lastCorePerLoopElements),
                "etc_lastCoreLastLoopElements": int(td.etc_lastCoreLastLoopElements),
                "tilingkey": int(td.tilingkey),
                "enableMoeSortHistogram": int(getattr(td, "enableMoeSortHistogram", 0)),
                "enableMoeSortVecCumsum": int(getattr(td, "enableMoeSortVecCumsum", 0)),
            },
            tilecnt=int(td.coreNum),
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
        """Single tile covers everything (vendor coreNum=1)."""
        del role, index
        del resolved, tile_id
        return TileFootprint.whole(tensor)


ASCENDC_MOE_SORT_ROWS = AscendCMoeSortRowsSpec()
TILING_SPECS = (ASCENDC_MOE_SORT_ROWS,)

