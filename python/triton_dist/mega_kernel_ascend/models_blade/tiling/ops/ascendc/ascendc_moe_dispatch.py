# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route moe_dispatch (bitcode entry).

Transparent-forward design (see ascendc_all_reduce): the vendor tiling
logic lives ONLY in the C++ tiling func; resolve() calls the prebuilt
ext and forwards its field values verbatim. semantic_attrs carry
rank / rank_size / global_expert_num.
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
from ._contracts import ascendc_moe_dispatch_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_MOE_DISPATCH_V1 = ascendc_moe_dispatch_contract()

@dataclass(frozen=True)
class AscendCMoeDispatchRowsSpec(RowTilingSpec):
    """Peer-rank-per-tile scheduling whose packed args are
    MoeDispatchTilingData (vendor-tiling passthrough)."""

    key = "ascendc_moe_dispatch.rows"
    policy_version = "v1"
    contract = ASCENDC_MOE_DISPATCH_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    # No compiled inner block: the AscendC entry is vendor bitcode and the
    # codegen ignores inner_block entirely (contract declares none).
    fixed_inner_block = MappingProxyType({})
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)

    def _default_geometry(self, problem):
        """Peer-rank tiles: no runtime geometry fields."""
        del problem
        return {}

    def _geometry_candidates(self, problem, inner_block):
        del problem, inner_block
        return ({},)

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Forward the ext's tiling fields verbatim; geometry is
        vendor-owned (see the all_reduce spec for the pattern)."""
        del selection
        attrs = {
            "rank": int((problem.semantic_attrs or {}).get("rank", 0)),
            "rank_size": int((problem.semantic_attrs or {}).get(
                "rank_size", 1)),
            "global_expert_num": int((problem.semantic_attrs or {}).get(
                "global_expert_num", 0)),
        }
        ctx = make_ctx("moe_dispatch", list(problem.inputs),
                       list(problem.outputs), attrs=attrs)
        ext = load_op_tiling_ext("moe_dispatch")
        td, _ = ext.moe_dispatch_tiling(ctx)
        return RuntimeTiling(
            args={
                "rank": int(td.rank),
                "rankSize": int(td.rankSize),
                "globalExpertNum": int(td.globalExpertNum),
                "localExpertNum": int(td.localExpertNum),
                "sendRows": int(td.sendRows),
                "recvCapacityRows": int(td.recvCapacityRows),
                "hiddenSize": int(td.hiddenSize),
                "scaleGroupsPerRow": int(td.scaleGroupsPerRow),
                "stageScaleOffset": int(td.stageScaleOffset),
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
        """Whole-tensor footprints: the per-peer send/recv split comes
        from the device kernel, which the host cannot reproduce
        faithfully -- conservative whole per the audit rule."""
        del role, index, resolved, tile_id
        return TileFootprint.whole(tensor)


ASCENDC_MOE_DISPATCH_ROWS = AscendCMoeDispatchRowsSpec()
TILING_SPECS = (ASCENDC_MOE_DISPATCH_ROWS,)
