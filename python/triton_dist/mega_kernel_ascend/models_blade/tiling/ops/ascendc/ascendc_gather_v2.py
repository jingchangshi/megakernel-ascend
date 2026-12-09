# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route gather_v2.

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
from ._contracts import ascendc_gather_v2_contract
from ._ext_loader import load_op_tiling_ext, make_ctx
from ._footprints import flat_window

ASCENDC_GATHER_V2_V1 = ascendc_gather_v2_contract()

@dataclass(frozen=True)
class AscendCGatherV2RowsSpec(RowTilingSpec):
    """Row-window scheduling whose packed args are
    GatherV2TilingData (vendor-tiling passthrough)."""

    key = "ascendc_gather_v2.rows"
    policy_version = "v2"
    contract = ASCENDC_GATHER_V2_V1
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
        ctx = make_ctx("gather_v2", list(problem.inputs), list(problem.outputs))
        ext = load_op_tiling_ext("gather_v2")
        td, _ = ext.gather_v2_tiling(ctx)
        # Vendor split: needCoreNum cores take perCoreElements+1 rows, the
        # rest take perCoreElements; recover the core count from the pair.
        per_core = int(td.perCoreElements)
        total = int(td.indicesSize)
        tail = int(td.needCoreNum)
        tilecnt = max(1, (total - tail) // per_core) if per_core else 1
        return RuntimeTiling(
            args={
                "needCoreNum": tail,
                "batchSize": int(td.batchSize),
                "outerSize": int(td.outerSize),
                "gatherDimSize": int(td.gatherDimSize),
                "gatherSize": int(td.gatherSize),
                "innerSize": int(td.innerSize),
                "xSize": int(td.xSize),
                "indicesSize": total,
                "ySize": int(td.ySize),
                "negativeIndexSupport": int(td.negativeIndexSupport),
                "TILE_ROWS": per_core,
                "lastCoreElements": int(td.lastCoreElements),
                "maxElement": int(td.maxElement),
                "indiceUbSize": int(td.indiceUbSize),
                "dtypeSize": int(td.dtypeSize),
                "supportOutOfBoundIndex": int(td.supportOutOfBoundIndex),
                "indicesDtypeSize": int(td.indicesDtypeSize),
            },
            tilecnt=tilecnt,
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
        """y[i] = x[indices[i]].
        x: any row can be gathered (indices are runtime data) -- whole.
        indices: whole -- the standard layout is [batch, count], whose
        first dim is the batch axis, not the gathered-count axis.
        y: the vendor head/tail core window (core t < lastCoreElements
        covers rows [t*(P+1), +P+1), the rest [lastCoreElements + t*P,
        +P), with P = perCoreElements and L = lastCoreElements).
        """
        del index
        if role == "input":
            return TileFootprint.whole(tensor)
        args = resolved.runtime.args
        p = int(args["TILE_ROWS"])
        head = int(args["lastCoreElements"])
        t = int(tile_id)
        if t < head:
            start, rows = t * (p + 1), p + 1
        else:
            start, rows = head + t * p, p
        # The kernel partitions flattened [batch, outer, gather] rows.
        # Map back into y's actual shape, including batch/outer axes.
        inner = int(args["innerSize"])
        return flat_window(tensor.shape, start * inner, (start + rows) * inner)


ASCENDC_GATHER_V2_ROWS = AscendCGatherV2RowsSpec()
TILING_SPECS = (ASCENDC_GATHER_V2_ROWS,)

