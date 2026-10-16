# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route index (bitcode entry).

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
from ._contracts import ascendc_index_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_INDEX_V1 = ascendc_index_contract()

_X_INPUT = 0
_INDICES_INPUT = 1


@dataclass(frozen=True)
class AscendCIndexRowsSpec(RowTilingSpec):
    """Row-window scheduling whose packed args are
    IndexTilingData (vendor-tiling passthrough).

    INT32 x: the kernel writes both outputs (y = gathered + 1,
    yBefore = gathered).  BF16 x: pure copy, yBefore is NOT written
    by the kernel -- callers that keep the buffer must not read it.
    """

    key = "ascendc_index.rows"
    policy_version = "v1"
    contract = ASCENDC_INDEX_V1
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
        ctx = make_ctx("index", list(problem.inputs), list(problem.outputs))
        ext = load_op_tiling_ext("index")
        td, _ = ext.index_tiling(ctx)
        return RuntimeTiling(
            args={
                "xSize": int(td.xSize),
                "dimSize": int(td.dimSize),
                "inner": int(td.inner),
                "mSize": int(td.mSize),
                "numCore": int(td.numCore),
                "TILE_ROWS": int(td.perCoreElements),
                "lastCoreElements": int(td.lastCoreElements),
                "maxChunk": int(td.maxChunk),
                "indicesDtypeSize": int(td.indicesDtypeSize),
                "inputDtypeKey": int(td.inputDtypeKey),
                "supportNegative": int(td.supportNegative),
            },
            tilecnt=int(td.numCore),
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
        """x: whole (any row can be gathered -- indices are runtime
        data; schema reads all).  indices: dim-m window.  y/yBefore:
        per-core row windows (uniform perCoreElements split,
        lastCoreElements = 0)."""
        if role == "input" and index == _X_INPUT:
            del resolved, tile_id
            return TileFootprint.whole(tensor)
        del index
        args = resolved.runtime.args
        rows = int(args["TILE_ROWS"])
        shape = tuple(int(v) for v in tensor.shape)
        return TileFootprint(
            (int(tile_id) * rows,) + (0,) * (len(shape) - 1),
            (rows,) + shape[1:],
        )


ASCENDC_INDEX_ROWS = AscendCIndexRowsSpec()
TILING_SPECS = (ASCENDC_INDEX_ROWS,)
