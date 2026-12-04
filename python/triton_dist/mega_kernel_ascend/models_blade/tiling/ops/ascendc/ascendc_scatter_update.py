# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route scatter_update.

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
from ._contracts import ascendc_scatter_update_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_SCATTER_UPDATE_V1 = ascendc_scatter_update_contract()

@dataclass(frozen=True)
class AscendCScatterUpdateRowsSpec(RowTilingSpec):
    """Single-tile scheduling whose packed args are
    ScatterUpdateTilingData (vendor-tiling passthrough)."""

    key = "ascendc_scatter_update.rows"
    policy_version = "v2"
    contract = ASCENDC_SCATTER_UPDATE_V1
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
        ctx = make_ctx("scatter_update", list(problem.inputs), list(problem.outputs))
        ext = load_op_tiling_ext("scatter_update")
        td, _ = ext.scatter_update_tiling(ctx)
        return RuntimeTiling(
            args={
                "totalRows": int(td.totalRows),
                "rowSize": int(td.rowSize),
                "updateRows": int(td.updateRows),
                "indicesDim": int(td.indicesDim),
                "dtypeSize": int(td.dtypeSize),
                "dtypeKey": int(td.dtypeKey),
                "TILE_ROWS": int(td.updateBlockRows),
                "numCores": int(td.numCores),
                "isFp8": int(td.isFp8),
            },
            tilecnt=int(td.numCores),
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
        """Updates/indices are sequential; destination rows are data-dependent."""
        if role == "input" and index in (1, 2):
            shape = tuple(int(v) for v in tensor.shape)
            if shape and shape[0] == int(resolved.runtime.args["updateRows"]):
                rows = int(resolved.runtime.args["TILE_ROWS"])
                return TileFootprint((int(tile_id) * rows,) + (0,) * (len(shape) - 1),
                                     (rows,) + shape[1:])
        return TileFootprint.whole(tensor)


ASCENDC_SCATTER_UPDATE_ROWS = AscendCScatterUpdateRowsSpec()
TILING_SPECS = (ASCENDC_SCATTER_UPDATE_ROWS,)

