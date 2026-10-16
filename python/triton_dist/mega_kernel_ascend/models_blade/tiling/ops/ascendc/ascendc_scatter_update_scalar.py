# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route scatter_update_scalar (bitcode entry).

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
from ._contracts import ascendc_scatter_update_scalar_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_SCATTER_UPDATE_SCALAR_V1 = ascendc_scatter_update_scalar_contract()


@dataclass(frozen=True)
class AscendCScatterUpdateScalarRowsSpec(RowTilingSpec):
    """Single-tile scheduling whose packed args are
    ScatterUpdateScalarTilingData (vendor-tiling passthrough)."""

    key = "ascendc_scatter_update_scalar.rows"
    policy_version = "v1"
    contract = ASCENDC_SCATTER_UPDATE_SCALAR_V1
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
        vendor-owned (see the add_rms_norm spec for the pattern).

        The row index rides as the ``index`` attr (an int64 tiling
        field); numCores is 1 -- the kernel copies every data row to y
        and replaces row ``index`` on a single core."""
        del selection
        attrs = {"index": int(problem.semantic_attrs.get(
            "index", 0)) if problem.semantic_attrs else 0}
        ctx = make_ctx("scatter_update_scalar", list(problem.inputs),
                       list(problem.outputs), attrs=attrs)
        ext = load_op_tiling_ext("scatter_update_scalar")
        td, _ = ext.scatter_update_scalar_tiling(ctx)
        return RuntimeTiling(
            args={
                "TILE_ROWS": int(td.totalRows),
                "rowSize": int(td.rowSize),
                "dtypeSize": int(td.dtypeSize),
                "dtypeKey": int(td.dtypeKey),
                "isFp8": int(td.isFp8),
                "numCores": int(td.numCores),
                "index": int(td.index),
            },
            tilecnt=max(1, int(td.numCores)),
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
        """Single whole-tensor tile (repeatedTile repeat = 1):
        whole footprint for data, updates, and y."""
        del resolved, tile_id, role, index
        return TileFootprint.whole(tensor)


ASCENDC_SCATTER_UPDATE_SCALAR_ROWS = AscendCScatterUpdateScalarRowsSpec()
TILING_SPECS = (ASCENDC_SCATTER_UPDATE_SCALAR_ROWS,)
