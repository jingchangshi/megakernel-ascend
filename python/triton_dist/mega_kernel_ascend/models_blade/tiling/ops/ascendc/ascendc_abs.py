# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route abs (bitcode entry).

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
from ._contracts import ascendc_abs_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_ABS_V1 = ascendc_abs_contract()

@dataclass(frozen=True)
class AscendCAbsRowsSpec(RowTilingSpec):
    """Row-window scheduling whose packed args are AbsTilingData."""

    key = "ascendc_abs.rows"
    policy_version = "v1"
    contract = ASCENDC_ABS_V1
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
        ctx = make_ctx("abs", list(problem.inputs), list(problem.outputs))
        ext = load_op_tiling_ext("abs")
        td, _ = ext.abs_tiling(ctx)
        return RuntimeTiling(
            args={
                "totalRows": int(td.totalRows),
                "rowSize": int(td.rowSize),
                "TILE_ROWS": int(td.blockRows),
                "dtypeSize": int(td.dtypeSize),
                "dtypeKey": int(td.dtypeKey),
            },
            tilecnt=cdiv(int(td.totalRows), int(td.blockRows)),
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
        """Uniform row window over the [rows, cols] tensor."""
        del role, index
        args = resolved.runtime.args
        shape = tuple(int(x) for x in tensor.shape)
        if not shape or shape[0] != int(args["totalRows"]):
            return None
        rows = int(args["TILE_ROWS"])
        return TileFootprint(
            (int(tile_id) * rows,) + (0,) * (len(shape) - 1),
            (rows,) + shape[1:],
        )


ASCENDC_ABS_ROWS = AscendCAbsRowsSpec()
TILING_SPECS = (ASCENDC_ABS_ROWS,)

