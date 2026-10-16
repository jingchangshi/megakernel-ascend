# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route select_v2 (bitcode entry).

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
from ._contracts import ascendc_select_v2_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_SELECT_V2_V1 = ascendc_select_v2_contract()


@dataclass(frozen=True)
class AscendCSelectV2RowsSpec(RowTilingSpec):
    """Row-window scheduling whose packed args are
    SelectV2TilingData (vendor-tiling passthrough)."""

    key = "ascendc_select_v2.rows"
    policy_version = "v1"
    contract = ASCENDC_SELECT_V2_V1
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
        ctx = make_ctx("select_v2", list(problem.inputs), list(problem.outputs))
        ext = load_op_tiling_ext("select_v2")
        td, _ = ext.select_v2_tiling(ctx)
        return RuntimeTiling(
            args={
                "m": int(td.m),
                "inner": int(td.inner),
                "TILE_ROWS": int(td.rowBlock),
                "numCore": int(td.numCore),
                "maxChunk": int(td.maxChunk),
                "dtypeKey": int(td.dtypeKey),
                "elementSize": int(td.elementSize),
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
        """cond {dim r}, true/false {dim r, all}, y tile {r, inner}
        (schema windows): one dim-0 window formula covers all four --
        cond is 1-D, the value tensors and y are [M, inner]."""
        del role, index
        args = resolved.runtime.args
        rows = int(args["TILE_ROWS"])
        shape = tuple(int(v) for v in tensor.shape)
        return TileFootprint(
            (int(tile_id) * rows,) + (0,) * (len(shape) - 1),
            (rows,) + shape[1:],
        )


ASCENDC_SELECT_V2_ROWS = AscendCSelectV2RowsSpec()
TILING_SPECS = (ASCENDC_SELECT_V2_ROWS,)
