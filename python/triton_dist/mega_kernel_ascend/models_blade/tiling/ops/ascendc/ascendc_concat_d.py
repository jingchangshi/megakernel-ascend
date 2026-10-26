# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route concat_D 2-D schema (bitcode entry).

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
from ._contracts import ascendc_concat_d_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_CONCAT_D_V1 = ascendc_concat_d_contract()


@dataclass(frozen=True)
class AscendCConcatDRowsSpec(RowTilingSpec):
    """Row-window scheduling whose packed args are
    ConcatOpTilingData (vendor-tiling passthrough, 2-D schema)."""

    key = "ascendc_concat_d.rows"
    policy_version = "v1"
    contract = ASCENDC_CONCAT_D_V1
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

        The struct has no core-count member, so tilecnt is derived:
        cdiv(totalRows, blockRows) mirrors the tiling func's
        numCore = min(totalRows, 24) split.
        """
        del selection
        ctx = make_ctx("concat_d_2d", list(problem.inputs), list(problem.outputs))
        ext = load_op_tiling_ext("concat_d_2d")
        td, _ = ext.concat_d_2d_tiling(ctx)
        tilecnt = max(1, cdiv(int(td.totalRows), int(td.blockRows)))
        return RuntimeTiling(
            args={
                "totalRows": int(td.totalRows),
                "x1Col": int(td.x1Col),
                "x2Col": int(td.x2Col),
                "yCol": int(td.yCol),
                "TILE_ROWS": int(td.blockRows),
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
        """x1/x2 {dim m, all}, y tile {m, yCol} (schema windows):
        one dim-0 row-window formula covers all three tensors."""
        del role, index
        args = resolved.runtime.args
        rows = int(args["TILE_ROWS"])
        shape = tuple(int(v) for v in tensor.shape)
        return TileFootprint(
            (int(tile_id) * rows,) + (0,) * (len(shape) - 1),
            (rows,) + shape[1:],
        )


ASCENDC_CONCAT_D_ROWS = AscendCConcatDRowsSpec()
TILING_SPECS = (ASCENDC_CONCAT_D_ROWS,)
