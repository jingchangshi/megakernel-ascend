# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route zeros_like (bitcode entry).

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
from ._contracts import ascendc_zeros_like_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_ZEROS_LIKE_V1 = ascendc_zeros_like_contract()

_X_INPUT = 0


@dataclass(frozen=True)
class AscendCZerosLikeRowsSpec(RowTilingSpec):
    """Row-window scheduling whose packed args are
    ZerosLikeTilingData (vendor-tiling passthrough)."""

    key = "ascendc_zeros_like.rows"
    policy_version = "v1"
    contract = ASCENDC_ZEROS_LIKE_V1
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
        ctx = make_ctx("zeros_like", list(problem.inputs), list(problem.outputs))
        ext = load_op_tiling_ext("zeros_like")
        td, _ = ext.zeros_like_tiling(ctx)
        return RuntimeTiling(
            args={
                "numElement": int(td.numElement),
                "rows": int(td.rows),
                "inner": int(td.inner),
                "TILE_ROWS": int(td.blockRows),
                "numCore": int(td.numCore),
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
        """x: whole (schema reads all; the kernel never reads x data).
        y: per-core row window (blockRows rows per tile)."""
        args = resolved.runtime.args
        if role == "input" and index == _X_INPUT:
            del resolved, tile_id
            return TileFootprint.whole(tensor)
        rows = int(args["TILE_ROWS"])
        shape = tuple(int(v) for v in tensor.shape)
        return TileFootprint(
            (int(tile_id) * rows,) + (0,) * (len(shape) - 1),
            (rows,) + shape[1:],
        )


ASCENDC_ZEROS_LIKE_ROWS = AscendCZerosLikeRowsSpec()
TILING_SPECS = (ASCENDC_ZEROS_LIKE_ROWS,)
