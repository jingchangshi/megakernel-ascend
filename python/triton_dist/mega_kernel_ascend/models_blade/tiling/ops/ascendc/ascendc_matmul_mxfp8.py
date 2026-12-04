# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route matmul_mxfp8.

Transparent-forward design (see ascendc_add_rms_norm): the vendor tiling
logic lives ONLY in the C++ tiling func; resolve() calls the prebuilt ext
and forwards its field values verbatim.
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
from ._contracts import ascendc_matmul_mxfp8_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

V1 = ascendc_matmul_mxfp8_contract()


@dataclass(frozen=True)
class MatmulMxfp8Spec(RowTilingSpec):
    """Row/whole-tensor scheduling for matmul_mxfp8."""

    key = "ascendc_matmul_mxfp8.rows"
    policy_version = "v2"
    contract = V1
    engine = "aic"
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
        ctx = make_ctx("matmul_mxfp8", list(problem.inputs),
                           list(problem.outputs))
        ext = load_op_tiling_ext("matmul_mxfp8")
        td, tiles = ext.matmul_mxfp8_tiling(ctx)
        return RuntimeTiling(
            args={
"M": int(td.M), "N": int(td.N), "K": int(td.K), "TM": int(td.TM),
                "TN": int(td.TN), "baseN": int(td.baseN),
            },
            tilecnt=cdiv(int(td.M), int(td.TM)) * cdiv(int(td.N), int(td.TN)),
        )

    def estimate_resources(self, problem, inner_block):
        """Conservative bound; vendor cube/mix modes vary."""
        del inner_block, problem
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=192 * 1024,
            aiv_parallelism_limit=None,
        )

    def tile_footprint(
        self, resolved, tile_id, tensor, *, role="input", index=0
    ):
        """Direct TM/TN dispatch, including NZ weights and row scales."""
        a = resolved.runtime.args
        m, n, k, tm, tn = (int(a[name]) for name in ("M", "N", "K", "TM", "TN"))
        mi, ni = divmod(int(tile_id), cdiv(n, tn))
        row, col = mi * tm, ni * tn
        nr, nc = min(tm, m - row), min(tn, n - col)
        shape = tuple(int(v) for v in tensor.shape)
        if role == "output" and index == 0 and shape == (m, n):
            return TileFootprint((row, col), (nr, nc))
        if role == "input":
            if index == 0 and shape == (m, k):
                return TileFootprint((row, 0), (nr, k))
            if index == 1 and len(shape) == 4 and shape[0] * shape[3] == n:
                # The NZ tensor is [N/32,K/16,16,32]. Include partial
                # outer N blocks rather than treating it as an ND matrix.
                first, last = col // shape[3], cdiv(col + nc, shape[3])
                return TileFootprint((first, 0, 0, 0),
                                     (last - first,) + shape[1:])
            if index in (2, 3) and shape and shape[0] == (m if index == 2 else n):
                start, count = (row, nr) if index == 2 else (col, nc)
                return TileFootprint((start,) + (0,) * (len(shape) - 1),
                                     (count,) + shape[1:])
        return None


ROWS = MatmulMxfp8Spec()
TILING_SPECS = (ROWS,)
