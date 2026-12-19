# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route matmul_lmheadA5.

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
    TilingProblem,
    TilingSelection,
    cdiv,
)
from .._base import RowTilingSpec
from ._contracts import ascendc_matmul_lmheadA5_contract
from ._ext_loader import load_op_tiling_ext, make_ctx
from ._footprints import catlass_matmul_footprint
from ._matmul_budget import matmul_tile_budget_attrs

V1 = ascendc_matmul_lmheadA5_contract()


@dataclass(frozen=True)
class MatmulLmheadA5Spec(RowTilingSpec):
    """Row/whole-tensor scheduling for matmul_lmheadA5."""

    key = "ascendc_matmul_lmheadA5.rows"
    policy_version = "v3"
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
        attrs = dict(matmul_tile_budget_attrs(problem) or {})
        if "tile_count" in problem.semantic_attrs:
            attrs["tile_count"] = problem.semantic_attrs["tile_count"]
        ctx = make_ctx("matmul_lmheadA5", list(problem.inputs),
                       list(problem.outputs), attrs=attrs or None)
        ext = load_op_tiling_ext("matmul_lmheadA5")
        td, tiles = ext.matmul_lmheadA5_tiling(ctx)
        if tiles and "repeat" in tiles[0]:
            tilecnt = int(tiles[0]["repeat"])
        else:
            tilecnt = (((int(td.M) + int(td.TM) - 1) // int(td.TM))
                       * ((int(td.N) + int(td.TN) - 1) // int(td.TN)))
        return RuntimeTiling(
            args={
"M": int(td.M), "N": int(td.N), "K": int(td.K), "TM": int(td.TM),
                "TN": int(td.TN),
            },
            tilecnt=tilecnt,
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
        """Decode all Catlass blocks assigned to this dispatch worker."""
        return catlass_matmul_footprint(
            resolved, tile_id, tensor, role=role, index=index,
            variant="columnmajor")


ROWS = MatmulLmheadA5Spec()
TILING_SPECS = (ROWS,)
