# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route matmulA5_fp8 (NZ weight, FP32 output)."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ...types import (
    ResourceEstimate,
    RuntimeTiling,
    TilingProblem,
    TilingSelection,
)
from .._base import RowTilingSpec
from ._contracts import ascendc_matmulA5_fp8_contract
from ._ext_loader import load_op_tiling_ext, make_ctx
from ._footprints import catlass_matmul_footprint
from ._matmul_budget import matmul_tile_budget_attrs

V1 = ascendc_matmulA5_fp8_contract()


@dataclass(frozen=True)
class MatmulA5Fp8Spec(RowTilingSpec):
    """Row/whole-tensor scheduling for matmulA5_fp8."""

    key = "ascendc_matmulA5_fp8.rows"
    policy_version = "v1"
    contract = V1
    engine = "aic"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({})
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Forward the ext's tiling fields verbatim with hardware tile budget."""
        del selection
        ctx = make_ctx(
            "matmulA5_fp8",
            list(problem.inputs),
            list(problem.outputs),
            attrs=matmul_tile_budget_attrs(problem),
        )
        ext = load_op_tiling_ext("matmulA5_fp8")
        td, tiles = ext.matmulA5_fp8_tiling(ctx)
        return RuntimeTiling(
            args={
                "M": int(td.M),
                "N": int(td.N),
                "K": int(td.K),
                "batchCount": int(td.batchCount),
                "TM": int(td.TM),
                "TN": int(td.TN),
            },
            tilecnt=int(tiles[0]["repeat"]),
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
            resolved, tile_id, tensor, role=role, index=index, variant="fp8_nz"
        )


ROWS = MatmulA5Fp8Spec()
TILING_SPECS = (ROWS,)
