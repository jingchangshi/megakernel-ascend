# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route all_reduce (bitcode entry).

External mode forwards the vendor extension's tiling fields. Planned mode
packs the native len/rowSize/rank/rankSize ABI without that extension.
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
from ._contracts import ascendc_all_reduce_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_ALL_REDUCE_V1 = ascendc_all_reduce_contract()

@dataclass(frozen=True)
class AscendCAllReduceRowsSpec(RowTilingSpec):
    """One chunk per rank; native planned and vendor external share packed args.

    Planned chunks balance all len elements; the vendor kernel truncates
    len/rankSize. Both keep source A5 BF16 accumulation in rank order.
    """

    key = "ascendc_all_reduce.rows"
    policy_version = "v1"
    contract = ASCENDC_ALL_REDUCE_V1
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
        """Pack native planned fields or forward the external vendor fields."""
        del selection
        attrs = {
            "rank": int((problem.semantic_attrs or {}).get("rank", 0)),
            "rank_size": int((problem.semantic_attrs or {}).get(
                "rank_size", 1)),
        }
        if (problem.semantic_attrs or {}).get("planned_collective"):
            x = problem.inputs[0]
            return RuntimeTiling(args={"len": int(x.numel()), "rowSize": int(x.shape[-1]),
                                       "rank": attrs["rank"], "rankSize": attrs["rank_size"]},
                                 tilecnt=attrs["rank_size"])
        ctx = make_ctx("all_reduce", list(problem.inputs),
                       list(problem.outputs), attrs=attrs)
        ext = load_op_tiling_ext("all_reduce")
        td, _ = ext.all_reduce_tiling(ctx)
        return RuntimeTiling(
            args={
                "len": int(td.len),
                "rowSize": int(td.rowSize),
                "rank": int(td.rank),
                "rankSize": int(td.rankSize),
            },
            tilecnt=int(td.rankSize),
        )

    def estimate_resources(self, problem, inner_block):
        """Native A5 reduction/staging can use the entire available UB."""
        del inner_block
        if (problem.semantic_attrs or {}).get("planned_collective"):
            return ResourceEstimate(
                engine=self.engine,
                ub_bytes=getattr(problem.hardware, "ub_bytes", None) or 512 * 1024,
                aiv_parallelism_limit=getattr(problem.hardware, "aiv_count", None),
            )
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=192 * 1024,
            aiv_parallelism_limit=None,
        )

    def tile_footprint(
        self, resolved, tile_id, tensor, *, role="input", index=0
    ):
        """Conservative whole-tensor footprints for both routes.

        Tile 0 stages the full input before publishing ready. Declaring only
        its output chunk as input would let it publish incomplete input.
        """
        del role, index, resolved, tile_id
        return TileFootprint.whole(tensor)


ASCENDC_ALL_REDUCE_ROWS = AscendCAllReduceRowsSpec()
TILING_SPECS = (ASCENDC_ALL_REDUCE_ROWS,)
