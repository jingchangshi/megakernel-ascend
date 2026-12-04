# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route all_reduce.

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
from ._footprints import flat_window

ASCENDC_ALL_REDUCE_V1 = ascendc_all_reduce_contract()

@dataclass(frozen=True)
class AscendCAllReduceRowsSpec(RowTilingSpec):
    """One chunk per rank; native planned and vendor external share packed args.

    Planned chunks balance all len elements; the vendor kernel truncates
    len/rankSize. Both keep source A5 BF16 accumulation in rank order.

    The TD planned entry is ``td_mk_all_reduce_v4``. Its packed tiling is
    ``(len, rowSize, rank, rankSize)`` and its tile count is ``rankSize``;
    tile ``i`` owns the output interval selected by the native one-shot
    partitioner. The input, stage and flag operands intentionally retain whole
    tensor footprints: tile zero stages the complete local input before it
    publishes the ready flag, and every tile may read every rank's stage.
    """

    key = "ascendc_all_reduce.rows"
    policy_version = "v2"
    contract = ASCENDC_ALL_REDUCE_V1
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
        """Pack ``len,rowSize,rank,rankSize`` and derive one tile per rank.

        Planned ``td_mk_all_reduce_v4`` consumes the same four-field payload;
        its native entry computes the outer interval from ``len`` and the tile
        index before reducing in rank order. The legacy external AscendC
        route obtains the equivalent fields from its host tiling extension.
        """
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
        """Describe TD planned tiling and its dependency footprint.

        For the output, mirror ``GetOneShotChunkInfo``: when there are at
        least as many rows as ranks, tile ranges are contiguous row windows;
        when rows are fewer than ranks, the native fallback partitions the
        flattened element range. The staging input and synchronization buffers
        remain whole because their ready/read-done protocol is collective.
        """
        if role == "output" and index == 0:
            a = resolved.runtime.args
            total, width, ranks = (int(a[name]) for name in ("len", "rowSize", "rankSize"))
            rows = total // width
            if rows >= ranks:
                base, extra = divmod(rows, ranks)
                start = (int(tile_id) * base + min(int(tile_id), extra)) * width
                count = (base + (int(tile_id) < extra)) * width
            else:
                count = total // ranks
                start = int(tile_id) * count
            return flat_window(tensor.shape, start, start + count)
        return TileFootprint.whole(tensor)


ASCENDC_ALL_REDUCE_ROWS = AscendCAllReduceRowsSpec()
TILING_SPECS = (ASCENDC_ALL_REDUCE_ROWS,)
