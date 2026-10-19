# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route rms_norm_rope_scatter (bitcode entry).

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
from ._contracts import ascendc_rms_norm_rope_scatter_contract, _f32_bits
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_RMS_NORM_ROPE_SCATTER_V1 = ascendc_rms_norm_rope_scatter_contract()

# Positional roles of the whole-tensor inputs this op binds.
_GAMMA_INPUT = 1
_KV_CACHE_INPUT = 4

_DEFAULT_EPSILON = 1e-5
@dataclass(frozen=True)
class AscendCRmsNormRopeScatterRowsSpec(RowTilingSpec):
    """Dual-tile-per-row scheduling (even=rms+quant+scatter,
    odd=rope+scatter) with RmsNormRopeSctterTilingData."""

    key = "ascendc_rms_norm_rope_scatter.rows"
    policy_version = "v1"
    contract = ASCENDC_RMS_NORM_ROPE_SCATTER_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    # No compiled inner block: the AscendC entry is vendor bitcode and the
    # codegen ignores inner_block entirely (contract declares none).
    fixed_inner_block = MappingProxyType({})
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)

    def _shape(self, problem: TilingProblem) -> tuple[int, int]:
        """Rows from X; width is the norm+rope head span (cache is 4-D)."""
        x = problem.inputs[0]
        return int(x.shape[0]), int(x.shape[-1])

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Forward the ext's tiling fields verbatim; geometry is
        vendor-owned (see the add_rms_norm spec for the pattern)."""
        del selection
        attrs = {"epsilon": float(problem.semantic_attrs.get(
            "epsilon", _DEFAULT_EPSILON))}
        ctx = make_ctx("rms_norm_rope_scatter", list(problem.inputs), list(problem.outputs), attrs=attrs)
        ext = load_op_tiling_ext("rms_norm_rope_scatter")
        td, _ = ext.rms_norm_rope_scatter_tiling(ctx)
        return RuntimeTiling(
            args={
                "row": int(td.row),
                "rmsNormHeadSize": int(td.rmsNormHeadSize),
                "ropeHeadSize": int(td.ropeHeadSize),
                "TILE_ROWS": int(td.rowTile),
                "epsilon": _f32_bits(td.epsilon),
                "reciprocal": _f32_bits(td.reciprocal),
            },
            tilecnt=cdiv(int(td.row), int(td.rowTile)) * 2,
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
        """Tile t covers row block t//2 (even = rms phase, odd = rope
        phase) for the token-axis inputs (x, sin/cos, cache_index -- all
        read per token row). gamma broadcasts, and kv_kr_cache is the
        scatter destination (cache rows are named by cache_index VALUES,
        not by position), so whole is the only honest answer for both --
        the vendor schema declares this op coarse for the same reason.
        """
        if role == "output" and index == 0:
            return TileFootprint.whole(tensor)
        if index == _GAMMA_INPUT or index == _KV_CACHE_INPUT:
            return TileFootprint.whole(tensor)
        rows = int(resolved.runtime.args["TILE_ROWS"])
        shape = tuple(int(x) for x in tensor.shape)
        return TileFootprint(
            (int(tile_id) // 2 * rows,) + (0,) * (len(shape) - 1),
            (rows,) + shape[1:],
        )


ASCENDC_RMS_NORM_ROPE_SCATTER_ROWS = AscendCRmsNormRopeScatterRowsSpec()
TILING_SPECS = (ASCENDC_RMS_NORM_ROPE_SCATTER_ROWS,)

