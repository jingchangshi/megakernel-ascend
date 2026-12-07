# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route matmul_rope.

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
from ._contracts import ascendc_matmul_rope_contract
from ._ext_loader import load_op_tiling_ext, make_ctx
from ._footprints import flat_window

V1 = ascendc_matmul_rope_contract()


@dataclass(frozen=True)
class MatmulRopeSpec(RowTilingSpec):
    """Row/whole-tensor scheduling for matmul_rope."""

    key = "ascendc_matmul_rope.rows"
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
        ctx = make_ctx("matmul_rope", list(problem.inputs),
                           list(problem.outputs))
        ext = load_op_tiling_ext("matmul_rope")
        td, tiles = ext.matmul_rope_tiling(ctx)
        return RuntimeTiling(
            args={
"bs": int(td.bs), "numHead": int(td.numHead),
                "matmulN": int(td.matmulN), "matmulK": int(td.matmulK),
                "ropeK": int(td.ropeK), "tBs": int(td.tBs),
                "tNumHead": int(td.tNumHead),
                "tMatmulN": int(td.tMatmulN),
            },
            tilecnt=cdiv(int(td.bs), int(td.tBs)) * cdiv(int(td.numHead), int(td.tNumHead)),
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
        """Token/head windows from matmul_rope_impl; workspace is packed."""
        a = resolved.runtime.args
        bs, heads, tb, th = (int(a[name]) for name in ("bs", "numHead", "tBs", "tNumHead"))
        ti, hi = divmod(int(tile_id), cdiv(heads, th))
        token, head = ti * tb, hi * th
        nt, nh = min(tb, bs - token), min(th, heads - head)
        shape = tuple(int(v) for v in tensor.shape)
        if role == "output":
            if index == 0 and len(shape) == 3:
                return TileFootprint((token, head, 0), (nt, nh, shape[2]))
            if index == 1:
                # tileWorkSpace = ws + bs_in_tile * heads_in_tile * K * tId;
                # this is tile-packed scratch, not [token, logical head*K].
                size = nt * nh * int(a["matmulK"])
                return flat_window(shape, size * int(tile_id), size * (int(tile_id) + 1))
        if role == "input":
            if index == 0 and shape == (bs, heads * (int(a["matmulK"]) + int(a["ropeK"]))):
                width = int(a["matmulK"]) + int(a["ropeK"])
                return TileFootprint((token, head * width), (nt, nh * width))
            if index == 1 and len(shape) == 3 and shape[0] == heads:
                return TileFootprint((head, 0, 0), (nh,) + shape[1:])
            if index in (2, 3) and len(shape) == 2 and shape[0] == bs:
                return TileFootprint((token, 0), (nt, shape[1]))
        return None


ROWS = MatmulRopeSpec()
TILING_SPECS = (ROWS,)
