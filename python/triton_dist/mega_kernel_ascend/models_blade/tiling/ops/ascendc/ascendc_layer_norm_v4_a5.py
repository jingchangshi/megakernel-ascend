# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route layer_norm_v4_a5.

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
from ._contracts import ascendc_layer_norm_v4_a5_contract, _f32_bits
from ._ext_loader import load_op_tiling_ext, make_ctx
from ._footprints import flat_window

ASCENDC_LAYER_NORM_V4_A5_V1 = ascendc_layer_norm_v4_a5_contract()

# Positional roles of the parameter inputs (shape carrier / weights).
_NORMALIZED_SHAPE_INPUT = 1
_GAMMA_INPUT = 2
_BETA_INPUT = 3

_DEFAULT_EPSILON = 1e-6
@dataclass(frozen=True)
class AscendCLayerNormV4A5RowsSpec(RowTilingSpec):
    """Row-block scheduling whose packed args are
    LayerNormV4A5TilingData (vendor-tiling passthrough)."""

    key = "ascendc_layer_norm_v4_a5.rows"
    policy_version = "v2"
    contract = ASCENDC_LAYER_NORM_V4_A5_V1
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
        """Forward the ext's tiling fields verbatim; geometry is
        vendor-owned (see the add_rms_norm spec for the pattern)."""
        del selection
        attrs = {"epsilon": float(problem.semantic_attrs.get(
            "epsilon", _DEFAULT_EPSILON))}
        ctx = make_ctx("layer_norm_v4_a5", list(problem.inputs), list(problem.outputs), attrs=attrs)
        ext = load_op_tiling_ext("layer_norm_v4_a5")
        td, _ = ext.layer_norm_v4_a5_tiling(ctx)
        return RuntimeTiling(
            args={
                "a": int(td.a),
                "aBlockFactor": int(td.aBlockFactor),
                "aUbFactor": int(td.aUbFactor),
                "aUbFactorAlignB32": int(td.aUbFactorAlignB32),
                "r": int(td.r),
                "rAlign": int(td.rAlign),
                "formerBlockUbLoops": int(td.formerBlockUbLoops),
                "tailBlockUbLoops": int(td.tailBlockUbLoops),
                "powerOfTwoForR": int(td.powerOfTwoForR),
                "epsilon": _f32_bits(td.epsilon),
                "nullptrGamma": int(td.nullptrGamma),
                "nullptrBeta": int(td.nullptrBeta),
                "reserved": int(td.reserved),
                "tilingKey": int(td.tilingKey),
            },
            tilecnt=cdiv(int(td.a), int(td.aBlockFactor)),
        )

    def estimate_resources(self, problem, inner_block):
        """Conservative UB bound; vendor modes vary."""
        del inner_block, problem
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=248 * 1024,
            aiv_parallelism_limit=None,
        )

    def tile_footprint(
        self, resolved, tile_id, tensor, *, role="input", index=0
    ):
        """Row window derived as aBlockFactor per tile (device dispatch:
        tId >= ceil(a/aBlockFactor) returns) for the token-axis tensors
        (x, y, mean, rstd); normalized_shape/gamma/beta are parameters
        every tile reads in full, so whole there."""
        if role == "input" and index in (_NORMALIZED_SHAPE_INPUT,
                                         _GAMMA_INPUT, _BETA_INPUT):
            return TileFootprint.whole(tensor)
        if not tensor.is_contiguous():
            return None
        args = resolved.runtime.args
        rows = int(args["aBlockFactor"])
        start = int(tile_id) * rows
        stop = min(start + rows, int(args["a"]))
        # a flattens every leading non-normalized dimension, not only
        # tensor dim 0. Statistics store one element per flattened row.
        if (role == "input" and index == 0) or (role == "output" and index == 0):
            width = int(args["r"])
        elif role == "output" and index in (1, 2):
            width = 1
        else:
            return None
        return flat_window(tensor.shape, start * width, stop * width)


ASCENDC_LAYER_NORM_V4_A5_ROWS = AscendCLayerNormV4A5RowsSpec()
TILING_SPECS = (ASCENDC_LAYER_NORM_V4_A5_ROWS,)
