# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route rms_norm_dynamic_mxfp8 (bitcode entry).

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
from ._contracts import ascendc_rms_norm_dynamic_mxfp8_contract, _f32_bits
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_RMS_NORM_DYNAMIC_MXFP8_V1 = ascendc_rms_norm_dynamic_mxfp8_contract()

# Positional role of the broadcast weight input.
_GAMMA_INPUT = 1

_DEFAULT_EPSILON = 1e-5
@dataclass(frozen=True)
class AscendCRmsNormDynamicMxfp8RowsSpec(RowTilingSpec):
    """Row-window scheduling whose packed args are
    RmsNormDynamicMxfp8TilingData (vendor-tiling passthrough)."""

    key = "ascendc_rms_norm_dynamic_mxfp8.rows"
    policy_version = "v1"
    contract = ASCENDC_RMS_NORM_DYNAMIC_MXFP8_V1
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
        attrs = {"epsilon": float(problem.semantic_attrs.get(
            "epsilon", _DEFAULT_EPSILON))}
        ctx = make_ctx("rms_norm_dynamic_mxfp8", list(problem.inputs), list(problem.outputs), attrs=attrs)
        ext = load_op_tiling_ext("rms_norm_dynamic_mxfp8")
        td, _ = ext.rms_norm_dynamic_mxfp8_tiling(ctx)
        return RuntimeTiling(
            args={
                "row": int(td.row),
                "col": int(td.col),
                "TILE_ROWS": int(td.rowTile),
                "colTile": int(td.colTile),
                "epsilon": _f32_bits(td.epsilon),
                "reciprocal": _f32_bits(td.reciprocal),
            },
            tilecnt=cdiv(int(td.row), int(td.rowTile)),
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
        """rowTile rows per tile (vendor rowTile=1) for the token-axis
        tensors (x, y, scale); gamma broadcasts, so whole there."""
        if role == "input" and index == _GAMMA_INPUT:
            return TileFootprint.whole(tensor)
        rows = int(resolved.runtime.args["TILE_ROWS"])
        shape = tuple(int(x) for x in tensor.shape)
        return TileFootprint(
            (int(tile_id) * rows,) + (0,) * (len(shape) - 1),
            (rows,) + shape[1:],
        )


ASCENDC_RMS_NORM_DYNAMIC_MXFP8_ROWS = AscendCRmsNormDynamicMxfp8RowsSpec()
TILING_SPECS = (ASCENDC_RMS_NORM_DYNAMIC_MXFP8_ROWS,)

