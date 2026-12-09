# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route rms_norm.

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
from ._contracts import ascendc_rms_norm_contract, _f32_bits
from ._ext_loader import load_op_tiling_ext, make_ctx
from ._footprints import flat_window

ASCENDC_RMS_NORM_V1 = ascendc_rms_norm_contract()

# Positional role of the broadcast weight input.
_GAMMA_INPUT = 1

_DEFAULT_EPSILON = 1e-5
@dataclass(frozen=True)
class AscendCRmsNormRowsSpec(RowTilingSpec):
    """Row-window scheduling whose packed args are
    RmsNormForwardTilingData (vendor-tiling passthrough)."""

    key = "ascendc_rms_norm.rows"
    policy_version = "v3"
    contract = ASCENDC_RMS_NORM_V1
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
        for key in ("head_dim", "num_heads", "stride", "offset"):
            if key in problem.semantic_attrs:
                attrs[key] = int(problem.semantic_attrs[key])
        ctx = make_ctx("rms_norm", list(problem.inputs), list(problem.outputs), attrs=attrs)
        ext = load_op_tiling_ext("rms_norm")
        td, _ = ext.rms_norm_tiling(ctx)
        return RuntimeTiling(
            args={
                "numRow": int(td.numRow),
                "numCol": int(td.numCol),
                "stride": int(td.stride),
                "batchSize": int(td.batchSize),
                "TILE_ROWS": int(td.blockFactor),
                "rowFactor": int(td.rowFactor),
                "ubFactor": int(td.ubFactor),
                "epsilon": _f32_bits(td.epsilon),
                "avgFactor": _f32_bits(td.avgFactor),
                "tilingkey": int(td.tilingkey),
                "offset": int(td.offset),
                "tileSize": int(td.tileSize),
            },
            tilecnt=cdiv(int(td.numRow), int(td.blockFactor)),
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
        """Map the kernel's head rows and input stride to tensor elements."""
        if role == "input" and index == _GAMMA_INPUT:
            return TileFootprint.whole(tensor)
        if not tensor.is_contiguous():
            return None
        args = resolved.runtime.args
        rows, cols = int(args["TILE_ROWS"]), int(args["numCol"])
        tile = int(tile_id)
        count = min(rows, max(0, int(args["numRow"]) - tile * rows))
        if role == "output" and index == 0:
            # y packs the normalized heads, even when x is packed QKV.
            return flat_window(tensor.shape, tile * rows * cols,
                               (tile * rows + count) * cols)
        if role != "input" or index != 0:
            return None
        stride, offset = int(args["stride"]), int(args["offset"])
        if int(args["tilingkey"]) % 10 == 1:
            # KernelRmsNormSplitD: xBase=offset+tileId*stride,
            # followed by row_work rows spaced by stride.
            # The device entry advances one stride per tile even though the
            # tiling payload may advertise a larger blockFactor. Such a
            # multi-row footprint cannot be represented soundly as one
            # contiguous interval; fall back to conservative dependencies.
            if rows != 1 or count != 1:
                return None
            start = offset + tile * stride
            stop = start + cols if count else start
        else:
            # KernelRmsNorm: tileSize tokens, blockFactor/tileSize heads
            # per token. Head rows are contiguous; tokens use input stride.
            tokens = int(args["tileSize"])
            if tokens <= 0 or rows % tokens:
                return None
            heads = rows // tokens
            if not heads or count % heads:
                return None
            start = offset + tile * stride * tokens
            stop = start + (count // heads - 1) * stride + heads * cols if count else start
        return flat_window(tensor.shape, start, stop)


ASCENDC_RMS_NORM_ROWS = AscendCRmsNormRowsSpec()
TILING_SPECS = (ASCENDC_RMS_NORM_ROWS,)

