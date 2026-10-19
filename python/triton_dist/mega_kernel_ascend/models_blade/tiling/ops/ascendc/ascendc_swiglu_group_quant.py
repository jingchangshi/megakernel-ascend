# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route swiglu_group_quant (bitcode entry).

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
from ._contracts import ascendc_swiglu_group_quant_contract, _f32_bits
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_SWIGLU_GROUP_QUANT_V1 = ascendc_swiglu_group_quant_contract()

_DEFAULT_EXPERT_TILE_COUNT = 32
@dataclass(frozen=True)
class AscendCSwigluGroupQuantRowsSpec(RowTilingSpec):
    """Expert-lane scheduling (one tile per expert stripe) whose
    packed args are SwigluGroupQuantTilingData."""

    key = "ascendc_swiglu_group_quant.rows"
    policy_version = "v1"
    contract = ASCENDC_SWIGLU_GROUP_QUANT_V1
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
        attrs = {
            "expert_tile_count": int(problem.semantic_attrs.get(
                "expert_tile_count", _DEFAULT_EXPERT_TILE_COUNT)),
            "quantMode": int(problem.semantic_attrs.get("quantMode", 1)),
        }
        ctx = make_ctx("swiglu_group_quant", list(problem.inputs), list(problem.outputs), attrs=attrs)
        ext = load_op_tiling_ext("swiglu_group_quant")
        td, _ = ext.swiglu_group_quant_tiling(ctx)
        return RuntimeTiling(
            args={
                "bs": int(td.bs),
                "d": int(td.d),
                "splitD": int(td.splitD),
                "scaleCol": int(td.scaleCol),
                "rowOfFormerBlock": int(td.rowOfFormerBlock),
                "rowOfTailBlock": int(td.rowOfTailBlock),
                "rowLoopOfFormerBlock": int(td.rowLoopOfFormerBlock),
                "rowLoopOfTailBlock": int(td.rowLoopOfTailBlock),
                "rowFactor": int(td.rowFactor),
                "tailRowFactorOfFormerBlock": int(td.tailRowFactorOfFormerBlock),
                "tailRowFactorOfTailBlock": int(td.tailRowFactorOfTailBlock),
                "dLoop": int(td.dLoop),
                "dFactor": int(td.dFactor),
                "tailDFactor": int(td.tailDFactor),
                "roundScale": int(td.roundScale),
                "outputOrigin": int(td.outputOrigin),
                "clampLimit": _f32_bits(td.clampLimit),
                "hasClampLimit": int(td.hasClampLimit),
                "g": int(td.g),
                "ubSize": int(td.ubSize),
                "gLoop": int(td.gLoop),
                "gFactor": int(td.gFactor),
                "tailGFactor": int(td.tailGFactor),
                "coreNum": int(td.coreNum),
                "expertTileCount": int(td.expertTileCount),
            },
            tilecnt=int(td.expertTileCount),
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
        """Expert lanes cover the full row extent."""
        del role, index
        del resolved, tile_id
        return TileFootprint.whole(tensor)


ASCENDC_SWIGLU_GROUP_QUANT_ROWS = AscendCSwigluGroupQuantRowsSpec()
TILING_SPECS = (ASCENDC_SWIGLU_GROUP_QUANT_ROWS,)

