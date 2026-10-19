# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route dynamic_quant_v2 (bitcode entry).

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
from ._contracts import ascendc_dynamic_quant_v2_contract, _f32_bits
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_DYNAMIC_QUANT_V2_V1 = ascendc_dynamic_quant_v2_contract()

@dataclass(frozen=True)
class AscendCDynamicQuantV2RowsSpec(RowTilingSpec):
    """Row-window scheduling whose packed args are
    DynamicQuantV2TilingData (vendor-tiling passthrough)."""

    key = "ascendc_dynamic_quant_v2.rows"
    policy_version = "v1"
    contract = ASCENDC_DYNAMIC_QUANT_V2_V1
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
        attrs = {"is_symmetrical": int(problem.semantic_attrs.get(
            "is_symmetrical", 0))}
        ctx = make_ctx("dynamic_quant_v2", list(problem.inputs), list(problem.outputs), attrs=attrs)
        ext = load_op_tiling_ext("dynamic_quant_v2")
        td, _ = ext.dynamic_quant_v2_tiling(ctx)
        return RuntimeTiling(
            args={
                "coreNum": int(td.coreNum),
                "rowLen": int(td.rowLen),
                "headCoreNum": int(td.headCoreNum),
                "TILE_ROWS": int(td.rowPerHeadCore),
                "rowPerTailCore": int(td.rowPerTailCore),
                "multiRowNumHeadCore": int(td.multiRowNumHeadCore),
                "multiRowNumTailCore": int(td.multiRowNumTailCore),
                "totalRows": int(td.totalRows),
                "ubSize": int(td.ubSize),
                "isSymmetrical": int(td.isSymmetrical),
                "dtypeMax": _f32_bits(td.dtypeMax),
                "dtypeMin": _f32_bits(td.dtypeMin),
            },
            tilecnt=int(td.coreNum),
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
        """Vendor head/tail core window :
        core t < headCoreNum covers [t*Rh, +Rh) rows, the rest
        [headCoreNum*Rh + k*Rt, +Rt) with Rh = rowPerHeadCore,
        Rt = rowPerTailCore; x/y/scale/offset share the row window."""
        del role, index
        args = resolved.runtime.args
        shape = tuple(int(x) for x in tensor.shape)
        if not shape or shape[0] != int(args["totalRows"]):
            return None
        head = int(args["headCoreNum"])
        rh = int(args["TILE_ROWS"])
        rt = int(args["rowPerTailCore"])
        t = int(tile_id)
        if t < head:
            start, rows = t * rh, rh
        else:
            start, rows = head * rh + (t - head) * rt, rt
        return TileFootprint(
            (start,) + (0,) * (len(shape) - 1),
            (rows,) + shape[1:],
        )


ASCENDC_DYNAMIC_QUANT_V2_ROWS = AscendCDynamicQuantV2RowsSpec()
TILING_SPECS = (ASCENDC_DYNAMIC_QUANT_V2_ROWS,)

