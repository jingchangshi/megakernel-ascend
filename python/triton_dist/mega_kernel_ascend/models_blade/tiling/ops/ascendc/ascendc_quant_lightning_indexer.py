# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route quant_lightning_indexer (bitcode entry).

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
from ._contracts import ascendc_quant_lightning_indexer_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

V1 = ascendc_quant_lightning_indexer_contract()


@dataclass(frozen=True)
class QuantLightningIndexerSpec(RowTilingSpec):
    """Row/whole-tensor scheduling for quant_lightning_indexer."""

    key = "ascendc_quant_lightning_indexer.rows"
    policy_version = "v1"
    contract = V1
    engine = "aic"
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
        attrs = dict(problem.semantic_attrs or {})
        ctx = make_ctx("quant_lightning_indexer",
                       list(problem.inputs), list(problem.outputs),
                       attrs=attrs)
        ext = load_op_tiling_ext("quant_lightning_indexer")
        td, tiles = ext.quant_lightning_indexer_tiling(ctx)
        return RuntimeTiling(
            args={
                "bSize": int(td.bSize),
                "tSize": int(td.tSize),
                "n2Size": int(td.n2Size),
                "gSize": int(td.gSize),
                "s1Size": int(td.s1Size),
                "s2Size": int(td.s2Size),
                "sparseCount": int(td.sparseCount),
                "keyStride0": int(td.keyStride0),
                "keyDequantScaleStride0": int(td.keyDequantScaleStride0),
                "usedCoreNum": int(td.usedCoreNum),
                "blockSize": int(td.blockSize),
                "maxBlockNumPerBatch": int(td.maxBlockNumPerBatch),
                "sparseMode": int(td.sparseMode),
                "queryLayout": int(td.queryLayout),
                "keyLayout": int(td.keyLayout),
                "mkTileMode": int(td.mkTileMode),
                "s1BaseSize": int(td.s1BaseSize),
                "s2BaseSize": int(td.s2BaseSize),
                "mBaseSize": int(td.mBaseSize),
                "totalTileNum": int(td.totalTileNum),
                "actualSeqQNum": int(td.actualSeqQNum),
                "actualSeqKNum": int(td.actualSeqKNum),
                "actualSeqQIsPrefix": int(td.actualSeqQIsPrefix),
                "actualSeqKIsPrefix": int(td.actualSeqKIsPrefix),
                # The two uint32[4096] arrays pack as zero padding (the
                # device reads the ios seq-length tensors instead).
                "reserved0": 0, "reserved1": 0, "reserved2": 0, "reserved3": 0,
                "queryDtype": int(td.queryDtype),
                "keyDtype": int(td.keyDtype),
                "weightsDtype": int(td.weightsDtype),
                "queryScaleDtype": int(td.queryScaleDtype),
                "keyScaleDtype": int(td.keyScaleDtype),
                "outputDtype": int(td.outputDtype),
            },
            tilecnt=int(td.totalTileNum),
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
        """Matmul tiles read whole operands (swizzled); conservative."""
        del resolved, tile_id, role, index
        return TileFootprint.whole(tensor)


ROWS = QuantLightningIndexerSpec()
TILING_SPECS = (ROWS,)
