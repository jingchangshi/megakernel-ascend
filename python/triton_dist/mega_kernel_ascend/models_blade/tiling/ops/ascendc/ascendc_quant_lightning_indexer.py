# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route quant_lightning_indexer.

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
        """Decode InitTileRange's batch/S1 block, preserving tail cleanup.

        The kernel may clear ALL invalid S1 rows in this batch when runtime
        query lengths shrink. Its output footprint must therefore include
        the entire batch, not just the current s1BaseSize block.
        """
        a = resolved.runtime.args
        if int(a["mkTileMode"]) != 0 or int(a["n2Size"]) != 1:
            return None
        batch, si = divmod(int(tile_id), cdiv(int(a["s1Size"]), int(a["s1BaseSize"])))
        token = si * int(a["s1BaseSize"])
        rows = min(int(a["s1BaseSize"]), int(a["s1Size"]) - token)
        shape = tuple(int(v) for v in tensor.shape)
        if role == "output":
            if index == 0 and len(shape) == 4:
                return TileFootprint((batch, 0, 0, 0), (1,) + shape[1:])
            # Workspace follows the physical AIC, not logical tile_id.
            return TileFootprint.whole(tensor)
        if role == "input":
            if index in (0, 2, 3) and int(a["queryLayout"]) == 0 and len(shape) >= 2 and shape[:2] == (int(a["bSize"]), int(a["s1Size"])):
                return TileFootprint((batch, token) + (0,) * (len(shape) - 2),
                                     (1, rows) + shape[2:])
            if index in (1, 4) and int(a["keyLayout"]) == 0 and shape and shape[0] == int(a["bSize"]):
                return TileFootprint((batch,) + (0,) * (len(shape) - 1), (1,) + shape[1:])
            if index in (5, 6) and shape == (int(a["bSize"]),):
                return TileFootprint((batch,), (1,))
            if index == 7 and len(shape) == 2 and shape[0] == int(a["bSize"]):
                return TileFootprint((batch, 0), (1, shape[1]))
        return TileFootprint.whole(tensor)


ROWS = QuantLightningIndexerSpec()
TILING_SPECS = (ROWS,)
