# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route kv_quant_sparse_flash_attention.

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
from ._contracts import ascendc_kv_quant_sparse_flash_attention_contract, _f32_bits
from ._ext_loader import load_op_tiling_ext, make_ctx

V1 = ascendc_kv_quant_sparse_flash_attention_contract()


@dataclass(frozen=True)
class KvQuantSparseFlashAttentionSpec(RowTilingSpec):
    """Row/whole-tensor scheduling for kv_quant_sparse_flash_attention."""

    key = "ascendc_kv_quant_sparse_flash_attention.rows"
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
        ctx = make_ctx("kv_quant_sparse_flash_attention",
                       list(problem.inputs), list(problem.outputs),
                       attrs=attrs)
        ext = load_op_tiling_ext("kv_quant_sparse_flash_attention")
        td, tiles = ext.kv_quant_sparse_flash_attention_tiling(ctx)
        return RuntimeTiling(
            args={
                "batchSize": int(td.batchSize),
                "seqSize": int(td.seqSize),
                "qSeqSize": int(td.qSeqSize),
                "blockSize": int(td.blockSize),
                "maxBlockNumPerBatch": int(td.maxBlockNumPerBatch),
                "actualLenDimsQ": int(td.actualLenDimsQ),
                "actualLenDimsKV": int(td.actualLenDimsKV),
                "scaleValue": _f32_bits(td.scaleValue),
                "nNumOfQInOneGroup": int(td.nNumOfQInOneGroup),
                "outputLayout": int(td.outputLayout),
                "sparseMode": int(td.sparseMode),
                "sparseBlockSize": int(td.sparseBlockSize),
                "sparseBlockCount": int(td.sparseBlockCount),
                "dSizeVInput": int(td.dSizeVInput),
                "isActualLenDimsNull": int(td.isActualLenDimsNull),
                "isActualLenDimsKVNull": int(td.isActualLenDimsKVNull),
                "s2": int(td.s2),
                "accumOutSize": int(td.accumOutSize),
                "logSumExpSize": int(td.logSumExpSize),
                "usedCoreNum": int(td.usedCoreNum),
                "mmResUbSize": int(td.mmResUbSize),
                "bmm2ResUbSize": int(td.bmm2ResUbSize),
                "mBaseSize": int(td.mBaseSize),
                "s2BaseSize": int(td.s2BaseSize),
                "queryDtype": int(td.queryDtype),
                "keyDtype": int(td.keyDtype),
                "outputDtype": int(td.outputDtype),
                "queryLayout": int(td.queryLayout),
                "keyLayout": int(td.keyLayout),
                "originalHeadNum": int(td.originalHeadNum),
                "headsPerTile": int(td.headsPerTile),
                "headTilesPerBatch": int(td.headTilesPerBatch),
                "totalTileNum": int(td.totalTileNum),
                "mkBatchSize": int(td.mkBatchSize),
                "mkDecodeOnly": int(td.mkDecodeOnly),
                "originalQSeqSize": int(td.originalQSeqSize),
                "reserved1": int(td.reserved1),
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
        """BuildDecodeTileParams fixes query/token/head and batch metadata.

        Paged KV addresses depend on runtime block tables, so the KV pool
        stays whole. Worker-owned scratch and the reserved value input
        retain conservative dependencies as in the Golden ABI.
        """
        a = resolved.runtime.args
        if not int(a["mkDecodeOnly"]) or int(a["qSeqSize"]) != 1:
            return None
        query, head_tile = divmod(int(tile_id), int(a["headTilesPerBatch"]))
        batch, token = divmod(query, int(a["originalQSeqSize"]))
        head, nh = head_tile * int(a["headsPerTile"]), int(a["headsPerTile"])
        shape = tuple(int(v) for v in tensor.shape)
        if role == "output":
            if index == 0 and len(shape) == 4:
                return TileFootprint((batch, token, head, 0), (1, 1, nh, shape[3]))
            # Workspace follows the physical AIC, not logical tile_id.
            return TileFootprint.whole(tensor)
        if role == "input":
            if index == 0 and len(shape) == 4:
                return TileFootprint((batch, token, head, 0), (1, 1, nh, shape[3]))
            if index == 3 and len(shape) == 4:
                return TileFootprint((batch, token, 0, 0), (1, 1) + shape[2:])
            if index == 1 and int(a["keyLayout"]) == 0 and len(shape) == 4:
                return TileFootprint((batch, 0, 0, 0), (1,) + shape[1:])
            if index == 4 and len(shape) == 2 and int(a["keyLayout"]) == 2:
                return TileFootprint((batch, 0), (1, shape[1]))
            if index in (5, 6) and shape == (int(a["mkBatchSize"]),):
                return TileFootprint((batch,), (1,))
        return TileFootprint.whole(tensor)


ROWS = KvQuantSparseFlashAttentionSpec()
TILING_SPECS = (ROWS,)
