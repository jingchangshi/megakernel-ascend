# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Contracts for AscendC extern-op tiling (device-ABI-coupled packing).

Every PackedLayout below is byte-exact against the vendor tiling struct
(verified with offsetof probes against 3rdparty/ascendc-ops headers):
field order, integer widths (i32 default, ":i64", ":u16", ":u8"), and
inter-field padding (":padN") all mirror the C layout.  Float members are
int32 entries carrying the IEEE-754 bit pattern (see _f32_bits).

"TILE_ROWS" marks the row-window field the scheduling layer pins; when the
vendor struct has no such member (the window is derived on device), the
contract still exposes TILE_ROWS as a geometry field but does NOT pack it.
"""
from __future__ import annotations

import struct

from ...types import PackedLayout, TilingContract


def _f32_bits(value: float) -> int:
    """IEEE-754 bit pattern of a float32, as a signed int32."""
    return struct.unpack("<i", struct.pack("<f", float(value)))[0]


def inject_aiv_lane_attr(
    attrs: dict[str, int],
    problem,
    *,
    attr_name: str = "lane_count",
) -> dict[str, int]:
    """Populate `attr_name` from semantic_attrs or hardware AIV launch width."""
    sem = problem.semantic_attrs or {}
    if attr_name in sem:
        attrs[attr_name] = int(sem[attr_name])
    elif attr_name not in attrs and problem.hardware is not None:
        aiv_count = getattr(problem.hardware, "aiv_count", None)
        if aiv_count is not None and int(aiv_count) > 0:
            attrs[attr_name] = int(aiv_count)
    return attrs


def ascendc_add_contract() -> TilingContract:
    """AscendC add_impl runtime ABI: AddOpTilingData, field-exact.

    Field order MUST match the device struct (the real blade
    tiling/ops/add_tiling.h): numRow, numCol, blockRows, x2Broadcast,
    dtypeKey
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("M", "N", "TILE_ROWS", "x2Broadcast", "dtypeKey"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_add_rms_norm_contract() -> TilingContract:
    """AscendC add_rms_norm_impl runtime ABI: AddRmsNormForwardTilingData."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("M", "N", "TILE_ROWS", "rowFactor", "ubFactor",
                    "epsilon", "avgFactor", "tilingkey"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_abs_contract() -> TilingContract:
    """abs_impl ABI: mk::operators::AbsTilingData (5 x uint32, 20 B)."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("totalRows", "rowSize", "TILE_ROWS", "dtypeSize",
                    "dtypeKey"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_rms_norm_contract() -> TilingContract:
    """rms_norm_forward_impl ABI: Mega::RmsNormForwardTilingData (48 B)."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("numRow", "numCol", "stride", "batchSize", "TILE_ROWS",
                    "rowFactor", "ubFactor", "epsilon", "avgFactor",
                    "tilingkey", "offset", "tileSize"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_gather_v2_contract() -> TilingContract:
    """gather_v2_impl ABI: TileOps::GatherV2TilingData (136 B, padded)."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("needCoreNum", ":pad4",
                    "batchSize:i64", "outerSize:i64", "gatherDimSize:i64",
                    "gatherSize:i64", "innerSize:i64", "xSize:i64",
                    "indicesSize:i64", "ySize:i64",
                    "negativeIndexSupport:u8", ":pad7",
                    "TILE_ROWS:i64", "lastCoreElements:i64", "maxElement:i64",
                    "indiceUbSize:i64", "dtypeSize:i64",
                    "supportOutOfBoundIndex:i64", "indicesDtypeSize:i64"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_layer_norm_v4_a5_contract() -> TilingContract:
    """tiled_layer_norm_v4_a5_impl ABI: LayerNormV4A5TilingData (56 B,
    pack(1) -- the vendor static_assert pins the size).

    The per-tile row window is aBlockFactor (device dispatch:
    blockNum = ceil(a / aBlockFactor), tId >= blockNum returns), so
    TILE_ROWS is a geometry field but not a packed member.
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("a:i64", "aBlockFactor:i64", "aUbFactor",
                    "aUbFactorAlignB32", "r", "rAlign",
                    "formerBlockUbLoops", "tailBlockUbLoops",
                    "powerOfTwoForR", "epsilon",
                    "nullptrGamma:u8", "nullptrBeta:u8", "reserved:u16",
                    "tilingKey"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_dynamic_quant_v2_contract() -> TilingContract:
    """tiled_dynamic_quant_v2_impl ABI: DynamicQuantV2TilingData (48 B)."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("coreNum", "rowLen", "headCoreNum", "TILE_ROWS",
                    "rowPerTailCore", "multiRowNumHeadCore",
                    "multiRowNumTailCore", "totalRows", "ubSize",
                    "isSymmetrical", "dtypeMax", "dtypeMin"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_scatter_update_contract() -> TilingContract:
    """scatter_update_impl ABI: ScatterUpdateTilingData (36 B)."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("totalRows", "rowSize", "updateRows", "indicesDim",
                    "dtypeSize", "dtypeKey", "TILE_ROWS", "numCores",
                    "isFp8"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_swiglu_forward_2d_contract() -> TilingContract:
    """swiglu_forward_impl ABI: SwiGluForwardTilingData (28 B, u16 tail).

    TILE_ROWS is the vendor's rowLenPerTile. The 2D registration assigns
    one row per tile; dispatch, the kernel row offset, and footprints
    must all use that same split.
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("rowLen", "colLen", "TILE_ROWS", "colLenPerTile",
                    "tileNumPerLine", "basicRowLen:u16", "basicColLen:u16",
                    "dataType:u16", ":pad2"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_indexer_rope_contract() -> TilingContract:
    """indexer_rope_impl ABI: IndexerRopeTilingData (8 x uint64, 64 B).

    One tile per token (rowTile is implicit 1): TILE_ROWS is a derived
    geometry field, not a packed member.
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("numTokens:i64", "numQHeads:i64", "numKHeads:i64",
                    "headDim:i64", "ropeDim:i64", "queryStride:i64",
                    "keyStride:i64", "cacheStride:i64"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_dynamic_mx_quant_contract() -> TilingContract:
    """tiled_dynamic_mx_quant_impl ABI: DynamicMxQuantTilingData (136 B)."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("totalTiles:i64", "tilingKey:i64", "ubSize:i64",
                    "roundMode:i64", "blockSize:i64", "totalCoreNum:i64",
                    "usedCoreNum:i64", "rowTileNum:i64", "colTileNum:i64",
                    "rowNum:i64", "colNum:i64", "colNormalBlockNum:i64",
                    "colTailLen:i64", "TILE_ROWS:i64", "rowTailLen:i64",
                    "maxUbBlockNum:i64", "dstTypeMax", "invDstTypeMax"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_swiglu_group_quant_contract() -> TilingContract:
    """swiglu_group_quant_impl ABI: SwigluGroupQuantTilingData (200 B).

    Tiles are expert lanes each covering the full row extent: TILE_ROWS is
    the geometry field (pinned to bs) but not a packed member; rowFactor is
    an inner loop factor, not the row window.
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("bs:i64", "d:i64", "splitD:i64", "scaleCol:i64",
                    "rowOfFormerBlock:i64", "rowOfTailBlock:i64",
                    "rowLoopOfFormerBlock:i64", "rowLoopOfTailBlock:i64",
                    "rowFactor:i64", "tailRowFactorOfFormerBlock:i64",
                    "tailRowFactorOfTailBlock:i64", "dLoop:i64",
                    "dFactor:i64", "tailDFactor:i64", "roundScale:i64",
                    "outputOrigin:i64", "clampLimit", ":pad4",
                    "hasClampLimit:i64",
                    "g:i64", "ubSize:i64", "gLoop:i64", "gFactor:i64",
                    "tailGFactor:i64", "coreNum:i64", "expertTileCount:i64"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_moe_gating_topk_contract() -> TilingContract:
    """moe_gating_topk_impl ABI: MoeGatingTopKRegbaseTilingData (144 B)."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("needCoreNum:i64", "rowCount:i64", "TILE_ROWS:i64",
                    "lastCoreRowCount:i64", "expertCount:i64", "addBias:i64",
                    "k:i64", "kGroup:i64", "groupCount:i64",
                    "perGroupExpertCount:i64", "perGroupExpertCountAlign:i64",
                    "groupSelectMode:i64", "renorm:i64", "normType:i64",
                    "outFlag:i64", "vmsCount:i64", "routedScalingFactor",
                    "eps", "hashFlag:u8", ":pad7"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_moe_sort_expertidx_and_token_count_contract() -> TilingContract:
    """moe_sort_expertidx_and_token_count_impl ABI.

    MoeSortExpertIdxAndTokenCountTilingData: 51 x int64, pack(1), 408 B.
    The nine leading pointer placeholders are never set (the kernel reads
    GM addresses from ios) and pack as zeros.
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("x:i64", "rowIdx:i64", "expertIdx:i64", "expandedX:i64",
                    "expandedRowIdx:i64", "expandedExpertIdx:i64",
                    "workspace:i64", "assist:i64", "expertTokensCount:i64",
                    "coreNum:i64", "n:i64", "cols:i64", "k:i64",
                    "expertEnd:i64", "expertStart:i64", "actualExpertNum:i64",
                    "expertNum:i64", "expertTokensNumType:i64",
                    "expertTokensNumFlag:i64", "dropPadMode:i64",
                    "rowIdxType:i64", "quantMode:i64", "isInputScale:i64",
                    "isInputOffset:i64", "gatherFirstFullload:i64",
                    "TILE_ROWS:i64", "expertCapacity:i64",
                    "vbs_needCoreNum:i64", "vbs_perCoreElements:i64",
                    "vbs_perCoreLoops:i64", "vbs_perCorePerLoopElements:i64",
                    "vbs_perCoreLastLoopElements:i64",
                    "vbs_lastCoreElements:i64", "vbs_lastCoreLoops:i64",
                    "vbs_lastCorePerLoopElements:i64",
                    "vbs_lastCoreLastLoopElements:i64",
                    "vbs_oneLoopMaxElements:i64",
                    "vms_needCoreNum:i64",
                    "sortOut_oneLoopMaxElements:i64",
                    "etc_needCoreNum:i64", "etc_perCoreElements:i64",
                    "etc_lastCoreElements:i64", "etc_perCoreLoops:i64",
                    "etc_perCorePerLoopElements:i64",
                    "etc_perCoreLastLoopElements:i64",
                    "etc_lastCoreLoops:i64", "etc_lastCorePerLoopElements:i64",
                    "etc_lastCoreLastLoopElements:i64", "tilingkey:i64",
                    "enableMoeSortHistogram:i64", "enableMoeSortVecCumsum:i64"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_moe_init_routing_v3_contract() -> TilingContract:
    """moe_init_routing_v3_impl ABI.

    MoeInitRoutingV3TilingData: 43 x int64, pack(1), 344 B.  Row window is
    derived (gor_perCoreIndicesElements); TILE_ROWS is geometry-only.
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("x:i64", "rowIdx:i64", "expertIdx:i64", "expandedX:i64",
                    "expandedRowIdx:i64", "expandedExpertIdx:i64",
                    "workspace:i64", "assist:i64", "expertTokensCount:i64",
                    "coreNum:i64", "n:i64", "cols:i64", "k:i64",
                    "expertEnd:i64", "expertStart:i64", "actualExpertNum:i64",
                    "expertNum:i64", "expertTokensNumType:i64",
                    "expertTokensNumFlag:i64", "dropPadMode:i64",
                    "rowIdxType:i64", "quantMode:i64", "isInputScale:i64",
                    "isInputOffset:i64", "gatherFirstFullload:i64",
                    "activeNum:i64", "expertCapacity:i64",
                    "gor_needCoreNum:i64", "gor_perCoreIndicesElements:i64",
                    "gor_lastCoreIndicesElements:i64",
                    "gor_perCoreIndicesLoops:i64",
                    "gor_perCorePerLoopIndicesElements:i64",
                    "gor_perCoreLastLoopIndicesElements:i64",
                    "gor_lastCoreIndicesLoops:i64",
                    "gor_lastCorePerLoopIndicesElements:i64",
                    "gor_lastCoreLastLoopIndicesElements:i64",
                    "gor_colsLoops:i64", "gor_perLoopCols:i64",
                    "gor_lastLoopCols:i64", "gor_activeNum:i64",
                    "gor_xCopyInQueueBufferNum:i64",
                    "gor_useCompactGatherOutDropPad:i64", "tilingkey:i64"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_moe_dispatch_contract() -> TilingContract:
    """moe_dispatch_impl ABI.

    MoeDispatchTilingData: 8 x uint32 + uint64, 40 B (32 is already
    8-aligned, no pad before stageScaleOffset).
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("rank", "rankSize", "globalExpertNum", "localExpertNum",
                    "sendRows", "recvCapacityRows", "hiddenSize",
                    "scaleGroupsPerRow", "stageScaleOffset:i64"),
        ),
    )


def ascendc_moe_combine_contract() -> TilingContract:
    """moe_combine_impl ABI.

    MoeCombineTilingData: 7 x uint32, 28 B (4-byte alignment, no tail pad).
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("rank", "rankSize", "globalExpertNum", "localExpertNum",
                    "sendRows", "recvCapacityRows", "hiddenSize"),
        ),
    )


def ascendc_moe_metadata_exchange_contract() -> TilingContract:
    """moe_metadata_exchange_impl ABI.

    MoeMetadataExchangeTilingData: 3 x uint32, 12 B.
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("rank", "rankSize", "globalExpertNum"),
        ),
    )


def ascendc_rms_norm_dynamic_mxfp8_contract() -> TilingContract:
    """rms_norm_dynamic_mxfp8_impl ABI (24 B)."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("row", "col", "TILE_ROWS", "colTile", "epsilon",
                    "reciprocal"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_rms_norm_rope_scatter_contract() -> TilingContract:
    """rms_norm_rope_scatter_impl ABI (24 B).

    Two tiles per row (even = rms-norm+quant+scatter, odd = rope+scatter).
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("row", "rmsNormHeadSize", "ropeHeadSize", "TILE_ROWS",
                    "epsilon", "reciprocal"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_moe_finalize_routing_v2_contract() -> TilingContract:
    """moe_finalize_routing_v2_impl ABI.

    MoeFinalizeRoutingV2TilingData: 29 x int64, 232 B.
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("totalCoreNum:i64", "usedCoreNum:i64", "skip2IsNull:i64",
                    "biasRowNum:i64", "totalRowNum:i64", "H:i64",
                    "normalH:i64", "unnormalH:i64", "hSliceNum:i64",
                    "normalK:i64", "unnormalK:i64", "kSliceNum:i64", "K:i64",
                    "TILE_ROWS:i64", "normalCoreLoopNum:i64",
                    "normalCoreHandleNumPerLoop:i64",
                    "normalCoreHandleNumTailLoop:i64",
                    "tailCoreHandleNum:i64", "tailCoreLoopNum:i64",
                    "tailCoreHandleNumPerLoop:i64",
                    "tailCoreHandleNumTailLoop:i64", "tilingKey:i64",
                    "skip1IsNull:i64", "dropPadMode:i64", "scalesIsNull:i64",
                    "workSpaceSize:i64", "nHParallelMode:i64",
                    "scalesDataType:i64", "roundRoutedBeforeSkip:i64"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


# ---- GLM5.2 cube/mix ops: matmul family (cube) + fused/attention (mix) -------


def ascendc_matmul_mxfp8_contract() -> TilingContract:
    """matmul_mxfp8_impl ABI: MatmulQuantOpArgs (6 x uint64, 48 B)."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("M:i64", "N:i64", "K:i64", "TM:i64", "TN:i64", "baseN:i64")),
        tile_geometry_fields=frozenset({"TILE_ROWS"}))


def ascendc_matmulA5_fp8_contract() -> TilingContract:
    """tiled_matmulA5_fp8_impl ABI: MatmulOpArgs (6 x uint64, 48 B)."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("M:i64", "N:i64", "K:i64", "batchCount:i64", "TM:i64", "TN:i64")),
        tile_geometry_fields=frozenset({"TILE_ROWS"}))


def ascendc_matmulA5_contract() -> TilingContract:
    """tiled_matmulA5 / columnmajor / f32_bf16 ABI: MatmulOpArgs (40 B)."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("M:i64", "N:i64", "K:i64", "TM:i64", "TN:i64")),
        tile_geometry_fields=frozenset({"TILE_ROWS"}))


def ascendc_matmul_transpose_contract() -> TilingContract:
    """tiled_matmul_transpose_impl ABI (4 x uint64, 32 B)."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("M:i64", "N:i64", "K:i64", "numBatchs:i64")),
        tile_geometry_fields=frozenset({"TILE_ROWS"}))


def ascendc_grouped_matmul_w4a8_contract() -> TilingContract:
    """tiled_grouped_matmul_{gateup,down}_w4a8 ABI: GroupedMatmulOpArgs."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("M:i64", "N:i64", "K:i64", "numGroups:i64",
                    "expertTileCount:i64")),
        tile_geometry_fields=frozenset({"TILE_ROWS"}))


def ascendc_grouped_matmul_w4a8_n_tiles_contract() -> TilingContract:
    """tiled_grouped_matmul_down_w4a8_n_tiles ABI: GroupedMatmulNTilesOpArgs (7 x u64, 56 B)."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("M:i64", "N:i64", "K:i64", "numGroups:i64",
                    "dispatchWorkers:i64", "blockN:i64", "numPartitions:i64")),
        tile_geometry_fields=frozenset({"TILE_ROWS"}))


def ascendc_grouped_matmul_gateup_swiglu_w4a8_contract() -> TilingContract:
    """tiled_grouped_matmul_w4a8_swiglu ABI: GroupedMatmulSwigluOpArgs
    (40 B matmul head + the 200 B swiglu tail at offset 40)."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("M:i64", "N:i64", "K:i64", "numGroups:i64",
                    "matmul_expertTileCount:i64",
                    "bs:i64", "d:i64", "splitD:i64", "scaleCol:i64",
                    "rowOfFormerBlock:i64", "rowOfTailBlock:i64",
                    "rowLoopOfFormerBlock:i64", "rowLoopOfTailBlock:i64",
                    "rowFactor:i64", "tailRowFactorOfFormerBlock:i64",
                    "tailRowFactorOfTailBlock:i64", "dLoop:i64",
                    "dFactor:i64", "tailDFactor:i64", "roundScale:i64",
                    "outputOrigin:i64", "clampLimit", ":pad4",
                    "hasClampLimit:i64", "g:i64", "ubSize:i64", "gLoop:i64",
                    "gFactor:i64", "tailGFactor:i64", "coreNum:i64",
                    "expertTileCount:i64")),
        tile_geometry_fields=frozenset({"TILE_ROWS"}))


def ascendc_grouped_matmul_gateup_swiglu_w4a8_n_tiles_contract() -> TilingContract:
    """tiled_grouped_matmul_w4a8_swiglu_n_tiles ABI: GroupedMatmulSwigluNTilesOpArgs
    (56 B matmul n-tiles head + the 200 B swiglu tail at offset 56)."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("M:i64", "N:i64", "K:i64", "numGroups:i64",
                    "dispatchWorkers:i64", "blockN:i64", "numPartitions:i64",
                    "bs:i64", "d:i64", "splitD:i64", "scaleCol:i64",
                    "rowOfFormerBlock:i64", "rowOfTailBlock:i64",
                    "rowLoopOfFormerBlock:i64", "rowLoopOfTailBlock:i64",
                    "rowFactor:i64", "tailRowFactorOfFormerBlock:i64",
                    "tailRowFactorOfTailBlock:i64", "dLoop:i64",
                    "dFactor:i64", "tailDFactor:i64", "roundScale:i64",
                    "outputOrigin:i64", "clampLimit", ":pad4",
                    "hasClampLimit:i64", "g:i64", "ubSize:i64", "gLoop:i64",
                    "gFactor:i64", "tailGFactor:i64", "coreNum:i64",
                    "expertTileCount:i64")),
        tile_geometry_fields=frozenset({"TILE_ROWS"}))


def ascendc_matmul_rope_contract() -> TilingContract:
    """matmul_rope_impl ABI: MatmulRopeTilingData (8 x uint32, 32 B)."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("bs", "numHead", "matmulN", "matmulK", "ropeK", "tBs",
                    "tNumHead", "tMatmulN")),
        tile_geometry_fields=frozenset({"TILE_ROWS"}))


def ascendc_kv_quant_sparse_flash_attention_contract() -> TilingContract:
    """kv_quant_sparse_flash_attention_impl ABI (176 B, nested).

    The three int64 members (blockSize, sparseBlockSize, dSizeVInput) each
    force 8-byte alignment in the C++ struct: 4 bytes of padding before
    each, plus 4 trailing bytes to 8-align the total -- 160 packed + 16
    padding = 176 (matches the ABI probe; this contract was written dense
    and never byte-parity-checked because no valid probe case existed).
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("batchSize", "seqSize", "qSeqSize", ":pad4",
                    "blockSize:i64",
                    "maxBlockNumPerBatch", "actualLenDimsQ",
                    "actualLenDimsKV", "scaleValue", "nNumOfQInOneGroup",
                    "outputLayout", "sparseMode", ":pad4",
                    "sparseBlockSize:i64",
                    "sparseBlockCount", ":pad4", "dSizeVInput:i64",
                    "isActualLenDimsNull", "isActualLenDimsKVNull",
                    "s2", "accumOutSize", "logSumExpSize", "usedCoreNum",
                    "mmResUbSize", "bmm2ResUbSize", "mBaseSize", "s2BaseSize",
                    "queryDtype", "keyDtype", "outputDtype", "queryLayout",
                    "keyLayout", "originalHeadNum", "headsPerTile",
                    "headTilesPerBatch", "totalTileNum", "mkBatchSize",
                    "mkDecodeOnly", "originalQSeqSize", "reserved1",
                    ":pad4")),
        tile_geometry_fields=frozenset({"TILE_ROWS"}))


def ascendc_quant_lightning_indexer_contract() -> TilingContract:
    """quant_lightning_indexer_impl ABI (32904 B).

    The two embedded uint32[4096] seq-length arrays are zero padding: the
    device prefers the ios seq-length tensors (they are only a fallback
    for null tensor callers, which this wiring never is).
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("bSize", "tSize", "n2Size", "gSize", "s1Size", "s2Size",
                    "sparseCount", "keyStride0", "keyDequantScaleStride0",
                    "usedCoreNum", "blockSize", "maxBlockNumPerBatch",
                    "sparseMode", "queryLayout", "keyLayout", "mkTileMode",
                    "s1BaseSize", "s2BaseSize", "mBaseSize", "totalTileNum",
                    "actualSeqQNum", "actualSeqKNum", "actualSeqQIsPrefix",
                    "actualSeqKIsPrefix", ":pad16384", ":pad16384",
                    "reserved0", "reserved1", "reserved2", "reserved3",
                    "queryDtype", "keyDtype", "weightsDtype",
                    "queryScaleDtype", "keyScaleDtype", "outputDtype")),
        tile_geometry_fields=frozenset({"TILE_ROWS"}))


# The A5 column-major / f32-bf16 / fp8-transB variants share the plain
# matmulA5 ABI (MatmulOpArgs, 40 B): alias the contract under their names.
ascendc_matmul_lmheadA5_contract = ascendc_matmulA5_contract
ascendc_matmulA5_f32_bf16_contract = ascendc_matmulA5_contract
ascendc_matmulA5_fp8_transB_contract = ascendc_matmulA5_contract


def ascendc_all_gather_contract() -> TilingContract:
    """all_gather_kernel_impl ABI: AllGatherTilingData (4 x uint32, 16 B).

    Field order matches the vendor header (all_gather/register/op_host/
    allgather_tiling.h); len = BYTES of one rank's data. The tile axis is
    the rank index (tilecnt = rankSize), so TILE_ROWS is a scheduling
    geometry field but not a packed member.
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("len", "rank", "rankSize", "numTokens"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )

def ascendc_all_reduce_contract() -> TilingContract:
    """allreduce_kernel_impl (A5 oneshot) ABI: AllReduceTilingData
    (4 x uint32, 16 B).

    A5 branch only: the A3 header variant drops rowSize (12 B); the ext
    and the device object must both bake ENABLE_PLATFORM_A5. len counts
    ELEMENTS (bf16-only kernel). The tile axis is the chunk index
    (tilecnt = rankSize), so TILE_ROWS is a scheduling geometry field but
    not a packed member.
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("len", "rowSize", "rank", "rankSize"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )

# ---- MTP op set ---------------------------------------------------------

def ascendc_equal_contract() -> TilingContract:
    """equal_impl ABI: EqualTilingData (16 B)."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("scalarValue", "numElement", "TILE_ROWS", "numCore"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )

def ascendc_zeros_like_contract() -> TilingContract:
    """zeros_like_impl ABI: ZerosLikeTilingData (20 B).

    The kernel clears INT32 words without a dtype field. For BF16, the
    vendor tiler halves the logical row width in inner/numElement while
    retaining rows/blockRows for logical row scheduling; each row must
    contain an even number of BF16 elements.
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("numElement", "rows", "inner", "TILE_ROWS", "numCore"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_select_v2_contract() -> TilingContract:
    """select_v2_impl ABI: SelectV2TilingData (28 B)."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("m", "inner", "TILE_ROWS", "numCore", "maxChunk",
                    "dtypeKey", "elementSize"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_concat_d_contract() -> TilingContract:
    """concat_D_impl (2-D schema) ABI: ConcatOpTilingData (20 B).

    The struct has no core-count member: numCore lives only in the tiling
    func; the spec derives tilecnt as cdiv(totalRows, blockRows).
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("totalRows", "x1Col", "x2Col", "yCol", "TILE_ROWS"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_index_contract() -> TilingContract:
    """index_impl ABI: IndexTilingData (80 B with C++ alignment).

    u32 numCore between u64 members forces :pad4 before
    perCoreElements, and the struct tail pads to the 8-byte multiple.
    Shared by the index and index_3d schemas (same kernel, same struct).
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("xSize:i64", "dimSize:i64", "inner:i64", "mSize:i64",
                    "numCore", ":pad4",
                    "TILE_ROWS:i64", "lastCoreElements:i64", "maxChunk:i64",
                    "indicesDtypeSize", "inputDtypeKey", "supportNegative",
                    ":pad4"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


ascendc_index_3d_contract = ascendc_index_contract


def ascendc_arg_max_v2_contract() -> TilingContract:
    """tiled_arg_max_v2_impl ABI: ArgMaxV2OpArgs (142 B, pragma pack(1)).

    The vendor struct is packed (no alignment padding), so the u16
    cutASize/cutRSize/cutNextASize members sit flush between u64s.
    Single task (realCoreNum = 1); the geometry pin is the full batch,
    packed at the struct's batch offset.
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("aSize:i64", "cutASize:u16", "rSize:i64", "cutRSize:u16",
                    "nextASize:i64", "cutNextASize:u16",
                    "realCoreNum:i64", "blkFactor:i64", "blkTailFactor:i64",
                    "tilingMode:i64", "aRaMode:i64", "workspaceSize:i64",
                    "TILE_ROWS:i64", "vocabSize:i64", "dim:i64", "keepdim:i64",
                    "strideBatch:i64", "inputDtype:i64", "outputDtype:i64",
                    "elementSize:i64"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_scatter_update_scalar_contract() -> TilingContract:
    """scatter_update_scalar_impl ABI: ScatterUpdateScalarTilingData (32 B).

    Six u32 members end exactly on the 8-byte boundary, so the trailing
    int64_t index needs no :pad4 (natural offset 24).
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("TILE_ROWS", "rowSize", "dtypeSize", "dtypeKey",
                    "isFp8", "numCores", "index:i64"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )
