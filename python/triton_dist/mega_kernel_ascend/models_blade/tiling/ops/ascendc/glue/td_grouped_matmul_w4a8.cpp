// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "grouped_matmul_w4a8/register/register_grouped_matmul_w4a8.h"

SwigluGroupQuantTilingData DoOpTiling(
    int64_t row, int64_t col, int64_t hasWeight, float clampLimit,
    int64_t ubSize, int64_t quantMode, int64_t coreNum, int64_t numGroups);

// Tiling entries redeclared directly (non-static in the register TU).
namespace mk::operators {

std::vector<mk::TileSize> GroupedMatmulTilingFunc(
    const OpTilingContext &ctx, GroupedMatmulOpArgs &opArgs);

std::vector<mk::TileSize> GroupedMatmulGateUpSwigluTilingFunc(
    const OpTilingContext &ctx, GroupedMatmulSwigluOpArgs &opArgs);

struct GroupedMatmulNTilesOpArgs {
    uint64_t M = 0;
    uint64_t N = 0;
    uint64_t K = 0;
    uint64_t numGroups = 0;
    uint64_t dispatchWorkers = 0;
    uint64_t blockN = 256;
    uint64_t numPartitions = 1;
};

static std::vector<mk::TileSize> GroupedMatmulNTilesTilingFunc(
    const OpTilingContext &ctx,
    GroupedMatmulNTilesOpArgs &opArgs) {
    if (ctx.inputs.size() < 2 || ctx.inputs[0].shape.size() < 2 || ctx.inputs[1].shape.size() != 5) {
        throw std::invalid_argument("grouped_matmul_w4a8_n_tiles requires 2D X and 5D Weight4BitnZ weight");
    }
    const auto &xShape = ctx.inputs[0].shape;
    const auto &wShape = ctx.inputs[1].shape;
    if (wShape[3] != 16 || wShape[4] != 32) {
        throw std::invalid_argument("grouped_matmul_w4a8_n_tiles weight tail dims must be [16, 32]");
    }
    int64_t totalM = xShape[0];
    int64_t numGroups = wShape[0];
    int64_t k = xShape[1];
    const int64_t weightK = wShape[1] * wShape[4];
    if (weightK != k && weightK * 2 != k) {
        throw std::invalid_argument(
            "grouped_matmul_w4a8_n_tiles weight K extent does not match activation K");
    }
    int64_t n = wShape[2] * wShape[3];
    if (totalM <= 0 || totalM > 4096) {
        throw std::invalid_argument("grouped_matmul_w4a8_n_tiles requires 0 < M <= 4096");
    }
    if (numGroups <= 0 || k <= 0 || (k % 32) != 0 || n <= 0 || (n % 16) != 0) {
        throw std::invalid_argument("grouped_matmul_w4a8_n_tiles requires positive numGroups, K % 32 == 0, N % 16 == 0");
    }
    int64_t dispatchWorkers = ctx.attrs.get<int64_t>("dispatch_workers", 0);
    int64_t blockN = ctx.attrs.get<int64_t>("block_n", 256);
    int64_t numPartitions = ctx.attrs.get<int64_t>("num_partitions", 1);
    if (dispatchWorkers <= 0 || dispatchWorkers > 65535) {
        throw std::invalid_argument("dispatch_workers must be in [1, 65535]");
    }
    if (blockN <= 0 || (blockN % 16) != 0 || blockN > 65535) {
        throw std::invalid_argument("block_n must be a positive multiple of 16 in [16, 65535]");
    }
    if (numPartitions <= 0 || numPartitions > dispatchWorkers || (dispatchWorkers % numPartitions) != 0) {
        throw std::invalid_argument("num_partitions must divide dispatch_workers cleanly");
    }
    opArgs.M = static_cast<uint64_t>(totalM);
    opArgs.N = static_cast<uint64_t>(n);
    opArgs.K = static_cast<uint64_t>(k);
    opArgs.numGroups = static_cast<uint64_t>(numGroups);
    opArgs.dispatchWorkers = static_cast<uint64_t>(dispatchWorkers);
    opArgs.blockN = static_cast<uint64_t>(blockN);
    opArgs.numPartitions = static_cast<uint64_t>(numPartitions);

    std::vector<int64_t> expertSplits(
        static_cast<size_t>(dispatchWorkers), numGroups / dispatchWorkers);
    for (int64_t i = 0; i < numGroups % dispatchWorkers; ++i) {
        ++expertSplits[static_cast<size_t>(i)];
    }
    return {
        mk::repeatedTile("Y", {totalM, n}, dispatchWorkers),
        mk::TileSize{"expert", std::vector<std::vector<int64_t>>{expertSplits}},
    };
}

struct GroupedMatmulSwigluNTilesOpArgs {
    GroupedMatmulNTilesOpArgs matmul;
    SwigluGroupQuantTilingData swiglu;
};

static int64_t RoundUpInt64(int64_t v, int64_t align) {
    return ((v + align - 1) / align) * align;
}

static int64_t GateUpSwigluNTilesSingleRowUbBytes(int64_t bufDFactor) {
    const int64_t t0RowBytes = RoundUpInt64(bufDFactor, 16) * 2;
    const int64_t t1RowBytes = RoundUpInt64(bufDFactor, 32) * 1;
    const int64_t fp32RowBytes = RoundUpInt64(bufDFactor, 8) * 4;
    const int64_t scaleColNum = RoundUpInt64((bufDFactor + 31) / 32, 16);
    const int64_t invScaleRowBytes = RoundUpInt64((bufDFactor + 7) / 8, 8) * 4;
    const int64_t qT0Bytes = RoundUpInt64(t0RowBytes, 256);
    const int64_t qT1Bytes = RoundUpInt64(t1RowBytes, 256);
    const int64_t qScaleBytes = RoundUpInt64(RoundUpInt64(scaleColNum, 32), 256);
    const int64_t fp32Bytes = RoundUpInt64(fp32RowBytes, 256);
    const int64_t invScaleBytes = std::max<int64_t>(512, RoundUpInt64(invScaleRowBytes, 256));
    return 2 * (3 * qT0Bytes + qT1Bytes + qScaleBytes) + fp32Bytes + invScaleBytes;
}

static int64_t GateUpSwigluSelectedUbBytes(int64_t rowFactor, int64_t dFactor, int64_t outputOrigin) {
    // Matches swiglu_group_quant CalcMxQuantTotalSize (including aligned OCP scale scratch).
    constexpr int64_t kSplitFactor = 32;
    constexpr int64_t kFp8Align = 32;
    constexpr int64_t kB16Align = 16;
    constexpr int64_t kB32Align = 8;
    constexpr int64_t kRepeatSize = 256;
    constexpr int64_t kDoubleBuffer = 2;

    if (rowFactor <= 0 || dFactor <= 0) {
        return -1;
    }
    const int64_t tryScaleCol = (dFactor + kSplitFactor - 1) / kSplitFactor;
    const int64_t scaleColAlign = RoundUpInt64(tryScaleCol, kB16Align);
    const int64_t x0Size = rowFactor * RoundUpInt64(dFactor, kB16Align) * 2 * kDoubleBuffer;
    const int64_t x1Size = rowFactor * RoundUpInt64(dFactor, kB16Align) * 2 * kDoubleBuffer;
    const int64_t ySize = rowFactor * RoundUpInt64(dFactor, kFp8Align) * 1 * kDoubleBuffer;
    const int64_t scaleSlotBytes = std::max<int64_t>(RoundUpInt64(rowFactor * scaleColAlign, kFp8Align), kRepeatSize);
    const int64_t scaleSize = scaleSlotBytes * kDoubleBuffer;
    const int64_t yFp32Size = rowFactor * RoundUpInt64(dFactor, kB32Align) * 4;
    const int64_t invScaleRaw = rowFactor * RoundUpInt64((dFactor + kB32Align - 1) / kB32Align, kB32Align) * 4;
    const int64_t ocpScratchSize = 2 * rowFactor * scaleColAlign * 2;
    const int64_t invScaleSize = std::max<int64_t>(invScaleRaw, ocpScratchSize);
    int64_t totalSize = x0Size + x1Size + ySize + scaleSize + yFp32Size + invScaleSize;
    if (outputOrigin != 0) {
        totalSize += rowFactor * RoundUpInt64(dFactor, kB16Align) * 2 * kDoubleBuffer;
    }
    return totalSize;
}

static std::vector<mk::TileSize> GroupedMatmulGateUpSwigluTilingFuncChecked(
    const OpTilingContext &ctx,
    GroupedMatmulSwigluOpArgs &opArgs) {
    if (ctx.inputs.size() < 2 || ctx.inputs[1].shape.size() != 5) {
        throw std::invalid_argument("grouped_matmul_w4a8_swiglu requires 5D Weight4BitnZ weight");
    }
    const auto &wShape = ctx.inputs[1].shape;
    if (wShape[3] != 16 || wShape[4] != 32) {
        throw std::invalid_argument("grouped_matmul_w4a8_swiglu weight tail dims must be [16, 32]");
    }
    int64_t gateUpN = wShape[2] * wShape[3];
    int64_t outputN = gateUpN / 2;
    if (gateUpN <= 0 || (gateUpN % 2) != 0 || !((outputN == 64) || (outputN == 128) || ((outputN % 256) == 0))) {
        throw std::invalid_argument(
            "grouped_matmul_w4a8_swiglu requires (N / 2) in {64, 128} or (N / 2) % 256 == 0 for safe MXFP8 UB alignment");
    }
    std::vector<mk::TileSize> tiles = ::mk::operators::GroupedMatmulGateUpSwigluTilingFunc(ctx, opArgs);
    int64_t dFactor = static_cast<int64_t>(opArgs.swiglu.dFactor);
    if (dFactor <= 0) {
        throw std::invalid_argument("grouped_matmul_w4a8_swiglu requires positive dFactor");
    }
    int64_t strideBytes = RoundUpInt64(dFactor, 32);
    int64_t rowStep = ((strideBytes % 256) == 0)
        ? 1
        : (((strideBytes % 128) == 0) ? 2 : (((strideBytes % 64) == 0) ? 4 : 8));
    if (rowStep > 1) {
        int64_t clampedRow = (static_cast<int64_t>(opArgs.swiglu.rowFactor) / rowStep) * rowStep;
        if (clampedRow <= 0) {
            if (dFactor >= 256) {
                dFactor = (dFactor / 256) * 256;
                int64_t splitD = static_cast<int64_t>(opArgs.swiglu.splitD);
                opArgs.swiglu.dFactor = static_cast<uint64_t>(dFactor);
                opArgs.swiglu.dLoop = static_cast<uint64_t>((splitD + dFactor - 1) / dFactor);
                opArgs.swiglu.tailDFactor = static_cast<uint64_t>((splitD % dFactor == 0) ? dFactor : (splitD % dFactor));
                strideBytes = RoundUpInt64(dFactor, 32);
                rowStep = 1;
            } else {
                throw std::invalid_argument(
                    "grouped_matmul_w4a8_swiglu rowFactor too small to maintain 256B MXFP8 output alignment");
            }
        }
    }
    if (rowStep > 1) {
        int64_t clampedRow = (static_cast<int64_t>(opArgs.swiglu.rowFactor) / rowStep) * rowStep;
        if (clampedRow != static_cast<int64_t>(opArgs.swiglu.rowFactor)) {
            opArgs.swiglu.rowFactor = clampedRow;
            int64_t rf = opArgs.swiglu.rowOfFormerBlock;
            int64_t rt = opArgs.swiglu.rowOfTailBlock;
            opArgs.swiglu.rowLoopOfFormerBlock = (rf + clampedRow - 1) / clampedRow;
            opArgs.swiglu.rowLoopOfTailBlock = (rt + clampedRow - 1) / clampedRow;
            opArgs.swiglu.tailRowFactorOfFormerBlock = (rf % clampedRow == 0) ? clampedRow : (rf % clampedRow);
            opArgs.swiglu.tailRowFactorOfTailBlock = (rt % clampedRow == 0) ? clampedRow : (rt % clampedRow);
        }
    }
    constexpr int64_t kMaxSwigluUbBytes = 253952;
    int64_t selectedUbBytes = GateUpSwigluSelectedUbBytes(
        static_cast<int64_t>(opArgs.swiglu.rowFactor),
        dFactor,
        static_cast<int64_t>(opArgs.swiglu.outputOrigin));
    if (selectedUbBytes <= 0 || selectedUbBytes > kMaxSwigluUbBytes) {
        throw std::invalid_argument(
            "grouped_matmul_w4a8_swiglu selected UB footprint exceeds ubSize");
    }
    return tiles;
}

static std::vector<mk::TileSize> GroupedMatmulGateUpSwigluNTilesTilingFunc(
    const OpTilingContext &ctx,
    GroupedMatmulSwigluNTilesOpArgs &opArgs) {
    static_assert(
        offsetof(GroupedMatmulSwigluNTilesOpArgs, swiglu) == sizeof(GroupedMatmulNTilesOpArgs),
        "fused N-tiles kernel tiling ABI must keep GroupedMatmulNTilesOpArgs first");
    if (ctx.inputs.size() < 2 || ctx.inputs[0].shape.size() < 2 || ctx.inputs[1].shape.size() != 5) {
        throw std::invalid_argument("grouped_matmul_w4a8_swiglu_n_tiles requires 2D X and 5D Weight4BitnZ weight");
    }
    const auto &xShape = ctx.inputs[0].shape;
    const auto &wShape = ctx.inputs[1].shape;
    if (wShape[3] != 16 || wShape[4] != 32) {
        throw std::invalid_argument("grouped_matmul_w4a8_swiglu_n_tiles weight tail dims must be [16, 32]");
    }
    int64_t totalM = xShape[0];
    int64_t numGroups = wShape[0];
    int64_t k = xShape[1];
    const int64_t weightK = wShape[1] * wShape[4];
    if (weightK != k && weightK * 2 != k) {
        throw std::invalid_argument(
            "grouped_matmul_gateup_swiglu_w4a8_n_tiles weight K extent does not match activation K");
    }
    int64_t gateUpN = wShape[2] * wShape[3];
    if (totalM <= 0 || totalM > 4096) {
        throw std::invalid_argument("grouped_matmul_w4a8_swiglu_n_tiles requires 0 < M <= 4096");
    }
    if (numGroups <= 0 || k <= 0 || (k % 32) != 0 || gateUpN <= 0 || (gateUpN % 2) != 0) {
        throw std::invalid_argument("grouped_matmul_w4a8_swiglu_n_tiles requires positive numGroups, K % 32 == 0, even N");
    }
    int64_t outputN = gateUpN / 2;
    if ((outputN % 64) != 0) {
        throw std::invalid_argument("grouped_matmul_w4a8_swiglu_n_tiles requires (N / 2) % 64 == 0");
    }
    int64_t dispatchWorkers = ctx.attrs.get<int64_t>("dispatch_workers", 0);
    int64_t blockN = ctx.attrs.get<int64_t>("block_n", 256);
    int64_t numPartitions = ctx.attrs.get<int64_t>("num_partitions", 1);
    if (dispatchWorkers <= 0 || dispatchWorkers > 65535) {
        throw std::invalid_argument("dispatch_workers must be in [1, 65535]");
    }
    if (!((blockN == 128) || ((blockN >= 256) && (blockN <= 8192) && ((blockN % 256) == 0)))) {
        throw std::invalid_argument("block_n must be 128 or a positive multiple of 256 in [256, 8192]");
    }
    int64_t requiredOutAlign = (blockN == 128) ? 128 : 256;
    if ((outputN % requiredOutAlign) != 0) {
        throw std::invalid_argument(
            "grouped_matmul_w4a8_swiglu_n_tiles requires (N / 2) to be aligned to 128 (block_n=128) or 256 (block_n>=256)");
    }
    if (numPartitions <= 0 || numPartitions > dispatchWorkers || (dispatchWorkers % numPartitions) != 0) {
        throw std::invalid_argument("num_partitions must divide dispatch_workers cleanly");
    }
    opArgs.matmul.M = static_cast<uint64_t>(totalM);
    opArgs.matmul.N = static_cast<uint64_t>(gateUpN);
    opArgs.matmul.K = static_cast<uint64_t>(k);
    opArgs.matmul.numGroups = static_cast<uint64_t>(numGroups);
    opArgs.matmul.dispatchWorkers = static_cast<uint64_t>(dispatchWorkers);
    opArgs.matmul.blockN = static_cast<uint64_t>(blockN);
    opArgs.matmul.numPartitions = static_cast<uint64_t>(numPartitions);

    constexpr int64_t ubSize = 253952;
    constexpr int64_t mxQuantMode = 1;
    opArgs.swiglu = ::DoOpTiling(
        totalM, gateUpN, 0, 0.0f,
        ubSize, mxQuantMode, dispatchWorkers, numGroups);
    if (blockN >= 256) {
        int64_t winCols = std::min<int64_t>(blockN, outputN);
        SwigluGroupQuantTilingData winTiling = ::DoOpTiling(
            totalM, 2 * winCols, 0, 0.0f,
            ubSize, mxQuantMode, dispatchWorkers, numGroups);
        int64_t maxSafeRows = (blockN >= 512) ? 16 : 32;
        if (winTiling.rowFactor > opArgs.swiglu.rowFactor) {
            opArgs.swiglu.rowFactor = std::min<int64_t>(winTiling.rowFactor, maxSafeRows);
        }
    }
    int64_t rawStepD = std::min<int64_t>(blockN, static_cast<int64_t>(opArgs.swiglu.dFactor));
    int64_t stepD = (rawStepD > 0) ? rawStepD : 256;
    int64_t bufD = (stepD < 256) ? 256 : stepD;
    if (GateUpSwigluNTilesSingleRowUbBytes(bufD) > ubSize) {
        throw std::invalid_argument("grouped_matmul_w4a8_swiglu_n_tiles single-row UB footprint exceeds ubSize");
    }
    opArgs.swiglu.expertTileCount = dispatchWorkers;

    std::vector<int64_t> expertSplits(
        static_cast<size_t>(dispatchWorkers), numGroups / dispatchWorkers);
    for (int64_t i = 0; i < numGroups % dispatchWorkers; ++i) {
        ++expertSplits[static_cast<size_t>(i)];
    }
    return {
        mk::repeatedTile("gateUp", {totalM, gateUpN}, dispatchWorkers),
        mk::repeatedTile("Y", {totalM, outputN}, dispatchWorkers),
        mk::repeatedTile("YScale", {totalM, outputN / 64, 2}, dispatchWorkers),
        mk::repeatedTile("YOrigin", {totalM, outputN}, dispatchWorkers),
        mk::TileSize{"expert", std::vector<std::vector<int64_t>>{expertSplits}},
    };
}

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_grouped_matmul_w4a8(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::mk::operators::GroupedMatmulOpArgs,
                                 "GroupedMatmulOpArgs")
    td_field(tiling_data_cls, "M", &::mk::operators::GroupedMatmulOpArgs::M);
    td_field(tiling_data_cls, "N", &::mk::operators::GroupedMatmulOpArgs::N);
    td_field(tiling_data_cls, "K", &::mk::operators::GroupedMatmulOpArgs::K);
    td_field(tiling_data_cls, "numGroups", &::mk::operators::GroupedMatmulOpArgs::numGroups);
    td_field(tiling_data_cls, "expertTileCount", &::mk::operators::GroupedMatmulOpArgs::expertTileCount);
    m.def("tiled_grouped_matmul_gateup_w4a8_tiling",
          triton_dist::wrap_tiling_func(
              &::mk::operators::GroupedMatmulTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
    m.def("tiled_grouped_matmul_down_w4a8_tiling",
          triton_dist::wrap_tiling_func(
              &::mk::operators::GroupedMatmulTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
    {
        py::class_<::mk::operators::GroupedMatmulNTilesOpArgs> nt_cls(
            m, "GroupedMatmulNTilesOpArgs");
        nt_cls.def(py::init<>());
        td_field(nt_cls, "M", &::mk::operators::GroupedMatmulNTilesOpArgs::M);
        td_field(nt_cls, "N", &::mk::operators::GroupedMatmulNTilesOpArgs::N);
        td_field(nt_cls, "K", &::mk::operators::GroupedMatmulNTilesOpArgs::K);
        td_field(nt_cls, "numGroups", &::mk::operators::GroupedMatmulNTilesOpArgs::numGroups);
        td_field(nt_cls, "dispatchWorkers", &::mk::operators::GroupedMatmulNTilesOpArgs::dispatchWorkers);
        td_field(nt_cls, "blockN", &::mk::operators::GroupedMatmulNTilesOpArgs::blockN);
        td_field(nt_cls, "numPartitions", &::mk::operators::GroupedMatmulNTilesOpArgs::numPartitions);
    }
    m.def("tiled_grouped_matmul_down_w4a8_n_tiles_tiling",
          triton_dist::wrap_tiling_func(
              &::mk::operators::GroupedMatmulNTilesTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

void td_register_grouped_matmul_gateup_swiglu_w4a8(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m,
        ::mk::operators::GroupedMatmulSwigluOpArgs,
        "GroupedMatmulSwigluOpArgs")
    tiling_data_cls.def_property_readonly(
        "M", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.matmul.M; });
    tiling_data_cls.def_property_readonly(
        "N", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.matmul.N; });
    tiling_data_cls.def_property_readonly(
        "K", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.matmul.K; });
    tiling_data_cls.def_property_readonly(
        "numGroups", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.matmul.numGroups; });
    tiling_data_cls.def_property_readonly(
        "matmul_expertTileCount", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.matmul.expertTileCount; });
    tiling_data_cls.def_property_readonly(
        "bs", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.bs; });
    tiling_data_cls.def_property_readonly(
        "d", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.d; });
    tiling_data_cls.def_property_readonly(
        "splitD", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.splitD; });
    tiling_data_cls.def_property_readonly(
        "scaleCol", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.scaleCol; });
    tiling_data_cls.def_property_readonly(
        "rowOfFormerBlock", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.rowOfFormerBlock; });
    tiling_data_cls.def_property_readonly(
        "rowOfTailBlock", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.rowOfTailBlock; });
    tiling_data_cls.def_property_readonly(
        "rowLoopOfFormerBlock", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.rowLoopOfFormerBlock; });
    tiling_data_cls.def_property_readonly(
        "rowLoopOfTailBlock", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.rowLoopOfTailBlock; });
    tiling_data_cls.def_property_readonly(
        "rowFactor", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.rowFactor; });
    tiling_data_cls.def_property_readonly(
        "tailRowFactorOfFormerBlock", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.tailRowFactorOfFormerBlock; });
    tiling_data_cls.def_property_readonly(
        "tailRowFactorOfTailBlock", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.tailRowFactorOfTailBlock; });
    tiling_data_cls.def_property_readonly(
        "dLoop", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.dLoop; });
    tiling_data_cls.def_property_readonly(
        "dFactor", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.dFactor; });
    tiling_data_cls.def_property_readonly(
        "tailDFactor", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.tailDFactor; });
    tiling_data_cls.def_property_readonly(
        "roundScale", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.roundScale; });
    tiling_data_cls.def_property_readonly(
        "outputOrigin", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.outputOrigin; });
    tiling_data_cls.def_property_readonly(
        "clampLimit", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return static_cast<double>(td.swiglu.clampLimit); });
    tiling_data_cls.def_property_readonly(
        "hasClampLimit", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.hasClampLimit; });
    tiling_data_cls.def_property_readonly(
        "g", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.g; });
    tiling_data_cls.def_property_readonly(
        "ubSize", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.ubSize; });
    tiling_data_cls.def_property_readonly(
        "gLoop", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.gLoop; });
    tiling_data_cls.def_property_readonly(
        "gFactor", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.gFactor; });
    tiling_data_cls.def_property_readonly(
        "tailGFactor", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.tailGFactor; });
    tiling_data_cls.def_property_readonly(
        "coreNum", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.coreNum; });
    tiling_data_cls.def_property_readonly(
        "expertTileCount", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.expertTileCount; });
    m.def("tiled_grouped_matmul_gateup_swiglu_w4a8_tiling",
          triton_dist::wrap_tiling_func(
              &::mk::operators::GroupedMatmulGateUpSwigluTilingFuncChecked),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
    m.def("gateup_swiglu_selected_ub_bytes",
          &::mk::operators::GateUpSwigluSelectedUbBytes,
          py::arg("row_factor"), py::arg("d_factor"), py::arg("output_origin") = 1);
    m.attr("_TD_TILING_ABI_VERSION") = 2;
    {
        py::class_<::mk::operators::GroupedMatmulSwigluNTilesOpArgs> snt_cls(
            m, "GroupedMatmulSwigluNTilesOpArgs");
        snt_cls.def(py::init<>());
        snt_cls.def_property_readonly("M", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.matmul.M; });
        snt_cls.def_property_readonly("N", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.matmul.N; });
        snt_cls.def_property_readonly("K", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.matmul.K; });
        snt_cls.def_property_readonly("numGroups", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.matmul.numGroups; });
        snt_cls.def_property_readonly("dispatchWorkers", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.matmul.dispatchWorkers; });
        snt_cls.def_property_readonly("blockN", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.matmul.blockN; });
        snt_cls.def_property_readonly("numPartitions", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.matmul.numPartitions; });
        snt_cls.def_property_readonly("bs", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.bs; });
        snt_cls.def_property_readonly("d", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.d; });
        snt_cls.def_property_readonly("splitD", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.splitD; });
        snt_cls.def_property_readonly("scaleCol", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.scaleCol; });
        snt_cls.def_property_readonly("rowOfFormerBlock", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.rowOfFormerBlock; });
        snt_cls.def_property_readonly("rowOfTailBlock", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.rowOfTailBlock; });
        snt_cls.def_property_readonly("rowLoopOfFormerBlock", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.rowLoopOfFormerBlock; });
        snt_cls.def_property_readonly("rowLoopOfTailBlock", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.rowLoopOfTailBlock; });
        snt_cls.def_property_readonly("rowFactor", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.rowFactor; });
        snt_cls.def_property_readonly("tailRowFactorOfFormerBlock", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.tailRowFactorOfFormerBlock; });
        snt_cls.def_property_readonly("tailRowFactorOfTailBlock", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.tailRowFactorOfTailBlock; });
        snt_cls.def_property_readonly("dLoop", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.dLoop; });
        snt_cls.def_property_readonly("dFactor", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.dFactor; });
        snt_cls.def_property_readonly("tailDFactor", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.tailDFactor; });
        snt_cls.def_property_readonly("roundScale", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.roundScale; });
        snt_cls.def_property_readonly("outputOrigin", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.outputOrigin; });
        snt_cls.def_property_readonly("clampLimit", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return static_cast<double>(td.swiglu.clampLimit); });
        snt_cls.def_property_readonly("hasClampLimit", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.hasClampLimit; });
        snt_cls.def_property_readonly("g", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.g; });
        snt_cls.def_property_readonly("ubSize", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.ubSize; });
        snt_cls.def_property_readonly("gLoop", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.gLoop; });
        snt_cls.def_property_readonly("gFactor", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.gFactor; });
        snt_cls.def_property_readonly("tailGFactor", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.tailGFactor; });
        snt_cls.def_property_readonly("coreNum", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.coreNum; });
        snt_cls.def_property_readonly("expertTileCount", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.expertTileCount; });
    }
    m.def("tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles_tiling",
          triton_dist::wrap_tiling_func(
              &::mk::operators::GroupedMatmulGateUpSwigluNTilesTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
