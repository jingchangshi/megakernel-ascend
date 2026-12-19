// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"
#include <cstddef>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "grouped_matmul_w4a8/register/register_grouped_matmul_w4a8.h"
// Tiling entries redeclared directly (non-static in the register TU).
namespace mk::operators {

std::vector<mk::TileSize> GroupedMatmulTilingFunc(
    const OpTilingContext &ctx, GroupedMatmulOpArgs &opArgs);

std::vector<mk::TileSize> GroupedMatmulGateUpSwigluTilingFunc(
    const OpTilingContext &ctx, GroupedMatmulSwigluOpArgs &opArgs);

std::vector<mk::TileSize> GroupedMatmulUbTilingFunc(
    const OpTilingContext &ctx, GroupedMatmulFusedArgs &opArgs);

static int64_t RoundUpInt64(int64_t v, int64_t align) {
    return ((v + align - 1) / align) * align;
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

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_grouped_matmul_w4a8(pybind11::module_& m) {
    static_assert(sizeof(GroupedMatmulFusedArgs) == 80);
    static_assert(offsetof(GroupedMatmulFusedArgs, routedScale) == 64);
    static_assert(offsetof(GroupedMatmulFusedArgs, tileN) == 72);
    {
        TRITON_DIST_BIND_TILING_DATA(m, GroupedMatmulFusedArgs, "GroupedMatmulFusedArgs")
#define TD_UB_FIELD(field) td_field(tiling_data_cls, #field, &GroupedMatmulFusedArgs::field)
        TD_UB_FIELD(m); TD_UB_FIELD(n); TD_UB_FIELD(k); TD_UB_FIELD(numExperts);
        TD_UB_FIELD(lanes); TD_UB_FIELD(topk); TD_UB_FIELD(hasSkip); TD_UB_FIELD(dumpIntermediates);
        TD_UB_FIELD(pipelineDepth); TD_UB_FIELD(tileN);
        tiling_data_cls.def_property_readonly("routedScale",
            [](const GroupedMatmulFusedArgs &td) { return td.routedScale; });
#undef TD_UB_FIELD
    }
    for (const auto *name : {"tiled_grouped_matmul_gateup_swiglu_ub_w4a8_tiling",
                             "tiled_grouped_matmul_finalize_ub_w4a8_tiling"}) {
        m.def(name, triton_dist::wrap_tiling_func(&::mk::operators::GroupedMatmulUbTilingFunc),
              py::arg("ctx"), py::arg("tiling_data") = py::none());
    }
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
}
