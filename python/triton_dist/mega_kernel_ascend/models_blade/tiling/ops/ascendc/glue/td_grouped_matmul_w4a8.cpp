// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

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
    int64_t k = wShape[1] * wShape[4];
    int64_t n = wShape[2] * wShape[3];
    if (totalM <= 0 || totalM > 512) {
        throw std::invalid_argument("grouped_matmul_w4a8_n_tiles supports small-M decode/prefill routing (0 < M <= 512)");
    }
    if (numGroups <= 0 || k <= 0 || (k % 32) != 0 || n <= 0 || (n % 16) != 0) {
        throw std::invalid_argument("grouped_matmul_w4a8_n_tiles requires positive numGroups, K % 32 == 0, N % 16 == 0");
    }
    int64_t dispatchWorkers = ctx.attrs.get<int64_t>("dispatch_workers", 0);
    int64_t blockN = ctx.attrs.get<int64_t>("block_n", 256);
    if (dispatchWorkers <= 0 || dispatchWorkers > 65535) {
        throw std::invalid_argument("dispatch_workers must be in [1, 65535]");
    }
    if (blockN <= 0 || (blockN % 16) != 0 || blockN > 65535) {
        throw std::invalid_argument("block_n must be a positive multiple of 16 in [16, 65535]");
    }
    opArgs.M = static_cast<uint64_t>(totalM);
    opArgs.N = static_cast<uint64_t>(n);
    opArgs.K = static_cast<uint64_t>(k);
    opArgs.numGroups = static_cast<uint64_t>(numGroups);
    opArgs.dispatchWorkers = static_cast<uint64_t>(dispatchWorkers);
    opArgs.blockN = static_cast<uint64_t>(blockN);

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
    int64_t k = wShape[1] * wShape[4];
    int64_t gateUpN = wShape[2] * wShape[3];
    if (totalM <= 0 || totalM > 512) {
        throw std::invalid_argument("grouped_matmul_w4a8_swiglu_n_tiles supports small-M decode/prefill routing (0 < M <= 512)");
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
    if (dispatchWorkers <= 0 || dispatchWorkers > 65535) {
        throw std::invalid_argument("dispatch_workers must be in [1, 65535]");
    }
    if (blockN < 128 || (blockN % 64) != 0 || blockN > 65535) {
        throw std::invalid_argument("block_n must be a multiple of 64 in [128, 65535]");
    }
    opArgs.matmul.M = static_cast<uint64_t>(totalM);
    opArgs.matmul.N = static_cast<uint64_t>(gateUpN);
    opArgs.matmul.K = static_cast<uint64_t>(k);
    opArgs.matmul.numGroups = static_cast<uint64_t>(numGroups);
    opArgs.matmul.dispatchWorkers = static_cast<uint64_t>(dispatchWorkers);
    opArgs.matmul.blockN = static_cast<uint64_t>(blockN);

    constexpr int64_t ubSize = 253952;
    constexpr int64_t mxQuantMode = 1;
    opArgs.swiglu = ::DoOpTiling(
        totalM, gateUpN, 0, 0.0f,
        ubSize, mxQuantMode, dispatchWorkers, numGroups);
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
              &::mk::operators::GroupedMatmulGateUpSwigluTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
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
