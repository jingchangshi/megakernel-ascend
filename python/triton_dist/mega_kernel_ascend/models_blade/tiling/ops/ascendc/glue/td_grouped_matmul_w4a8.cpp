// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "grouped_matmul_w4a8/register/register_grouped_matmul_w4a8.h"
// Tiling entries redeclared directly (non-static in the register TU).
namespace mk::operators {

std::vector<mk::TileSize> GroupedMatmulTilingFunc(
    const OpTilingContext &ctx, GroupedMatmulOpArgs &opArgs);

std::vector<mk::TileSize> GroupedMatmulGateUpSwigluTilingFunc(
    const OpTilingContext &ctx, GroupedMatmulSwigluOpArgs &opArgs);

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
}
