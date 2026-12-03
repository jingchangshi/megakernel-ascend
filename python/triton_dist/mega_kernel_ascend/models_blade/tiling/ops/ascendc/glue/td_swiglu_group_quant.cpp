// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "swiglu_group_quant/register/register_swiglu_group_quant.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> SwigluGroupQuantTilingFunc(
    const OpTilingContext &ctx,
    SwigluGroupQuantOpArgs &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_swiglu_group_quant(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::SwigluGroupQuantOpArgs, "SwigluGroupQuantOpArgs")
    td_field(tiling_data_cls, "bs", &mk::operators::SwigluGroupQuantOpArgs::bs);
    td_field(tiling_data_cls, "d", &mk::operators::SwigluGroupQuantOpArgs::d);
    td_field(tiling_data_cls, "splitD", &mk::operators::SwigluGroupQuantOpArgs::splitD);
    td_field(tiling_data_cls, "scaleCol", &mk::operators::SwigluGroupQuantOpArgs::scaleCol);
    td_field(tiling_data_cls, "rowOfFormerBlock", &mk::operators::SwigluGroupQuantOpArgs::rowOfFormerBlock);
    td_field(tiling_data_cls, "rowOfTailBlock", &mk::operators::SwigluGroupQuantOpArgs::rowOfTailBlock);
    td_field(tiling_data_cls, "rowLoopOfFormerBlock", &mk::operators::SwigluGroupQuantOpArgs::rowLoopOfFormerBlock);
    td_field(tiling_data_cls, "rowLoopOfTailBlock", &mk::operators::SwigluGroupQuantOpArgs::rowLoopOfTailBlock);
    td_field(tiling_data_cls, "rowFactor", &mk::operators::SwigluGroupQuantOpArgs::rowFactor);
    td_field(tiling_data_cls, "tailRowFactorOfFormerBlock", &mk::operators::SwigluGroupQuantOpArgs::tailRowFactorOfFormerBlock);
    td_field(tiling_data_cls, "tailRowFactorOfTailBlock", &mk::operators::SwigluGroupQuantOpArgs::tailRowFactorOfTailBlock);
    td_field(tiling_data_cls, "dLoop", &mk::operators::SwigluGroupQuantOpArgs::dLoop);
    td_field(tiling_data_cls, "dFactor", &mk::operators::SwigluGroupQuantOpArgs::dFactor);
    td_field(tiling_data_cls, "tailDFactor", &mk::operators::SwigluGroupQuantOpArgs::tailDFactor);
    td_field(tiling_data_cls, "roundScale", &mk::operators::SwigluGroupQuantOpArgs::roundScale);
    td_field(tiling_data_cls, "outputOrigin", &mk::operators::SwigluGroupQuantOpArgs::outputOrigin);
    tiling_data_cls.def_property_readonly(
        "clampLimit", [](const mk::operators::SwigluGroupQuantOpArgs &td) { return td.clampLimit; });
    td_field(tiling_data_cls, "hasClampLimit", &mk::operators::SwigluGroupQuantOpArgs::hasClampLimit);
    td_field(tiling_data_cls, "g", &mk::operators::SwigluGroupQuantOpArgs::g);
    td_field(tiling_data_cls, "ubSize", &mk::operators::SwigluGroupQuantOpArgs::ubSize);
    td_field(tiling_data_cls, "gLoop", &mk::operators::SwigluGroupQuantOpArgs::gLoop);
    td_field(tiling_data_cls, "gFactor", &mk::operators::SwigluGroupQuantOpArgs::gFactor);
    td_field(tiling_data_cls, "tailGFactor", &mk::operators::SwigluGroupQuantOpArgs::tailGFactor);
    td_field(tiling_data_cls, "coreNum", &mk::operators::SwigluGroupQuantOpArgs::coreNum);
    td_field(tiling_data_cls, "expertTileCount", &mk::operators::SwigluGroupQuantOpArgs::expertTileCount);
    m.def("swiglu_group_quant_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::SwigluGroupQuantTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
