// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

// The mk:: shim, included directly -- do not rely on the bundle header to
// pull it in transitively.
#include "register_add_rms_norm.h"
// The tiling ABI struct, included directly
#include "op_host/add_rms_norm_tiling.h"

// The tiling entry, declared directly: the real bundle's
// register_add_rms_norm.h (MK_DECLARE_OP-only per the blade convention)
// declares neither schema nor tiling function -- both live in
// register_add_rms_norm.cpp. A matching redeclaration from a fuller header
// is legal C++.
namespace mk::operators {

std::vector<mk::TileSize> AddRmsNormTilingFunc(const mk::OpTilingContext &ctx,
                                               AddRmsNormForwardTilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_add_rms_norm(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::AddRmsNormForwardTilingData,
                                 "AddRmsNormForwardTilingData")
    td_field(tiling_data_cls, "numRow", &::AddRmsNormForwardTilingData::numRow);
    td_field(tiling_data_cls, "numCol", &::AddRmsNormForwardTilingData::numCol);
    td_field(tiling_data_cls, "blockFactor", &::AddRmsNormForwardTilingData::blockFactor);
    td_field(tiling_data_cls, "rowFactor", &::AddRmsNormForwardTilingData::rowFactor);
    td_field(tiling_data_cls, "ubFactor", &::AddRmsNormForwardTilingData::ubFactor);
    // epsilon / avgFactor are native floats: td_field casts to int64_t, so
    // bind them as-is.
    tiling_data_cls.def_property_readonly(
        "epsilon", [](const ::AddRmsNormForwardTilingData &td) { return td.epsilon; });
    tiling_data_cls.def_property_readonly(
        "avgFactor", [](const ::AddRmsNormForwardTilingData &td) { return td.avgFactor; });
    td_field(tiling_data_cls, "tilingkey", &::AddRmsNormForwardTilingData::tilingkey);
    m.def("add_rms_norm_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::AddRmsNormTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
