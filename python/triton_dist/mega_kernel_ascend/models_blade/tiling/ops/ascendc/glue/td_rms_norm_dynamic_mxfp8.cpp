// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "rms_norm_dynamic_mxfp8/register/register_rms_norm_dynamic_mxfp8.h"
#include "rms_norm_dynamic_mxfp8/register/op_host/rms_norm_dynamic_mxfp8_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> RmsNormDynamicMxfp8TilingFunc(
    const OpTilingContext &ctx,
    rmsNormDynamicMxQuant::RmsNormDynamicMxfp8TilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_rms_norm_dynamic_mxfp8(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, rmsNormDynamicMxQuant::RmsNormDynamicMxfp8TilingData, "RmsNormDynamicMxfp8TilingData")
    td_field(tiling_data_cls, "row", &rmsNormDynamicMxQuant::RmsNormDynamicMxfp8TilingData::row);
    td_field(tiling_data_cls, "col", &rmsNormDynamicMxQuant::RmsNormDynamicMxfp8TilingData::col);
    td_field(tiling_data_cls, "rowTile", &rmsNormDynamicMxQuant::RmsNormDynamicMxfp8TilingData::rowTile);
    td_field(tiling_data_cls, "colTile", &rmsNormDynamicMxQuant::RmsNormDynamicMxfp8TilingData::colTile);
    tiling_data_cls.def_property_readonly(
        "epsilon", [](const rmsNormDynamicMxQuant::RmsNormDynamicMxfp8TilingData &td) { return td.epsilon; });
    tiling_data_cls.def_property_readonly(
        "reciprocal", [](const rmsNormDynamicMxQuant::RmsNormDynamicMxfp8TilingData &td) { return td.reciprocal; });
    m.def("rms_norm_dynamic_mxfp8_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::RmsNormDynamicMxfp8TilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
