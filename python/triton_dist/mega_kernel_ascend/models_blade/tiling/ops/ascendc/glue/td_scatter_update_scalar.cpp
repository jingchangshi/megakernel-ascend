// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "scatter_update_scalar/register/register_scatter_update_scalar.h"
#include "scatter_update_scalar/register/op_host/scatter_update_scalar_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> ScatterUpdateScalarTilingFunc(
    const OpTilingContext &ctx,
    ScatterUpdateScalarTilingData &t);

}  // namespace mk::operators

void td_register_scatter_update_scalar(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::ScatterUpdateScalarTilingData, "ScatterUpdateScalarTilingData")
    td_field(tiling_data_cls, "totalRows", &mk::operators::ScatterUpdateScalarTilingData::totalRows);
    td_field(tiling_data_cls, "rowSize", &mk::operators::ScatterUpdateScalarTilingData::rowSize);
    td_field(tiling_data_cls, "dtypeSize", &mk::operators::ScatterUpdateScalarTilingData::dtypeSize);
    td_field(tiling_data_cls, "dtypeKey", &mk::operators::ScatterUpdateScalarTilingData::dtypeKey);
    td_field(tiling_data_cls, "isFp8", &mk::operators::ScatterUpdateScalarTilingData::isFp8);
    td_field(tiling_data_cls, "numCores", &mk::operators::ScatterUpdateScalarTilingData::numCores);
    td_field(tiling_data_cls, "index", &mk::operators::ScatterUpdateScalarTilingData::index);
    m.def("scatter_update_scalar_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::ScatterUpdateScalarTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
