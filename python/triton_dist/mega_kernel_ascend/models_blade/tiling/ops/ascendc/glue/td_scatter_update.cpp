// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "scatter_update/register/register_scatter_update.h"
#include "scatter_update/register/op_host/scatter_update_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> ScatterUpdateTilingFunc(
    const OpTilingContext &ctx,
    ScatterUpdateTilingData &t);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_scatter_update(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::ScatterUpdateTilingData, "ScatterUpdateTilingData")
    td_field(tiling_data_cls, "totalRows", &mk::operators::ScatterUpdateTilingData::totalRows);
    td_field(tiling_data_cls, "rowSize", &mk::operators::ScatterUpdateTilingData::rowSize);
    td_field(tiling_data_cls, "updateRows", &mk::operators::ScatterUpdateTilingData::updateRows);
    td_field(tiling_data_cls, "indicesDim", &mk::operators::ScatterUpdateTilingData::indicesDim);
    td_field(tiling_data_cls, "dtypeSize", &mk::operators::ScatterUpdateTilingData::dtypeSize);
    td_field(tiling_data_cls, "dtypeKey", &mk::operators::ScatterUpdateTilingData::dtypeKey);
    td_field(tiling_data_cls, "updateBlockRows", &mk::operators::ScatterUpdateTilingData::updateBlockRows);
    td_field(tiling_data_cls, "numCores", &mk::operators::ScatterUpdateTilingData::numCores);
    td_field(tiling_data_cls, "isFp8", &mk::operators::ScatterUpdateTilingData::isFp8);
    m.def("scatter_update_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::ScatterUpdateTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
