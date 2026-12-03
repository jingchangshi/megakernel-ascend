// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "select_v2/register/register_select_v2.h"
#include "select_v2/register/op_host/select_v2_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> SelectV2TilingFunc(
    const OpTilingContext &ctx,
    SelectV2TilingData &tilingData);

}  // namespace mk::operators

void td_register_select_v2(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::SelectV2TilingData, "SelectV2TilingData")
    td_field(tiling_data_cls, "m", &mk::operators::SelectV2TilingData::m);
    td_field(tiling_data_cls, "inner", &mk::operators::SelectV2TilingData::inner);
    td_field(tiling_data_cls, "rowBlock", &mk::operators::SelectV2TilingData::rowBlock);
    td_field(tiling_data_cls, "numCore", &mk::operators::SelectV2TilingData::numCore);
    td_field(tiling_data_cls, "maxChunk", &mk::operators::SelectV2TilingData::maxChunk);
    td_field(tiling_data_cls, "dtypeKey", &mk::operators::SelectV2TilingData::dtypeKey);
    td_field(tiling_data_cls, "elementSize", &mk::operators::SelectV2TilingData::elementSize);
    m.def("select_v2_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::SelectV2TilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
