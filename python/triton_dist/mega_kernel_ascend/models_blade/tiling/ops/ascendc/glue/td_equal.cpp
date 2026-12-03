// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "equal/register/register_equal.h"
#include "equal/register/op_host/equal_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> EqualTilingFunc(
    const OpTilingContext &ctx,
    EqualTilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_equal(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::EqualTilingData, "EqualTilingData")
    td_field(tiling_data_cls, "scalarValue", &mk::operators::EqualTilingData::scalarValue);
    td_field(tiling_data_cls, "numElement", &mk::operators::EqualTilingData::numElement);
    td_field(tiling_data_cls, "blockSize", &mk::operators::EqualTilingData::blockSize);
    td_field(tiling_data_cls, "numCore", &mk::operators::EqualTilingData::numCore);
    m.def("equal_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::EqualTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
