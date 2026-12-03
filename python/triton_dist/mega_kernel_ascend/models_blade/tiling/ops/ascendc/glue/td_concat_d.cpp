// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "concat_D/register/register_concat_D.h"
#include "concat_D/register/op_host/concat_D_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention. ConcatOpTilingData is at
// global scope in the vendor header.
namespace mk::operators {

std::vector<mk::TileSize> Concat2dTilingFunc(
    const OpTilingContext &ctx,
    ::ConcatOpTilingData &tilingData);

}  // namespace mk::operators

void td_register_concat_d_2d(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::ConcatOpTilingData, "ConcatOpTilingData")
    td_field(tiling_data_cls, "totalRows", &::ConcatOpTilingData::totalRows);
    td_field(tiling_data_cls, "x1Col", &::ConcatOpTilingData::x1Col);
    td_field(tiling_data_cls, "x2Col", &::ConcatOpTilingData::x2Col);
    td_field(tiling_data_cls, "yCol", &::ConcatOpTilingData::yCol);
    td_field(tiling_data_cls, "blockRows", &::ConcatOpTilingData::blockRows);
    m.def("concat_d_2d_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::Concat2dTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
