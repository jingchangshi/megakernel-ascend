// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "zeros_like/register/register_zeros_like.h"
#include "zeros_like/register/op_host/zeros_like_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> ZerosLikeTilingFunc(
    const OpTilingContext &ctx,
    ZerosLikeTilingData &tilingData);

}  // namespace mk::operators

void td_register_zeros_like(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::ZerosLikeTilingData, "ZerosLikeTilingData")
    td_field(tiling_data_cls, "numElement", &mk::operators::ZerosLikeTilingData::numElement);
    td_field(tiling_data_cls, "rows", &mk::operators::ZerosLikeTilingData::rows);
    td_field(tiling_data_cls, "inner", &mk::operators::ZerosLikeTilingData::inner);
    td_field(tiling_data_cls, "blockRows", &mk::operators::ZerosLikeTilingData::blockRows);
    td_field(tiling_data_cls, "numCore", &mk::operators::ZerosLikeTilingData::numCore);
    m.def("zeros_like_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::ZerosLikeTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
