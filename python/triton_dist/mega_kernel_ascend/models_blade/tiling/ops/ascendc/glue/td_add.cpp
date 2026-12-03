// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

// The mk:: shim, included directly -- do not rely on the bundle header to
// pull it in transitively.
#include "register_add.h"
// The tiling ABI struct, included directly
#include "op_host/add_tiling.h"

// The tiling entry, declared directly: the real bundle's register_add.h
// (MK_DECLARE_OP-only per the blade convention) declares neither schema
// nor tiling function -- both live in register_add.cpp. A matching
// redeclaration from a fuller header is legal C++.
namespace mk::operators {

std::vector<mk::TileSize> AddTilingFunc(const mk::OpTilingContext &ctx,
                                        AddOpTilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_add(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::AddOpTilingData, "AddOpTilingData")
    td_field(tiling_data_cls, "numRow", &::AddOpTilingData::numRow);
    td_field(tiling_data_cls, "numCol", &::AddOpTilingData::numCol);
    td_field(tiling_data_cls, "blockRows", &::AddOpTilingData::blockRows);
    td_field(tiling_data_cls, "x2Broadcast", &::AddOpTilingData::x2Broadcast);
    td_field(tiling_data_cls, "dtypeKey", &::AddOpTilingData::dtypeKey);
    m.def("add_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::AddTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
