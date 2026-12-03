// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "swiglu/register/register_swiglu.h"
#include "swiglu/register/op_host/swiglu_forward_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> SwigluForwardTilingFunc(
    const OpTilingContext &ctx,
    TileOps::SwiGluForwardTilingData &opArgs);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_swiglu_forward_2d(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, TileOps::SwiGluForwardTilingData, "SwiGluForwardTilingData")
    td_field(tiling_data_cls, "rowLen", &TileOps::SwiGluForwardTilingData::rowLen);
    td_field(tiling_data_cls, "colLen", &TileOps::SwiGluForwardTilingData::colLen);
    td_field(tiling_data_cls, "rowLenPerTile", &TileOps::SwiGluForwardTilingData::rowLenPerTile);
    td_field(tiling_data_cls, "colLenPerTile", &TileOps::SwiGluForwardTilingData::colLenPerTile);
    td_field(tiling_data_cls, "tileNumPerLine", &TileOps::SwiGluForwardTilingData::tileNumPerLine);
    td_field(tiling_data_cls, "basicRowLen", &TileOps::SwiGluForwardTilingData::basicRowLen);
    td_field(tiling_data_cls, "basicColLen", &TileOps::SwiGluForwardTilingData::basicColLen);
    td_field(tiling_data_cls, "dataType", &TileOps::SwiGluForwardTilingData::dataType);
    m.def("swiglu_forward_2d_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::SwigluForwardTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
