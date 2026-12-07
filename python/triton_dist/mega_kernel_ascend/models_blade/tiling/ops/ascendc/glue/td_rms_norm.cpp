// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "rms_norm/register/register_rms_norm.h"
// add_rms_norm ships an older CANN copy of this header (AsdOps
// namespace) sharing the same include guard; drop the guard so the
// bundle's Mega-namespace header below is processed as well.
#ifdef ASCEND_OPS_RMSNORMFORWARD_TILING_DATA_H
#undef ASCEND_OPS_RMSNORMFORWARD_TILING_DATA_H
#endif
#include "rms_norm/register/op_host/rms_norm_tiling_data.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> RmsNormTilingFunc(
    const OpTilingContext &ctx,
    Mega::RmsNormForwardTilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_rms_norm(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, Mega::RmsNormForwardTilingData, "RmsNormForwardTilingData")
    td_field(tiling_data_cls, "numRow", &Mega::RmsNormForwardTilingData::numRow);
    td_field(tiling_data_cls, "numCol", &Mega::RmsNormForwardTilingData::numCol);
    td_field(tiling_data_cls, "stride", &Mega::RmsNormForwardTilingData::stride);
    td_field(tiling_data_cls, "batchSize", &Mega::RmsNormForwardTilingData::batchSize);
    td_field(tiling_data_cls, "blockFactor", &Mega::RmsNormForwardTilingData::blockFactor);
    td_field(tiling_data_cls, "rowFactor", &Mega::RmsNormForwardTilingData::rowFactor);
    td_field(tiling_data_cls, "ubFactor", &Mega::RmsNormForwardTilingData::ubFactor);
    tiling_data_cls.def_property_readonly(
        "epsilon", [](const Mega::RmsNormForwardTilingData &td) { return td.epsilon; });
    tiling_data_cls.def_property_readonly(
        "avgFactor", [](const Mega::RmsNormForwardTilingData &td) { return td.avgFactor; });
    td_field(tiling_data_cls, "tilingkey", &Mega::RmsNormForwardTilingData::tilingkey);
    td_field(tiling_data_cls, "offset", &Mega::RmsNormForwardTilingData::offset);
    td_field(tiling_data_cls, "tileSize", &Mega::RmsNormForwardTilingData::tileSize);
    m.def("rms_norm_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::RmsNormTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
