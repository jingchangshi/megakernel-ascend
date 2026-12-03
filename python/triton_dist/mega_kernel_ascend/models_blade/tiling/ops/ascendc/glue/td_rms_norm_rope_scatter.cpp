// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "rms_norm_rope_scatter/register/register_rms_norm_rope_scatter.h"
#include "rms_norm_rope_scatter/register/op_host/rms_norm_rope_scatter_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> RmsNormRopeScatterTilingFunc(
    const OpTilingContext &ctx,
    rmsNormRope::RmsNormRopeSctterTilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_rms_norm_rope_scatter(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, rmsNormRope::RmsNormRopeSctterTilingData, "RmsNormRopeSctterTilingData")
    td_field(tiling_data_cls, "row", &rmsNormRope::RmsNormRopeSctterTilingData::row);
    td_field(tiling_data_cls, "rmsNormHeadSize", &rmsNormRope::RmsNormRopeSctterTilingData::rmsNormHeadSize);
    td_field(tiling_data_cls, "ropeHeadSize", &rmsNormRope::RmsNormRopeSctterTilingData::ropeHeadSize);
    td_field(tiling_data_cls, "rowTile", &rmsNormRope::RmsNormRopeSctterTilingData::rowTile);
    tiling_data_cls.def_property_readonly(
        "epsilon", [](const rmsNormRope::RmsNormRopeSctterTilingData &td) { return td.epsilon; });
    tiling_data_cls.def_property_readonly(
        "reciprocal", [](const rmsNormRope::RmsNormRopeSctterTilingData &td) { return td.reciprocal; });
    m.def("rms_norm_rope_scatter_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::RmsNormRopeScatterTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
