// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "moe_gating_topk/register/register_moe_gating_topk.h"
#include "moe_gating_topk/register/op_host/moe_gating_top_k_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> MoeGatingTopKTilingFunc(
    const OpTilingContext &ctx,
    MoeGatingTopKOpArgs &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_moe_gating_topk(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::MoeGatingTopKOpArgs, "MoeGatingTopKOpArgs")
    td_field(tiling_data_cls, "needCoreNum", &mk::operators::MoeGatingTopKOpArgs::needCoreNum);
    td_field(tiling_data_cls, "rowCount", &mk::operators::MoeGatingTopKOpArgs::rowCount);
    td_field(tiling_data_cls, "perCoreRowCount", &mk::operators::MoeGatingTopKOpArgs::perCoreRowCount);
    td_field(tiling_data_cls, "lastCoreRowCount", &mk::operators::MoeGatingTopKOpArgs::lastCoreRowCount);
    td_field(tiling_data_cls, "expertCount", &mk::operators::MoeGatingTopKOpArgs::expertCount);
    td_field(tiling_data_cls, "addBias", &mk::operators::MoeGatingTopKOpArgs::addBias);
    td_field(tiling_data_cls, "k", &mk::operators::MoeGatingTopKOpArgs::k);
    td_field(tiling_data_cls, "kGroup", &mk::operators::MoeGatingTopKOpArgs::kGroup);
    td_field(tiling_data_cls, "groupCount", &mk::operators::MoeGatingTopKOpArgs::groupCount);
    td_field(tiling_data_cls, "perGroupExpertCount", &mk::operators::MoeGatingTopKOpArgs::perGroupExpertCount);
    td_field(tiling_data_cls, "perGroupExpertCountAlign", &mk::operators::MoeGatingTopKOpArgs::perGroupExpertCountAlign);
    td_field(tiling_data_cls, "groupSelectMode", &mk::operators::MoeGatingTopKOpArgs::groupSelectMode);
    td_field(tiling_data_cls, "renorm", &mk::operators::MoeGatingTopKOpArgs::renorm);
    td_field(tiling_data_cls, "normType", &mk::operators::MoeGatingTopKOpArgs::normType);
    td_field(tiling_data_cls, "outFlag", &mk::operators::MoeGatingTopKOpArgs::outFlag);
    td_field(tiling_data_cls, "vmsCount", &mk::operators::MoeGatingTopKOpArgs::vmsCount);
    tiling_data_cls.def_property_readonly(
        "routedScalingFactor", [](const mk::operators::MoeGatingTopKOpArgs &td) { return td.routedScalingFactor; });
    tiling_data_cls.def_property_readonly(
        "eps", [](const mk::operators::MoeGatingTopKOpArgs &td) { return td.eps; });
    td_field(tiling_data_cls, "hashFlag", &mk::operators::MoeGatingTopKOpArgs::hashFlag);
    m.def("moe_gating_topk_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::MoeGatingTopKTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
