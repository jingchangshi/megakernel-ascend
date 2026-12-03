// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "moe_finalize_routing_v2/register/register_moe_finalize_routing_v2.h"
#include "moe_finalize_routing_v2/register/op_host/moe_finalize_routing_v2_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> MoeFinalizeRoutingV2TilingFunc(
    const OpTilingContext &ctx,
    MoeFinalizeRoutingV2OpArgs &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_moe_finalize_routing_v2(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::MoeFinalizeRoutingV2OpArgs, "MoeFinalizeRoutingV2OpArgs")
    td_field(tiling_data_cls, "totalCoreNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::totalCoreNum);
    td_field(tiling_data_cls, "usedCoreNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::usedCoreNum);
    td_field(tiling_data_cls, "skip2IsNull", &mk::operators::MoeFinalizeRoutingV2OpArgs::skip2IsNull);
    td_field(tiling_data_cls, "biasRowNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::biasRowNum);
    td_field(tiling_data_cls, "totalRowNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::totalRowNum);
    td_field(tiling_data_cls, "H", &mk::operators::MoeFinalizeRoutingV2OpArgs::H);
    td_field(tiling_data_cls, "normalH", &mk::operators::MoeFinalizeRoutingV2OpArgs::normalH);
    td_field(tiling_data_cls, "unnormalH", &mk::operators::MoeFinalizeRoutingV2OpArgs::unnormalH);
    td_field(tiling_data_cls, "hSliceNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::hSliceNum);
    td_field(tiling_data_cls, "normalK", &mk::operators::MoeFinalizeRoutingV2OpArgs::normalK);
    td_field(tiling_data_cls, "unnormalK", &mk::operators::MoeFinalizeRoutingV2OpArgs::unnormalK);
    td_field(tiling_data_cls, "kSliceNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::kSliceNum);
    td_field(tiling_data_cls, "K", &mk::operators::MoeFinalizeRoutingV2OpArgs::K);
    td_field(tiling_data_cls, "normalCoreHandleNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::normalCoreHandleNum);
    td_field(tiling_data_cls, "normalCoreLoopNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::normalCoreLoopNum);
    td_field(tiling_data_cls, "normalCoreHandleNumPerLoop", &mk::operators::MoeFinalizeRoutingV2OpArgs::normalCoreHandleNumPerLoop);
    td_field(tiling_data_cls, "normalCoreHandleNumTailLoop", &mk::operators::MoeFinalizeRoutingV2OpArgs::normalCoreHandleNumTailLoop);
    td_field(tiling_data_cls, "tailCoreHandleNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::tailCoreHandleNum);
    td_field(tiling_data_cls, "tailCoreLoopNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::tailCoreLoopNum);
    td_field(tiling_data_cls, "tailCoreHandleNumPerLoop", &mk::operators::MoeFinalizeRoutingV2OpArgs::tailCoreHandleNumPerLoop);
    td_field(tiling_data_cls, "tailCoreHandleNumTailLoop", &mk::operators::MoeFinalizeRoutingV2OpArgs::tailCoreHandleNumTailLoop);
    td_field(tiling_data_cls, "tilingKey", &mk::operators::MoeFinalizeRoutingV2OpArgs::tilingKey);
    td_field(tiling_data_cls, "skip1IsNull", &mk::operators::MoeFinalizeRoutingV2OpArgs::skip1IsNull);
    td_field(tiling_data_cls, "dropPadMode", &mk::operators::MoeFinalizeRoutingV2OpArgs::dropPadMode);
    td_field(tiling_data_cls, "scalesIsNull", &mk::operators::MoeFinalizeRoutingV2OpArgs::scalesIsNull);
    td_field(tiling_data_cls, "workSpaceSize", &mk::operators::MoeFinalizeRoutingV2OpArgs::workSpaceSize);
    td_field(tiling_data_cls, "nHParallelMode", &mk::operators::MoeFinalizeRoutingV2OpArgs::nHParallelMode);
    td_field(tiling_data_cls, "scalesDataType", &mk::operators::MoeFinalizeRoutingV2OpArgs::scalesDataType);
    td_field(tiling_data_cls, "roundRoutedBeforeSkip", &mk::operators::MoeFinalizeRoutingV2OpArgs::roundRoutedBeforeSkip);
    m.def("moe_finalize_routing_v2_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::MoeFinalizeRoutingV2TilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
