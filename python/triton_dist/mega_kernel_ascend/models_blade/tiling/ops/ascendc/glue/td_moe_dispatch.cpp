// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

// ios: [expanded_x, expanded_scale, expert_cumsum_matrix,
//      recv_x, recv_scale, local_expert_cumsum, local_active_experts,
//      comm_shmem]; one tile per peer rank (tileNum == rankSize).
#include "moe_dispatch/register/register_moe_dispatch.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> MoeDispatchTilingFunc(
    const OpTilingContext &ctx, MoeDispatchTilingData &tilingData);

}  // namespace mk::operators

void td_register_moe_dispatch(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::MoeDispatchTilingData, "MoeDispatchTilingData")
    td_field(tiling_data_cls, "rank", &mk::operators::MoeDispatchTilingData::rank);
    td_field(tiling_data_cls, "rankSize", &mk::operators::MoeDispatchTilingData::rankSize);
    td_field(tiling_data_cls, "globalExpertNum", &mk::operators::MoeDispatchTilingData::globalExpertNum);
    td_field(tiling_data_cls, "localExpertNum", &mk::operators::MoeDispatchTilingData::localExpertNum);
    td_field(tiling_data_cls, "sendRows", &mk::operators::MoeDispatchTilingData::sendRows);
    td_field(tiling_data_cls, "recvCapacityRows", &mk::operators::MoeDispatchTilingData::recvCapacityRows);
    td_field(tiling_data_cls, "hiddenSize", &mk::operators::MoeDispatchTilingData::hiddenSize);
    td_field(tiling_data_cls, "scaleGroupsPerRow", &mk::operators::MoeDispatchTilingData::scaleGroupsPerRow);
    td_field(tiling_data_cls, "stageScaleOffset", &mk::operators::MoeDispatchTilingData::stageScaleOffset);
    m.def("moe_dispatch_tiling",
          triton_dist::wrap_tiling_func(&mk::operators::MoeDispatchTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
