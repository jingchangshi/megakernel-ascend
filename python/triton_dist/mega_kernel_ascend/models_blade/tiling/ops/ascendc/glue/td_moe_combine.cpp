// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

// ios: [local_expert_output, expert_cumsum_matrix, returned_output,
//      comm_shmem]; one tile per peer rank (tileNum == rankSize).
#include "moe_combine/register/register_moe_combine.h"

namespace mk::operators {

std::vector<mk::TileSize> MoeCombineTilingFunc(
    const OpTilingContext &ctx, MoeCombineTilingData &tilingData);

}  // namespace mk::operators

void td_register_moe_combine(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::MoeCombineTilingData, "MoeCombineTilingData")
    td_field(tiling_data_cls, "rank", &mk::operators::MoeCombineTilingData::rank);
    td_field(tiling_data_cls, "rankSize", &mk::operators::MoeCombineTilingData::rankSize);
    td_field(tiling_data_cls, "globalExpertNum", &mk::operators::MoeCombineTilingData::globalExpertNum);
    td_field(tiling_data_cls, "localExpertNum", &mk::operators::MoeCombineTilingData::localExpertNum);
    td_field(tiling_data_cls, "sendRows", &mk::operators::MoeCombineTilingData::sendRows);
    td_field(tiling_data_cls, "recvCapacityRows", &mk::operators::MoeCombineTilingData::recvCapacityRows);
    td_field(tiling_data_cls, "hiddenSize", &mk::operators::MoeCombineTilingData::hiddenSize);
    m.def("moe_combine_tiling",
          triton_dist::wrap_tiling_func(&mk::operators::MoeCombineTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
