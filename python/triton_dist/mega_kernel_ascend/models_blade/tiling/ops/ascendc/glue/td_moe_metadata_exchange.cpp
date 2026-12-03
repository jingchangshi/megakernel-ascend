// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

// ios: [local_expert_cumsum, expert_cumsum_matrix, comm_shmem]; single tile
// (one core keeps the matrix columns off shared cachelines).
#include "moe_metadata_exchange/register/register_moe_metadata_exchange.h"

namespace mk::operators {

std::vector<mk::TileSize> MoeMetadataExchangeTilingFunc(
    const OpTilingContext &ctx, MoeMetadataExchangeTilingData &tilingData);

}  // namespace mk::operators

void td_register_moe_metadata_exchange(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::MoeMetadataExchangeTilingData, "MoeMetadataExchangeTilingData")
    td_field(tiling_data_cls, "rank", &mk::operators::MoeMetadataExchangeTilingData::rank);
    td_field(tiling_data_cls, "rankSize", &mk::operators::MoeMetadataExchangeTilingData::rankSize);
    td_field(tiling_data_cls, "globalExpertNum", &mk::operators::MoeMetadataExchangeTilingData::globalExpertNum);
    m.def("moe_metadata_exchange_tiling",
          triton_dist::wrap_tiling_func(&mk::operators::MoeMetadataExchangeTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
