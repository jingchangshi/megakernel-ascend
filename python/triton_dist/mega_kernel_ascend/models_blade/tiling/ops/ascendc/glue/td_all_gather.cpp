// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

// ios: [x, allgather_ranks, y, shmem_buf]; the kernel reads slots 0/2/3 only,
// slot 1 is a schema shape-carrier. One tile per rank: tile i gathers
// rank i's chunk and scatters it into the token-major y column slice.
// len counts BYTES of one rank's data.
#include "all_gather/register/register_all_gather.h"

namespace mk::operators {
std::vector<mk::TileSize> AllGatherTilingFunc(
    const OpTilingContext &ctx,
    AllGatherOpArgs &opArgs);

}  // namespace mk::operators

namespace {

std::vector<mk::TileSize> AllGatherTilingFuncFlat(
    const mk::OpTilingContext &ctx, AllGatherTilingData &td) {
    mk::operators::AllGatherOpArgs args{};
    args.tilingData = td;
    std::vector<mk::TileSize> tiles =
        mk::operators::AllGatherTilingFunc(ctx, args);
    td = args.tilingData;
    return tiles;
}

}  // namespace

void td_register_all_gather(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, AllGatherTilingData, "AllGatherTilingData")
    td_field(tiling_data_cls, "len", &AllGatherTilingData::len);
    td_field(tiling_data_cls, "rank", &AllGatherTilingData::rank);
    td_field(tiling_data_cls, "rankSize", &AllGatherTilingData::rankSize);
    td_field(tiling_data_cls, "numTokens", &AllGatherTilingData::numTokens);
    m.def("all_gather_tiling",
          triton_dist::wrap_tiling_func(&AllGatherTilingFuncFlat),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
