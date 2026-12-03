// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

// ios: [x, y, stage_shmem, sync_shmem]; tile i reduces chunk i of the
// row-split. len counts ELEMENTS (bf16-only kernel).
#include "all_reduce/register/register_all_reduce.h"

namespace mk::operators {

std::vector<mk::TileSize> AllReduceTilingFunc(
    const OpTilingContext &ctx,
    AllReduceOpArgs &opArgs);

}  // namespace mk::operators

namespace {

std::vector<mk::TileSize> AllReduceTilingFuncFlat(
    const mk::OpTilingContext &ctx, AllReduceTilingData &td) {
    mk::operators::AllReduceOpArgs args{};
    args.tilingData = td;
    std::vector<mk::TileSize> tiles =
        mk::operators::AllReduceTilingFunc(ctx, args);
    td = args.tilingData;
    return tiles;
}

}  // namespace

void td_register_all_reduce(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, AllReduceTilingData, "AllReduceTilingData")
    td_field(tiling_data_cls, "len", &AllReduceTilingData::len);
    td_field(tiling_data_cls, "rowSize", &AllReduceTilingData::rowSize);
    td_field(tiling_data_cls, "rank", &AllReduceTilingData::rank);
    td_field(tiling_data_cls, "rankSize", &AllReduceTilingData::rankSize);
    m.def("all_reduce_tiling",
          triton_dist::wrap_tiling_func(&AllReduceTilingFuncFlat),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
