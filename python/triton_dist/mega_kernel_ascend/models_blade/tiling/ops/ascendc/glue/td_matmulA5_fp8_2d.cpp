// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include <cstdlib>

#include "td_glue.h"
#include "td_matmul_budget.h"

// The embedded register source defines a weak extern "C"
// __dso_handle, which conflicts with pybind11 headers already
// included in this TU: rename the vestigial definition away.
#define __dso_handle vendor_dso_handle_fp8_2d
#define MatmulOpArgs MatmulOpArgsFp8_2d
#define TritonOperator TritonOperatorFp8_2d
#define clampToSupportedTN clampToSupportedTN_matmulA5_fp8_2d
#define matmulDispatchTiles td_matmul_dispatch_tiles
#include "matmulA5_fp8_2d/register/register_matmulA5_fp8_2d.cpp"
#undef matmulDispatchTiles
#undef clampToSupportedTN
#undef MatmulOpArgs
#undef TritonOperator
#undef __dso_handle
// Embedded register TU (static tiling funcs). mk::operators::
// MatmulOpArgs has the same layout as matmulA5's and is bound ONCE in
// _glue_matmulA5.cpp; this TU only adds the tiling entry.
using triton_dist::td_field;

static std::vector<triton_dist::TileSize> td_matmulA5_fp8_transB_tiling_with_budget(
    const triton_dist::OpTilingContext &ctx,
    ::mk::operators::MatmulOpArgsFp8_2d &tilingData) {
    auto limit = ::mk::operators::detail::td_read_max_tiles_attr(ctx);
    if (!limit.has_value() && std::getenv("MK_MATMUL_MAX_TILES") != nullptr) {
        limit = ::mk::operators::detail::matmulDispatchTileLimit();
    }
    if (limit.has_value()) {
        triton_dist::OpTilingContext adapted = ctx;
        if (adapted.attrs.items.find("tile_count") == adapted.attrs.items.end()) {
            const uint64_t n = adapted.inputs.size() > 1 && !adapted.inputs[1].shape.empty()
                ? static_cast<uint64_t>(adapted.inputs[1].shape[0]) : 0;
            const int64_t tc = (*limit == 0)
                ? static_cast<int64_t>(std::max<uint64_t>(32, (n + 127) / 128))
                : static_cast<int64_t>(*limit);
            adapted.attrs.items["tile_count"] = tc;
        }
        ::mk::operators::detail::ScopedMatmulDispatchTileLimit scope(*limit);
        auto tiles = ::mk::operators::MatmulFP8TransBTilingFunc(adapted, tilingData);
        if (*limit > 0 && tiles.size() == 1 &&
            std::holds_alternative<triton_dist::RepeatedTile>(tiles[0].sizes)) {
            const auto &rep = std::get<triton_dist::RepeatedTile>(tiles[0].sizes);
            if (rep.repeat > static_cast<std::int64_t>(*limit)) {
                return {::mk::repeatedTile(
                    tiles[0].outputName, rep.tileSizes,
                    static_cast<std::int64_t>(*limit))};
            }
        }
        return tiles;
    }
    return ::mk::operators::MatmulFP8TransBTilingFunc(ctx, tilingData);
}

void td_register_matmulA5_fp8_transB(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::mk::operators::MatmulOpArgsFp8_2d,
                                 "MatmulOpArgsFp8_2d")
    td_field(tiling_data_cls, "M", &::mk::operators::MatmulOpArgsFp8_2d::M);
    td_field(tiling_data_cls, "N", &::mk::operators::MatmulOpArgsFp8_2d::N);
    td_field(tiling_data_cls, "K", &::mk::operators::MatmulOpArgsFp8_2d::K);
    td_field(tiling_data_cls, "TM", &::mk::operators::MatmulOpArgsFp8_2d::TM);
    td_field(tiling_data_cls, "TN", &::mk::operators::MatmulOpArgsFp8_2d::TN);
    m.def("matmulA5_fp8_transB_tiling",
          triton_dist::wrap_tiling_func(&td_matmulA5_fp8_transB_tiling_with_budget),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
