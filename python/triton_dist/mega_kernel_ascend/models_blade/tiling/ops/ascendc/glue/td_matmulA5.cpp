// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"
#include "td_matmul_budget.h"

// The embedded register source defines a weak extern "C"
// __dso_handle, which conflicts with pybind11 headers already
// included in this TU: rename the vestigial definition away.
#define __dso_handle vendor_dso_handle_a5
// clampToSupportedTN is a non-static free helper that c2b53233 also
// defines in matmulA5_fp8_2d's register -- rename per embedded section
// so the shared TU holds one copy per op.
#define clampToSupportedTN clampToSupportedTN_matmulA5
#define matmulDispatchTiles td_matmul_dispatch_tiles
#include "matmulA5/register/register_matmulA5.cpp"
#undef matmulDispatchTiles
#undef clampToSupportedTN
#undef __dso_handle
// Embedded register TU (static tiling funcs, see
// _glue_matmul_mxfp8.cpp). Binds mk::operators::MatmulOpArgs for the
// whole module; matmulA5_fp8_2d's glue reuses it without re-binding.
using triton_dist::td_field;

void td_register_matmulA5(pybind11::module_& m);
void td_register_matmul_lmheadA5(pybind11::module_& m);
void td_register_matmulA5_f32_bf16(pybind11::module_& m);

void td_register_matmulA5(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::mk::operators::MatmulOpArgs,
                                 "MatmulOpArgs")
    td_field(tiling_data_cls, "M", &::mk::operators::MatmulOpArgs::M);
    td_field(tiling_data_cls, "N", &::mk::operators::MatmulOpArgs::N);
    td_field(tiling_data_cls, "K", &::mk::operators::MatmulOpArgs::K);
    td_field(tiling_data_cls, "TM", &::mk::operators::MatmulOpArgs::TM);
    td_field(tiling_data_cls, "TN", &::mk::operators::MatmulOpArgs::TN);
    m.def("matmulA5_tiling",
          triton_dist::wrap_tiling_func<mk::operators::MatmulOpArgs>(
              &::mk::operators::MatmulTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

static std::vector<triton_dist::TileSize> td_matmul_lmheadA5_tiling_with_budget(
    const triton_dist::OpTilingContext &ctx,
    ::mk::operators::MatmulOpArgs &tilingData) {
    auto limit = ::mk::operators::detail::td_read_max_tiles_attr(ctx);
    std::optional<::mk::operators::detail::ScopedMatmulDispatchTileLimit> scope;
    triton_dist::OpTilingContext adapted = ctx;
    if (limit.has_value()) {
        if (adapted.attrs.items.find("tile_count") == adapted.attrs.items.end() && *limit > 0) {
            adapted.attrs.items["tile_count"] = static_cast<int64_t>(*limit);
        }
        scope.emplace(*limit);
    }
    ::mk::operators::MatmulLmHeadTilingFunc(adapted, tilingData);
    const uint64_t hostTiles = (tilingData.TM > 0 && tilingData.TN > 0)
        ? (((tilingData.M + tilingData.TM - 1) / tilingData.TM) *
           ((tilingData.N + tilingData.TN - 1) / tilingData.TN))
        : 0;
    const uint64_t dispatched = ::mk::operators::detail::td_matmul_dispatch_tiles(
        hostTiles, "matmul_lmheadA5", tilingData.M, tilingData.N, tilingData.K);
    return {::mk::repeatedTile(
        "C",
        std::vector<int64_t>{static_cast<int64_t>(tilingData.M),
                             static_cast<int64_t>(tilingData.N)},
        static_cast<int64_t>(dispatched))};
}

void td_register_matmul_lmheadA5(pybind11::module_& m) {
    m.def("matmul_lmheadA5_tiling",
          triton_dist::wrap_tiling_func(&td_matmul_lmheadA5_tiling_with_budget),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

static std::vector<triton_dist::TileSize> td_matmulA5_f32_bf16_tiling_with_budget(
    const triton_dist::OpTilingContext &ctx,
    ::mk::operators::MatmulOpArgs &tilingData) {
    auto limit = ::mk::operators::detail::td_read_max_tiles_attr(ctx);
    if (limit.has_value()) {
        triton_dist::OpTilingContext adapted = ctx;
        if (adapted.attrs.items.find("tile_count") == adapted.attrs.items.end() && *limit > 0) {
            adapted.attrs.items["tile_count"] = static_cast<int64_t>(*limit);
        }
        ::mk::operators::detail::ScopedMatmulDispatchTileLimit scope(*limit);
        return ::mk::operators::MatmulF32Bf16TilingFunc(adapted, tilingData);
    }
    return ::mk::operators::MatmulF32Bf16TilingFunc(ctx, tilingData);
}

void td_register_matmulA5_f32_bf16(pybind11::module_& m) {
    m.def("matmulA5_f32_bf16_tiling",
          triton_dist::wrap_tiling_func(&td_matmulA5_f32_bf16_tiling_with_budget),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
