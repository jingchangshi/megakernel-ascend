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

namespace {
// 32-aligned TN candidates supported by exact-match branches in
// tiled_matmulA5_fp8_transB_matmul_impl. Excludes non-16-aligned TN=24 (which
// causes nonfinite outputs on Ascend950 for shapes like TP=8 N=512) and avoids
// tiny fragmented TN=16/48 tiles when N >= 32.
constexpr int64_t kTdFp82dSafeTN[] = {32, 64, 96, 128, 192, 256, 384};

uint64_t td_fp8_2d_host_tiles(const ::mk::operators::MatmulOpArgsFp8_2d &td) {
    if (td.TM == 0 || td.TN == 0) {
        return 0;
    }
    return ((td.M + td.TM - 1) / td.TM) * ((td.N + td.TN - 1) / td.TN);
}

std::vector<triton_dist::TileSize> td_rebuild_fp8_2d_tiles(
    const ::mk::operators::MatmulOpArgsFp8_2d &tilingData,
    uint64_t hostTiles) {
    const bool useRegularTile = std::getenv("FP8_2D_TILING_REGULAR") != nullptr;
    if (!useRegularTile) {
        return {::mk::repeatedTile(
            "C",
            std::vector<int64_t>{static_cast<int64_t>(tilingData.M),
                                 static_cast<int64_t>(tilingData.N)},
            static_cast<int64_t>(hostTiles))};
    }
    std::vector<int64_t> sizes = {
        static_cast<int64_t>(tilingData.TM),
        static_cast<int64_t>(tilingData.TN),
    };
    return {{"C", std::move(sizes)}};
}

void td_enforce_safe_fp8_2d_tn(
    int64_t effectiveTileCount,
    ::mk::operators::MatmulOpArgsFp8_2d &tilingData,
    std::vector<triton_dist::TileSize> &tiles) {
    if (tilingData.TM > 16 || tilingData.N < 32 || (tilingData.TN % 32 == 0)) {
        return;
    }
    const uint64_t mTiles = (tilingData.M + tilingData.TM - 1) / tilingData.TM;
    uint64_t safeTN = static_cast<uint64_t>(::mk::operators::selectOptimalTN(
        tilingData.N, mTiles, effectiveTileCount, kTdFp82dSafeTN,
        sizeof(kTdFp82dSafeTN) / sizeof(kTdFp82dSafeTN[0])));
    safeTN = std::min(safeTN, tilingData.N);
    tilingData.TN = safeTN;
    tiles = td_rebuild_fp8_2d_tiles(tilingData, td_fp8_2d_host_tiles(tilingData));
}
}  // namespace

static std::vector<triton_dist::TileSize> td_matmulA5_fp8_transB_tiling_with_budget(
    const triton_dist::OpTilingContext &ctx,
    ::mk::operators::MatmulOpArgsFp8_2d &tilingData) {
    auto limit = ::mk::operators::detail::td_read_max_tiles_attr(ctx);
    if (!limit.has_value() && std::getenv("MK_MATMUL_MAX_TILES") != nullptr) {
        limit = ::mk::operators::detail::matmulDispatchTileLimit();
    }
    const bool hasExplicitTileCount =
        ctx.attrs.items.find("tile_count") != ctx.attrs.items.end();

    if (!limit.has_value()) {
        auto tiles = ::mk::operators::MatmulFP8TransBTilingFunc(ctx, tilingData);
        const int64_t effectiveTc = std::max<int64_t>(1, ctx.attrs.get<int64_t>("tile_count", 32));
        td_enforce_safe_fp8_2d_tn(effectiveTc, tilingData, tiles);
        return tiles;
    }

    ::mk::operators::detail::ScopedMatmulDispatchTileLimit scope(*limit);
    triton_dist::OpTilingContext adapted = ctx;
    int64_t effectiveTc = std::max<int64_t>(1, adapted.attrs.get<int64_t>("tile_count", 32));

    if (!hasExplicitTileCount) {
        if (*limit == 0) {
            const uint64_t n = adapted.inputs.size() > 1 && !adapted.inputs[1].shape.empty()
                ? static_cast<uint64_t>(adapted.inputs[1].shape[0]) : 0;
            effectiveTc = static_cast<int64_t>(std::max<uint64_t>(32, (n + 127) / 128));
            adapted.attrs.items["tile_count"] = effectiveTc;
        } else {
            // Treat max_tiles as an upper-bound budget, not a forced split target:
            // keep the aligned natural tiling whenever it already fits within
            // *limit (for *limit <= 32), and only inject tile_count = *limit to
            // shrink when natural tiles exceed the budget or when the caller
            // explicitly raised the budget above the 32-core vendor default.
            ::mk::operators::MatmulOpArgsFp8_2d naturalData{};
            auto naturalTiles = ::mk::operators::MatmulFP8TransBTilingFunc(ctx, naturalData);
            td_enforce_safe_fp8_2d_tn(32, naturalData, naturalTiles);
            if (*limit <= 32 && td_fp8_2d_host_tiles(naturalData) <= *limit) {
                tilingData = naturalData;
                return naturalTiles;
            }
            effectiveTc = static_cast<int64_t>(*limit);
            adapted.attrs.items["tile_count"] = effectiveTc;
        }
    }

    auto tiles = ::mk::operators::MatmulFP8TransBTilingFunc(adapted, tilingData);
    td_enforce_safe_fp8_2d_tn(effectiveTc, tilingData, tiles);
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
