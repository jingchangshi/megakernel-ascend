// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#ifndef TRITON_DIST_TD_MATMUL_BUDGET_H
#define TRITON_DIST_TD_MATMUL_BUDGET_H

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>

#include "common/matmul_dispatch_tiling.h"

namespace mk::operators::detail {

inline thread_local std::optional<uint64_t> g_td_matmul_dispatch_tile_limit;

struct ScopedMatmulDispatchTileLimit {
    std::optional<uint64_t> prev;
    explicit ScopedMatmulDispatchTileLimit(uint64_t limit)
        : prev(g_td_matmul_dispatch_tile_limit) {
        if (limit > 65535) {
            throw std::invalid_argument("max_tiles must be an integer in [0, 65535]");
        }
        g_td_matmul_dispatch_tile_limit = limit;
    }
    ~ScopedMatmulDispatchTileLimit() {
        g_td_matmul_dispatch_tile_limit = prev;
    }
    ScopedMatmulDispatchTileLimit(const ScopedMatmulDispatchTileLimit &) = delete;
    ScopedMatmulDispatchTileLimit &operator=(const ScopedMatmulDispatchTileLimit &) = delete;
};

inline uint64_t td_matmul_dispatch_tiles(
    uint64_t originalTiles,
    const char *op,
    uint64_t m,
    uint64_t n,
    uint64_t k) {
    if (g_td_matmul_dispatch_tile_limit.has_value()) {
        const uint64_t limit = *g_td_matmul_dispatch_tile_limit;
        return limit == 0 ? originalTiles : std::min(originalTiles, limit);
    }
    return matmulDispatchTiles(originalTiles, op, m, n, k);
}

inline std::optional<uint64_t> td_read_max_tiles_attr(
    const triton_dist::OpTilingContext &ctx) {
    auto it = ctx.attrs.items.find("max_tiles");
    if (it == ctx.attrs.items.end()) {
        return std::nullopt;
    }
    const auto *val = std::get_if<int64_t>(&it->second);
    if (val == nullptr || *val < 0 || *val > 65535) {
        throw std::invalid_argument("max_tiles must be an integer in [0, 65535]");
    }
    return static_cast<uint64_t>(*val);
}

}  // namespace mk::operators::detail

#endif  // TRITON_DIST_TD_MATMUL_BUDGET_H
