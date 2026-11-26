// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#if defined(__DAV_VEC__)
#include "kernel_operator.h"
#include "planned_all_gather.h"

struct TdAllGatherTiling { uint32_t len, rank, rankSize, numTokens; };
static_assert(sizeof(TdAllGatherTiling) == 16);

// IO: x, shape-carrier, y, stage, flags. Keep the source's rank-per-tile copy
// and token-major layout, with the shared read-completion protocol. Flags are owned by
// ShmemPersistent, never placed outside the input-sized stage allocation.
extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_td_mk_all_gather_v4(uint64_t ios, uint64_t args, int32_t tileId, int32_t tileCount) {
    auto *io = reinterpret_cast<__gm__ uint64_t *>(ios);
    auto *tiling = reinterpret_cast<__gm__ TdAllGatherTiling *>(args);
    const uint32_t len = tiling->len, rank = tiling->rank;
    const uint32_t ranks = tiling->rankSize, tokens = tiling->numTokens;
    if (tileId >= ranks) return;
    tdGatherRanks(reinterpret_cast<GM_ADDR>(io[0]), reinterpret_cast<GM_ADDR>(io[2]),
                     reinterpret_cast<GM_ADDR>(io[3]), reinterpret_cast<GM_ADDR>(io[4]),
                     len, rank, ranks, tileId, tokens);
}
extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_td_mk_allgather_rows_v4(uint64_t ios, uint64_t args, int32_t tile, int32_t tiles, int32_t rank, int32_t ranks, int32_t elemBytes) {
    auto *io = reinterpret_cast<__gm__ uint64_t *>(ios);
    auto *a = reinterpret_cast<__gm__ uint32_t *>(args);
    uint32_t rows = a[0], columns = a[1], tileRows = a[2];
    tdGatherRows((GM_ADDR)io[0], (GM_ADDR)io[1], (GM_ADDR)io[2], (GM_ADDR)io[3],
        rows, columns, tileRows, elemBytes, rank, ranks, tile, tiles);
}
#endif
