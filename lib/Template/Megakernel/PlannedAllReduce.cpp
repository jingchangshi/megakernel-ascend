// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#if defined(__DAV_VEC__)
#include "kernel_operator.h"
#include "planned_all_reduce.h"
struct TdAllReduceTiling { uint32_t len, rowSize, rank, rankSize; };
static_assert(sizeof(TdAllReduceTiling) == 16);
extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_td_mk_all_reduce_v4(uint64_t ios, uint64_t args, int32_t tile, int32_t tiles) {
    auto *io = reinterpret_cast<__gm__ uint64_t *>(ios);
    // Read fields in GM without an implicit cross-address-space struct copy.
    auto *t = reinterpret_cast<__gm__ TdAllReduceTiling *>(args);
    // Balanced element slices retain the source's rank-order reduction while
    // covering the tail that len/ranks truncation used to drop.
    uint32_t start = uint64_t(t->len) * tile / tiles;
    uint32_t end = uint64_t(t->len) * (tile + 1) / tiles;
    tdAllReduce<bfloat16_t>((GM_ADDR)io[0], (GM_ADDR)io[1], (GM_ADDR)io[2], (GM_ADDR)io[3],
        t->len, start, end - start, t->rank, t->rankSize, tile, tiles);
}
extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_td_mk_allreduce_tiles_v4(uint64_t ios, uint64_t args, int32_t tile, int32_t tiles, int32_t rank, int32_t ranks) {
    auto *io = reinterpret_cast<__gm__ uint64_t *>(ios);
    auto *a = reinterpret_cast<__gm__ uint32_t *>(args);
    uint32_t n = a[0], width = a[1], start = tile * width;
    uint32_t count = n - start < width ? n - start : width;
    tdAllReduce<bfloat16_t>((GM_ADDR)io[0], (GM_ADDR)io[3], (GM_ADDR)io[1], (GM_ADDR)io[2],
        n, start, count, rank, ranks, tile, tiles);
}
#endif
