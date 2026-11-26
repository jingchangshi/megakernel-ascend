// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#pragma once

// sync points at four uint64 IO slots: scoreboard, target, CSR rows, columns.
inline __aicore__ void tdMkFusionWait(__gm__ uint64_t *sync, int32_t inner) {
    auto *score = reinterpret_cast<__gm__ int32_t *>(sync[0]);
    auto *targets = reinterpret_cast<__gm__ int32_t *>(sync[1]);
    const int32_t target = targets[inner];
    while (AscendC::ReadGmByPassDCache(score + inner) != target) {}
    // Consume exactly this invocation's incoming notifications. The same
    // persistent scoreboard is reusable without a host reset on replay.
    atomicAdd(score + inner, -target);
}

inline __aicore__ void tdMkFusionNotify(__gm__ uint64_t *sync, int32_t inner) {
    auto *score = reinterpret_cast<__gm__ int32_t *>(sync[0]);
    auto *rows = reinterpret_cast<__gm__ int32_t *>(sync[2]);
    auto *columns = reinterpret_cast<__gm__ int32_t *>(sync[3]);
    for (int32_t edge = rows[inner]; edge < rows[inner + 1]; ++edge)
        atomicAdd(score + columns[edge], 1);
}
