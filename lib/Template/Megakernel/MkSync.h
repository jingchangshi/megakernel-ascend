#pragma once

/**
 * @file MkSync.h
 * @brief Device-side pre-dispatch synchronization wrappers.
 *
 * The generated Triton dispatcher owns the single cross-op sync point:
 *   mk_sync_wait -> compute -> notify_cond -> notify_downstream
 * CounterSyncInfo is the shared host/device ABI.
 */
#include "kernel_operator.h"
#include "counter_sync.h"

extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_mk_sync_wait(uint64_t counters, uint64_t infoAddress,
                                    uint32_t syncMeta) {
    // skipPreDispatch: the producer already guaranteed readiness.
    if (infoAddress == 0 || (syncMeta & TASK_SYNC_SKIP_MASK)) return;
    auto *info = reinterpret_cast<__gm__ CounterSyncInfo *>(infoAddress);
    auto *base = reinterpret_cast<__gm__ uint8_t *>(counters);
    const uint32_t count = syncMeta & TASK_SYNC_MY_COUNT_MASK;
    for (uint32_t i = 0; i < count; ++i) {
        auto *counter = reinterpret_cast<__gm__ int32_t *>(base + info->myCounter[i]);
        while (AscendC::ReadGmByPassDCache(counter) != 0) {}
    }
}

extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_notify_downstream(uint64_t infoAddress, uint32_t depCount,
                                        uint64_t counters) {
    if (infoAddress == 0) return;
    auto *info = reinterpret_cast<__gm__ CounterSyncInfo *>(infoAddress);
    auto *base = reinterpret_cast<__gm__ uint8_t *>(counters);
    auto *deps = reinterpret_cast<__gm__ uint32_t *>(base + info->depListOffset);
    for (uint32_t i = 0; i < depCount; ++i) {
        atomicAdd(reinterpret_cast<__gm__ int32_t *>(base + deps[i]), -1);
    }
}
