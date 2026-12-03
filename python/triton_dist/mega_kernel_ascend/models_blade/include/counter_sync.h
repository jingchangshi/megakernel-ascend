#pragma once

#include <cstdint>

#ifndef MY_COUNTER_MAX_NUM
#define MY_COUNTER_MAX_NUM 8
#endif

constexpr uint32_t TASK_SYNC_MY_COUNT_MASK = 0xFU;
constexpr uint32_t TASK_SYNC_DEP_COUNT_SHIFT = 4U;
constexpr uint32_t TASK_SYNC_DEP_COUNT_MASK = 0x3FFU;
constexpr uint32_t TASK_SYNC_SKIP_SHIFT = 14U;
constexpr uint32_t TASK_SYNC_NEXT_SKIP_SHIFT = 15U;
constexpr uint32_t TASK_SYNC_INLINE_SYNC_SHIFT = 16U;
constexpr uint32_t TASK_SYNC_SKIP_MASK = 1U << TASK_SYNC_SKIP_SHIFT;
constexpr uint32_t TASK_SYNC_NEXT_SKIP_MASK = 1U << TASK_SYNC_NEXT_SKIP_SHIFT;

// Per-tile sync info. myCounter/depList entries are byte offsets from
// countersBase, not pointers; the device rebuilds absolute addresses.
struct __attribute__((aligned(64))) CounterSyncInfo {
    uint16_t myCount;
    uint32_t myCounter[MY_COUNTER_MAX_NUM];
    uint16_t depCount;
    uint16_t skipPreDispatch;
    uint16_t inlineSync;  // Must match builder HostCounterSyncInfo.
    uint16_t nextTileSkipPreDispatch;
    uint32_t depListOffset;
};
