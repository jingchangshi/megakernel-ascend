// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#pragma once

// Native megakernel Metrics/TaskStat wire layout. Keep the assertions in TD's
// launcher in sync. Each persistent worker owns exactly one of these buffers.
// Must match the native AICORE_MAX_EVENT_NUMS and Python PROFILE_MAX_TASKS.
constexpr int32_t kTdCoreMaxTaskRecords = 10000;

struct TdCoreTaskStat {
    int16_t opId;
    int16_t tileId;
    int32_t reserved;
    int64_t execStart;
    int64_t execEnd;
    int64_t padding[5];
};
struct TdCoreMetrics {
    int64_t taskCount;
    int64_t isMetricStop;
    int64_t padding[6];
    TdCoreTaskStat tasks[kTdCoreMaxTaskRecords];
};
static_assert(sizeof(TdCoreTaskStat) == 64, "TaskStat ABI drift");
static_assert(sizeof(TdCoreMetrics) == 640064, "Metrics ABI drift");

extern "C" {
// The benchmark worker already drains the preceding tile and synchronizes
// the current tile before its end sample. Leave GM untouched between ticks.
__aicore__ __attribute__((always_inline)) int64_t
_mlir_ciface_dtile_profile_clock() {
    return get_sys_cnt();
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_profile_record(uint64_t address, int32_t index,
                                 int32_t opId, int32_t tileId,
                                 int64_t begin, int64_t end) {
    auto *metrics = reinterpret_cast<__gm__ TdCoreMetrics *>(address);
    if (!metrics || index < 0 || index >= kTdCoreMaxTaskRecords) return;
    // Only this worker owns this line. Publish the count once in finish.
    auto *stat = &metrics->tasks[index];
    stat->opId = static_cast<int16_t>(opId);
    stat->tileId = static_cast<int16_t>(tileId);
    stat->execStart = begin;
    stat->execEnd = end;
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_profile_begin(uint64_t address, int32_t index,
                                int32_t opId, int32_t tileId) {
    auto *metrics = reinterpret_cast<__gm__ TdCoreMetrics *>(address);
    if (!metrics || index < 0 || index >= kTdCoreMaxTaskRecords) return;
    // Drain preceding work before sampling the scalar system counter.
    pipe_barrier(PIPE_ALL);
    auto *stat = &metrics->tasks[index];
    stat->opId = static_cast<int16_t>(opId);
    stat->tileId = static_cast<int16_t>(tileId);
    stat->execStart = get_sys_cnt();
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_profile_end(uint64_t address, int32_t index) {
    auto *metrics = reinterpret_cast<__gm__ TdCoreMetrics *>(address);
    if (!metrics || index < 0 || index >= kTdCoreMaxTaskRecords) return;
    // The generated worker executes its completion barrier before this call.
    metrics->tasks[index].execEnd = get_sys_cnt();
    metrics->taskCount = index + 1;
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_dtile_profile_finish(uint64_t address, int32_t count) {
    auto *metrics = reinterpret_cast<__gm__ TdCoreMetrics *>(address);
    if (!metrics) return;
    pipe_barrier(PIPE_ALL);
    const int32_t recorded = count < kTdCoreMaxTaskRecords ? count : kTdCoreMaxTaskRecords;
    for (int32_t i = 0; i < recorded; ++i) {
        dcci(&metrics->tasks[i], SINGLE_CACHE_LINE, CACHELINE_OUT);
    }
    metrics->taskCount = recorded;
    // Publish records before announcing completion to the AICPU reader.
    pipe_barrier(PIPE_ALL);
    metrics->isMetricStop = 1;
    dcci(metrics, SINGLE_CACHE_LINE, CACHELINE_OUT);
}
}
