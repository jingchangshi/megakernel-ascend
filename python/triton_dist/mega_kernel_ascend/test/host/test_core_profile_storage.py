# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Exercise native profiling storage across Session replays without an NPU."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[5]
DRIVER = ROOT / 'python/triton_dist/mega_kernel_ascend/models_blade/driver.cpp'


class CoreProfileStorageTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('g++'), 'g++ required')
    def test_graph_isolation_replay_reset_and_completion_validation(self):
        source = DRIVER.read_text()
        start = source.index('static void allocate_core_profile(')
        end = source.index('static void prepare_context(', start)
        helpers = source[start:end]
        with tempfile.TemporaryDirectory(prefix='td-profile-storage-') as tmp:
            cpp, binary = Path(tmp) / 'test.cpp', Path(tmp) / 'test'
            cpp.write_text(PREAMBLE + helpers + MAIN)
            subprocess.run(['g++', '-std=c++17', '-Wall', '-Wextra', '-Werror',
                            '-I', str(ROOT), str(cpp), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True, capture_output=True)


PREAMBLE = r'''
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include "python/triton_dist/mega_kernel_ascend/models_blade/include/utils.h"
#undef MK_ASSERT
#define MK_ASSERT(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (0)
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 1, ACL_MEMCPY_DEVICE_TO_HOST = 2;
int allocations = 0, resets = 0;
int aclrtMalloc(void **ptr, size_t bytes, int) {
    ++allocations; *ptr = std::malloc(bytes); return *ptr ? 0 : -1;
}
int aclrtMallocHost(void **ptr, size_t bytes) { return aclrtMalloc(ptr, bytes, 0); }
int aclrtMemsetAsync(void *ptr, size_t bytes, int value, size_t count, void *) {
    assert(count <= bytes); ++resets; std::memset(ptr, value, count); return 0;
}
int aclrtMemcpyAsync(void *dst, size_t bytes, const void *src, size_t count, int, void *) {
    assert(count <= bytes); std::memcpy(dst, src, count); return 0;
}
int aclrtMemcpy(void *dst, size_t bytes, const void *src, size_t count, int kind) {
    return aclrtMemcpyAsync(dst, bytes, src, count, kind, nullptr);
}
struct DeviceResources { int aicDim = 1, aivDim = 2; void *aicStream = nullptr; };
struct GraphContext {
    std::shared_ptr<DeviceResources> device;
    void *aicProfSts = nullptr, *aicProfInitialHeader = nullptr;
};
'''

MAIN = r'''
int main() {
    auto device = std::make_shared<DeviceResources>();
    GraphContext first{device}, second{device};
    allocate_core_profile(first);
    void *firstBuffer = first.aicProfSts;
    allocate_core_profile(first);
    assert(allocations == 2 && first.aicProfSts == firstBuffer);
    allocate_core_profile(second);
    assert(allocations == 4 && first.aicProfSts != second.aicProfSts);
    reset_core_profile(first);
    auto *metrics = static_cast<Metrics *>(first.aicProfSts);
    for (int i = 0; i < 3; ++i)
        assert(metrics[i].taskCount == 0 && metrics[i].isMetricStop == 1);
    bool rejectedEmpty = false;
    try { validate_core_profile(first); }
    catch (const std::runtime_error &) { rejectedEmpty = true; }
    assert(rejectedEmpty);
    metrics[0].taskCount = 123;
    metrics[0].tasks[0].execStart = 99;
    validate_core_profile(first);
    reset_core_profile(second);
    assert(metrics[0].taskCount == 123); // another graph cannot reset this graph
    reset_core_profile(first);
    assert(resets == 3 && metrics[0].taskCount == 0);
    assert(metrics[0].tasks[0].execStart == 0); // no stale replay records
    metrics[0].taskCount = AICORE_MAX_EVENT_NUMS;
    validate_core_profile(first); // full buffer is valid, with saturation reported
    metrics[0].isMetricStop = 0;
    bool rejectedIncomplete = false;
    try { validate_core_profile(first); }
    catch (const std::runtime_error &) { rejectedIncomplete = true; }
    assert(rejectedIncomplete);
    // Unselected replays only touch the gate. The next selected replay
    // clears stale headers and waits for each active worker to publish.
    metrics[0].tasks[0].execStart = 77;
    metrics[2].isMetricStop = 1;
    prepare_benchmark_profile(first, false);
    assert(metrics[0].align[0] != 0 && metrics[0].tasks[0].execStart == 77);
    assert(metrics[2].isMetricStop == 1 && resets == 4);
    prepare_benchmark_profile(first, true);
    assert(metrics[0].align[0] == 0 && metrics[0].tasks[0].execStart == 0);
    assert(metrics[2].isMetricStop == 0 && resets == 5);
    for (auto *graph : {&first, &second}) {
        std::free(graph->aicProfSts);
        std::free(graph->aicProfInitialHeader);
    }
}
'''

if __name__ == '__main__':
    unittest.main()
