#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <TritonDistributed/OpGraph.h>
#include <TritonDistributed/TileGraph.h>
#include "launch_plan.h"
#include "cb_ctx.h"
#include "logger.h"
#include "print_callback.h"
#include "skip_inactive_callback.h"
#include "utils.h"

#include "runtime/runtime/kernel.h"
#include "runtime/runtime/dev.h"
#include <driver/ascend_hal.h>
#include "runtime/runtime/rt_ffts.h"
#include "acl/acl_rt.h"

#include "securec.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include "aicpu_profile_config.h"
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <dlfcn.h>
#include <memory>
#include <mutex>

namespace py = pybind11;
#ifdef ENABLE_TENSOR_DUMP
inline constexpr bool kTensorDumpEnabled = true;
#else
inline constexpr bool kTensorDumpEnabled = false;
#endif

// Runtime errors must stop launch, including partial allocation failures.
#undef MK_ASSERT
#define MK_ASSERT(expr) do { if (!(expr)) throw std::runtime_error("Ascend runtime check failed: " #expr); } while (0)

static bool aicore_profiling_enabled() {
    const char *enabled = std::getenv("ENABLE_PROFILE_AICORE");
    return enabled && (!strcasecmp(enabled, "on") || !strcasecmp(enabled, "true") || !strcmp(enabled, "1"));
}

static bool mk_driver_verbose() {
    const char *enabled = std::getenv("MK_DRIVER_VERBOSE");
    return enabled && (!strcasecmp(enabled, "on") || !strcasecmp(enabled, "true") || !strcmp(enabled, "1"));
}

// ════════════════════════════════════════════════════════════════════════════
// GraphContext + globals
// ════════════════════════════════════════════════════════════════════════════
// Max devices this process can drive; real device count comes from
// aclrtGetDeviceCount() and must not exceed this capacity.
inline constexpr uint32_t kMaxDeviceNum = 16;
struct tagRegBaseAddr {
    bool flag;
    uint64_t regBaseAddr;
    tagRegBaseAddr() : flag(false), regBaseAddr(0) {}
};
tagRegBaseAddr regBaseAddrArray[kMaxDeviceNum];

// Resources are owned at the same levels as the source runtime. Graph state
// stays resident; activation only selects an existing graph ID.
struct GraphContext;
struct RegisteredKernel {
    std::string code;
    std::string stubName;
    int kernelType = 0;
    void *binaryHandle = nullptr;
    size_t functionStub = 0; // address must remain stable until unregister
};
struct HostStaging {
    void *data = nullptr;
    size_t capacity = 0;
    GraphContext *copyingGraph = nullptr; // cleared before graph destruction
};
struct DeviceResources {
    uint32_t devId = 0;
    uint32_t physicalId = 0;
    aclrtStream aicStream = nullptr;
    void *aicLocal = nullptr;
    void *syncBlockLock = nullptr;
    int64_t aicDim = 0, aivDim = 0;
    std::vector<uint64_t> registers;
    bool registersCached = false;
    std::unordered_map<uint64_t, GraphContext *> graphs;
    std::unordered_multimap<size_t, std::shared_ptr<RegisteredKernel>> kernels;
    std::shared_ptr<HostStaging> staging;
    uint64_t activeGraphId = 0;
    int (*unregisterBinary)(void *) = nullptr;
    int (*abortStream)(aclrtStream) = nullptr;

    void release();
};
struct GraphContext {
    void *aicProfSts = nullptr;
    void *aicProfInitialHeader = nullptr;
    int profileLevel = 0;
    bool profileCore = false;
    std::shared_ptr<DeviceResources> device;
    std::shared_ptr<RegisteredKernel> kernel;
    uint64_t graphId = 0;
    aclrtEvent ev = nullptr;
    aclrtEvent doneEv = nullptr;
    aclrtEvent inputReadyEv = nullptr;
    aclrtEvent uploadEv = nullptr;
    bool uploadPending = false, uploadUntracked = false;
    void *aicCtx = nullptr;
    void *cbData = nullptr;
    std::string callbackIdentity;
    uint32_t callbackContext = 0;
    void *condRegion = nullptr;
    bool resetSyncBlockLock = true;
    uint64_t cbDependScoreBoardOffset = 0;
    uint64_t cbDependScoreBoardSize = 0;
    bool ctxCopied = false;
    bool cbDataCopied = false;
    bool scoreboardPreCleared = false;
    uint32_t ioTableOffset = 0;
    uint32_t tilingTableOffset = 0;
    size_t tilingTableBytes = 0;
    size_t contextBytes = 0;
    size_t cbDataCapacity = 0;
    size_t contextUploads = 0, callbackUploads = 0;
};

// Recursive for session teardown -> last BufferManager owner destruction.
static std::recursive_mutex g_launchMutex;
static std::unordered_set<int> g_failedDevices;
static std::unordered_map<int, std::shared_ptr<DeviceResources>> g_devices;
static std::weak_ptr<HostStaging> g_hostStaging;
// The device-side manager has no unload operation and outlives graph/device
// buffers. Preserve its per-device load registry across the last graph close.
static std::array<std::unordered_set<std::string>, kMaxDeviceNum> g_loadedCallbacks;
static uint64_t g_nextGraphId = 1; // zero marks a device with no active graph
static uint64_t g_kernelSerial = 0;

// ABI guards: these layouts must stay in lockstep with the aicpu runtime
// (libaicpu_manager.so / libprint_callback.so) and with the Triton mirrors in
// kernels/task_context_blade.py.
static_assert(offsetof(TaskEle, dispatchHeader) == 8, "TaskEle ABI drift");
static_assert(offsetof(TaskEle, launchMeta) == 16, "TaskEle ABI drift");
static_assert(offsetof(TaskEle, data) == 24, "TaskEle ABI drift");
static_assert(offsetof(TaskEle, dependInfo) == 32, "TaskEle ABI drift");
static_assert(offsetof(TaskEle, addr) == 40, "TaskEle ABI drift");
static_assert(offsetof(TaskEle, mix_aiv_offset) == 48, "TaskEle ABI drift");
static_assert(offsetof(TaskEle, args_offset) == 56, "TaskEle ABI drift");
static_assert(sizeof(TaskEle) == 64, "TaskEle ABI drift");
static_assert(offsetof(OpCtx, syncMeta) == 32, "OpCtx ABI drift");
static_assert(offsetof(AicCtx, cbHash) == 24, "AicCtx ABI drift");
static_assert(offsetof(AicCtx, countersBase) == 72, "AicCtx ABI drift");
// OpCtx is aligned(64), so the flexible opCtx[] member lands on the next
// 64B boundary after countersBase (72+8=80 -> 128).
static_assert(offsetof(AicCtx, opCtx) == 128, "AicCtx ABI drift");
static_assert(offsetof(AicLocal, condAddr) == 24, "AicLocal.condAddr ABI drift");
static_assert(offsetof(AicLocal, ring) == 64, "AicLocal.ring ABI drift");
static_assert(sizeof(AicLocal) == 64 + TASK_RING_SIZE * 64, "AicLocal ABI drift");
static_assert(sizeof(CounterSyncInfo) == 64, "CounterSyncInfo ABI drift");
static_assert(sizeof(triton_dist::HostCounterSyncInfo) == sizeof(CounterSyncInfo), "counter ABI drift");
#define CHECK_COUNTER_FIELD(field) static_assert(offsetof(triton_dist::HostCounterSyncInfo, field) == offsetof(CounterSyncInfo, field), "counter ABI drift: " #field)
CHECK_COUNTER_FIELD(myCount);
CHECK_COUNTER_FIELD(myCounter);
CHECK_COUNTER_FIELD(depCount);
CHECK_COUNTER_FIELD(skipPreDispatch);
CHECK_COUNTER_FIELD(inlineSync);
CHECK_COUNTER_FIELD(nextTileSkipPreDispatch);
CHECK_COUNTER_FIELD(depListOffset);
#undef CHECK_COUNTER_FIELD
#ifdef ENABLE_PLATFORM_A5
static_assert(offsetof(AicpuCtxArgs, condRegion) == 1024, "AicpuCtxArgs.condRegion ABI drift");
static_assert(offsetof(AicpuCtxArgs, graphId) == 1032, "AicpuCtxArgs.graphId ABI drift");
static_assert(offsetof(AicpuCtxArgs, profileEvents) == 1040, "AicpuCtxArgs.profileEvents ABI drift");
static_assert(offsetof(AicpuCtxArgs, profileCounts) == 1048, "AicpuCtxArgs.profileCounts ABI drift");
static_assert(offsetof(AicpuCtxArgs, kernel_type) == 1056, "AicpuCtxArgs.kernel_type ABI drift");
#endif

static uint32_t get_device_count()
{
    uint32_t count = 0;
    if (aclrtGetDeviceCount(&count) != ACL_SUCCESS || count == 0) {
        printf("aclrtGetDeviceCount failed, fallback to %u\n", kMaxDeviceNum);
        return kMaxDeviceNum;
    }
    if (count > kMaxDeviceNum) {
        printf("device count %u exceeds capacity %u\n", count, kMaxDeviceNum);
        count = kMaxDeviceNum;
    }
    return count;
}

static uint32_t physical_device_id(uint32_t logicalDeviceId)
{
    int32_t physical = static_cast<int32_t>(logicalDeviceId);
    if (aclrtGetPhyDevIdByLogicDevId(static_cast<int32_t>(logicalDeviceId), &physical) != ACL_SUCCESS) {
        printf("aclrtGetPhyDevIdByLogicDevId(logical=%u) failed; using logical id\n", logicalDeviceId);
        return logicalDeviceId;
    }
    return static_cast<uint32_t>(physical);
}

uint64_t get_register_base_addr(int32_t deviceId, uint32_t physicalId)
{
    if (deviceId < 0 || static_cast<uint32_t>(deviceId) >= get_device_count()) {
        mk_err("Invalid device ID %d.\n", deviceId);
        return 0;
    }

    if (regBaseAddrArray[deviceId].flag == true) {
        mk_info("register base addr 0x%" PRIx64 ".\n", regBaseAddrArray[deviceId].regBaseAddr);
        return regBaseAddrArray[deviceId].regBaseAddr;
    }

    auto halFunc = (int (*)(int type, void *paramValue, size_t paramValueSize, void *outValue,
                            size_t *outSizeRet))dlsym(nullptr, "halMemCtl");
    if (halFunc == nullptr) {
        mk_err("Hal function not found.");
        return 0;
    }

    struct AddrMapInPara inMapPara;
    struct AddrMapOutPara outMapPara;
    inMapPara.devid = physicalId;
    inMapPara.addr_type = ADDR_MAP_TYPE_REG_AIC_CTRL;  // ADDR_MAP_TYPE_REG_AIC_CTRL == 2
    auto ret = halFunc(0, reinterpret_cast<void *>(&inMapPara), sizeof(struct AddrMapInPara),
                       reinterpret_cast<void *>(&outMapPara), nullptr);
    if (ret != 0) {
        mk_err("Map reg addr fail, maybe others are using current device. (ret=%d)\n", ret);
        return 0;
    }
    regBaseAddrArray[deviceId].regBaseAddr = outMapPara.ptr;
    regBaseAddrArray[deviceId].flag = true;
    return outMapPara.ptr;
}

// AICORE count for the current A5 device.
// TODO: query at runtime via rtGetDeviceInfo(devId, RT_MODULE_TYPE_AICORE,
//       INFO_TYPE_CORE_NUM, &n); returns the DAV_3510 constant for now.
static uint32_t get_aicore_num()
{
    return DAV_3510::MAX_CORE;
}

int get_register_base_addr_dav3510(int32_t deviceId, uint32_t physicalId, std::vector<uint64_t> &regs)
{
    int64_t aicDim = 0, aivDim = 0, dieNum = 0;
    if (rtGetDeviceInfo(deviceId, RT_MODULE_TYPE_AICORE, INFO_TYPE_CORE_NUM, &aicDim) ||
        rtGetDeviceInfo(deviceId, RT_MODULE_TYPE_VECTOR_CORE, INFO_TYPE_CORE_NUM, &aivDim) ||
        rtGetDeviceInfo(deviceId, RT_MODULE_TYPE_AICORE, INFO_TYPE_DIE_NUM, &dieNum)) {
        mk_err("query core/die info failed");
        return -1;
    }
    if (aicDim <= 0 || aivDim <= 0 || dieNum <= 0) return -1;

    uint32_t max_core = get_aicore_num();
    uint32_t vdc = static_cast<uint32_t>(aivDim / aicDim);   // vector cores per AICORE
    uint32_t sub_core_per_aicore = vdc + 1;
    uint32_t aicore_per_die = max_core / static_cast<uint32_t>(dieNum);
    uint32_t aiv_base_offset = aicore_per_die;
    uint32_t sub_core_per_die = aicore_per_die * sub_core_per_aicore;
    size_t max_index = static_cast<size_t>(max_core) * sub_core_per_aicore;

    auto halFunc = (int (*)(unsigned int devId, struct res_map_info *res_info, unsigned long *va,
        unsigned int *len))dlsym(nullptr, "halResMap");
    if (!halFunc) return -1;
    unsigned int devId = physicalId;

    struct res_map_info mapInfo;
    mapInfo.target_proc_type = tagProcType::PROCESS_CP1;
    mapInfo.res_type = res_map_type::RES_AICORE;
    mapInfo.flag = 0;
    mapInfo.rsv[0] = 0;

    regs.resize(max_index);
    for (uint32_t coreIndex = 0; coreIndex < max_core; coreIndex++) {
        mapInfo.res_id = coreIndex;
        unsigned long mapAddr = 0;
        unsigned int len = 0x300000;
        if (halFunc(devId, &mapInfo, &mapAddr, &len) || mapAddr == 0 || len < 0x300000) return -1;
        uint32_t dieIdx = coreIndex / aicore_per_die;
        uint32_t localIdx = coreIndex % aicore_per_die;
        uint32_t dieBase = dieIdx * sub_core_per_die;

        uint32_t aicoreIndex = dieBase + localIdx;
        uint32_t aivFirstIndex = dieBase + aiv_base_offset + localIdx * vdc;
        mk_debug("coreIndex = %d, aicoreIndex = %d, mapAddr = %llx\n", coreIndex,  aicoreIndex, mapAddr);
        // set base address, the offset is decided by aicpu
        regs[aicoreIndex] = mapAddr;
        for (uint32_t j = 0; j < vdc; ++j) {
            uint32_t aivIndex = aivFirstIndex + j;
            regs[aivIndex] = mapAddr;
        }
    }
    return 0;
}

// ════════════════════════════════════════════════════════════════════════════
// Custom functions
// ════════════════════════════════════════════════════════════════════════════

static std::shared_ptr<RegisteredKernel> register_kernel(
    DeviceResources &device, const std::string &objectPath, int kernelType) {
    std::ifstream file(objectPath, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0)
        throw std::runtime_error("cannot load custom kernel: " + objectPath);
    std::string code(static_cast<size_t>(file.tellg()), '\0');
    file.seekg(0);
    if (!file.read(code.data(), code.size()))
        throw std::runtime_error("cannot read custom kernel: " + objectPath);
    const size_t hash = std::hash<std::string>{}(code);
    auto range = device.kernels.equal_range(hash);
    for (auto it = range.first; it != range.second;) {
        auto registered = it->second;
        // Hash narrows the lookup only. Never alias unequal code or launch ABI.
        if (registered->kernelType == kernelType && registered->code == code)
            return registered;
        ++it;
    }
    auto kernel = std::make_shared<RegisteredKernel>();
    kernel->code = std::move(code);
    kernel->stubName = "kernel_mega_" + std::to_string(++g_kernelSerial);
    kernel->kernelType = kernelType;
    rtDevBinary_t binary{
        .magic = static_cast<uint32_t>(kernelType == 1 ? RT_DEV_BINARY_MAGIC_ELF_AIVEC : RT_DEV_BINARY_MAGIC_ELF),
        .version = 0, .data = kernel->code.data(), .length = kernel->code.size()};
    try {
        MK_ASSERT(0 == rtDevBinaryRegister(&binary, &kernel->binaryHandle));
        MK_ASSERT(0 == rtFunctionRegister(kernel->binaryHandle, &kernel->functionStub,
                                          kernel->stubName.c_str(), "kernel", 0));
        device.kernels.emplace(hash, kernel);
    } catch (...) {
        if (kernel->binaryHandle && device.unregisterBinary(kernel->binaryHandle) != 0) {
            g_failedDevices.insert(device.devId);
            (void)new std::shared_ptr<RegisteredKernel>(kernel);
        }
        throw;
    }
    return kernel;
}

static int mega_launch_aicore(const GraphContext &env, uint32_t blockDim) {
    void *syncBlockLock = env.device->syncBlockLock;
    if (env.resetSyncBlockLock)
        MK_ASSERT(0 == aclrtMemsetAsync(syncBlockLock, sizeof(int64_t), 0,
            sizeof(int64_t), env.device->aicStream));
    if (mk_driver_verbose()) {
        printf("[custom_aicore] sync=%p aicCtx=%p blockDim=%u\n", syncBlockLock, (void*)env.aicCtx, blockDim);
    }
    struct {
        void *syncBlockLock;
        void *workspace;
        int64_t ctxData;
        int32_t gridX;
        int32_t gridY;
        int32_t gridZ;
    } launch_args = {syncBlockLock, nullptr, (int64_t)env.aicCtx, (int32_t)blockDim, 1, 1};
    return rtKernelLaunch(&env.kernel->functionStub, blockDim, &launch_args, sizeof(launch_args), NULL, (rtStream_t)env.device->aicStream);
}

// ════════════════════════════════════════════════════════════════════════════
// fill_op_ctx_table (simplified: only io pointers, no nm parsing)
// ════════════════════════════════════════════════════════════════════════════

static int fill_op_ctx_table(GraphContext &env, triton_dist::OpHandle oh[], size_t opLen, AicCtx *ctx,
                      char *io_start, char *args_start, size_t ioBytes,
                      const std::vector<std::string> &tiling_ops,
                      const std::vector<uint32_t> &dispatch_types) {
    if (tiling_ops.size() != opLen) {
        printf("invalid tiling table: %zu payloads for %zu ops\n",
               tiling_ops.size(), opLen);
        return -1;
    }
    char *ctx_base = reinterpret_cast<char*>(ctx);
    const size_t tiling_offset = static_cast<size_t>(args_start - ctx_base);
    // Variable-size per-op payloads: each op's tiling struct is laid out
    // at its own 8-aligned offset (vendor structs of any size, e.g. the
    // 32KB quant_lightning_indexer data); the device reads per-op
    // y.tiling_offset and knows no stride.
    size_t cursor = 0;
    for (size_t i = 0; i < opLen; i++) {
        const std::string &payload = tiling_ops[i];
        cursor = (cursor + 7) & ~size_t(7);
        if (tiling_offset + cursor + payload.size() > MEGA_MAX_AIC_CTX_SIZE) {
            printf("tiling table exceeds AIC context: offset=%zu bytes=%zu limit=%lu\n",
                   tiling_offset + cursor, payload.size(),
                   static_cast<unsigned long>(MEGA_MAX_AIC_CTX_SIZE));
            return -1;
        }
        memcpy(args_start + cursor, payload.data(), payload.size());
        cursor += payload.size();
        OpCtx &y = ctx->opCtx[i];
        // Dispatch-type ID for the kernel's bisection on dispatch_type.
        // Passed directly from the OpGraph — no OpHandle intermediate.
        if (i >= dispatch_types.size())
            throw std::runtime_error(
                "dispatch_types vector too small: " + std::to_string(i) +
                " >= " + std::to_string(dispatch_types.size()));
        y.addr = reinterpret_cast<void*>(
            static_cast<uintptr_t>(dispatch_types[i]));
        y.mix_aiv_offset = 0;
        char *io_ptr = io_start + i * ioBytes;
        memcpy(io_ptr, oh[i].io, ioBytes);
        y.args_offset = static_cast<uint32_t>(io_ptr - ctx_base);
        y.tiling_offset = static_cast<uint32_t>(tiling_offset +
            ((cursor - payload.size() + 7) & ~size_t(7)));
        y.type = OP_TYPE_CUBE + (static_cast<uint32_t>(oh[i].kernel_type) & OP_TYPE_MASK);
        y.kernel_type = oh[i].kernel_type;
        y.syncMeta = oh[i].unifiedSyncMeta;
    }
    env.ioTableOffset = static_cast<uint32_t>(io_start - ctx_base);
    env.tilingTableOffset = static_cast<uint32_t>(tiling_offset);
    env.tilingTableBytes = cursor;
    return 0;
}

// ════════════════════════════════════════════════════════════════════════════
// init_aic_ctx
// ════════════════════════════════════════════════════════════════════════════

static void fill_aic_ctx_meta(AicCtx *ctx, const GraphContext &env, size_t opLen,
    uint32_t blockDim, const std::string &cbSoName) {
    ctx->opLen = opLen;
    ctx->cbHash = std::hash<std::string>()(cbSoName);
    ctx->blockDim = blockDim;
    ctx->aicCnt = env.device->aicDim;
    ctx->aivCnt = env.device->aivDim;
    ctx->devId = env.device->physicalId;
    ctx->ioCapacity = triton_dist::OpHandle::kIoCapacity;
    ctx->profileFlags = env.profileLevel > 0 ? MEGA_PROFILE_AICPU : 0;
    ctx->profileFilterLevel = env.profileLevel;
    if (env.profileCore) {
        ctx->profileFlags |= MEGA_PROFILE_AICORE;
        ctx->profSts = static_cast<Metrics *>(env.aicProfSts);
    }
    // countersBase = cbData + the serialized counters-segment offset;
    // cbData is set up before this call, so the offset is ready here.
    ctx->countersBase = reinterpret_cast<__gm__ uint8_t*>(
        reinterpret_cast<uintptr_t>(env.cbData) + env.cbDependScoreBoardOffset);
}

static void init_aic_ctx(AicCtx *ctx, const GraphContext &env, size_t opLen, uint32_t blockDim, const std::string &cb) {
    memset(ctx, 0, offsetof(AicCtx, opCtx));
    ctx->local = static_cast<AicLocal*>(env.device->aicLocal);
    fill_aic_ctx_meta(ctx, env, opLen, blockDim, cb);
    uint64_t fftsAddr = 0;
    uint32_t fftsLen = 0;
    rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);
    ctx->fftsAddr = fftsAddr;
}

// ════════════════════════════════════════════════════════════════════════════
// mega_init_device
// ════════════════════════════════════════════════════════════════════════════

void DeviceResources::release() {
    for (auto &entry : kernels) {
        if (entry.second->binaryHandle) {
            MK_ASSERT(0 == unregisterBinary(entry.second->binaryHandle));
            entry.second->binaryHandle = nullptr;
        }
    }
    kernels.clear();
    for (void **ptr : {&aicLocal, &syncBlockLock}) {
        if (*ptr) { MK_ASSERT(0 == aclrtFree(*ptr)); *ptr = nullptr; }
    }
    if (aicStream) { MK_ASSERT(0 == aclrtDestroyStream(aicStream)); aicStream = nullptr; }
    if (staging && staging.use_count() == 1 && staging->data) {
        MK_ASSERT(0 == aclrtFreeHost(staging->data)); staging->data = nullptr;
    }
    staging.reset();
}

static void acquire_device(GraphContext &env, uint32_t devId) {
    MK_ASSERT(devId < get_device_count());
    auto existing = g_devices.find(devId);
    env.device = existing == g_devices.end() ? nullptr : existing->second;
    if (env.device) return;
    // Publish only after complete initialization. The session owns even a
    // partially initialized device, so its rollback can release every field.
    auto device = env.device = std::make_shared<DeviceResources>();
    device->devId = devId;
    device->physicalId = physical_device_id(devId);
    device->unregisterBinary = reinterpret_cast<int (*)(void *)>(dlsym(nullptr, "rtDevBinaryUnRegister"));
    if (!device->unregisterBinary)
        throw std::runtime_error("runtime lacks rtDevBinaryUnRegister required for owned kernel registration");
    device->abortStream = reinterpret_cast<int (*)(aclrtStream)>(dlsym(nullptr, "aclrtStreamAbort"));
    if (!device->abortStream)
        throw std::runtime_error("runtime lacks aclrtStreamAbort required for safe launch cleanup");
    MK_ASSERT(0 == aclrtCreateStream(&device->aicStream));
    MK_ASSERT(0 == rtGetDeviceInfo(devId, RT_MODULE_TYPE_AICORE, INFO_TYPE_CORE_NUM, &device->aicDim));
    MK_ASSERT(0 == rtGetDeviceInfo(devId, RT_MODULE_TYPE_VECTOR_CORE, INFO_TYPE_CORE_NUM, &device->aivDim));
    MK_ASSERT(0 == aclrtMalloc(&device->aicLocal, std::max(device->aicDim + device->aivDim, 2 * device->aivDim) * sizeof(AicLocal), ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(0 == aclrtMalloc(&device->syncBlockLock, sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST));
    device->staging = g_hostStaging.lock();
    if (!device->staging) {
        device->staging = std::make_shared<HostStaging>();
        device->staging->capacity = MEGA_MAX_AIC_CTX_SIZE + MEGA_DEFAULT_CB_CTX_SIZE;
        MK_ASSERT(0 == aclrtMallocHost(&device->staging->data, device->staging->capacity));
        g_hostStaging = device->staging;
    }
    g_devices[devId] = device;
}

static void init_graph(GraphContext &env, const std::string &objectPath, int kernelType) {
    env.kernel = register_kernel(*env.device, objectPath, kernelType);
    MK_ASSERT(0 == aclrtMalloc(&env.aicCtx, MEGA_MAX_AIC_CTX_SIZE, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(0 == aclrtMalloc(&env.cbData, MEGA_DEFAULT_CB_CTX_SIZE, ACL_MEM_MALLOC_HUGE_FIRST));
    env.cbDataCapacity = MEGA_DEFAULT_CB_CTX_SIZE;
    MK_ASSERT(0 == aclrtMalloc(&env.condRegion, MEGA_COND_REGION_SIZE, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(0 == aclrtMemsetAsync(env.condRegion, MEGA_COND_REGION_SIZE, 0,
                                    MEGA_COND_REGION_SIZE, env.device->aicStream));
    MK_ASSERT(0 == aclrtCreateEventExWithFlag(&env.ev, ACL_EVENT_SYNC));
    MK_ASSERT(0 == aclrtCreateEventExWithFlag(&env.doneEv, ACL_EVENT_SYNC));
    MK_ASSERT(0 == aclrtCreateEventExWithFlag(&env.inputReadyEv, ACL_EVENT_SYNC));
    MK_ASSERT(0 == aclrtCreateEventExWithFlag(&env.uploadEv, ACL_EVENT_SYNC));
    env.graphId = g_nextGraphId++;
    env.device->graphs.emplace(env.graphId, &env);
}

// ════════════════════════════════════════════════════════════════════════════
// setup_cb_data
// ════════════════════════════════════════════════════════════════════════════

static int setup_cb_data(GraphContext &env, void *cbData, size_t cbDataSize) {
    if (cbData != nullptr && !env.cbDataCopied) {
        env.cbDependScoreBoardOffset = *((uint64_t*)cbData);
        env.cbDependScoreBoardSize = (*((uint64_t*)cbData + 1)) * 64;
        if (mk_driver_verbose()) {
            printf("[setup_cb_data] scoreboard offset=%llu size=%llu\n",
                env.cbDependScoreBoardOffset, env.cbDependScoreBoardSize);
        }
        if (cbDataSize > env.cbDataCapacity) {
            void *next = nullptr;
            MK_ASSERT(0 == aclrtMalloc(&next, cbDataSize, ACL_MEM_MALLOC_HUGE_FIRST));
            const int ret = aclrtFree(env.cbData);
            if (ret) {
                (void)aclrtFree(next);
                return ret;
            }
            env.cbData = next;
            if (mk_driver_verbose()) {
                printf("[setup_cb_data] Reallocated cbData to %zu bytes\n", cbDataSize);
            }
            env.cbDataCapacity = cbDataSize;
        }
        auto *host = static_cast<char *>(env.device->staging->data) + MEGA_MAX_AIC_CTX_SIZE;
        memcpy(host, cbData, cbDataSize);
        MK_ASSERT(0 == aclrtMemcpyAsync(env.cbData, env.cbDataCapacity, host, cbDataSize,
                                       ACL_MEMCPY_HOST_TO_DEVICE, env.device->aicStream));
        env.cbDataCopied = true;
        ++env.callbackUploads;
    }

    return 0;
}

// ════════════════════════════════════════════════════════════════════════════
// setup_or_update_ctx
// ════════════════════════════════════════════════════════════════════════════

static int setup_or_update_ctx(GraphContext &env, triton_dist::OpHandle oh[], size_t opLen, uint32_t blockDim,
                        const std::string &cbSoName,
                        const std::vector<std::string> &tiling_ops,
                        const std::vector<uint32_t> &dispatch_types,
                        bool refreshCtx) {
    if ((!env.ctxCopied) || refreshCtx) {
        AicCtx *ctx = static_cast<AicCtx *>(env.device->staging->data);
        init_aic_ctx(ctx, env, opLen, blockDim, cbSoName);

        const size_t ioBytes = sizeof(void *) * triton_dist::OpHandle::kIoCapacity;
        char *io_start = reinterpret_cast<char *>(ALIGN_UP(reinterpret_cast<uintptr_t>(&ctx->opCtx[opLen]), 8));
        char *args_start = reinterpret_cast<char *>(ALIGN_UP(reinterpret_cast<uintptr_t>(io_start + opLen * ioBytes), 8));
        if (static_cast<size_t>(args_start - reinterpret_cast<char *>(ctx)) > MEGA_MAX_AIC_CTX_SIZE)
            throw std::invalid_argument("op and IO tables exceed AIC context capacity");
        int ret = fill_op_ctx_table(env, oh, opLen, ctx, io_start, args_start, ioBytes, tiling_ops, dispatch_types);
        if (ret != 0) return ret;

        const size_t copyBytes = static_cast<size_t>(args_start -
            reinterpret_cast<char *>(ctx)) + env.tilingTableBytes;
        MK_ASSERT(0 == aclrtMemcpyAsync(env.aicCtx, MEGA_MAX_AIC_CTX_SIZE, ctx,
            copyBytes, ACL_MEMCPY_HOST_TO_DEVICE, env.device->aicStream));
        env.contextBytes = copyBytes;
        env.ctxCopied = true;
        ++env.contextUploads;
    }
    // Stable session replay: IO addresses and tiling stay resident.
    return 0;
}

// ════════════════════════════════════════════════════════════════════════════
// load_and_launch_callback
// ════════════════════════════════════════════════════════════════════════════

static int load_and_launch_callback(GraphContext &env, const std::string &cb, const std::string &cbSoName, aclrtStream aicpuStream) {
    char resolved[PATH_MAX];
    if (!realpath(cb.c_str(), resolved)) {
        printf("cannot resolve callback path: %s\n", cb.c_str());
        return -1;
    }
    FILE *fp = fopen(resolved, "r");
    if (!fp) {
        printf("cannot open callback: %s\n", cb.c_str());
        return -1;
    }
    fseek(fp, 0, SEEK_END);
    size_t size = static_cast<size_t>(ftell(fp));
    CbLoadArgs *args = reinterpret_cast<CbLoadArgs *>(malloc(sizeof(CbLoadArgs) + size));
    if (!args) {
        fclose(fp);
        return -1;
    }
    args->bufSize = size;
    fseek(fp, 0, SEEK_SET);
    if (fread(args->soBuf, size, 1, fp) != 1) {
        fclose(fp);
        free(args);
        return -1;
    }
    fclose(fp);
    strcpy_s(args->kernelName, sizeof(args->kernelName), "loadCb");
    strcpy_s(args->soName, sizeof(args->soName), "libaicpu_manager.so");
    args->hash = std::hash<std::string>()(cbSoName);

    rtAicpuArgsEx_t rtArgs;
    memset(&rtArgs, 0, sizeof(rtArgs));
    rtArgs.args = args;
    rtArgs.argsSize = sizeof(CbLoadArgs) + size;
    rtArgs.kernelNameAddrOffset = offsetof(CbLoadArgs, kernelName);
    rtArgs.soNameAddrOffset = offsetof(CbLoadArgs, soName);

    int ret = rtAicpuKernelLaunchExWithArgs(rtKernelType_t::KERNEL_TYPE_AICPU_KFC,
        "LOADCB_AICPU", 1, &rtArgs, nullptr, reinterpret_cast<rtStream_t>(aicpuStream), 0);
    if (ret) {
        printf("callback launch error %d\n", ret);
    }
    free(args);
    return ret;
}

// ════════════════════════════════════════════════════════════════════════════
// mega_init_ctx
// ════════════════════════════════════════════════════════════════════════════

struct PlanData;
static void prepare_context(GraphContext &env, PlanData &plan,
                            uint32_t blockDim, const std::vector<std::string> &tilingData);

static std::string callback_runtime_identity(const GraphContext &env) {
    return env.callbackIdentity + ":ctx" + std::to_string(env.callbackContext) +
           ":" + std::to_string(env.device->devId);
}

static int prepare_callback(GraphContext &env, const std::string &callback, aclrtStream caller) {
    MK_ASSERT(env.ctxCopied && env.cbDataCopied);
    const std::string identity = callback_runtime_identity(env);
    const size_t localBytes = std::max(env.device->aicDim + env.device->aivDim, 2 * env.device->aivDim) * sizeof(AicLocal);
    MK_ASSERT(0 == aclrtMemsetAsync(env.device->aicLocal, localBytes, 0, localBytes, env.device->aicStream));
    // Reset the cond slots for this launch: the manager's checkComplete
    // starts from a zero finishedIdx view at every handShakeAic, and the
    // slots are persistent HBM (vendor clears them per launch, right here
    // between setup_or_update_ctx and the event record).
    MK_ASSERT(0 == aclrtMemsetAsync(env.condRegion, MEGA_COND_REGION_SIZE, 0,
                           MEGA_COND_REGION_SIZE, env.device->aicStream));
    MK_ASSERT(0 == aclrtRecordEvent(env.ev, env.device->aicStream));
    auto &callbacks = g_loadedCallbacks.at(env.device->devId);
    if (!callbacks.count(identity)) {
        MK_ASSERT(0 == load_and_launch_callback(env, callback, identity, caller));
        callbacks.insert(identity);
    }
    return 0;
}

// ════════════════════════════════════════════════════════════════════════════
// mega_launch_aicpu
// ════════════════════════════════════════════════════════════════════════════

static int mega_launch_aicpu(const GraphContext &env, uint32_t aicpuBlockDim, aclrtStream aicpuStream, void *cbData, uint32_t flags, int kernel_type) {
    MK_ASSERT(0 == aclrtStreamWaitEvent(aicpuStream, env.ev));
    AicpuCtxArgs args{};
    strcpy(args.kernelName, "testFunc"); // kernel name in aicpu_manger.cpp
    strcpy(args.soName, "libaicpu_manager.so"); // shared library compiled from aicpu_manger.cpp
    args.cbData = env.cbData;
    args.ctx = (AicCtx *)env.aicCtx;
    args.aicpuDim = aicpuBlockDim;
    args.flags = flags;
    args.condRegion = env.condRegion;
    args.graphId = 0;
    args.kernel_type = kernel_type;  // 0=cube, 1=aiv, 2=mix; 3=uninitialized
#ifdef ENABLE_PLATFORM_A3
    args.regBaseAddr = get_register_base_addr(static_cast<int32_t>(env.device->devId), env.device->physicalId);
    if (!args.regBaseAddr) return -1;
#endif

#ifdef ENABLE_PLATFORM_A5
    if (mk_driver_verbose()) {
        printf("ENABLE_PLATFORM_A5 \n");
    }
    auto &regs = env.device->registers;
    if (!env.device->registersCached) {
        if (get_register_base_addr_dav3510(static_cast<int32_t>(env.device->devId), env.device->physicalId, regs)) return -1;
        env.device->registersCached = true;
    }
    if (mk_driver_verbose()) {
        printf("regs.size() = %d \n", (int)regs.size());
    }
    if (0 < regs.size() && regs.size() <= DAV_3510::MAX_CORE * 3) {
        for (int i = 0; i < (int)regs.size(); ++i) {
            args.regsAddr[i] = regs[i];
        }
    }
#endif

    rtAicpuArgsEx_t rtArgs;
    memset(&rtArgs, 0, sizeof(rtArgs));
    rtArgs.args = &args;
    rtArgs.argsSize = sizeof(args);
    rtArgs.kernelNameAddrOffset = offsetof(AicpuCtxArgs, kernelName);
    rtArgs.soNameAddrOffset = offsetof(AicpuCtxArgs, soName);

    int ret = rtAicpuKernelLaunchExWithArgs(rtKernelType_t::KERNEL_TYPE_AICPU,
        "LOADCB_AICPU", aicpuBlockDim, &rtArgs, nullptr, reinterpret_cast<rtStream_t>(aicpuStream), 0);
    if (ret) {
        printf("aicpu launch error %d\n", ret);
        return ret;
    }
    return 0;
}

// ════════════════════════════════════════════════════════════════════════════
// launch_kernels_and_finish (with custom aicore)
// ════════════════════════════════════════════════════════════════════════════

static int launch_kernels_and_finish(GraphContext &env, uint32_t blockDim,
                              uint32_t aicpuBlockDim, aclrtStream aicpuStream,
                              void *cbData, uint32_t flags, int kernel_type) {
    int ret;
    if ((ret = mega_launch_aicore(env, blockDim))) {
        printf("mega launch aicore error\n");
        return ret;
    }
    const char *inject = std::getenv("TRITON_DIST_TEST_FAIL_AICPU_LAUNCH");
    if (inject && std::strcmp(inject, "1") == 0) {
        printf("[test] injected AICPU launch failure after AICore submission\n");
        return -1;
    }
    if ((ret = mega_launch_aicpu(env, aicpuBlockDim, aicpuStream, cbData, flags, kernel_type))) {
        printf("mega launch aicpu error\n");
        return ret;
    }
#ifdef ENABLE_TENSOR_DUMP
    // Match the source Dump build: both engines have completed when run returns.
    MK_ASSERT(0 == aclrtSynchronizeStream(env.device->aicStream));
    MK_ASSERT(0 == aclrtSynchronizeStream(aicpuStream));
#else
    MK_ASSERT(0 == aclrtRecordEvent(env.ev, aicpuStream));
    MK_ASSERT(0 == aclrtStreamWaitEvent(env.device->aicStream, env.ev));
    MK_ASSERT(0 == aclrtRecordEvent(env.doneEv, env.device->aicStream));
    MK_ASSERT(0 == aclrtStreamWaitEvent(aicpuStream, env.doneEv));
#endif
    return 0;
}

// ════════════════════════════════════════════════════════════════════════════
// PlanData: replaces LaunchPlan, only what we need
// ════════════════════════════════════════════════════════════════════════════

struct PlanData {
    std::vector<triton_dist::OpHandle> opHandles;
    // Dense dispatch-type ID per op, read from the OpGraph attrs written by
    // ModelBuilder._register_op. Flows into OpCtx.addr for the kernel's
    // dispatch_type bisection.
    std::vector<uint32_t> dispatchTypes;
    std::vector<triton_dist::TileOpIoPlan> tileOpIoByOp;
    // Input-port positions of the active-expert list for each registered
    // expert-up op. Derived from tensor IDs during plan construction so replay
    // does not assume a vendor-specific port such as io[5].
    std::vector<int> activeExpertInputByOp;
    triton_dist::SerializedCbCtx serializedCbCtx;
};

// ════════════════════════════════════════════════════════════════════════════
// bind_op_handles: fill OpHandle.io[] from OpGraph external_addr
// ════════════════════════════════════════════════════════════════════════════

static std::vector<int> op_io_ids(const triton_dist::OpNode &op) {
    std::vector<int> ids(op.inputs.begin(), op.inputs.end());
    ids.insert(ids.end(), op.outputs.begin(), op.outputs.end());
    ids.insert(ids.end(), op.workspaces.begin(), op.workspaces.end());
    const auto found = op.attrs.items.find("td_io_order");
    if (found == op.attrs.items.end()) return ids;
    const auto *order = std::get_if<std::vector<int64_t>>(&found->second);
    if (!order || order->size() != ids.size())
        throw std::invalid_argument("td_io_order must be a permutation of operator IO");
    std::vector<int64_t> expected(ids.begin(), ids.end()), actual(*order);
    std::sort(expected.begin(), expected.end());
    std::sort(actual.begin(), actual.end());
    if (expected != actual)
        throw std::invalid_argument("td_io_order must be a permutation of operator IO");
    return std::vector<int>(order->begin(), order->end());
}

// Refresh the address-bearing part of the skip-inactive callback payload after
// a Session external binding update.  The callback stores the routed GMM
// addresses separately from the OpHandle IO table, so rebinding only the
// handles would leave the callback with stale pointers.
static void refresh_skip_callback_context(PlanData &plan) {
    triton_dist::callbacks::SkipInactiveCtx ctx;
    if (!ctx.deserialize(plan.serializedCbCtx.data()))
        throw std::runtime_error("invalid cached skip callback context");
    std::vector<uint64_t> active(ctx.opCount, 0);
    for (uint32_t i = 0; i < ctx.opCount; ++i) {
        uint32_t up = ctx.gmmByProducer[i];
        if (up == UINT32_MAX) continue;
        if (up >= ctx.opCount)
            throw std::runtime_error("invalid cached expert op");
        const int input = up < plan.activeExpertInputByOp.size()
            ? plan.activeExpertInputByOp[up] : -1;
        if (input < 0 || static_cast<size_t>(input) >= triton_dist::OpHandle::kIoCapacity)
            throw std::runtime_error("cached skip callback active-expert input mapping is missing");
        active[up] = reinterpret_cast<uint64_t>(plan.opHandles.at(up).io[input]);
    }
    ctx.activeExpertAddrs = active.data();
    plan.serializedCbCtx.blob = ctx.serialize();
}

static void bind_op_handles(std::vector<triton_dist::OpHandle> &opHandles,
                            const triton_dist::OpGraph &graph, int kernel_type,
                            const std::vector<int> &op_kernel_types = {}) {
    std::unordered_map<int, void*> tensorAddrs;
    for (const auto &t : graph.tensors)
        tensorAddrs[t.id] = t.desc.externalAddr;

    for (const auto &op : graph.ops) {
        if (op.id < 0 || static_cast<size_t>(op.id) >= opHandles.size() ||
            op.inputs.size() + op.outputs.size() + op.workspaces.size() > triton_dist::OpHandle::kIoCapacity)
            throw std::runtime_error("invalid op ID or IO capacity");
        triton_dist::OpHandle &handle = opHandles[op.id];
        // Truncating would silently produce a different name, so refuse instead.
        if (op.type.size() >= triton_dist::OpHandle::kNameCapacity) {
            throw std::runtime_error("op type name exceeds OpHandle::kNameCapacity: " + op.type);
        }
        std::snprintf(handle.kernelName, sizeof(handle.kernelName), "%s", op.type.c_str());
        // Per-op override: op_kernel_types[op.id] >= 0 wins, else the global
        // launch type.  The global value stays authoritative for the binary
        // registration (ELF magic) and the AICPU-side kernel type.
        int kt = kernel_type;
        if (static_cast<size_t>(op.id) < op_kernel_types.size() &&
            op_kernel_types[op.id] >= 0)
            kt = op_kernel_types[op.id];
        if (kt < 0 || kt > 2 || (kernel_type != 2 && kt != kernel_type))
            throw std::invalid_argument("operator core type is incompatible with the launched kernel lanes");
        handle.kernel_type = static_cast<MK_KernelType>(kt | TRITON_FLAG);
        // Filled from the source per-tile aggregation after building CbCtx.
        handle.unifiedSyncMeta = SYNC_META_SENTINEL;
        if (mk_driver_verbose()) {
            printf("[bind] op%d %-16s kernel_type=0x%x\n",
                   op.id, op.type.c_str(), kt | TRITON_FLAG);
        }
        size_t ioIdx = 0;
        // Existing TD kernels keep their original slots when capture moves a
        // scratch input/output into the semantic workspace list.
        for (int tid : op_io_ids(op))
            handle.io[ioIdx++] = tensorAddrs.at(tid);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Fallback when no tile graph is supplied.
// ════════════════════════════════════════════════════════════════════════════

static void emitNodesForOp(const triton_dist::OpNode &op,
                           std::vector<triton_dist::TileNode> &nodes,
                           std::vector<std::pair<uint32_t, uint32_t>> &opTileRanges) {
    uint32_t tileCount = 24;
    auto it = op.attrs.items.find("tile_count");
    if (it != op.attrs.items.end())
        tileCount = static_cast<uint32_t>(std::get<int64_t>(it->second));

    uint32_t start = static_cast<uint32_t>(nodes.size());
    for (uint32_t t = 0; t < tileCount; ++t) {
        triton_dist::TileNode n;
        n.id = start + t;
        // Narrowed on purpose: buildCbCtxData uses UINT16_MAX as the
        // virtual-node sentinel for opId, so widening these silently breaks
        // that test.
        n.opId = static_cast<uint16_t>(op.id);
        n.tileId = static_cast<uint16_t>(t);
        n.outputIndex = 0;
        nodes.push_back(n);
    }
    opTileRanges.push_back({start, tileCount});
}

// ════════════════════════════════════════════════════════════════════════════
// Conservative fallback edges when no tile graph is supplied.
// ════════════════════════════════════════════════════════════════════════════

static void buildTileGraphEdges(const triton_dist::OpGraph &g,
                                const std::vector<std::pair<uint32_t, uint32_t>> &opTileRanges,
                                std::vector<triton_dist::TileEdge> &edges) {
    for (const auto &op : g.ops) {
        for (int depOpId : op.dependOpsId) {
            auto &depRange = opTileRanges[depOpId];
            auto &curRange = opTileRanges[op.id];
            for (uint32_t bt = 0; bt < curRange.second; ++bt) {
                for (uint32_t at = 0; at < depRange.second; ++at) {
                    triton_dist::TileEdge e;
                    e.src = depRange.first + at;
                    e.dst = curRange.first + bt;
                    edges.push_back(e);
                }
            }
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Adopt the resolved split and dependencies from Blade's tile graph.
// ════════════════════════════════════════════════════════════════════════════

static void adoptTileGraph(const triton_dist::TileGraph &tg, size_t opCount,
                           std::vector<triton_dist::TileNode> &nodes,
                           std::vector<triton_dist::TileEdge> &edges,
                           std::vector<std::pair<uint32_t, uint32_t>> &opTileRanges) {
    nodes = tg.nodes;
    edges = tg.edges;

    // Verify dense ids, per-op contiguity, and tile-id order.
    if (opCount >= UINT16_MAX) {
        throw std::runtime_error("op count collides with the virtual-node sentinel");
    }
    opTileRanges.assign(opCount, {0u, 0u});
    std::vector<char> seen(opCount, 0);
    for (uint32_t i = 0; i < nodes.size(); ++i) {
        const auto &n = nodes[i];
        if (n.id != i) {
            throw std::runtime_error("tile graph node ids must be dense and in order");
        }
        if (n.opId == UINT16_MAX) {
            if (n.tileId > 1 || n.outputIndex != 0)
                throw std::runtime_error("invalid virtual node mode");
            continue;
        }
        if (n.opId >= opCount) {
            throw std::runtime_error("tile graph references an op outside the op graph");
        }
        auto &range = opTileRanges[n.opId];
        if (!seen[n.opId]) {
            seen[n.opId] = 1;
            range.first = i;
        } else if (i != range.first + range.second) {
            throw std::runtime_error("tile graph tiles of one op are not contiguous");
        }
        if (n.tileId != range.second || n.tileId >= UINT16_MAX) {
            throw std::runtime_error("tile graph tile ids must run 0..n-1 within an op");
        }
        range.second += 1;
    }
    for (size_t i = 0; i < opCount; ++i) {
        if (!seen[i]) {
            throw std::runtime_error("tile graph has no tiles for op " + std::to_string(i));
        }
    }
    std::vector<std::vector<uint32_t>> next(nodes.size()), prev(nodes.size());
    for (const auto &e : edges) {
        if (e.src >= nodes.size() || e.dst >= nodes.size()) {
            throw std::runtime_error("tile graph edge references a tile outside the graph");
        }
        next[e.src].push_back(e.dst);
        prev[e.dst].push_back(e.src);
        if (nodes[e.src].opId == UINT16_MAX && nodes[e.dst].opId == UINT16_MAX)
            throw std::runtime_error("nested virtual nodes are not supported by the star reducer");
    }
    std::vector<uint32_t> pending(nodes.size()), ready;
    for (uint32_t i = 0; i < nodes.size(); ++i) {
        pending[i] = static_cast<uint32_t>(prev[i].size());
        if (!pending[i]) ready.push_back(i);
        if (nodes[i].opId != UINT16_MAX) continue;
        if (prev[i].empty() || next[i].empty())
            throw std::runtime_error("virtual node requires predecessors and successors");
        if (nodes[i].tileId == 1) {
            for (auto dst : next[i]) {
                if (prev[dst].size() != 1)
                    throw std::runtime_error("single-producer virtual node cannot bypass another dependency");
            }
        }
    }
    for (size_t cursor = 0; cursor < ready.size(); ++cursor) {
        for (auto dst : next[ready[cursor]]) {
            if (--pending[dst] == 0) ready.push_back(dst);
        }
    }
    if (ready.size() != nodes.size()) throw std::runtime_error("cyclic TileGraph");
}

// ════════════════════════════════════════════════════════════════════════════
// Built callback context data.
// ════════════════════════════════════════════════════════════════════════════

struct BuiltCbCtxData {
    std::vector<triton_dist::Op> opsBuf;
    std::vector<triton_dist::Tile> tilesBuf;
    std::vector<uint32_t> edgesBuf;
    std::vector<uint32_t> readyTilesBuf;
    std::vector<int32_t> scoreboardBuf;
    std::vector<char> opTypesBuf;
    uint32_t opTypeStride{0};
    std::vector<int32_t> countersBuf;
    std::vector<uint32_t> counterDepListBuf;
    std::vector<triton_dist::HostCounterSyncInfo> counterSyncInfoBuf;
};

// ════════════════════════════════════════════════════════════════════════════
// buildCbCtxData
// Real tiles contribute their kernel-type decrement; virtual tiles never
// execute on AICore and have no outgoing device-counter contribution.
// ════════════════════════════════════════════════════════════════════════════

static BuiltCbCtxData buildCbCtxData(
    const triton_dist::OpGraph &g,
    const std::vector<triton_dist::TileNode> &nodes,
    const std::vector<triton_dist::TileEdge> &edges,
    const std::vector<std::pair<uint32_t, uint32_t>> &opTileRanges,
    const std::vector<triton_dist::OpHandle> &opHandles,
    const std::unordered_set<uint32_t> &skipPreDispatchOps = {}) {

    const uint32_t nodeCount = static_cast<uint32_t>(nodes.size());
    BuiltCbCtxData storage;

    // ops[]
    storage.opsBuf.resize(opTileRanges.size());
    for (size_t i = 0; i < opTileRanges.size(); ++i) {
        storage.opsBuf[i] = {opTileRanges[i].first, opTileRanges[i].second, -1};
    }

    // tileToPostTiles / tileToPrevTiles
    std::vector<std::vector<uint32_t>> tileToPostTiles(nodeCount);
    std::vector<std::vector<uint32_t>> tileToPrevTiles(nodeCount);
    storage.scoreboardBuf.assign(nodeCount, 0);
    for (const auto &e : edges) {
        tileToPostTiles[e.src].push_back(e.dst);
        tileToPrevTiles[e.dst].push_back(e.src);
        storage.scoreboardBuf[e.dst] += 1;
    }

    // tiles[] + edgesBuf
    storage.tilesBuf.resize(nodeCount);
    uint32_t offset = 0;
    for (const auto &n : nodes) {
        uint32_t postCount = static_cast<uint32_t>(tileToPostTiles[n.id].size());
        storage.tilesBuf[n.id] = {n.opId, n.tileId,
            postCount == 0 ? UINT32_MAX : offset, postCount};
        if (postCount > 0) {
            storage.edgesBuf.insert(storage.edgesBuf.end(),
                tileToPostTiles[n.id].begin(), tileToPostTiles[n.id].end());
            offset += postCount;
        }
    }

    // readyTiles[]
    for (uint32_t i = 0; i < nodeCount; ++i) {
        if (storage.scoreboardBuf[i] == 0) {
            storage.readyTilesBuf.push_back(i);
        }
    }

    // opTypes
    size_t maxTypeLen = 0;
    for (const auto &op : g.ops) {
        maxTypeLen = std::max(maxTypeLen, op.type.size());
    }
    storage.opTypeStride = static_cast<uint32_t>(maxTypeLen + 1);
    storage.opTypesBuf.assign(
        static_cast<size_t>(storage.opTypeStride) * g.ops.size(), '\0');
    for (const auto &op : g.ops) {
        std::copy(op.type.begin(), op.type.end(),
            storage.opTypesBuf.data() + static_cast<size_t>(op.id) * storage.opTypeStride);
    }

    constexpr size_t counterStride = COUNTER_INTERVAL / sizeof(int32_t);
    storage.countersBuf.assign(static_cast<size_t>(nodeCount) * counterStride, 0);
    for (const auto &e : edges) {
        // Virtual tiles run only on the scheduler. Successors wait on the
        // virtual tile's counter, not on a fictitious AICore completion.
        if (nodes[e.src].opId == UINT16_MAX) continue;
        storage.countersBuf[e.dst * counterStride] += is_mix_op_type(opHandles[nodes[e.src].opId].kernel_type) ? 3 : 1;
    }

    // counterDepList[]: per-tile packed successor byte offsets, followed by
    // counterSyncInfo[] with uint32 offsets relative to countersBase (the
    // device rebuilds absolute addresses via AicCtx.countersBase + offset).
    storage.counterDepListBuf.assign(storage.edgesBuf.size(), 0);
    storage.counterSyncInfoBuf.resize(nodeCount);
    uint32_t depListCursor = 0;
    const uint32_t depListBaseOffset = 2U * nodeCount * COUNTER_INTERVAL;
    for (uint32_t i = 0; i < nodeCount; ++i) {
        if (nodes[i].opId == UINT16_MAX) continue;
        auto &info = storage.counterSyncInfoBuf[i];
        info.depCount = 0;
        info.myCount = 0;
        info.skipPreDispatch = skipPreDispatchOps.count(nodes[i].opId) != 0;
        info.nextTileSkipPreDispatch = 0;
        info.depListOffset = depListBaseOffset +
            depListCursor * static_cast<uint32_t>(sizeof(uint32_t));

        // Guard fixed-size dependency arrays.
        bool hasMySelf = false;
        for (uint32_t prev : tileToPrevTiles[i]) {
            uint32_t prevOpId = storage.tilesBuf[prev].opId;
            if (prevOpId == UINT16_MAX) {
                if (info.myCount >= MY_COUNTER_MAX_NUM) {
                    throw std::runtime_error(
                        "tile " + std::to_string(i) + " has more than " +
                        std::to_string(MY_COUNTER_MAX_NUM) +
                        " virtual predecessors; raise MY_COUNTER_MAX_NUM");
                }
                info.myCounter[info.myCount++] =
                    static_cast<uint32_t>(prev * COUNTER_INTERVAL);
            } else {
                if (!hasMySelf) {
                    if (info.myCount >= MY_COUNTER_MAX_NUM)
                        throw std::runtime_error("tile counter dependency capacity exceeded");
                    info.myCounter[info.myCount++] =
                        static_cast<uint32_t>(i * COUNTER_INTERVAL);
                    hasMySelf = true;
                }
            }
        }
        for (uint32_t post : tileToPostTiles[i]) {
            bool skipPost = false;
            if (nodes[post].opId == UINT16_MAX) {
                bool anySkip = false;
                bool anyNonSkip = false;
                for (auto dst : tileToPostTiles[post]) {
                    if (skipPreDispatchOps.count(nodes[dst].opId) != 0) {
                        anySkip = true;
                    } else {
                        anyNonSkip = true;
                    }
                }
                if (anySkip) {
                    info.nextTileSkipPreDispatch = 1;
                }
                skipPost = (anySkip && !anyNonSkip);
            } else {
                skipPost = skipPreDispatchOps.count(nodes[post].opId) != 0;
                if (skipPost) {
                    info.nextTileSkipPreDispatch = 1;
                }
            }
            if (skipPost) {
                continue;
            }
            if (info.depCount >= COUNTER_DEP_MAX_NUM) {
                throw std::runtime_error(
                    "tile " + std::to_string(i) + " has more than " +
                    std::to_string(COUNTER_DEP_MAX_NUM) +
                    " successors; raise COUNTER_DEP_MAX_NUM or tile coarser");
            }
            if (depListCursor >= storage.counterDepListBuf.size()) {
                throw std::runtime_error(
                    "packed depList exceeds tile graph edge count");
            }
            storage.counterDepListBuf[depListCursor++] =
                static_cast<uint32_t>(post * COUNTER_INTERVAL);
            ++info.depCount;
        }
    }

    return storage;
}

// ════════════════════════════════════════════════════════════════════════════
// makeCbCtxView
// ════════════════════════════════════════════════════════════════════════════
template <class Ctx = triton_dist::CbCtxBase>
static Ctx makeCbCtxView(BuiltCbCtxData &storage) {
    Ctx view;
    auto &base = static_cast<triton_dist::CbCtxBase &>(view);
    base.ops = storage.opsBuf.empty() ? nullptr : storage.opsBuf.data();
    base.tiles = storage.tilesBuf.empty() ? nullptr : storage.tilesBuf.data();
    base.edges = storage.edgesBuf.empty() ? nullptr : storage.edgesBuf.data();
    base.readyTiles = storage.readyTilesBuf.empty() ? nullptr : storage.readyTilesBuf.data();
    base.scoreboard = storage.scoreboardBuf.empty() ? nullptr : storage.scoreboardBuf.data();
    base.opTypesData = storage.opTypesBuf.empty() ? nullptr : storage.opTypesBuf.data();
    base.counters = storage.countersBuf.empty() ? nullptr : storage.countersBuf.data();
    base.countersCopy = base.counters;
    base.counterDepList = storage.counterDepListBuf.empty() ? nullptr : storage.counterDepListBuf.data();
    base.counterSyncInfo = storage.counterSyncInfoBuf.empty() ? nullptr : storage.counterSyncInfoBuf.data();
    base.opTypeStride = storage.opTypeStride;
    base.opCount = static_cast<uint32_t>(storage.opsBuf.size());
    base.edgeCount = static_cast<uint32_t>(storage.edgesBuf.size());
    base.totalTileCount = static_cast<uint32_t>(storage.tilesBuf.size());
    base.readyTileCount = static_cast<uint32_t>(storage.readyTilesBuf.size());
    return view;
}

// ════════════════════════════════════════════════════════════════════════════
// buildLaunchPlanBase: bypass LaunchPlanner, calls the above functions
// ════════════════════════════════════════════════════════════════════════════

static void prepareInactiveExperts(
    triton_dist::callbacks::SkipInactiveCtx &ctx, const triton_dist::OpGraph &graph,
    const std::vector<triton_dist::OpHandle> &handles,
    const std::vector<std::array<uint32_t, 3>> &groups,
    const std::unordered_set<uint32_t> &skipOps,
    std::vector<uint64_t> &active, std::vector<uint32_t> &producers,
    std::vector<int> &activeInputByOp) {
    if ((groups.empty() && (ctx.numExperts || ctx.skipSteps || ctx.expertsPerTile != 1)) ||
        (!groups.empty() && (!ctx.numExperts || !ctx.expertsPerTile ||
                            ctx.expertsPerTile > ctx.numExperts))) {
        throw std::runtime_error("skip callback metadata does not describe captured expert groups");
    }
    std::unordered_set<uint32_t> occupied;
    auto successors = [&](uint32_t op, uint32_t lane) {
        const auto &tile = ctx.tiles[ctx.ops[op].baseIndex + lane];
        std::vector<uint32_t> result;
        if (tile.count) result.assign(ctx.edges + tile.offset, ctx.edges + tile.offset + tile.count);
        std::sort(result.begin(), result.end());
        return result;
    };
    for (const auto &group : groups) {
        const auto producer = group[0], up = group[1], down = group[2];
        if (!(producer < up && up < down && down < ctx.opCount) || down - up != ctx.skipSteps ||
            !ctx.ops[producer].totalTiles || !occupied.insert(producer).second) {
            throw std::runtime_error("invalid or overlapping inactive expert group");
        }
        const auto &upOp = graph.ops[up];
        const auto &downOp = graph.ops[down];
        const auto &initOp = graph.ops[producer];
        // Check logical tensor ids, not recyclable addresses from earlier layers.
        bool foundSort = false;
        int compactInput = -1;
        int activeInput = -1;
        int activeTensor = -1;
        int compactTensor = -1;
        auto input_index = [](const triton_dist::OpNode &op, int tensorId) {
            for (size_t index = 0; index < op.inputs.size(); ++index) {
                if (op.inputs[index] == tensorId) return static_cast<int>(index);
            }
            return -1;
        };
        auto descriptor = [&](int tensorId) -> const triton_dist::TensorDesc & {
            for (const auto &tensor : graph.tensors) {
                if (tensor.id == tensorId) return tensor.desc;
            }
            throw std::runtime_error("skip callback tensor descriptor is missing");
        };
        auto is_active_list = [&](int tensorId) {
            const auto &desc = descriptor(tensorId);
            return desc.dtype == triton_dist::DType::I32 && desc.shape.size() == 1 &&
                   desc.shape[0] >= static_cast<int64_t>(ctx.numExperts) + 1;
        };
        auto is_compact_list = [&](int tensorId) {
            const auto &desc = descriptor(tensorId);
            return desc.dtype == triton_dist::DType::I64 && desc.shape.size() == 1 &&
                   desc.shape[0] == static_cast<int64_t>(ctx.numExperts);
        };
        for (uint32_t op = 0; op < producer; ++op) {
            const auto &sort = graph.ops[op];
            for (int first : sort.outputs) {
                for (int second : sort.outputs) {
                    if (first == second || input_index(upOp, first) < 0 ||
                        input_index(upOp, second) < 0) {
                        continue;
                    }
                    if (is_active_list(second) && is_compact_list(first)) {
                        foundSort = true;
                        compactTensor = first;
                        activeTensor = second;
                    }
                }
            }
        }
        if (!foundSort) throw std::runtime_error("skip callback compact active list has no sort/count producer");
        compactInput = input_index(upOp, compactTensor);
        activeInput = input_index(upOp, activeTensor);
        const int downCompactInput = input_index(downOp, compactTensor);
        if (compactInput < 0 || activeInput < 0 ||
            downCompactInput < 0 || input_index(downOp, activeTensor) < 0 ||
            !handles[up].io[activeInput]) {
            throw std::runtime_error("skip callback routing/GMM tensor bindings do not match");
        }
        size_t initFanout = 0;
        for (int output : initOp.outputs) {
            if (input_index(upOp, output) >= 0) ++initFanout;
        }
        if (initFanout < 2) {
            throw std::runtime_error("skip callback routing/GMM tensor bindings do not match");
        }
        bool hasExpertWeight = false;
        for (int tensor : upOp.inputs) {
            const auto &desc = descriptor(tensor);
            if (desc.shape.size() >= 2 &&
                desc.shape[0] == static_cast<int64_t>(ctx.numExperts)) {
                hasExpertWeight = true;
                break;
            }
        }
        if (!hasExpertWeight || !is_active_list(activeTensor) || !is_compact_list(compactTensor)) {
            throw std::runtime_error("skip callback expert count/list descriptors do not match");
        }
        for (uint32_t op = up; op <= down; ++op) {
            if (!occupied.insert(op).second || ctx.ops[op].totalTiles != ctx.expertsPerTile ||
                !skipOps.count(op)) {
                throw std::runtime_error("skip callback requires uniform expert lanes and skipPreDispatch");
            }
            if (op > up) {
                const auto &prev = graph.ops[op - 1];
                const auto &next = graph.ops[op];
                size_t matches = 0;
                for (int output : prev.outputs) {
                    if (input_index(next, output) >= 0) ++matches;
                }
                if (matches == 0) {
                    throw std::runtime_error("skip callback expert chain IO mismatch");
                }
            }
        }
        std::vector<uint32_t> upTiles;
        for (uint32_t lane = 0; lane < ctx.expertsPerTile; ++lane) {
            if (ctx.scoreboard[ctx.ops[up].baseIndex + lane] !=
                static_cast<int32_t>(ctx.ops[producer].totalTiles))
                throw std::runtime_error("up lanes must depend only on init-routing completion");
            upTiles.push_back(ctx.ops[up].baseIndex + lane);
        }
        for (uint32_t tile = 0; tile < ctx.ops[producer].totalTiles; ++tile) {
            if (successors(producer, tile) != upTiles)
                throw std::runtime_error("skip callback init-routing fanout must contain only up lanes");
        }
        for (uint32_t op = up; op < down; ++op) {
            for (uint32_t lane = 0; lane < ctx.expertsPerTile; ++lane) {
                if (successors(op, lane) != std::vector<uint32_t>{ctx.ops[op + 1].baseIndex + lane})
                    throw std::runtime_error("skip callback requires matching-lane expert dependencies");
                if (ctx.scoreboard[ctx.ops[op + 1].baseIndex + lane] != 1)
                    throw std::runtime_error("expert lane has additional unsatisfied dependencies");
            }
        }
        const auto terminalFanout = successors(down, 0);
        for (auto target : terminalFanout) {
            if (!skipOps.count(ctx.tiles[target].opId))
                throw std::runtime_error("inactive lane consumer must skip device counter polling");
        }
        for (uint32_t lane = 1; lane < ctx.expertsPerTile; ++lane) {
            if (successors(down, lane) != terminalFanout)
                throw std::runtime_error("inactive completion requires uniform down-lane fanout");
        }
        active[up] = reinterpret_cast<uint64_t>(handles[up].io[activeInput]);
        activeInputByOp[up] = activeInput;
        producers[producer] = up;
    }
}

static int callback_context_kind(const std::string &path, int context) {
    if (context == -1) {
        const auto name = path.substr(path.find_last_of("/\\") + 1);
        if (name == "libdefault_callback.so") context = 0;
        else if (name == "libskip_inactive_callback.so") context = 2;
        else context = 1; // Existing TD callbacks use PrintCtx by default.
    }
    if (context < 0 || context > 2)
        throw std::invalid_argument("callback requires an explicit supported metadata context");
    return context;
}

static PlanData buildLaunchPlanBase(const triton_dist::OpGraph &graph,
                                    const std::string &tilegraph_path,
                                    int kernel_type = 2,
                                    const std::vector<int> &op_kernel_types = {},
                                    const std::vector<uint32_t> &dispatch_types = {},
                                    const std::string &callback_path = "libprint_callback.so",
                                    uint32_t num_experts = 0, uint32_t skip_steps = 0,
                                    uint32_t expert_lanes = 1,
                                    const std::vector<std::array<uint32_t, 3>> &expert_groups = {},
                                    const std::vector<uint32_t> &skip_pre_dispatch_ops = {},
                                    int callback_context = -1) {
    PlanData plan;

    plan.opHandles.resize(graph.ops.size());
    bind_op_handles(plan.opHandles, graph, kernel_type, op_kernel_types);

    plan.dispatchTypes.assign(graph.ops.size(), 0);
    if (!dispatch_types.empty()) {
        // Explicit per-op dispatch types win: the compiler owns these dense
        // variant IDs, so the launch plan receives them directly instead of
        // depending on optional OpGraph attrs (which elide by default).
        if (dispatch_types.size() != graph.ops.size())
            throw std::invalid_argument("dispatch_types must cover every op");
        plan.dispatchTypes = dispatch_types;
    } else {
        // Compatibility fallback for statically dumped graphs.
        for (const auto &op : graph.ops) {
            if (op.id < 0 || static_cast<size_t>(op.id) >= plan.dispatchTypes.size())
                throw std::runtime_error("invalid op ID for dispatch type");
            plan.dispatchTypes[static_cast<size_t>(op.id)] =
                static_cast<uint32_t>(op.attrs.get<int64_t>("dispatch_type", 0));
        }
    }

    // TileOpIoPlan per op, straight off the graph.
    plan.tileOpIoByOp.resize(graph.ops.size());
    for (const auto &op : graph.ops) {
        const size_t ioCount = op.inputs.size() + op.outputs.size() + op.workspaces.size();
        if (ioCount > triton_dist::OpHandle::kIoCapacity) {
            throw std::runtime_error("op IO count exceeds OpHandle capacity for op: " + op.type);
        }
        plan.tileOpIoByOp[static_cast<size_t>(op.id)] =
            triton_dist::TileOpIoPlan{op.inputs, op.outputs, op.workspaces};
    }

    std::vector<triton_dist::TileNode> nodes;
    std::vector<triton_dist::TileEdge> edges;
    std::vector<std::pair<uint32_t, uint32_t>> opTileRanges;

    if (!tilegraph_path.empty()) {
        triton_dist::TileGraph tg;
        std::string err;
        if (!triton_dist::load_tilegraph_from_file(tilegraph_path, tg, &err)) {
            throw std::runtime_error("load_tilegraph failed: " + err);
        }
        adoptTileGraph(tg, graph.ops.size(), nodes, edges, opTileRanges);
    } else {
        // Without a tile graph, use the legacy per-op fallback.
        printf("[WARN] no tilegraph_path; falling back to per-op tile_count from "
               "OpGraph attrs (default 24). Ops resolving to more tiles than that "
               "will leave their tail unwritten.\n");
        for (const auto &op : graph.ops) {
            emitNodesForOp(op, nodes, opTileRanges);
        }
        buildTileGraphEdges(graph, opTileRanges, edges);
    }

    const int context = callback_context_kind(callback_path, callback_context);
    const bool skip = context == 2;
    if (!skip && (num_experts || skip_steps || expert_lanes != 1 ||
                  !expert_groups.empty() || !skip_pre_dispatch_ops.empty())) {
        throw std::runtime_error("expert metadata requires the skip-inactive callback context");
    }
    std::unordered_set<uint32_t> skipOps(skip_pre_dispatch_ops.begin(), skip_pre_dispatch_ops.end());
    for (auto op : skipOps) {
        if (op >= graph.ops.size()) throw std::runtime_error("invalid skipPreDispatch op id");
    }
    BuiltCbCtxData cbData = buildCbCtxData(graph, nodes, edges, opTileRanges, plan.opHandles, skipOps);
    // Source LaunchPlanner aggregation: use one packed value only when every
    // real tile of the op agrees; otherwise retain the per-tile fallback.
    {
        const uint32_t opCount = static_cast<uint32_t>(plan.opHandles.size());
        const uint32_t tileCount = static_cast<uint32_t>(cbData.tilesBuf.size());
        std::vector<uint32_t> firstMeta(opCount, 0);
        std::vector<bool> seen(opCount, false);
        std::vector<bool> uniform(opCount, true);
        for (uint32_t i = 0; i < tileCount; ++i) {
            const auto &tile = cbData.tilesBuf[i];
            if (tile.opId == UINT16_MAX || tile.opId >= opCount) {
                continue;
            }
            const auto &info = cbData.counterSyncInfoBuf[i];
            const uint32_t meta = packSyncMeta(static_cast<uint32_t>(info.myCount),
                                               static_cast<uint32_t>(info.depCount),
                                               static_cast<uint32_t>(info.skipPreDispatch),
                                               static_cast<uint32_t>(info.nextTileSkipPreDispatch));
            if (!seen[tile.opId]) {
                firstMeta[tile.opId] = meta;
                seen[tile.opId] = true;
            } else if (firstMeta[tile.opId] != meta) {
                uniform[tile.opId] = false;
            }
        }
        for (uint32_t opId = 0; opId < opCount; ++opId) {
            plan.opHandles[opId].unifiedSyncMeta =
                (seen[opId] && uniform[opId]) ? firstMeta[opId] : SYNC_META_SENTINEL;
        }
    }
    if (skip) {
        auto ctx = makeCbCtxView<triton_dist::callbacks::SkipInactiveCtx>(cbData);
        ctx.numExperts = num_experts;
        ctx.skipSteps = skip_steps;
        ctx.expertsPerTile = expert_lanes;
        std::vector<uint64_t> active(graph.ops.size(), 0);
        std::vector<uint32_t> producers(graph.ops.size(), UINT32_MAX);
        plan.activeExpertInputByOp.assign(graph.ops.size(), -1);
        prepareInactiveExperts(ctx, graph, plan.opHandles, expert_groups, skipOps,
                               active, producers, plan.activeExpertInputByOp);
        ctx.activeExpertAddrs = active.data();
        ctx.gmmByProducer = producers.data();
        plan.serializedCbCtx.blob = ctx.serialize();
    } else if (context == 0) {
        plan.serializedCbCtx.blob = makeCbCtxView<>(cbData).serialize();
    } else {
        plan.serializedCbCtx.blob = makeCbCtxView<triton_dist::callbacks::PrintCtx>(cbData).serialize();
    }

    return plan;
}

// Host-only cache payload: no device resources or borrowed Python owners.
// Every instance copies it and resolves its own GM/External/SHMEM addresses.
struct PlanTemplate {
    PlanData plan;
    std::vector<uint8_t> graphIdentity;
    std::string tileIdentity;
    int callbackContext;
    int kernelType;
    std::vector<int> opKernelTypes;
    std::vector<uint32_t> dispatchTypes;
    uint32_t numExperts, skipSteps, expertLanes;
    std::vector<std::array<uint32_t, 3>> expertGroups;
    std::vector<uint32_t> skipOps;
};

static std::vector<uint8_t> plan_graph_identity(triton_dist::OpGraph graph) {
    for (auto &tensor : graph.tensors) tensor.desc.externalAddr = nullptr;
    return triton_dist::serialize_opgraph(graph);
}

static std::string tile_file_identity(const std::string &path) {
    if (path.empty()) return {};
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot read tile graph for plan cache");
    return std::string(std::istreambuf_iterator<char>(file), {});
}

static void rebind_plan(PlanData &plan, const triton_dist::OpGraph &graph, bool skip) {
    for (const auto &op : graph.ops) {
        const auto ids = op_io_ids(op);
        for (size_t i = 0; i < ids.size(); ++i)
            plan.opHandles.at(op.id).io[i] = graph.tensors.at(ids[i]).desc.externalAddr;
    }
    if (skip) {
        triton_dist::callbacks::SkipInactiveCtx ctx;
        if (!ctx.deserialize(plan.serializedCbCtx.data()))
            throw std::runtime_error("invalid cached skip callback context");
        std::vector<uint64_t> active(ctx.opCount, 0);
        for (uint32_t i = 0; i < ctx.opCount; ++i) {
            uint32_t up = ctx.gmmByProducer[i];
            if (up == UINT32_MAX) continue;
            if (up >= ctx.opCount) throw std::runtime_error("invalid cached expert op");
            const int input = up < plan.activeExpertInputByOp.size()
                ? plan.activeExpertInputByOp[up] : -1;
            if (input < 0 || static_cast<size_t>(input) >= triton_dist::OpHandle::kIoCapacity)
                throw std::runtime_error("cached skip callback active-expert input mapping is missing");
            active[up] = reinterpret_cast<uint64_t>(plan.opHandles.at(up).io[input]);
        }
        ctx.activeExpertAddrs = active.data();
        plan.serializedCbCtx.blob = ctx.serialize();
    }
}

// ════════════════════════════════════════════════════════════════════════════
// launch
// ════════════════════════════════════════════════════════════════════════════

struct DeviceScope {
    int32_t previous = -1;
    bool switched = false;
    explicit DeviceScope(int device) {
        if (aclrtGetDevice(&previous) != 0) previous = -1;
        if (previous != device) {
            MK_ASSERT(0 == aclrtSetDevice(device));
            switched = true;
        }
    }
    ~DeviceScope() { if (switched && previous >= 0) (void)aclrtSetDevice(previous); }
};

#include "buffer_manager.h"


// Called with the launch lock held. A copy event protects both pinned regions
// across graphs/devices; no graph can destroy an outstanding copy's host source.
static void wait_upload(GraphContext &env) {
    if (!env.uploadPending) return;
    DeviceScope device(env.device->devId);
    if (env.uploadUntracked) MK_ASSERT(0 == aclrtSynchronizeStream(env.device->aicStream));
    else MK_ASSERT(0 == aclrtSynchronizeEvent(env.uploadEv));
    env.uploadPending = env.uploadUntracked = false;
    if (env.device->staging->copyingGraph == &env)
        env.device->staging->copyingGraph = nullptr;
}

// Profiling storage belongs to a graph Session. Its pinned header remains
// alive until all stream work has drained, including on partial failures.
static void allocate_core_profile(GraphContext &env) {
    static_assert(sizeof(TaskStat) == 64 && offsetof(TaskStat, execStart) == 8, "TaskStat ABI drift");
    static_assert(sizeof(Metrics) == 640064 && offsetof(Metrics, tasks) == 64, "Metrics ABI drift");
    const size_t workers = static_cast<size_t>(std::max(env.device->aicDim + env.device->aivDim, 2 * env.device->aivDim));
    if (!env.aicProfSts)
        MK_ASSERT(0 == aclrtMalloc(&env.aicProfSts, workers * sizeof(Metrics), ACL_MEM_MALLOC_HUGE_FIRST));
    if (!env.aicProfInitialHeader) {
        MK_ASSERT(0 == aclrtMallocHost(&env.aicProfInitialHeader, 64));
        memset(env.aicProfInitialHeader, 0, 64);
        static_cast<int64_t *>(env.aicProfInitialHeader)[1] = 1;
    }
}

static void reset_core_profile(GraphContext &env) {
    const size_t workers = static_cast<size_t>(std::max(env.device->aicDim + env.device->aivDim, 2 * env.device->aivDim));
    const size_t bytes = workers * sizeof(Metrics);
    auto stream = env.device->aicStream;
    MK_ASSERT(0 == aclrtMemsetAsync(env.aicProfSts, bytes, 0, bytes, stream));
    // Dumps also visit unused lanes, which have no worker to publish completion.
    for (size_t worker = 0; worker < workers; ++worker) {
        MK_ASSERT(0 == aclrtMemcpyAsync(static_cast<char *>(env.aicProfSts) + worker * sizeof(Metrics),
            64, env.aicProfInitialHeader, 64, ACL_MEMCPY_HOST_TO_DEVICE, stream));
    }
    printf("[AICORE_PROFILE] enabled=1 workers=%zu capacity=10000 events/worker\n", workers);
}

static void validate_core_profile(const GraphContext &env) {
    int64_t total = 0;
    size_t saturated = 0;
    const size_t workers = static_cast<size_t>(std::max(env.device->aicDim + env.device->aivDim, 2 * env.device->aivDim));
    for (size_t worker = 0; worker < workers; ++worker) {
        int64_t header[2] = {};
        MK_ASSERT(0 == aclrtMemcpy(header, sizeof(header),
            static_cast<char *>(env.aicProfSts) + worker * sizeof(Metrics),
            sizeof(header), ACL_MEMCPY_DEVICE_TO_HOST));
        if (header[0] < 0 || header[0] > AICORE_MAX_EVENT_NUMS || header[1] != 1)
            throw std::runtime_error("Invalid or incomplete AI Core profiling buffer");
        total += header[0];
        saturated += header[0] == AICORE_MAX_EVENT_NUMS;
    }
    printf("[AICORE_PROFILE] recorded=%lld saturated_workers=%zu (raw_profile_aicore_*.data on device)\n",
        static_cast<long long>(total), saturated);
    if (total == 0)
        throw std::runtime_error("AI Core profiling returned no tasks; set ENABLE_PROFILE_AICORE=ON before compiling the graph");
}

static void prepare_context(GraphContext &env, PlanData &plan,
                            uint32_t blockDim, const std::vector<std::string> &tilingData) {
    auto &staging = *env.device->staging;
    if (staging.copyingGraph) wait_upload(*staging.copyingGraph);
    size_t required = MEGA_MAX_AIC_CTX_SIZE + plan.serializedCbCtx.size();
    if (required > staging.capacity) {
        // Allocate first: a failure leaves the previous usable staging intact.
        void *next = nullptr;
        MK_ASSERT(0 == aclrtMallocHost(&next, required));
        if (aclrtFreeHost(staging.data) != 0) {
            (void)aclrtFreeHost(next);
            throw std::runtime_error("cannot replace Host staging");
        }
        staging.data = next;
        staging.capacity = required;
    }
    env.uploadPending = env.uploadUntracked = true;
    staging.copyingGraph = &env;
    env.ctxCopied = false;
    env.cbDataCopied = false;
    env.scoreboardPreCleared = false;
    const std::string identity = callback_runtime_identity(env);
    MK_ASSERT(0 == setup_cb_data(env, plan.serializedCbCtx.data(), plan.serializedCbCtx.size()));
    MK_ASSERT(0 == setup_or_update_ctx(env, plan.opHandles.data(), plan.opHandles.size(),
                                       blockDim, identity, tilingData, plan.dispatchTypes, true));
    MK_ASSERT(0 == aclrtRecordEvent(env.uploadEv, env.device->aicStream));
    env.uploadUntracked = false;
}

// A session pins its graph, borrowed owners and the device/binary shared by
// live graphs. No graph owns a private scheduler stream or private staging.
struct SessionResources {
    GraphContext env;
    PlanData plan;
    // Tensor ids in the same order as each OpHandle's IO array.  Keeping
    // this table in the live Session lets us rebind only declared External
    // tensors without rebuilding the graph or launch plan.
    std::vector<std::vector<int>> opIoTensorIds;
    std::vector<bool> externalTensor;
    bool skipCallback = false;
    py::tuple owners;
    py::tuple pendingOwners;
    std::shared_ptr<BufferManager> memory;
    std::unordered_map<int, py::object> externalOwners;
    aclrtStream callerStream = nullptr; // borrowed; never destroy it
    std::unordered_map<aclrtStream, aclrtEvent> consumerEvents;
    std::unordered_set<aclrtStream> pendingConsumers;
    bool doneRecorded = false;

    void drain() {
        if (doneRecorded) {
            MK_ASSERT(0 == aclrtSynchronizeEvent(env.doneEv));
            doneRecorded = false;
        }
        wait_upload(env);
        for (auto stream : pendingConsumers)
            MK_ASSERT(0 == aclrtSynchronizeEvent(consumerEvents.at(stream)));
        pendingConsumers.clear();
    }
    void release() {
        for (void **ptr : {&env.aicCtx, &env.cbData, &env.aicProfSts, &env.condRegion}) {
            if (*ptr) { MK_ASSERT(0 == aclrtFree(*ptr)); *ptr = nullptr; }
        }
        if (env.aicProfInitialHeader) {
            MK_ASSERT(0 == aclrtFreeHost(env.aicProfInitialHeader));
            env.aicProfInitialHeader = nullptr;
        }
        for (auto *event : {&env.ev, &env.doneEv, &env.inputReadyEv, &env.uploadEv}) {
            if (*event) { MK_ASSERT(0 == aclrtDestroyEvent(*event)); *event = nullptr; }
        }
        for (auto it = consumerEvents.begin(); it != consumerEvents.end();) {
            MK_ASSERT(0 == aclrtDestroyEvent(it->second));
            it = consumerEvents.erase(it);
        }
        env.kernel.reset(); // registrations belong to the device, not its last graph
        if (env.device) {
            env.device->graphs.erase(env.graphId);
            if (env.device->activeGraphId == env.graphId) env.device->activeGraphId = 0;
            if (!g_devices.count(env.device->devId)) {
                // Only unpublished, partially constructed devices roll back here.
                if (env.device->aicStream) MK_ASSERT(0 == aclrtSynchronizeStream(env.device->aicStream));
                env.device->release();
            }
            env.device.reset();
        }
        if (memory) { memory->detach(); memory.reset(); }
    }
};

class Session {
    py::dict profileMetadata;
    std::unique_ptr<SessionResources> state;
    int deviceId = -1, blockDim = 0, aicpuBlockDim = 0, kernelType = 0;
    std::string callbackPath, objectPath, graphPath;
    std::vector<std::string> tilingData;
    std::shared_ptr<PlanTemplate> planTemplate;
    bool planCacheHit = false;
    bool buildStarted = false;
    bool built = false;
    bool quarantined = false;
    uint64_t rebindCount = 0;

    void requireOpen() const {
        if (!state || !built) throw std::runtime_error("session is not built or is closed");
        if (g_failedDevices.count(deviceId))
            throw std::runtime_error("previous launch completion unknown; restart this process before using the device");
    }
    void quarantine() {
        // The scheduler may still touch every address in this context. Retain
        // the complete ownership chain if execution/cleanup is unconfirmed.
        g_failedDevices.insert(deviceId);
        quarantined = true;
        (void)state.release();
    }
public:
    Session() = default;

    void build(int device_id, int block_dim, int aicpu_block_dim,
               const std::string &object_path, const std::string &graph_path,
               const std::string &tilegraph_path, const std::string &callback_path,
               int kernel_type, const std::vector<std::string> &tiling_data,
               const std::vector<int> &op_kernel_types,
               const std::vector<uint32_t> &dispatch_types,
               py::tuple owners, const std::string &callback_identity,
               uint32_t num_experts, uint32_t skip_steps, uint32_t expert_lanes,
               const std::vector<std::array<uint32_t, 3>> &expert_groups,
               const std::vector<uint32_t> &skip_pre_dispatch_ops,
               std::shared_ptr<BufferManager> memory,
               std::shared_ptr<PlanTemplate> cached_plan, int callback_context,
               bool reset_sync_block_lock) {
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        if (buildStarted) throw std::runtime_error("session build already started or session is closed");
        buildStarted = true;
        deviceId = device_id;
        blockDim = block_dim;
        aicpuBlockDim = aicpu_block_dim;
        kernelType = kernel_type;
        callbackPath = callback_path;
        objectPath = object_path;
        graphPath = graph_path;
        tilingData = tiling_data;
        if (deviceId < 0 || deviceId >= int(kMaxDeviceNum) || blockDim <= 0 || aicpuBlockDim <= 0 || aicpuBlockDim > 6 || kernelType < 0 || kernelType > 2)
            throw std::invalid_argument("invalid session device/dimensions");
        if (g_failedDevices.count(deviceId))
            throw std::runtime_error("previous launch completion unknown; restart this process before using the device");
        const int profileLevel = td_aicpu_profile_level();
        const bool profileCore = aicore_profiling_enabled();
        const int context = callback_context_kind(callback_path, callback_context);
        triton_dist::OpGraph graph;
        std::string err;
        if (!triton_dist::load_opgraph_from_file(graph_path, graph, &err))
            throw std::runtime_error("load_opgraph failed: " + err);
        if (!memory && !graph.tensorInitData.empty())
            throw std::invalid_argument("tensor init data requires a native BufferManager");
        DeviceScope device(deviceId);
        state = std::make_unique<SessionResources>();
        state->env.resetSyncBlockLock = reset_sync_block_lock;
        try {
            if (memory) {
                memory->acquire(graph, deviceId);
                state->memory = std::move(memory);
            }
            state->owners = std::move(owners);
            const auto graphIdentity = plan_graph_identity(graph);
            const auto tileIdentity = tile_file_identity(tilegraph_path);
            if (cached_plan) {
                const auto &p = *cached_plan;
                if (p.graphIdentity != graphIdentity || p.tileIdentity != tileIdentity ||
                    p.callbackContext != context || p.kernelType != kernelType || p.opKernelTypes != op_kernel_types ||
                    p.dispatchTypes != dispatch_types ||
                    p.numExperts != num_experts || p.skipSteps != skip_steps || p.expertLanes != expert_lanes ||
                    p.expertGroups != expert_groups || p.skipOps != skip_pre_dispatch_ops)
                    throw std::invalid_argument("cached launch plan construction conditions differ");
                planTemplate = std::move(cached_plan);
                state->plan = planTemplate->plan;
                rebind_plan(state->plan, graph, context == 2);
                planCacheHit = true;
            } else {
                state->plan = buildLaunchPlanBase(
                    graph, tilegraph_path, kernelType, op_kernel_types, dispatch_types, callbackPath,
                    num_experts, skip_steps, expert_lanes, expert_groups, skip_pre_dispatch_ops, context);
                planTemplate = std::make_shared<PlanTemplate>(PlanTemplate{
                    state->plan, graphIdentity, tileIdentity, context, kernelType, op_kernel_types,
                    dispatch_types, num_experts, skip_steps, expert_lanes, expert_groups,
                    skip_pre_dispatch_ops});
                auto unbound = graph;
                for (auto &tensor : unbound.tensors) tensor.desc.externalAddr = nullptr;
                rebind_plan(planTemplate->plan, unbound, context == 2);
            }
            state->opIoTensorIds.clear();
            state->opIoTensorIds.reserve(graph.ops.size());
            state->externalTensor.assign(graph.tensors.size(), false);
            for (const auto &tensor : graph.tensors)
                state->externalTensor.at(static_cast<size_t>(tensor.id)) =
                    tensor.desc.poolHint == triton_dist::MemoryPool::External;
            for (const auto &op : graph.ops)
                state->opIoTensorIds.push_back(op_io_ids(op));
            state->skipCallback = context == 2;
            if (tilingData.size() != graph.ops.size())
                throw std::invalid_argument("tiling table must cover every op");
            for (size_t i = 0; i < graph.ops.size(); ++i) {
                const auto &op = graph.ops[i];
                const auto ids = op_io_ids(op);
                for (size_t j = 0; j < ids.size(); ++j)
                    if (!state->plan.opHandles[i].io[j] && graph.tensors.at(ids[j]).desc.bytes())
                        throw std::invalid_argument("unbound op IO; use planned memory or provide an External tensor");
            }
            state->env.callbackIdentity = callback_identity.empty() ? callbackPath : callback_identity;
            state->env.callbackContext = context;
            acquire_device(state->env, deviceId);
            const auto &device = *state->env.device;
            const int64_t maxBlocks = kernelType == 1 ? device.aivDim : device.aicDim;
            if (blockDim > maxBlocks) throw std::invalid_argument("block_dim exceeds the launched core capacity");
            init_graph(state->env, object_path, kernelType);
            state->env.profileLevel = profileLevel;
            state->env.profileCore = profileCore;
            if (profileCore) allocate_core_profile(state->env);
            prepare_context(state->env, state->plan, blockDim, tilingData);
            profileMetadata["schema_version"] = 1;
            profileMetadata["device_id"] = deviceId;
            profileMetadata["block_dim"] = blockDim;
            profileMetadata["vector_companions"] = device.aivDim / device.aicDim;
            profileMetadata["kernel_type"] = kernelType;
            profileMetadata["graph_path"] = graphPath;
#ifdef ENABLE_PLATFORM_A5
            profileMetadata["platform"] = "A5";
#else
            profileMetadata["platform"] = "A3";
#endif
            py::list ops;
            for (const auto &op : graph.ops) {
                py::dict entry;
                entry["id"] = op.id;
                entry["name"] = op.name.empty() ? op.type : op.name;
                entry["type"] = op.type;
                ops.append(entry);
            }
            profileMetadata["ops"] = ops;
            built = true;
        } catch (...) {
            try { state->drain(); state->release(); state.reset(); }
            catch (...) { quarantine(); }
            throw;
        }
    }

    void run(uint64_t stream_address, py::object profile_metadata) {
        if (!profile_metadata.is_none() && !py::isinstance<py::dict>(profile_metadata))
            throw std::invalid_argument("profile_metadata must be a dictionary or None");
        const int profileLevel = td_aicpu_profile_level();
        const bool profileCore = aicore_profiling_enabled();
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        requireOpen();
        DeviceScope device(deviceId);
        auto &env = state->env;
        state->callerStream = reinterpret_cast<aclrtStream>(stream_address);
        bool computeStarted = false;
        try {
            if (env.profileLevel != profileLevel || env.profileCore != profileCore) {
                // Only a configuration change re-uploads the persistent context.
                state->drain();
                env.profileLevel = profileLevel;
                env.profileCore = profileCore;
                if (profileCore) allocate_core_profile(env);
                prepare_context(env, state->plan, blockDim, tilingData);
            }
            env.device->activeGraphId = env.graphId;
            // Input producers on the caller stream must finish before AICore
            // occupies the cores, even when they are unrelated Torch kernels.
            MK_ASSERT(0 == aclrtRecordEvent(env.inputReadyEv, state->callerStream));
            MK_ASSERT(0 == aclrtStreamWaitEvent(env.device->aicStream, env.inputReadyEv));
            if (profileCore) reset_core_profile(env);
            if (profileLevel > 0)
                printf("[AICPU_PROFILE] requested=1 level=%d\n", profileLevel);
            MK_ASSERT(0 == prepare_callback(env, callbackPath, state->callerStream));
            computeStarted = true;
            MK_ASSERT(0 == launch_kernels_and_finish(env, blockDim, aicpuBlockDim,
                state->callerStream, state->plan.serializedCbCtx.data(), 0, kernelType));
            state->doneRecorded = !kTensorDumpEnabled;
            if (profileLevel > 0 || profileCore) {
                // Profiling output and header validation require completed work.
                // Ordinary Session submissions retain their asynchronous behavior.
                state->drain();
                if (profileCore) validate_core_profile(env);
            }
        } catch (...) {
            if (!computeStarted) {
                try {
                    // A failed event/callback submission can leave joins queued
                    // before compute starts. Drain them before destroying events.
                    MK_ASSERT(0 == aclrtSynchronizeStream(env.device->aicStream));
                    MK_ASSERT(0 == aclrtSynchronizeStream(state->callerStream));
                    state->drain(); state->release(); state.reset();
                }
                catch (...) { computeStarted = true; }
            }
            if (computeStarted) {
                // Stop both sides of a partial handshake before reporting failure.
                const int aicError = env.device->abortStream(env.device->aicStream);
                const int cpuError = env.device->abortStream(state->callerStream);
                quarantine();
                if (aicError || cpuError) {
                    fprintf(stderr, "cannot confirm device tasks stopped: aic=%d aicpu=%d; terminating process\n",
                            aicError, cpuError);
                    std::abort();
                }
                throw std::runtime_error("MegaKernel launch failed on device " + std::to_string(deviceId) +
                    ": object=" + objectPath + ", graph=" + graphPath +
                    "; both streams aborted; resources retained, restart this process");
            }
            throw;
        }
        if (!profile_metadata.is_none())
            profile_metadata.attr("update")(profileMetadata);
    }

    void rebindExternal(const py::dict &bindings, py::tuple owners) {
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        requireOpen();
        if (!state->memory) throw std::runtime_error("rebind_external requires a native BufferManager");
        auto graph = state->memory->reboundGraph(bindings);
        auto bound = graph;
        state->memory->resolve(bound);
        PlanData next = state->plan;
        rebind_plan(next, bound, planTemplate->callbackContext == 2);
        // Old owners survive the drain. New owners survive even if cleanup
        // fails after uploading some of their addresses into the context.
        state->pendingOwners = owners;
        synchronize();
        DeviceScope device(deviceId);
        try {
            prepare_context(state->env, next, blockDim, tilingData);
            state->memory->commitBindings(std::move(graph), owners);
            state->plan = std::move(next);
            state->owners = std::move(owners);
            state->pendingOwners = py::tuple();
            ++rebindCount;
        } catch (...) {
            try { state->drain(); state->release(); state.reset(); }
            catch (...) { quarantine(); }
            throw;
        }
    }

    // Refresh external device addresses for an already-built graph.  This is
    // the TD equivalent of Golden/BlockRT updateExternalAddrs(): topology,
    // tensor metadata, tiling and callback selection remain frozen, while
    // caller-owned External buffers may move (for example after a KV-pool
    // replacement).  The previous launch and registered consumers are drained
    // before changing the device context, so no in-flight kernel can observe a
    // partially rebound IO table.
    void updateExternalAddrs(const py::dict &updates, const py::dict &owners) {
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        requireOpen();
        if (updates.empty()) return;
        if (owners.size() != updates.size())
            throw std::invalid_argument("external address updates require matching tensor owners");
        std::unordered_map<int, void *> changed;
        auto nextOwners = state->externalOwners;
        for (const auto &item : updates) {
            const int tensorId = py::cast<int>(item.first);
            const uint64_t address = py::cast<uint64_t>(item.second);
            if (tensorId < 0 || static_cast<size_t>(tensorId) >= state->externalTensor.size())
                throw std::invalid_argument("external address update has an invalid tensor id");
            if (!state->externalTensor[static_cast<size_t>(tensorId)])
                throw std::invalid_argument("external address update targets a managed tensor");
            if (address == 0)
                throw std::invalid_argument("external address update cannot bind a null pointer");
            if (!owners.contains(item.first) || owners[item.first].is_none())
                throw std::invalid_argument("external address update is missing its tensor owner");
            py::object owner = py::reinterpret_borrow<py::object>(owners[item.first]);
            if (py::cast<uint64_t>(owner.attr("data_ptr")()) != address)
                throw std::invalid_argument("external tensor owner does not match its address");
            nextOwners[tensorId] = std::move(owner);
            changed[tensorId] = reinterpret_cast<void *>(static_cast<uintptr_t>(address));
        }

        auto nextPlan = state->plan;
        std::unordered_set<int> rebound;
        for (size_t opId = 0; opId < state->opIoTensorIds.size(); ++opId) {
            const auto &ids = state->opIoTensorIds[opId];
            auto &handle = nextPlan.opHandles.at(opId);
            for (size_t io = 0; io < ids.size(); ++io) {
                auto it = changed.find(ids[io]);
                if (it == changed.end()) continue;
                handle.io[io] = it->second;
                rebound.insert(ids[io]);
            }
        }
        if (rebound.size() != changed.size())
            throw std::invalid_argument("external address update targets an unused tensor");
        if (state->skipCallback)
            refresh_skip_callback_context(nextPlan);

        // prepare_context drains any prior staging upload, refreshes the
        // callback payload and copies the new OpHandle IO table to device
        // memory.  This is a one-time cost on a pool switch, not a per-replay
        // graph compilation or Session construction.
        try {
            DeviceScope device(deviceId);
            state->drain();
            // Old owners stay pinned until all old work and consumers finish.
            // New owners must be in state before any asynchronous upload, so
            // quarantine retains them too if the upload fails partway through.
            state->externalOwners = std::move(nextOwners);
            state->plan = std::move(nextPlan);
            prepare_context(state->env, state->plan, blockDim, tilingData);
        } catch (...) {
            quarantine();
            throw std::runtime_error("external address refresh failed; session resources retained, restart this process");
        }
    }

    void recordConsumer(uint64_t stream_address) {
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        requireOpen();
        DeviceScope device(deviceId);
        auto stream = reinterpret_cast<aclrtStream>(stream_address);
        auto &event = state->consumerEvents[stream];
        try {
            if (!event) MK_ASSERT(0 == aclrtCreateEventExWithFlag(&event, ACL_EVENT_SYNC));
            MK_ASSERT(0 == aclrtRecordEvent(event, stream));
        }
        catch (...) {
            // Only this failed marker has no event boundary. Confirm its
            // stream before allowing owner release, or retain the whole state.
            if (!event) state->consumerEvents.erase(stream);
            if (aclrtSynchronizeStream(stream) != 0) quarantine();
            throw;
        }
        state->pendingConsumers.insert(stream);
    }

    std::shared_ptr<PlanTemplate> cachedPlan() const { return planTemplate; }

    bool isQuarantined() const { return quarantined; }

    py::dict runtimeReport() const {
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        requireOpen();
        const auto &env = state->env;
        const auto &device = *env.device;
        const size_t binaries = device.kernels.size();
        py::dict report;
        report["graph_id"] = env.graphId;
        report["active_graph_id"] = device.activeGraphId;
        report["device_id"] = deviceId;
        report["device_graphs"] = device.graphs.size();
        report["device_binaries"] = binaries;
        report["aic_stream"] = reinterpret_cast<uintptr_t>(device.aicStream);
        report["aic_local"] = reinterpret_cast<uintptr_t>(device.aicLocal);
        report["sync_block_lock"] = reinterpret_cast<uintptr_t>(device.syncBlockLock);
        report["host_staging"] = reinterpret_cast<uintptr_t>(device.staging->data);
        report["binary_handle"] = reinterpret_cast<uintptr_t>(env.kernel->binaryHandle);
        report["function_stub"] = reinterpret_cast<uintptr_t>(&env.kernel->functionStub);
        report["aic_context"] = reinterpret_cast<uintptr_t>(env.aicCtx);
        report["callback_data"] = reinterpret_cast<uintptr_t>(env.cbData);
        report["events"] = std::array<uintptr_t, 4>{reinterpret_cast<uintptr_t>(env.ev),
            reinterpret_cast<uintptr_t>(env.doneEv), reinterpret_cast<uintptr_t>(env.inputReadyEv),
            reinterpret_cast<uintptr_t>(env.uploadEv)};
        report["upload_pending"] = env.uploadPending;
        report["op_len"] = state->plan.opHandles.size();
        report["block_dim"] = blockDim;
        report["callback_bytes"] = state->plan.serializedCbCtx.size();
        report["context_bytes"] = env.contextBytes;
        report["callback_capacity"] = env.cbDataCapacity;
        report["context_uploads"] = env.contextUploads;
        report["callback_uploads"] = env.callbackUploads;
        report["counter_interval"] = COUNTER_INTERVAL;
        report["plan_cache_hit"] = planCacheHit;
        report["rebind_count"] = rebindCount;
        report["tensor_dump_enabled"] = kTensorDumpEnabled;
#if defined(ENABLE_PLATFORM_A5)
        report["platform"] = "A5";
#elif defined(ENABLE_PLATFORM_A3)
        report["platform"] = "A3";
#else
        report["platform"] = "unspecified";
#endif
#ifdef ENABLE_PRE_DISPATCH
        report["pre_dispatch_enabled"] = true;
#else
        report["pre_dispatch_enabled"] = false;
#endif
        return report;
    }

    void synchronize() {
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        requireOpen();
        try { DeviceScope device(deviceId); state->drain(); }
        catch (...) {
            quarantine();
            throw std::runtime_error("session completion unknown; resources retained, restart this process");
        }
    }

    void copyTo(const py::object &key, const py::bytes &data) {
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        requireOpen();
        if (!state->memory) throw std::runtime_error("session has no native BufferManager");
        synchronize();
        DeviceScope device(deviceId);
        state->memory->upload(state->memory->tensorId(key), data.cast<std::string>());
    }
    py::bytes copyFrom(const py::object &key) {
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        requireOpen();
        if (!state->memory) throw std::runtime_error("session has no native BufferManager");
        synchronize();
        DeviceScope device(deviceId);
        return state->memory->download(state->memory->tensorId(key));
    }
    std::vector<std::vector<uint64_t>> ioAddresses() const {
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        requireOpen();
        std::vector<std::vector<uint64_t>> result;
        for (const auto &handle : state->plan.opHandles) {
            std::vector<uint64_t> io;
            for (const auto ptr : handle.io) io.push_back(reinterpret_cast<uint64_t>(ptr));
            result.push_back(std::move(io));
        }
        return result;
    }

    void close() {
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        buildStarted = true;
        if (quarantined)
            throw std::runtime_error("session completion unknown; resources retained, restart this process");
        if (!state) return;
        if (g_failedDevices.count(deviceId)) {
            quarantine();
            throw std::runtime_error("device completion unknown; session resources retained, restart this process");
        }
        try {
            DeviceScope device(deviceId);
            state->drain(); state->release(); state.reset();
        }
        catch (...) {
            quarantine();
            throw std::runtime_error("session cleanup unconfirmed; resources retained, restart this process");
        }
    }
    ~Session() { try { close(); } catch (...) {} }
};

// Explicit process/device shutdown only. Closing the last graph does not call
// this; registered code, scheduler memory/stream and staging stay resident.
static void release_device(int deviceId) {
    std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
    auto found = g_devices.find(deviceId);
    if (found == g_devices.end()) return;
    if (g_failedDevices.count(deviceId)) throw std::runtime_error("device completion unknown; restart this process");
    if (!found->second->graphs.empty()) throw std::runtime_error("close all graphs before releasing the device");
    DeviceScope device(deviceId);
    try {
        MK_ASSERT(0 == aclrtSynchronizeStream(found->second->aicStream));
        found->second->release();
        g_devices.erase(found);
    } catch (...) { g_failedDevices.insert(deviceId); throw; }
}

PYBIND11_MODULE(megakernel_driver, m) {
    m.doc() = "Ascend megakernel runtime";
    m.attr("TENSOR_DUMP_ENABLED") = kTensorDumpEnabled;
    m.def("release_device", &release_device, py::arg("device_id"));
    py::class_<PlanTemplate, std::shared_ptr<PlanTemplate>>(m, "PlanTemplate");
    py::class_<BufferManager, std::shared_ptr<BufferManager>>(m, "BufferManager")
        .def(py::init<const std::string &, const py::dict &, int, py::tuple, uint64_t, uint64_t, py::object>(),
             py::arg("graph_bytes"), py::arg("plan"), py::arg("device_id"),
             py::arg("owners") = py::tuple(), py::arg("shmem_base") = 0,
             py::arg("shmem_size") = 0, py::arg("shmem_owner") = py::none())
        .def("allocate", &BufferManager::allocate)
        .def("rebind_external", &BufferManager::rebindExternal, py::arg("bindings"), py::arg("owners"))
        .def("device_ptr", &BufferManager::devicePtr, py::arg("tensor"))
        .def("memory_report", &BufferManager::memoryReport)
        .def("copy_to", &BufferManager::copyTo, py::arg("tensor"), py::arg("data"))
        .def("copy_from", &BufferManager::copyFrom, py::arg("tensor"))
        .def("close", &BufferManager::close);
    py::class_<Session>(m, "Session")
        .def("build", &Session::build,
             py::arg("device_id"), py::arg("block_dim"), py::arg("aicpu_block_dim"),
             py::arg("object_path"), py::arg("graph_path"), py::arg("tilegraph_path"),
             py::arg("callback_path"), py::arg("kernel_type"), py::arg("tiling_data"),
             py::arg("op_kernel_types"), py::arg("dispatch_types"), py::arg("owners"),
             py::arg("callback_identity"), py::arg("num_experts") = 0,
             py::arg("skip_steps") = 0, py::arg("moe_experts_per_tile") = 1,
             py::arg("inactive_expert_groups") = std::vector<std::array<uint32_t, 3>>{},
             py::arg("skip_pre_dispatch_ops") = std::vector<uint32_t>{},
             py::arg("memory_manager") = nullptr, py::arg("cached_plan") = nullptr,
             py::arg("callback_context") = -1, py::arg("reset_sync_block_lock") = true)
        .def("run", &Session::run, py::arg("stream_address"), py::arg("profile_metadata") = py::none())
        .def("copy_to", &Session::copyTo, py::arg("tensor"), py::arg("data"))
        .def("copy_from", &Session::copyFrom, py::arg("tensor"))
        .def("update_external_addrs", &Session::updateExternalAddrs,
             py::arg("updates"), py::arg("owners"))
        .def("io_addresses", &Session::ioAddresses)
        .def("rebind_external", &Session::rebindExternal, py::arg("bindings"), py::arg("owners"))
        .def("cached_plan", &Session::cachedPlan)
        .def_property_readonly("quarantined", &Session::isQuarantined)
        .def("runtime_report", &Session::runtimeReport)
        .def("record_consumer", &Session::recordConsumer, py::arg("stream_address"))
        .def("synchronize", &Session::synchronize)
        .def("close", &Session::close);
    m.def("create_session", [] { return std::make_unique<Session>(); });

    // Host-only launch-plan validation entrypoint.
    m.def("build_plan_simulated", [](const std::string &graph_path,
                                      const std::string &object_path,
                                      const std::string &tilegraph_path,
                                      int kernel_type, const std::string &callback_path,
                                      uint32_t num_experts, uint32_t skip_steps, uint32_t expert_lanes,
                                      const std::vector<std::array<uint32_t, 3>> &expert_groups,
                                      const std::vector<uint32_t> &skip_ops, int callback_context) {
        triton_dist::OpGraph graph;
        std::string err;
        if (!triton_dist::load_opgraph_from_file(graph_path, graph, &err))
            throw std::runtime_error("load_opgraph failed: " + err);
        auto plan = buildLaunchPlanBase(graph, tilegraph_path, kernel_type, {}, {},
            callback_path, num_experts, skip_steps, expert_lanes, expert_groups, skip_ops, callback_context);
        py::dict out;
        out["op_count"] = graph.ops.size();
        out["tensor_count"] = graph.tensors.size();
        out["handle_count"] = plan.opHandles.size();
        out["tile_io_count"] = plan.tileOpIoByOp.size();
        out["serialized_cbctx_bytes"] = plan.serializedCbCtx.size();
        out["serialized_cbctx"] = py::bytes(
            reinterpret_cast<const char *>(plan.serializedCbCtx.data()), plan.serializedCbCtx.size());
        out["kernel_names"] = py::make_tuple([&]() {
            py::list names;
            for (const auto &h : plan.opHandles) names.append(h.kernelName);
            return names;
        }());
        return out;
    }, py::arg("graph_path"), py::arg("object_path") = std::string(),
       py::arg("tilegraph_path") = std::string(), py::arg("kernel_type") = 2,
       py::arg("callback_path") = "libprint_callback.so",
       py::arg("num_experts") = 0, py::arg("skip_steps") = 0,
       py::arg("moe_experts_per_tile") = 1,
       py::arg("inactive_expert_groups") = std::vector<std::array<uint32_t, 3>>{},
       py::arg("skip_pre_dispatch_ops") = std::vector<uint32_t>{}, py::arg("callback_context") = -1);

    m.def("query_aicpu_build_info", [](int32_t device_id) {
        struct BuildInfoProbeArgs {
            char kernelName[64];
            char soName[64];
            uint64_t outHbmAddr;
            uint32_t outCapacity;
            uint32_t reserved;
        };
        struct BuildInfoProbeResult {
            uint64_t magic;
            uint32_t version;
            uint32_t buildIdLen;
            uint8_t buildId[32];
            char buildTag[64];
            uint32_t preDispatchEnabled;
            uint32_t reserved;
        };

        DeviceScope scope(device_id);
        aclrtStream stream = nullptr;
        MK_ASSERT(0 == aclrtCreateStream(&stream));
        void *outDev = nullptr;
        int allocRet = aclrtMalloc(&outDev, sizeof(BuildInfoProbeResult), ACL_MEM_MALLOC_HUGE_FIRST);
        if (allocRet != 0) {
            aclrtDestroyStream(stream);
            throw std::runtime_error("aclrtMalloc failed in query_aicpu_build_info: " + std::to_string(allocRet));
        }
        int memsetRet = aclrtMemset(outDev, sizeof(BuildInfoProbeResult), 0, sizeof(BuildInfoProbeResult));
        if (memsetRet != 0) {
            aclrtFree(outDev);
            aclrtDestroyStream(stream);
            throw std::runtime_error("aclrtMemset failed in query_aicpu_build_info: " + std::to_string(memsetRet));
        }

        BuildInfoProbeArgs args{};
        std::snprintf(args.kernelName, sizeof(args.kernelName), "%s", "mkQueryBuildInfo");
        std::snprintf(args.soName, sizeof(args.soName), "%s", "libaicpu_manager.so");
        args.outHbmAddr = reinterpret_cast<uint64_t>(outDev);
        args.outCapacity = sizeof(BuildInfoProbeResult);

        rtAicpuArgsEx_t rtArgs{};
        rtArgs.args = &args;
        rtArgs.argsSize = sizeof(args);
        rtArgs.kernelNameAddrOffset = offsetof(BuildInfoProbeArgs, kernelName);
        rtArgs.soNameAddrOffset = offsetof(BuildInfoProbeArgs, soName);

        int launchRet = rtAicpuKernelLaunchExWithArgs(
            rtKernelType_t::KERNEL_TYPE_AICPU_KFC, "LOADCB_AICPU", 1, &rtArgs, nullptr,
            reinterpret_cast<rtStream_t>(stream), 0);
        int syncRet = (launchRet == 0) ? aclrtSynchronizeStream(stream) : launchRet;
        BuildInfoProbeResult host{};
        int copyRet = (syncRet == 0)
            ? aclrtMemcpy(&host, sizeof(host), outDev, sizeof(host), ACL_MEMCPY_DEVICE_TO_HOST)
            : syncRet;
        if (launchRet == 0 && syncRet != 0) {
            // Stream completion is unknown; retain outDev and stream so an
            // in-flight AICPU probe cannot write to freed device memory.
            throw std::runtime_error(
                "mkQueryBuildInfo probe failed launch=" + std::to_string(launchRet) +
                " sync=" + std::to_string(syncRet) + " copy=" + std::to_string(copyRet));
        }
        aclrtFree(outDev);
        aclrtDestroyStream(stream);
        if (launchRet != 0 || copyRet != 0) {
            throw std::runtime_error(
                "mkQueryBuildInfo probe failed launch=" + std::to_string(launchRet) +
                " sync=" + std::to_string(syncRet) + " copy=" + std::to_string(copyRet));
        }
        static constexpr char kHex[] = "0123456789abcdef";
        std::string buildIdHex;
        const uint32_t len = std::min<uint32_t>(host.buildIdLen, 32U);
        buildIdHex.reserve(len * 2);
        for (uint32_t i = 0; i < len; ++i) {
            buildIdHex.push_back(kHex[(host.buildId[i] >> 4) & 0xF]);
            buildIdHex.push_back(kHex[host.buildId[i] & 0xF]);
        }
        host.buildTag[sizeof(host.buildTag) - 1] = '\0';
        py::dict result;
        result["magic"] = host.magic;
        result["version"] = host.version;
        result["build_id_len"] = host.buildIdLen;
        result["build_id_hex"] = buildIdHex;
        result["build_tag"] = std::string(host.buildTag);
        result["pre_dispatch_enabled"] = (host.preDispatchEnabled != 0);
        return result;
    }, py::arg("device_id") = 0);
}
