#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <TritonDistributed/OpGraph.h>
#include <TritonDistributed/TileGraph.h>
#include "launch_plan.h"
#include "cb_ctx.h"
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
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <dlfcn.h>

namespace py = pybind11;

// ════════════════════════════════════════════════════════════════════════════
// DevEnv + globals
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

// Keep the image and the host stub alive until binary unregistration succeeds.
struct RegisteredKernel {
    std::vector<char> image;
    std::string stubName;
    size_t stub = 0;
    void *binary = nullptr;
    int type = -1;
    bool ready = false;
};

struct DevEnv {
    aclrtStream aicStream = nullptr;
    std::unordered_set<std::string> cbMap;
    struct OpInfo { void *addr; int64_t mix_aiv_offset; };
    std::unordered_map<std::string, OpInfo> opMap;

    aclrtEvent ev = nullptr;
    aclrtEvent evPrevLaunch = nullptr;

    void *aicHdl = nullptr;
    std::unique_ptr<RegisteredKernel> kernel;
    void *syncBlockLock = nullptr;
    void *aicCtx = nullptr;
    void *aicLocal = nullptr;
    void *cbData = nullptr;
    uint64_t cbDependScoreBoardOffset = 0;
    uint64_t cbDependScoreBoardSize = 0;

    bool ctxCopied = false;
    bool cbDataCopied = false;
    bool scoreboardPreCleared = false;
    uint32_t ioTableOffset = 0;
    uint32_t tilingTableOffset = 0;
    size_t tilingTableBytes = 0;

    int64_t aicDim = 0, aivDim = 0;
    uint32_t devId = 0;
    uint32_t cbDataCapacity = 0;
    bool inited = false;
    DevEnv() {}
};

static DevEnv g_devEnv[kMaxDeviceNum];
static void *g_aicCopyBuf = nullptr;
// The staging buffer and per-device runtime state are shared between launches.
static std::mutex g_launchMutex;
static uint64_t g_kernelSerial = 0;
static bool g_failedDevice[kMaxDeviceNum] = {};
using StreamAbortFn = int (*)(aclrtStream);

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
static_assert(sizeof(AicLocal) == 64 + TASK_RING_SIZE * 64, "AicLocal ABI drift");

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

uint64_t get_register_base_addr(int32_t deviceId)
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
    inMapPara.devid = static_cast<uint32_t>(deviceId);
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

int get_register_base_addr_dav3510(int32_t deviceId, std::vector<uint64_t> &regs)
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
    unsigned int devId = deviceId; // GetLogDeviceId();

    struct res_map_info mapInfo;
    mapInfo.target_proc_type = tagProcType::PROCESS_CP1;
    mapInfo.res_type = res_map_type::RES_AICORE;
    mapInfo.flag = 0;
    mapInfo.rsv[0] = 0;

    regs.resize(max_index);
    for (uint32_t coreIndex = 0; coreIndex < max_core; coreIndex++) {
        mapInfo.res_id = coreIndex;
        unsigned long mapAddr;
        unsigned int len = 0x300000;
        halFunc(devId, &mapInfo, &mapAddr, &len);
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

static int mega_register_kernel(DevEnv &env, const char *object_path, int kernel_type) {
    std::ifstream file(object_path, std::ios::binary | std::ios::ate);
    if (!file) {
        printf("cannot load custom kernel .o: %s\n", object_path);
        return -1;
    }
    const auto size = file.tellg();
    if (size <= 0) {
        printf("empty or unreadable custom kernel: %s\n", object_path);
        return -1;
    }
    std::vector<char> image(static_cast<size_t>(size));
    file.seekg(0);
    if (!file.read(image.data(), static_cast<std::streamsize>(image.size()))) {
        printf("cannot read custom kernel: %s\n", object_path);
        return -1;
    }
    // Compare content as well as type: callers may replace a file in place.
    if (env.kernel && env.kernel->ready && env.kernel->type == kernel_type &&
        env.kernel->image == image) {
        return 0;
    }

    // Allocate the next stub before freeing the previous one, so two successive
    // registrations cannot accidentally share the same host stub address.
    auto next = std::make_unique<RegisteredKernel>();
    next->image = std::move(image);
    next->type = kernel_type;
    next->stubName = "kernel_mega_" + std::to_string(++g_kernelSerial);
    if (env.kernel && env.kernel->binary) {
        const int ret = rtDevBinaryUnRegister(env.kernel->binary);
        if (ret) {
            printf("rtDevBinaryUnRegister failed %d\n", ret);
            return ret;  // Keep the old image and stub alive; do not launch.
        }
    }
    env.aicHdl = nullptr;
    env.kernel = std::move(next);
    auto &kernel = *env.kernel;
    rtDevBinary_t binary{};
    binary.magic = (kernel_type == 1) ? RT_DEV_BINARY_MAGIC_ELF_AIVEC : RT_DEV_BINARY_MAGIC_ELF;
    binary.version = 0;
    binary.data = kernel.image.data();
    binary.length = kernel.image.size();
    int ret = rtDevBinaryRegister(&binary, &kernel.binary);
    if (ret) {
        printf("rtDevBinaryRegister failed %d\n", ret);
        return ret;
    }
    ret = rtFunctionRegister(kernel.binary, &kernel.stub, kernel.stubName.c_str(), "kernel", 0);
    if (ret) {
        printf("rtFunctionRegister failed %d\n", ret);
        // Keep this partially registered binary owned by env. A later retry
        // unregisters it before replacing its image/stub.
        return ret;
    }
    kernel.ready = true;
    env.aicHdl = &kernel.stub;
    printf("[mega_register_kernel] devId=%u type=%d stub=%s object=%s\n",
           env.devId, kernel_type, kernel.stubName.c_str(), object_path);
    return 0;
}

static int mega_launch_aicore(const DevEnv &env, uint32_t blockDim) {
    void *syncBlockLock = env.syncBlockLock;
    int64_t lockInitVal = 0;
    const int ret = aclrtMemcpy(syncBlockLock, sizeof(int64_t), &lockInitVal,
                               sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret) return ret;
    printf("[custom_aicore] sync=%p aicCtx=%p blockDim=%u\n", syncBlockLock, (void*)env.aicCtx, blockDim);
    struct {
        void *syncBlockLock;
        void *workspace;
        int64_t ctxData;
        int32_t gridX;
        int32_t gridY;
        int32_t gridZ;
    } launch_args = {syncBlockLock, nullptr, (int64_t)env.aicCtx, (int32_t)blockDim, 1, 1};
    return rtKernelLaunch(env.aicHdl, blockDim, &launch_args, sizeof(launch_args), NULL, (rtStream_t)env.aicStream);
}

// ════════════════════════════════════════════════════════════════════════════
// fill_op_ctx_table (simplified: only io pointers, no nm parsing)
// ════════════════════════════════════════════════════════════════════════════

static int fill_op_ctx_table(DevEnv &env, triton_dist::OpHandle oh[], size_t opLen, AicCtx *ctx,
                              char *io_start, char *&args_start, size_t ioBytes,
                              const std::vector<std::string> &tiling_ops) {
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
        y.addr = env.aicHdl;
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

static void fill_aic_ctx_meta(AicCtx *ctx, const DevEnv &env, size_t opLen,
    uint32_t blockDim, const std::string &cbSoName) {
    ctx->opLen = opLen;
    ctx->cbHash = std::hash<std::string>()(cbSoName);
    ctx->blockDim = blockDim;
    ctx->aicCnt = env.aicDim;
    ctx->aivCnt = env.aivDim;
    ctx->devId = env.devId;
    ctx->ioCapacity = triton_dist::OpHandle::kIoCapacity;
    ctx->profileFlags = 0;
    ctx->profileFilterLevel = 0;
    // countersBase = cbData + the serialized counters-segment offset;
    // cbData is set up before this call, so the offset is ready here.
    ctx->countersBase = reinterpret_cast<__gm__ uint8_t*>(
        reinterpret_cast<uintptr_t>(env.cbData) + env.cbDependScoreBoardOffset);
}

static void init_aic_ctx(AicCtx *ctx, const DevEnv &env, size_t opLen, uint32_t blockDim, const std::string &cb) {
    memset(ctx, 0, offsetof(AicCtx, opCtx));
    ctx->local = static_cast<AicLocal*>(env.aicLocal);
    fill_aic_ctx_meta(ctx, env, opLen, blockDim, cb);
    uint64_t fftsAddr = 0;
    uint32_t fftsLen = 0;
    rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);
    ctx->fftsAddr = fftsAddr;
}

// ════════════════════════════════════════════════════════════════════════════
// mega_init_device
// ════════════════════════════════════════════════════════════════════════════

static int mega_init_device(uint32_t devId, const char *object_path, int kernel_type) {
    MK_ASSERT(devId < get_device_count());
    auto &env = g_devEnv[devId];
    if (env.inited) {
        // The preceding callback stream was synchronized before launch returned.
        // Also finish all AIC work before replacing a binary or shared buffers.
        const int ret = aclrtSynchronizeStream(env.aicStream);
        if (ret) return ret;
        return mega_register_kernel(env, object_path, kernel_type);
    }

    // Retain one device reference for the lifetime of these cached resources.
    // Each launch separately balances its own SetDevice/ResetDevice pair.
    // Do not release this reference while env still owns streams and pointers.
    const int retainRet = aclrtSetDevice(devId);
    if (retainRet) return retainRet;
    env.devId = devId;

    const auto failInit = [&](int error) {
        if (env.ev) aclrtDestroyEvent(env.ev);
        if (env.syncBlockLock) aclrtFree(env.syncBlockLock);
        if (env.cbData) aclrtFree(env.cbData);
        if (env.aicLocal) aclrtFree(env.aicLocal);
        if (env.aicCtx) aclrtFree(env.aicCtx);
        if (env.aicStream) aclrtDestroyStream(env.aicStream);
        env = DevEnv{};
        aclrtResetDevice(devId);  // Balance only the failed persistent retain.
        return error;
    };
    int ret = aclrtCreateStream(&env.aicStream);
    if (ret) return failInit(ret);
    ret = aclrtMalloc(&env.aicCtx, MEGA_MAX_AIC_CTX_SIZE, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret) return failInit(ret);
    ret = rtGetDeviceInfo(devId, RT_MODULE_TYPE_AICORE, INFO_TYPE_CORE_NUM, &env.aicDim);
    if (ret) return failInit(ret);
    ret = rtGetDeviceInfo(devId, RT_MODULE_TYPE_VECTOR_CORE, INFO_TYPE_CORE_NUM, &env.aivDim);
    if (ret) return failInit(ret);
    printf("[mega_init_device] devId=%u aicDim=%ld aivDim=%ld\n", devId, env.aicDim, env.aivDim);
    ret = aclrtMalloc(&env.aicLocal, (env.aicDim + env.aivDim) * sizeof(AicLocal), ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret) return failInit(ret);
    ret = aclrtMalloc(&env.cbData, MEGA_DEFAULT_CB_CTX_SIZE, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret) return failInit(ret);
    env.cbDataCapacity = MEGA_DEFAULT_CB_CTX_SIZE;
    ret = aclrtCreateEventExWithFlag(&env.ev, ACL_EVENT_SYNC);
    if (ret) return failInit(ret);
    ret = aclrtMalloc(&env.syncBlockLock, sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret) return failInit(ret);
    env.inited = true;
    return mega_register_kernel(env, object_path, kernel_type);
}

// ════════════════════════════════════════════════════════════════════════════
// dump_core_info
// ════════════════════════════════════════════════════════════════════════════

static void dump_core_info(const DevEnv &env, uint32_t blockDim) {
    printf("[mega_init_ctx] devId=%u aicDim=%ld aivDim=%ld vdc=%ld blockDim=%u\n",
        env.devId, env.aicDim, env.aivDim, env.aivDim / std::max(env.aicDim, 1L), blockDim);
}

// ════════════════════════════════════════════════════════════════════════════
// setup_cb_data
// ════════════════════════════════════════════════════════════════════════════

static int setup_cb_data(DevEnv &env, void *cbData, size_t cbDataSize) {
    if (cbData != nullptr && !env.cbDataCopied) {
        env.cbDependScoreBoardOffset = *((uint64_t*)cbData);
        env.cbDependScoreBoardSize = (*((uint64_t*)cbData + 1)) * 64;
        printf("[setup_cb_data] scoreboard offset=%llu size=%llu\n",
            env.cbDependScoreBoardOffset, env.cbDependScoreBoardSize);
        if (cbDataSize > env.cbDataCapacity) {
            // mega_init_device has synchronized the preceding launch. Allocate
            // first so allocation failure cannot invalidate the existing buffer.
            void *newCbData = nullptr;
            int ret = aclrtMalloc(&newCbData, cbDataSize, ACL_MEM_MALLOC_HUGE_FIRST);
            if (ret) return ret;
            ret = aclrtFree(env.cbData);
            if (ret) {
                aclrtFree(newCbData);
                return ret;
            }
            env.cbData = newCbData;
            printf("[setup_cb_data] Reallocated cbData to %zu bytes\n", cbDataSize);
            env.cbDataCapacity = cbDataSize;
        }
        const int ret = aclrtMemcpyAsync(env.cbData, env.cbDataCapacity, cbData, cbDataSize,
                                        ACL_MEMCPY_HOST_TO_DEVICE, env.aicStream);
        if (ret) return ret;
        env.cbDataCopied = true;
    }

    return 0;
}

// ════════════════════════════════════════════════════════════════════════════
// setup_or_update_ctx
// ════════════════════════════════════════════════════════════════════════════

static int setup_or_update_ctx(DevEnv &env, triton_dist::OpHandle oh[], size_t opLen, uint32_t blockDim,
                        const std::string &cbSoName,
                        const std::vector<std::string> &tiling_ops,
                        bool refreshCtx) {
    if ((!env.ctxCopied) || refreshCtx) {
        if (!g_aicCopyBuf) {
            const int ret = aclrtMallocHost(&g_aicCopyBuf, MEGA_MAX_AIC_CTX_SIZE);
            if (ret) return ret;
        }
        AicCtx *ctx = static_cast<AicCtx *>(g_aicCopyBuf);
        init_aic_ctx(ctx, env, opLen, blockDim, cbSoName);

        const size_t ioBytes = sizeof(void *) * triton_dist::OpHandle::kIoCapacity;
        char *io_start = reinterpret_cast<char *>(ALIGN_UP(reinterpret_cast<uintptr_t>(&ctx->opCtx[opLen]), 8));
        char *args_start = reinterpret_cast<char *>(ALIGN_UP(reinterpret_cast<uintptr_t>(io_start + opLen * ioBytes), 8));
        int ret = fill_op_ctx_table(env, oh, opLen, ctx, io_start, args_start, ioBytes, tiling_ops);
        if (ret != 0) return ret;

        const size_t copyBytes = static_cast<size_t>(args_start -
            reinterpret_cast<char *>(ctx)) + env.tilingTableBytes;
        ret = aclrtMemcpyAsync(env.aicCtx, MEGA_MAX_AIC_CTX_SIZE, ctx,
            copyBytes, ACL_MEMCPY_HOST_TO_DEVICE, env.aicStream);
        if (ret) return ret;
        env.ctxCopied = true;
    } else {
        const size_t ioBytes = sizeof(void *) * triton_dist::OpHandle::kIoCapacity;
        char *io_start = static_cast<char *>(g_aicCopyBuf) + env.ioTableOffset;
        for (size_t i = 0; i < opLen; i++) {
            memcpy(io_start + i * ioBytes, oh[i].io, ioBytes);
        }
        MK_ASSERT(0 == aclrtMemcpyAsync(static_cast<char *>(env.aicCtx) + env.ioTableOffset,
            opLen * ioBytes, io_start, opLen * ioBytes, ACL_MEMCPY_HOST_TO_DEVICE, env.aicStream));
        size_t total = 0;
        for (const auto &payload : tiling_ops) {
            total = (total + 7) & ~size_t(7);
            total += payload.size();
        }
        if (total != env.tilingTableBytes) {
            printf("tiling table layout changed on refresh: bytes=%zu expected=%u\n",
                   total, env.tilingTableBytes);
            return -1;
        }
        size_t cursor = 0;
        for (const auto &payload : tiling_ops) {
            cursor = (cursor + 7) & ~size_t(7);
            memcpy(static_cast<char *>(g_aicCopyBuf) + env.tilingTableOffset + cursor,
                   payload.data(), payload.size());
            cursor += payload.size();
        }
        MK_ASSERT(0 == aclrtMemcpyAsync(static_cast<char *>(env.aicCtx) + env.tilingTableOffset,
            env.tilingTableBytes, static_cast<char *>(g_aicCopyBuf) + env.tilingTableOffset,
            env.tilingTableBytes,
            ACL_MEMCPY_HOST_TO_DEVICE, env.aicStream));
    }
    return 0;
}

// ════════════════════════════════════════════════════════════════════════════
// load_and_launch_callback
// ════════════════════════════════════════════════════════════════════════════

static int load_and_launch_callback(DevEnv &env, const std::string &cb, const std::string &cbSoName, aclrtStream aicpuStream) {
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
    env.cbMap.insert(cb);
    return ret;
}

// ════════════════════════════════════════════════════════════════════════════
// mega_init_ctx
// ════════════════════════════════════════════════════════════════════════════

static int mega_init_ctx(DevEnv &env, triton_dist::OpHandle oh[], size_t opLen, uint32_t blockDim,
                  const std::string &cb, void *cbData, size_t cbDataSize,
                  aclrtStream aicpuStream, const std::vector<std::string> &tiling_data, bool refreshCtx) {
    int ret;
    const std::string cbSoName = cb + std::to_string(env.devId);
    dump_core_info(env, blockDim);
    if (refreshCtx) {
        env.cbDataCopied = false;
        env.scoreboardPreCleared = false;
        env.ctxCopied = false;
    }
    ret = setup_cb_data(env, cbData, cbDataSize);
    if (ret != 0) return ret;
    ret = setup_or_update_ctx(env, oh, opLen, blockDim, cbSoName, tiling_data, refreshCtx);
    if (ret != 0) return ret;
    ret = aclrtRecordEvent(env.ev, env.aicStream);
    if (ret) return ret;
    if (env.cbMap.find(cb) == env.cbMap.end()) {
        ret = load_and_launch_callback(env, cb, cbSoName, aicpuStream);
        if (ret != 0) return ret;
    }
    return 0;
}

// ════════════════════════════════════════════════════════════════════════════
// mega_launch_aicpu
// ════════════════════════════════════════════════════════════════════════════

static int mega_launch_aicpu(const DevEnv &env, uint32_t aicpuBlockDim, aclrtStream aicpuStream, void *cbData, uint32_t flags, int kernel_type) {
    MK_ASSERT(0 == aclrtStreamWaitEvent(aicpuStream, env.ev));
    AicpuCtxArgs args;
    strcpy(args.kernelName, "testFunc"); // kernel name in aicpu_manger.cpp
    strcpy(args.soName, "libaicpu_manager.so"); // shared library compiled from aicpu_manger.cpp
    args.cbData = env.cbData;
    args.ctx = (AicCtx *)env.aicCtx;
    args.aicpuDim = aicpuBlockDim;
    args.flags = flags;
    args.kernel_type = kernel_type;  // 0=cube, 1=aiv, 2=mix; 3=uninitialized
#ifdef ENABLE_PLATFORM_A3
    args.regBaseAddr = get_register_base_addr(static_cast<int32_t>(env.devId));
#endif

#ifdef ENABLE_PLATFORM_A5
    printf("ENABLE_PLATFORM_A5 \n");
    std::vector<uint64_t> regs;
    get_register_base_addr_dav3510((int32_t &)env.devId, regs);
    printf("regs.size() = %d \n", (int)regs.size());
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

static int launch_kernels_and_finish(DevEnv &env, int32_t devId, uint32_t blockDim,
                              uint32_t aicpuBlockDim, aclrtStream aicpuStream,
                              void *cbData, uint32_t flags, int kernel_type) {
    int ret;
    if ((ret = mega_launch_aicore(env, blockDim))) {
        printf("mega launch aicore error\n");
        return ret;
    }
    // Explicit fault injection for the partial-launch cleanup regression.
    const char *inject = std::getenv("TRITON_DIST_TEST_FAIL_AICPU_LAUNCH");
    if (inject && std::strcmp(inject, "1") == 0) {
        printf("[test] injected AICPU launch failure after AICore submission\n");
        return -1;
    }
    if ((ret = mega_launch_aicpu(env, aicpuBlockDim, aicpuStream, cbData, flags, kernel_type))) {
        printf("mega launch aicpu error\n");
        return ret;
    }
    MK_ASSERT(0 == aclrtRecordEvent(env.ev, aicpuStream));
    MK_ASSERT(0 == aclrtStreamWaitEvent(g_devEnv[devId].aicStream, env.ev));

    // [DEV io] readback
    {
        const size_t opCtxOff = offsetof(AicCtx, opCtx);
        const size_t argsOffInOpCtx = offsetof(OpCtx, args_offset);
        const size_t argsOff = opCtxOff + argsOffInOpCtx;
        size_t ioTableOff = env.ioTableOffset;
        uint64_t devIo[4] = {0};
        uint64_t devArgsOff = 0;
        aclrtMemcpy(&devArgsOff, 4, (char*)env.aicCtx + argsOff, 4, ACL_MEMCPY_DEVICE_TO_HOST);
        aclrtMemcpy(devIo, 24, (char*)env.aicCtx + ioTableOff, 24, ACL_MEMCPY_DEVICE_TO_HOST);
    }
    return 0;
}

// ════════════════════════════════════════════════════════════════════════════
// PlanData: replaces LaunchPlan, only what we need
// ════════════════════════════════════════════════════════════════════════════

struct PlanData {
    std::vector<triton_dist::OpHandle> opHandles;
    std::vector<triton_dist::TileOpIoPlan> tileOpIoByOp;
    triton_dist::SerializedCbCtx serializedCbCtx;
};

// ════════════════════════════════════════════════════════════════════════════
// bind_op_handles: fill OpHandle.io[] from OpGraph external_addr
// ════════════════════════════════════════════════════════════════════════════

static void bind_op_handles(std::vector<triton_dist::OpHandle> &opHandles,
                            const triton_dist::OpGraph &graph, int kernel_type,
                            const std::vector<int> &op_kernel_types = {}) {
    std::unordered_map<int, void*> tensorAddrs;
    for (const auto &t : graph.tensors)
        tensorAddrs[t.id] = t.desc.externalAddr;

    for (const auto &op : graph.ops) {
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
        handle.kernel_type = static_cast<MK_KernelType>(kt | TRITON_FLAG);
        // No per-op syncMeta aggregation: the sentinel makes the aicpu
        // side fall back to per-tile dependInfo reads.
        handle.unifiedSyncMeta = SYNC_META_SENTINEL;
        printf("[bind] op%d %-16s kernel_type=0x%x\n",
               op.id, op.type.c_str(), kt | TRITON_FLAG);
        size_t ioIdx = 0;
        for (int tid : op.inputs)
            if (ioIdx < triton_dist::OpHandle::kIoCapacity) handle.io[ioIdx++] = tensorAddrs[tid];
        for (int tid : op.outputs)
            if (ioIdx < triton_dist::OpHandle::kIoCapacity) handle.io[ioIdx++] = tensorAddrs[tid];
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
    opTileRanges.assign(opCount, {0u, 0u});
    std::vector<char> seen(opCount, 0);
    for (uint32_t i = 0; i < nodes.size(); ++i) {
        const auto &n = nodes[i];
        if (n.id != i) {
            throw std::runtime_error("tile graph node ids must be dense and in order");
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
        if (n.tileId != range.second) {
            throw std::runtime_error("tile graph tile ids must run 0..n-1 within an op");
        }
        range.second += 1;
    }
    for (size_t i = 0; i < opCount; ++i) {
        if (!seen[i]) {
            throw std::runtime_error("tile graph has no tiles for op " + std::to_string(i));
        }
    }
    for (const auto &e : edges) {
        if (e.src >= nodes.size() || e.dst >= nodes.size()) {
            throw std::runtime_error("tile graph edge references a tile outside the graph");
        }
    }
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
// Hardcoded: all ops are TRITON_MIX → counter decrement by 3
// ════════════════════════════════════════════════════════════════════════════

static BuiltCbCtxData buildCbCtxData(
    const triton_dist::OpGraph &g,
    const std::vector<triton_dist::TileNode> &nodes,
    const std::vector<triton_dist::TileEdge> &edges,
    const std::vector<std::pair<uint32_t, uint32_t>> &opTileRanges,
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

    // counters[] (hardcoded opIsMix=all 1 → +3). One int32 per tile:
    // on A5 COUNTER_INTERVAL == 4, so the serialized counters segment
    // (totalTileCount * COUNTER_INTERVAL / sizeof(int32_t) int32s) is exactly
    // this buffer, matching upstream launch_planner.
    static_assert(COUNTER_INTERVAL == sizeof(int32_t),
        "vendored driver is A5-only: counters buffers are sized one int32 "
        "per tile (build with ENABLE_PLATFORM_A5)");
    storage.countersBuf.assign(nodeCount, 0);
    for (const auto &e : edges) {
        storage.countersBuf[e.dst] += 3;
    }

    // counterDepList[]: per-tile packed successor byte offsets, followed by
    // counterSyncInfo[] with uint32 offsets relative to countersBase (the
    // device rebuilds absolute addresses via AicCtx.countersBase + offset).
    storage.counterDepListBuf.assign(storage.edgesBuf.size(), 0);
    storage.counterSyncInfoBuf.resize(nodeCount);
    uint32_t depListCursor = 0;
    const uint32_t depListBaseOffset = 2U * nodeCount * COUNTER_INTERVAL;
    for (uint32_t i = 0; i < nodeCount; ++i) {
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
                    info.myCounter[info.myCount++] =
                        static_cast<uint32_t>(i * COUNTER_INTERVAL);
                    hasMySelf = true;
                }
            }
        }
        for (uint32_t post : tileToPostTiles[i]) {
            if (skipPreDispatchOps.count(nodes[post].opId)) {
                info.nextTileSkipPreDispatch = 1;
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
    std::vector<uint64_t> &active, std::vector<uint32_t> &producers) {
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
        const bool fused = ctx.opTypeIs(up, "tiled_grouped_matmul_gateup_swiglu_w4a8");
        if ((!ctx.opTypeIs(producer, "moe_init_routing_v3") &&
             !ctx.opTypeIs(producer, "moe_init_routing") &&
             !ctx.opTypeIs(producer, "ascendc_moe_init_routing_v3")) ||
            (fused ? down != up + 1 : (down != up + 2 ||
                (!ctx.opTypeIs(up, "tiled_grouped_matmul_down_w4a8") &&
                 !ctx.opTypeIs(up, "tiled_grouped_matmul_gateup_w4a8")))) ||
            !ctx.opTypeIs(down, "tiled_grouped_matmul_down_w4a8")) {
            throw std::runtime_error("unsupported native expert chain for skip callback");
        }
        if (!fused && !ctx.opTypeIs(up + 1, "ascendc_swiglu_group_quant"))
            throw std::runtime_error("skip callback requires native expert-lane SwiGLU");
        const auto &upOp = graph.ops[up];
        const auto &downOp = graph.ops[down];
        const auto &initOp = graph.ops[producer];
        if (upOp.inputs.size() < 7 || downOp.inputs.size() < 7 || initOp.outputs.size() < 2 ||
            upOp.inputs[0] != initOp.outputs[0] || upOp.inputs[3] != initOp.outputs[1] ||
            downOp.inputs[2] != upOp.inputs[2] || downOp.inputs[5] != upOp.inputs[5] ||
            !handles[up].io[5]) {
            throw std::runtime_error("skip callback routing/GMM tensor bindings do not match");
        }
        // Check logical tensor ids, not recyclable addresses from earlier layers.
        bool foundSort = false;
        for (uint32_t op = 0; op < producer; ++op) {
            const auto &sort = graph.ops[op];
            if ((ctx.opTypeIs(op, "moe_sort_expertidx_and_token_count") ||
                 ctx.opTypeIs(op, "ascendc_moe_sort_expertidx_and_token_count")) &&
                sort.outputs.size() >= 4 &&
                sort.outputs[2] == upOp.inputs[2] && sort.outputs[3] == upOp.inputs[5]) {
                foundSort = true;
            }
        }
        if (!foundSort) throw std::runtime_error("skip callback compact active list has no sort/count producer");
        auto descriptor = [&](int tensorId) -> const triton_dist::TensorDesc & {
            for (const auto &tensor : graph.tensors) {
                if (tensor.id == tensorId) return tensor.desc;
            }
            throw std::runtime_error("skip callback tensor descriptor is missing");
        };
        const auto &weight = descriptor(upOp.inputs[1]);
        const auto &compact = descriptor(upOp.inputs[5]);
        if (weight.shape.empty() || weight.shape[0] != ctx.numExperts ||
            compact.dtype != triton_dist::DType::I32 || compact.shape.size() != 1 ||
            compact.shape[0] < static_cast<int64_t>(ctx.numExperts) + 1) {
            throw std::runtime_error("skip callback expert count/compact-list descriptor mismatch");
        }
        for (uint32_t op = up; op <= down; ++op) {
            if (!occupied.insert(op).second || ctx.ops[op].totalTiles != ctx.expertsPerTile ||
                !skipOps.count(op)) {
                throw std::runtime_error("skip callback requires uniform expert lanes and skipPreDispatch");
            }
            if (op > up) {
                const auto &prev = graph.ops[op - 1];
                const auto &next = graph.ops[op];
                const size_t output = fused && op == down ? 1 : 0;
                if (prev.outputs.size() <= output || next.inputs.empty() ||
                    prev.outputs[output] != next.inputs[0]) {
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
        active[up] = reinterpret_cast<uint64_t>(handles[up].io[5]);
        producers[producer] = up;
    }
}

static PlanData buildLaunchPlanBase(const triton_dist::OpGraph &graph,
                                    const std::string &tilegraph_path,
                                    int kernel_type = 2,
                                    const std::vector<int> &op_kernel_types = {},
                                    const std::string &callback_path = "libprint_callback.so",
                                    uint32_t num_experts = 0, uint32_t skip_steps = 0,
                                    uint32_t expert_lanes = 1,
                                    const std::vector<std::array<uint32_t, 3>> &expert_groups = {},
                                    const std::vector<uint32_t> &skip_pre_dispatch_ops = {}) {
    PlanData plan;

    plan.opHandles.resize(graph.ops.size());
    bind_op_handles(plan.opHandles, graph, kernel_type, op_kernel_types);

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

    const auto callback = callback_path.substr(callback_path.find_last_of("/\\") + 1);
    const bool skip = callback == "libskip_inactive_callback.so";
    if (!skip && (num_experts || skip_steps || expert_lanes != 1 ||
                  !expert_groups.empty() || !skip_pre_dispatch_ops.empty())) {
        throw std::runtime_error("expert metadata requires libskip_inactive_callback.so");
    }
    std::unordered_set<uint32_t> skipOps(skip_pre_dispatch_ops.begin(), skip_pre_dispatch_ops.end());
    for (auto op : skipOps) {
        if (op >= graph.ops.size()) throw std::runtime_error("invalid skipPreDispatch op id");
    }
    BuiltCbCtxData cbData = buildCbCtxData(graph, nodes, edges, opTileRanges, skipOps);
    if (skip) {
        auto ctx = makeCbCtxView<triton_dist::callbacks::SkipInactiveCtx>(cbData);
        ctx.numExperts = num_experts;
        ctx.skipSteps = skip_steps;
        ctx.expertsPerTile = expert_lanes;
        std::vector<uint64_t> active(graph.ops.size(), 0);
        std::vector<uint32_t> producers(graph.ops.size(), UINT32_MAX);
        prepareInactiveExperts(ctx, graph, plan.opHandles, expert_groups, skipOps, active, producers);
        ctx.activeExpertAddrs = active.data();
        ctx.gmmByProducer = producers.data();
        plan.serializedCbCtx.blob = ctx.serialize();
    } else if (callback == "libdefault_callback.so") {
        plan.serializedCbCtx.blob = makeCbCtxView<>(cbData).serialize();
    } else {
        plan.serializedCbCtx.blob = makeCbCtxView<triton_dist::callbacks::PrintCtx>(cbData).serialize();
    }

    return plan;
}

// ════════════════════════════════════════════════════════════════════════════
// launch
// ════════════════════════════════════════════════════════════════════════════


// Per-call stream/reference cleanup. The launch plan must outlive this scope.
struct LaunchScope {
    int deviceId;
    aclrtStream stream = nullptr;
    bool deviceAcquired = false;
    aclrtStream aicStream = nullptr;
    StreamAbortFn abortStream = nullptr;
    bool launchPending = false;
    bool streamCompleted = false;

    int close() {
        int firstError = 0;
        if (launchPending) {
            // AICore can be polling for an AICPU handshake forever. Waiting is
            // not cancellation: stop BOTH mutually dependent streams first.
            g_failedDevice[deviceId] = true;
            const int aicError = abortStream(aicStream);
            const int cpuError = abortStream(stream);
            fprintf(stderr, "partial launch aborted: aic=%d aicpu=%d; restart process\n",
                    aicError, cpuError);
            launchPending = false;
            if (aicError || cpuError) {
                // Do not unwind/free host buffers still potentially in use.
                fprintf(stderr, "cannot confirm device tasks stopped; terminating process\n");
                std::abort();
            }
            // Synchronizing an aborted stream reports STREAM_ABORT; do not
            // mistake it for another cleanup failure or wait on it again.
        } else if (stream && !streamCompleted) {
            firstError = aclrtSynchronizeStream(stream);
            if (firstError) fprintf(stderr, "cleanup synchronize failed: %d\n", firstError);
        }
        if (stream) {
            const int ret = aclrtDestroyStream(stream);
            if (ret) fprintf(stderr, "aclrtDestroyStream failed: %d\n", ret);
            if (!firstError) firstError = ret;
            stream = nullptr;
        }
        if (deviceAcquired) {
            const int ret = aclrtResetDevice(deviceId);
            if (ret) fprintf(stderr, "aclrtResetDevice failed: %d\n", ret);
            if (!firstError) firstError = ret;
            deviceAcquired = false;
        }
        return firstError;
    }

    ~LaunchScope() {
        const int ret = close();
        if (ret) printf("launch cleanup failed: %d\n", ret);
    }
};

static int launch(int device_id, int block_dim, int aicpu_block_dim,
                   std::string object_path, std::string graph_path,
                   std::string tilegraph_path,
                   std::string callback_path, int kernel_type,
                   const std::vector<std::string> &tiling_data,
                   std::vector<int> op_kernel_types,
                   uint32_t num_experts, uint32_t skip_steps, uint32_t expert_lanes,
                   const std::vector<std::array<uint32_t, 3>> &expert_groups,
                   const std::vector<uint32_t> &skip_pre_dispatch_ops) {
    std::lock_guard<std::mutex> lock(g_launchMutex);
    if (device_id < 0 || static_cast<uint32_t>(device_id) >= get_device_count()) {
        printf("invalid device_id: %d\n", device_id);
        return -1;
    }
    if (g_failedDevice[device_id]) {
        fprintf(stderr, "device launch state invalid after failure; restart process\n");
        return -1;
    }
    // Resolve before submitting work; older runtimes must fail safely rather
    // than enter a partial launch without a supported cancellation mechanism.
    auto abortStream = reinterpret_cast<StreamAbortFn>(dlsym(RTLD_DEFAULT, "aclrtStreamAbort"));
    if (!abortStream) {
        fprintf(stderr, "aclrtStreamAbort is required for safe launch cleanup\n");
        return -1;
    }
    triton_dist::OpGraph graph;
    std::string err;
    if (!triton_dist::load_opgraph_from_file(graph_path, graph, &err)) {
        printf("load_opgraph failed: %s\n", err.c_str());
        return -1;
    }

    // 2. Build plan manually
    auto plan = buildLaunchPlanBase(graph, tilegraph_path, kernel_type, op_kernel_types,
        callback_path, num_experts, skip_steps, expert_lanes, expert_groups, skip_pre_dispatch_ops);


    LaunchScope call{device_id};
    int ret = aclrtSetDevice(device_id);
    if (ret) return ret;
    call.deviceAcquired = true;
    ret = aclrtCreateStream(&call.stream);
    if (ret) return ret;

    DevEnv &env = g_devEnv[device_id];
    if ((ret = mega_init_device(device_id, object_path.c_str(), kernel_type))) {
        printf("mega init device failed: %d\n", ret);
        return ret;
    }
    // Always copy this launch's graph and rebuild its complete context. Model
    // changes can alter tile counts, dependencies, op counts and payload sizes.
    if ((ret = mega_init_ctx(env, plan.opHandles.data(), plan.opHandles.size(), block_dim,
                      callback_path, plan.serializedCbCtx.data(), plan.serializedCbCtx.size(),
                      call.stream, tiling_data, true))) {
        // Host staging buffers and plan data must survive any enqueued copies.
        aclrtSynchronizeStream(env.aicStream);
        printf("mega_init_ctx failed: %d\n", ret);
        return ret;
    }
    call.aicStream = env.aicStream;
    call.abortStream = abortStream;
    call.launchPending = true;
    if ((ret = launch_kernels_and_finish(env, device_id, block_dim, aicpu_block_dim,
                                  call.stream, plan.serializedCbCtx.data(), 0, kernel_type))) {
        printf("launch_kernels_and_finish failed: %d\n", ret);
        return ret;
    }
    // Join both streams before the next graph can replace any runtime state.
    ret = aclrtSynchronizeStream(call.stream);
    if (ret) return ret;
    ret = aclrtSynchronizeStream(env.aicStream);
    if (ret) return ret;
    call.launchPending = false;
    call.streamCompleted = true;
    ret = call.close();
    if (ret) return ret;
    printf("launch OK\n");
    return 0;
}

PYBIND11_MODULE(megakernel_driver, m) {
    m.doc() = "Ascend megakernel runtime";
    m.def("launch", &launch,
          py::arg("device_id"), py::arg("block_dim"),
          py::arg("aicpu_block_dim"),
          py::arg("object_path"), py::arg("graph_path"),
          py::arg("tilegraph_path") = std::string(),
          py::arg("callback_path"), py::arg("kernel_type") = 2,
          py::arg("tiling_data") = std::vector<std::string>(),
          py::arg("op_kernel_types") = std::vector<int>{},
          py::arg("num_experts") = 0, py::arg("skip_steps") = 0,
          py::arg("moe_experts_per_tile") = 1,
          py::arg("inactive_expert_groups") = std::vector<std::array<uint32_t, 3>>{},
          py::arg("skip_pre_dispatch_ops") = std::vector<uint32_t>{});

    // Host-only launch-plan validation entrypoint.
    m.def("build_plan_simulated", [](const std::string &graph_path,
                                      const std::string &object_path,
                                      const std::string &tilegraph_path,
                                      int kernel_type, const std::string &callback_path,
                                      uint32_t num_experts, uint32_t skip_steps, uint32_t expert_lanes,
                                      const std::vector<std::array<uint32_t, 3>> &expert_groups,
                                      const std::vector<uint32_t> &skip_ops) {
        triton_dist::OpGraph graph;
        std::string err;
        if (!triton_dist::load_opgraph_from_file(graph_path, graph, &err))
            throw std::runtime_error("load_opgraph failed: " + err);
        auto plan = buildLaunchPlanBase(graph, tilegraph_path, kernel_type, {},
            callback_path, num_experts, skip_steps, expert_lanes, expert_groups, skip_ops);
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
       py::arg("skip_pre_dispatch_ops") = std::vector<uint32_t>{});
}
