#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <string>

#ifndef __CCE_AICORE__
#define __gm__
#endif

#define MEGA_MAX_AIC_CTX_SIZE (2UL<<20)
#define MEGA_DEFAULT_CB_CTX_SIZE (4UL<<20)

#define QUIT_OPCODE ((uint16_t)(-1))
#define TASK_RING_SIZE 16
#define AICORE_MAX_EVENT_NUMS 10000

struct TaskStat {
    int16_t opId;
    int16_t tileId;
    int32_t reserved;
    int64_t execStart;
    int64_t execEnd;
    int64_t align[5]; // Cacheline 对齐
};

struct Metrics {
    int64_t taskCount;
    int64_t isMetricStop;
    int64_t align[6];  // Cacheline 对齐
    TaskStat tasks[AICORE_MAX_EVENT_NUMS];
};

enum AicDfxSts {
    STAGE_INIT = 0,
    STAGE_START = 1,
    STAGE_AICPU_HS = 2,
    STAGE_READY = 3,
    STAGE_START_LOOP = 4,
    STAGE_QUIT = 5,
    STAGE_QUIT_ACK = 6
};

constexpr uint32_t TRITON_FLAG = 0x0100;
constexpr uint32_t OP_TYPE_MASK = 0x00FF;

enum class MK_KernelType : uint32_t {
    CUBE = 0,
    VEC  = 1,
    MIX  = 2,
    AscendC_CUBE = CUBE,
    AscendC_VEC  = VEC,
    AscendC_MIX  = MIX,
    TRITON_CUBE = TRITON_FLAG | CUBE,
    TRITON_VEC  = TRITON_FLAG | VEC,
    TRITON_MIX  = TRITON_FLAG | MIX
};

inline bool is_triton_op_type(MK_KernelType type) {
    return (static_cast<uint32_t>(type) & TRITON_FLAG) != 0;
}
inline bool is_mix_op_type(MK_KernelType type) {
    return (static_cast<uint32_t>(type) & OP_TYPE_MASK) == static_cast<uint32_t>(MK_KernelType::MIX);
}
inline bool is_aic_op_type(MK_KernelType type) {
    return (static_cast<uint32_t>(type) & OP_TYPE_MASK) == static_cast<uint32_t>(MK_KernelType::CUBE);
}
inline bool is_aiv_op_type(MK_KernelType type) {
    return (static_cast<uint32_t>(type) & OP_TYPE_MASK) == static_cast<uint32_t>(MK_KernelType::VEC);
}

enum {
    OP_TYPE_CUBE = 101,
    OP_TYPE_VEC,
    OP_TYPE_MIX,
};

#define COUNTER_DEP_MAX_NUM 768
#define MY_COUNTER_MAX_NUM 8

// launchMeta high 32 bits: the pre-dispatch sync fields below, read straight
// from the task ring cacheline without fetching CounterSyncInfo.
constexpr uint32_t TASK_SYNC_MY_COUNT_MASK = 0xFU;
constexpr uint32_t TASK_SYNC_DEP_COUNT_SHIFT = 4U;
constexpr uint32_t TASK_SYNC_DEP_COUNT_MASK = 0x3FFU;
constexpr uint32_t TASK_SYNC_SKIP_SHIFT = 14U;
constexpr uint32_t TASK_SYNC_NEXT_SKIP_SHIFT = 15U;

// Marks an op whose tiles do NOT share one unified syncMeta; the host then
// falls back to reading dependInfo per tile.
constexpr uint32_t SYNC_META_SENTINEL = 0xFFFFFFFFu;

// Per-tile sync info. myCounter/depList entries are byte offsets from
// countersBase, not pointers; the device rebuilds absolute addresses.
struct __attribute__((aligned(64))) CounterSyncInfo {
    uint16_t myCount;
    uint32_t myCounter[MY_COUNTER_MAX_NUM];
    uint16_t depCount;
    uint16_t skipPreDispatch;
    uint16_t nextTileSkipPreDispatch;
    uint32_t depListOffset;
};

// Packs opId/tileId/tileCnt/opType into the single header word AICore reads
// from the ring; the individual fields are never read on dispatch.
static inline uint64_t packDispatchHeader(uint16_t opId, uint16_t tileId, uint16_t tileCnt, uint8_t opType)
{
    return ((uint64_t)opId << 48) |
           ((uint64_t)tileId << 32) |
           ((uint64_t)tileCnt << 16) |
           ((uint64_t)opType);
}

struct TaskEleSlot {
    uint8_t opType; // aic/aiv/mix
    uint8_t reverse[1];
    uint16_t tileCnt;
    uint16_t tileId;
    uint16_t opId;
};

union TaskUnionSlot  {
    uint64_t dispatchHeader;
    struct TaskEleSlot eleSlot;
};

struct __attribute__((aligned(64))) TaskEle {
    uint16_t opId;
    uint16_t tileId;
    uint16_t tileCnt;
    uint8_t taskMode = 0; // default mode
    uint8_t opType = 0; // aic/aiv/mix
    uint64_t dispatchHeader; // packed opId/tileId/tileCnt in an AICore ring slot
    uint64_t launchMeta = 0; // low 32 bits: MK_KernelType; high 32 bits: packed pre-dispatch metadata.
    __gm__ void *data = nullptr; // args ptr
    __gm__ struct CounterSyncInfo *dependInfo = nullptr;
    void *addr = nullptr;                // device kernel func addr (OpCtx.addr)
    int64_t mix_aiv_offset = 0;           // AIV func offset (OpCtx.mix_aiv_offset)
    uint32_t args_offset = 0;             // ios region offset (OpCtx.args_offset)
    uint32_t tiling_offset = 0;           // args region offset (OpCtx.tiling_offset)
    TaskEle() = default;
    TaskEle(uint16_t opIdIN, uint16_t tileIdIn, uint16_t tileCntIn)
        : opId(opIdIN), tileId(tileIdIn), tileCnt(tileCntIn),
          dispatchHeader(packDispatchHeader(opIdIN, tileIdIn, tileCntIn, 0)){}
};

// Pure-scalar pack of the pre-dispatch sync metadata (launchMeta high 32 bits).
// Host-safe: no __gm__/CCE dependency.
static inline uint32_t packSyncMeta(uint32_t myCount, uint32_t depCount,
                                    uint32_t skipPreDispatch, uint32_t nextTileSkipPreDispatch)
{
    return myCount
         | (depCount << TASK_SYNC_DEP_COUNT_SHIFT)
         | (skipPreDispatch << TASK_SYNC_SKIP_SHIFT)
         | ((nextTileSkipPreDispatch != 0) << TASK_SYNC_NEXT_SKIP_SHIFT);
}


static inline uint64_t packLaunchMeta(MK_KernelType kernelType,
                                      __gm__ const CounterSyncInfo *dependInfo,
                                      uint32_t opSyncMeta, int curTid)
{
    (void)curTid;
    uint32_t syncMeta = 0;
#if defined(ENABLE_PRE_DISPATCH)
    if (opSyncMeta != SYNC_META_SENTINEL) {
        syncMeta = opSyncMeta;
    } else if (dependInfo != nullptr) {
        uint32_t myCount = static_cast<uint32_t>(dependInfo->myCount);
        uint32_t depCount = static_cast<uint32_t>(dependInfo->depCount);
        uint32_t skipPreDispatch = static_cast<uint32_t>(dependInfo->skipPreDispatch);
        uint32_t nextTileSkipPreDispatch = static_cast<uint32_t>(dependInfo->nextTileSkipPreDispatch);
        syncMeta = packSyncMeta(myCount, depCount, skipPreDispatch, nextTileSkipPreDispatch);
    }
#else
    (void)dependInfo;
    (void)opSyncMeta;
#endif
    return static_cast<uint64_t>(static_cast<uint32_t>(kernelType))
         | (static_cast<uint64_t>(syncMeta) << 32U);
}

struct __attribute__((aligned(64))) AicLocal {
    volatile uint64_t _lastInfo;
    uint16_t blockID;
    uint16_t coreID;
    uint16_t subBlockID;
    uint16_t globalBlockID;
    volatile uint32_t dfxSts;
    TaskEle ring[TASK_RING_SIZE] __attribute__((aligned(64)));
};

struct __attribute__((aligned(64))) OpCtx {
    void *addr;
    // In mix ops, addr stands for the addr of mix_aic, and addr + mix_aiv_offset stands for mix_aiv
    int64_t mix_aiv_offset;
    uint32_t args_offset;
    uint32_t tiling_offset;
    uint32_t type;
    MK_KernelType kernel_type;
    uint32_t syncMeta;
    char _end_pos[0];
};

struct AicCtx {
    __gm__ struct AicLocal* local = nullptr;
    __gm__ struct Metrics* profSts = nullptr;
    uint32_t profileFlags = 0;
    int32_t profileFilterLevel = 0;
    size_t cbHash;
    uint16_t opLen;
    uint16_t blockDim;
    uint16_t aicCnt, aivCnt;
    uint16_t devId;
    uint64_t fftsAddr;
    uint16_t ioCapacity;
    uintptr_t workspace;
    __gm__ uint8_t *countersBase = nullptr;
    struct OpCtx opCtx[0];
};

enum MegaProfileFlags : uint32_t {
    MEGA_PROFILE_AICPU = 1U << 0,
    MEGA_PROFILE_AICORE = 1U << 1,
};

namespace DAV_3510 {
    constexpr uint32_t MAX_CORE = 36;
}

struct __attribute__((aligned(64))) AicpuCtxArgs {
    char kernelName[64] = {'\0'};
    char soName[64] = {'\0'};
    void *cbData;
    uint32_t aicpuDim;
    AicCtx *ctx;
    uint32_t flags;
#ifdef ENABLE_PLATFORM_A3
    uint64_t regBaseAddr;
#endif

#ifdef ENABLE_PLATFORM_A5
    uint64_t regsAddr[DAV_3510::MAX_CORE * 3];
#endif
    uint32_t kernel_type = 3;  // 0=cube, 1=aiv, 2=mix, 3=uninitialized(AscendC)
};

struct __attribute__((aligned(64))) CbLoadArgs {
    char kernelName[64] = {'\0'};
    char soName[64] = {'\0'};
    size_t hash;
    size_t bufSize;
    char soBuf[0];
};

#ifndef __CCE_AICORE__

#include <cstdio>

#ifndef MK_ASSERT
#define MK_ASSERT(cond) do { if (!(cond)) printf("MK_ASSERT FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond); } while(0)
#endif

#ifndef mk_info
#define mk_info(fmt, ...) printf(fmt, ##__VA_ARGS__)
#endif

#ifndef mk_err
#define mk_err(fmt, ...) printf(fmt, ##__VA_ARGS__)
#endif

#ifndef mk_debug
#define mk_debug(fmt, ...) do { if (0) printf(fmt, ##__VA_ARGS__); } while(0)
#endif

#ifndef likely
#define likely(x) __builtin_expect(!!(x), 1)
#endif
#ifndef unlikely
#define unlikely(x) __builtin_expect(!!(x), 0)
#endif
#define UNUSED(x) ((void)(x))

#ifndef ALIGN_DOWN
#define ALIGN_DOWN(val, align) (decltype(val))((val) & (~((decltype(val))((align)-1))))
#endif
#ifndef ALIGN_UP
#define ALIGN_UP(val, align) ALIGN_DOWN(((val) + ((decltype(val))(align)-1)), align)
#endif

struct set_aic_id_arg {
    uint32_t aic_id;
};
struct set_dev_id_arg {
    uint32_t dev_id;
};
#define IOCTRL_SET_DEV_ID _IOWR('D', 11, set_dev_id_arg)
#define IOCTRL_SET_AIC_ID _IOWR('D', 12, set_aic_id_arg)

struct __attribute__((aligned(64))) PreloadDesc {
    bool needPreload = false; // 算子是否预加载
    bool notifyAll = false;   // 通知所有tile还是通知单个tile
    int nextPreload = 0;  // 下一个预加载算子id的增量， 如op12要预加载op15，则nextPreload=3; 而0表示后续无预加载算子
};

#endif
