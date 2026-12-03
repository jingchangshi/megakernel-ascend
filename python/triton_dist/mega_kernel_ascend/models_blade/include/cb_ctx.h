#pragma once

#include <cstddef>
#include <cstring>
#include <cstdint>
#include <type_traits>
#include <vector>
#include <string>

namespace triton_dist {

struct Op {
    uint32_t baseIndex{0};
    uint32_t totalTiles{0};
    int32_t opPrepareImplIndex{-1};    // -1 represents opPrepareFunc is nullptr
};

struct Tile {
    uint32_t opId{0};
    uint32_t tileId{0};    // local
    uint32_t offset{0};
    uint32_t count{0};
    int32_t tileReadyImplIndex{-1};    // -1 represents tileReadyFunc is nullptr
};

#ifdef ENABLE_PLATFORM_A5
#define COUNTER_INTERVAL 4
#else
#define COUNTER_INTERVAL 64
#endif
// 与 runtime/utils.h 中的 CounterSyncInfo 布局一致
// myCounter/depList: byte offsets from the counters base, not pointers.
#define COUNTER_DEP_MAX_NUM 768
#define MY_COUNTER_MAX_NUM 8

struct __attribute__((aligned(64))) HostCounterSyncInfo {
    uint16_t myCount;
    uint32_t myCounter[MY_COUNTER_MAX_NUM];      // 相对 countersBase 的字节偏移, 自身节点+虚拟节点
    uint16_t depCount;                           // 出边数
    uint16_t skipPreDispatch;
    uint16_t inlineSync;                // syncCounter 下沉到算子 _impl: 1=走 5 参数 + MK_SYNC_WAIT
    uint16_t nextTileSkipPreDispatch;
    uint32_t depListOffset;       // 相对 countersBase 的字节偏移, 指向 dst 计数器
};

// Stable callback ABI. This struct is intentionally POD-like so it can be copied
// across host/device boundaries after its pointer fields are rebound.
struct CbCtxBase {
    const Op *ops{nullptr};                           // size: opCount
    const Tile *tiles{nullptr};                       // size: totalTileCount
    const uint32_t *edges{nullptr};                   // size: edgeCount
    const uint32_t *readyTiles{nullptr};
    int32_t *scoreboard{nullptr};                     // const indegree size: totalTileCount
    int32_t *scoreboardProgress{nullptr};             // runtime stisfied count size: totalTileCount 
    const char *opTypesData{nullptr};                 // size: opCount * opTypeStride
    int32_t *counters{nullptr};                       // size: totalTileCount (indegree counter)
    int32_t *countersCopy{nullptr};                       // size: totalTileCount (indegree counter)
    const uint32_t *counterDepList{nullptr};          // size: edgeCount (packed per-tile successor offsets)
    const HostCounterSyncInfo *counterSyncInfo{nullptr}; // size: totalTileCount (per-tile sync info)
    uint32_t opTypeStride{0};
    uint32_t opCount{0};
    uint32_t edgeCount{0};
    uint32_t totalTileCount{0};
    uint32_t readyTileCount{0};

    inline uint32_t tileGlobal(uint32_t opId, uint32_t tileId) {
        return ops[opId].baseIndex + tileId;
    }

    inline const char *opTypeAt(uint32_t opId) const {
        if (!opTypesData || opTypeStride == 0 || opId >= opCount) {
            return "";
        }
        return opTypesData + static_cast<size_t>(opId) * opTypeStride;
    }

    inline bool opTypeIs(uint32_t opId, const char *expected) const {
        if (!expected) {
            return false;
        }
        return std::strcmp(opTypeAt(opId), expected) == 0;
    }

    size_t serializedSize() const;
    std::vector<uint8_t> serialize() const;
    bool deserialize(const void *blob);
    void SetCounterSyncInfo();
};

struct SerializedCbCtx {
    std::vector<uint8_t> blob;

    const uint8_t *data() const { return blob.empty() ? nullptr : blob.data(); }
    uint8_t *data() { return blob.empty() ? nullptr : blob.data(); }
    size_t size() const { return blob.size(); }
};

static_assert(std::is_standard_layout_v<Op>, "OpRange must be standard layout");
static_assert(std::is_trivially_copyable_v<Op>, "OpRange must be trivially copyable");
static_assert(std::is_standard_layout_v<Tile>, "OpRange must be standard layout");
static_assert(std::is_trivially_copyable_v<Tile>, "OpRange must be trivially copyable");
static_assert(std::is_standard_layout_v<CbCtxBase>, "CbCtxBase must be standard layout");
static_assert(std::is_trivially_copyable_v<CbCtxBase>, "CbCtxBase must be trivially copyable");

inline size_t serializedCbCtxAlignUp(size_t value, size_t alignment) {
    if (alignment <= 1) {
        return value;
    }
    const size_t mask = alignment - 1;
    return (value + mask) & ~mask;
}

namespace {
size_t alignUp(size_t value, size_t alignment) {
    if (alignment <= 1) {
        return value;
    }
    const size_t mask = alignment - 1;
    return (value + mask) & ~mask;
}

template <class T>
void reserveScalar(size_t &cursor) {
    cursor = alignUp(cursor, alignof(T));
    cursor += sizeof(T);
}

template <class T>
void reserveSegment(size_t &cursor, size_t count) {
    if (count == 0) {
        return;
    }
    cursor = alignUp(cursor, alignof(T));
    cursor += count * sizeof(T);
}

template <class T>
void writeScalar(uint8_t *dst, size_t &cursor, const T &value) {
    cursor = alignUp(cursor, alignof(T));
    std::memcpy(dst + cursor, &value, sizeof(T));
    cursor += sizeof(T);
}

template <class T>
void writeScalarConst(uint8_t *dst, size_t cursor, const T &value) {
    cursor = alignUp(cursor, alignof(T));
    std::memcpy(dst + cursor, &value, sizeof(T));
}

template <class T>
void writeSegment(uint8_t *dst, size_t &cursor, const T *src, size_t count) {
    if (count == 0) {
        return;
    }
    cursor = alignUp(cursor, alignof(T));
    std::memcpy(dst + cursor, src, count * sizeof(T));
    cursor += count * sizeof(T);
}

template <class T>
void writeZeroSegment(uint8_t *dst, size_t &cursor, size_t count) {
    if (count == 0) {
        return;
    }
    cursor = alignUp(cursor, alignof(T));
    std::memset(dst + cursor, 0, count * sizeof(T));
    cursor += count * sizeof(T);
}

template <class T>
void readScalar(const uint8_t *src, size_t &cursor, T &value) {
    cursor = alignUp(cursor, alignof(T));
    std::memcpy(&value, src + cursor, sizeof(T));
    cursor += sizeof(T);
}

template <class T>
const T *readSegment(const uint8_t *src, size_t &cursor, size_t count) {
    if (count == 0) {
        return nullptr;
    }
    cursor = alignUp(cursor, alignof(T));
    const T *out = reinterpret_cast<const T *>(src + cursor);
    cursor += count * sizeof(T);
    return out;
}

size_t opTypesBytes(const CbCtxBase &ctx) {
    if (!ctx.opTypesData || ctx.opTypeStride == 0 || ctx.opCount == 0) {
        return 0;
    }
    return static_cast<size_t>(ctx.opCount) * ctx.opTypeStride;
}

} // namespace

inline size_t CbCtxBase::serializedSize() const {
    size_t cursor = 0;
    reserveScalar<uint64_t>(cursor); // dependScoreBoardOffset
    reserveScalar<uint64_t>(cursor); // dependScoreBoardSize
    reserveScalar<uint32_t>(cursor); // opTypeStride
    reserveScalar<uint32_t>(cursor); // opCount
    reserveScalar<uint32_t>(cursor); // edgeCount
    reserveScalar<uint32_t>(cursor); // totalTileCount
    reserveScalar<uint32_t>(cursor); // readyTileCount
    reserveSegment<Op>(cursor, opCount); // ops
    reserveSegment<Tile>(cursor, totalTileCount); // tileInofs
    reserveSegment<uint32_t>(cursor, edgeCount); // edges
    reserveSegment<uint32_t>(cursor, readyTileCount); // readyTiles
    reserveSegment<int32_t>(cursor, totalTileCount); // scoreboard
    reserveSegment<int32_t>(cursor, totalTileCount); // scoreboardProgress
    reserveSegment<char>(cursor, opTypesBytes(*this)); // opTypesData
    cursor = alignUp(cursor, 64);
    cursor += 64; // Keep the readCond callback-blob ABI; slot is now reserved.
    reserveSegment<int32_t>(cursor, totalTileCount * COUNTER_INTERVAL / sizeof(int32_t));                           // counters
    reserveSegment<int32_t>(cursor, totalTileCount * COUNTER_INTERVAL / sizeof(int32_t));                           // countersCopy
    reserveSegment<uint32_t>(cursor, edgeCount);                                                                   // counterDepList
    reserveSegment<HostCounterSyncInfo>(cursor, totalTileCount);               // per-tile sync info
    return cursor;
}

inline std::vector<uint8_t> CbCtxBase::serialize() const {
    std::vector<uint8_t> blob(serializedSize(), 0);
    size_t cursor = 16;
    writeScalarConst<uint64_t>(blob.data(), 8, totalTileCount);  // dependScoreBoardSize
    writeScalar<uint32_t>(blob.data(), cursor, opTypeStride);
    writeScalar<uint32_t>(blob.data(), cursor, opCount);
    writeScalar<uint32_t>(blob.data(), cursor, edgeCount);
    writeScalar<uint32_t>(blob.data(), cursor, totalTileCount);
    writeScalar<uint32_t>(blob.data(), cursor, readyTileCount);
    writeSegment<Op>(blob.data(), cursor, ops, opCount);
    writeSegment<Tile>(blob.data(), cursor, tiles, totalTileCount);
    writeSegment<uint32_t>(blob.data(), cursor, edges, edgeCount);
    writeSegment<uint32_t>(blob.data(), cursor, readyTiles, readyTileCount);
    writeSegment<int32_t>(blob.data(), cursor, scoreboard, totalTileCount);
    writeZeroSegment<int32_t>(blob.data(), cursor, totalTileCount);
    writeSegment<char>(blob.data(), cursor, opTypesData, opTypesBytes(*this));
    cursor = alignUp(cursor, 64); // 确保counters的起始位置是64位对齐, aicore.cpp dcci接口刷新1个完整cacheline
    cursor += 64; // Reserved compatibility cacheline; serialize() leaves it zero.
    writeScalarConst<uint64_t>(blob.data(), 0, cursor); // countersSegmentOffset
    writeSegment<int32_t>(blob.data(), cursor, counters, totalTileCount * COUNTER_INTERVAL / sizeof(int32_t));
    writeSegment<int32_t>(blob.data(), cursor, countersCopy, totalTileCount * COUNTER_INTERVAL / sizeof(int32_t));
    writeSegment<uint32_t>(blob.data(), cursor, counterDepList, edgeCount);
    writeSegment<HostCounterSyncInfo>(blob.data(), cursor, counterSyncInfo, totalTileCount);

    return blob;
}

inline void CbCtxBase::SetCounterSyncInfo()
{
    // Restore the initial indegree counts for this launch round.
    std::memcpy(counters, countersCopy, totalTileCount * COUNTER_INTERVAL);
}

inline bool CbCtxBase::deserialize(const void *blob) {
    if (!blob) {
        return false;
    }

    const auto *src = static_cast<const uint8_t *>(blob);
    size_t cursor = 16;
    readScalar<uint32_t>(src, cursor, opTypeStride);
    readScalar<uint32_t>(src, cursor, opCount);
    readScalar<uint32_t>(src, cursor, edgeCount);
    readScalar<uint32_t>(src, cursor, totalTileCount);
    readScalar<uint32_t>(src, cursor, readyTileCount);

    ops = readSegment<Op>(src, cursor, static_cast<size_t>(opCount));
    tiles = readSegment<Tile>(src, cursor, static_cast<size_t>(totalTileCount));
    edges = readSegment<uint32_t>(src, cursor, static_cast<size_t>(edgeCount));
    readyTiles = readSegment<uint32_t>(src, cursor, static_cast<size_t>(readyTileCount));
    scoreboard = const_cast<int32_t *>(readSegment<int32_t>(src, cursor, static_cast<size_t>(totalTileCount)));
    scoreboardProgress = const_cast<int32_t *>(readSegment<int32_t>(src, cursor, static_cast<size_t>(totalTileCount)));
    opTypesData = readSegment<char>(src, cursor, static_cast<size_t>(opCount) * opTypeStride);
    cursor = alignUp(cursor, 64); // 确保counters的起始位置是64位对齐, aicore.cpp dcci接口刷新1个完整cacheline
    cursor += 64; // Skip the reserved compatibility cacheline.
    counters = const_cast<int32_t *>(readSegment<int32_t>(src, cursor, static_cast<size_t>(totalTileCount) * COUNTER_INTERVAL / sizeof(int32_t)));
    countersCopy = const_cast<int32_t *>(readSegment<int32_t>(src, cursor, static_cast<size_t>(totalTileCount) * COUNTER_INTERVAL / sizeof(int32_t)));
    counterDepList = readSegment<uint32_t>(src, cursor, static_cast<size_t>(edgeCount));
    counterSyncInfo = readSegment<HostCounterSyncInfo>(src, cursor, static_cast<size_t>(totalTileCount));
    return true;
}

} // namespace triton_dist