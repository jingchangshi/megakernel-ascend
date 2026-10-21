#pragma once

#include <cstddef>
#include <cstring>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "utils.h"

namespace triton_dist {

// Host-side IO contract for one tiled operation.
struct TileOpIoPlan {
    std::vector<int> inputs;
    std::vector<int> outputs;
    std::vector<int> workspaces;
};

struct OpHandle {
    static constexpr size_t kNameCapacity = 256;
    static constexpr size_t kIoCapacity = 32;

    char kernelName[kNameCapacity]{};
    char objectPath[kNameCapacity]{};
    void *io[kIoCapacity]{};
    void *tilingData{nullptr};
    size_t tilingDataSize{0};
    MK_KernelType kernel_type{MK_KernelType::CUBE};
    // Per-op unified pre-dispatch syncMeta, or SYNC_META_SENTINEL when this
    // op's tiles do not share one; flows into OpCtx.syncMeta for packLaunchMeta.
    uint32_t unifiedSyncMeta{SYNC_META_SENTINEL};

    OpHandle() = default;

    OpHandle(const OpHandle &other)
        : tilingDataSize(other.tilingDataSize),
          kernel_type(other.kernel_type),
          unifiedSyncMeta(other.unifiedSyncMeta),
          tilingDataAlign_(other.tilingDataAlign_)
    {
        std::memcpy(kernelName, other.kernelName, sizeof(kernelName));
        std::memcpy(objectPath, other.objectPath, sizeof(objectPath));
        std::memcpy(io, other.io, sizeof(io));
        cloneTilingDataFrom(other);
    }

    OpHandle &operator=(const OpHandle &other)
    {
        if (this != &other) {
            resetTilingData();
            std::memcpy(kernelName, other.kernelName, sizeof(kernelName));
            std::memcpy(objectPath, other.objectPath, sizeof(objectPath));
            std::memcpy(io, other.io, sizeof(io));
            tilingData = nullptr;
            tilingDataSize = other.tilingDataSize;
            kernel_type = other.kernel_type;
            unifiedSyncMeta = other.unifiedSyncMeta;
            tilingDataAlign_ = other.tilingDataAlign_;
            cloneTilingDataFrom(other);
        }
        return *this;
    }

    OpHandle(OpHandle &&other) noexcept
        : tilingData(other.tilingData),
          tilingDataSize(other.tilingDataSize),
          kernel_type(other.kernel_type),
          unifiedSyncMeta(other.unifiedSyncMeta),
          tilingDataAlign_(other.tilingDataAlign_)
    {
        std::memcpy(kernelName, other.kernelName, sizeof(kernelName));
        std::memcpy(objectPath, other.objectPath, sizeof(objectPath));
        std::memcpy(io, other.io, sizeof(io));
        other.tilingData = nullptr;
        other.tilingDataSize = 0;
        other.tilingDataAlign_ = alignof(std::max_align_t);
        std::memset(other.io, 0, sizeof(other.io));
    }

    OpHandle &operator=(OpHandle &&other) noexcept
    {
        if (this != &other) {
            resetTilingData();
            std::memcpy(kernelName, other.kernelName, sizeof(kernelName));
            std::memcpy(objectPath, other.objectPath, sizeof(objectPath));
            std::memcpy(io, other.io, sizeof(io));
            tilingData = other.tilingData;
            tilingDataSize = other.tilingDataSize;
            kernel_type = other.kernel_type;
            unifiedSyncMeta = other.unifiedSyncMeta;
            tilingDataAlign_ = other.tilingDataAlign_;
            other.tilingData = nullptr;
            other.tilingDataSize = 0;
            other.tilingDataAlign_ = alignof(std::max_align_t);
            std::memset(other.io, 0, sizeof(other.io));
        }
        return *this;
    }

    ~OpHandle()
    {
        resetTilingData();
    }

    void clearIo() {
        std::memset(io, 0, sizeof(io));
    }

private:
    void allocateTilingData(size_t size)
    {
        tilingData = ::operator new(size, std::align_val_t(tilingDataAlign_));
    }

    void resetTilingData()
    {
        if (tilingData) {
            ::operator delete(tilingData, std::align_val_t(tilingDataAlign_));
        }
        tilingData = nullptr;
        tilingDataSize = 0;
        tilingDataAlign_ = alignof(std::max_align_t);
    }

    void cloneTilingDataFrom(const OpHandle &other)
    {
        if (other.tilingData) {
            allocateTilingData(other.tilingDataSize);
            std::memcpy(tilingData, other.tilingData, other.tilingDataSize);
        }
    }

    size_t tilingDataAlign_{alignof(std::max_align_t)};
};

} // namespace triton_dist
