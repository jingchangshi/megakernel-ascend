#pragma once

#include "cb_ctx.h"
#include <stdexcept>

namespace triton_dist::callbacks {

// Wire mirror of megakernel/examples/callbacks/skip_inactive_callback.
// Keep field order/alignment identical to the installed AICPU callback.
struct SkipInactiveCtx : CbCtxBase {
    const uint64_t *activeExpertAddrs{nullptr};
    const uint32_t *gmmByProducer{nullptr};
    uint32_t *producerTileReadyCount{nullptr};
    uint32_t numExperts{0};
    uint32_t skipSteps{0};
    uint32_t expertsPerTile{1};  // Actual expert lane count (legacy ABI name).

    size_t serializedSize() const {
        size_t cursor = CbCtxBase::serializedSize();
        reserveScalar<uint32_t>(cursor);
        reserveScalar<uint32_t>(cursor);
        reserveScalar<uint32_t>(cursor);
        reserveSegment<uint64_t>(cursor, opCount);
        reserveSegment<uint32_t>(cursor, opCount);
        reserveSegment<uint32_t>(cursor, opCount);
        return cursor;
    }

    std::vector<uint8_t> serialize() const {
        if (opCount && (!activeExpertAddrs || !gmmByProducer)) {
            throw std::runtime_error("skip callback address/mapping arrays are missing");
        }
        auto blob = CbCtxBase::serialize();
        size_t cursor = blob.size();
        blob.resize(serializedSize(), 0);
        writeScalar(blob.data(), cursor, numExperts);
        writeScalar(blob.data(), cursor, skipSteps);
        writeScalar(blob.data(), cursor, expertsPerTile);
        writeSegment(blob.data(), cursor, activeExpertAddrs, opCount);
        writeSegment(blob.data(), cursor, gmmByProducer, opCount);
        // Always reset completion counts, including graph replay.
        writeZeroSegment<uint32_t>(blob.data(), cursor, opCount);
        return blob;
    }

    bool deserialize(const void *raw) {
        if (!CbCtxBase::deserialize(raw)) return false;
        const auto *bytes = static_cast<const uint8_t *>(raw);
        size_t cursor = CbCtxBase::serializedSize();
        readScalar<uint32_t>(bytes, cursor, numExperts);
        readScalar<uint32_t>(bytes, cursor, skipSteps);
        readScalar<uint32_t>(bytes, cursor, expertsPerTile);
        activeExpertAddrs = readSegment<uint64_t>(bytes, cursor, opCount);
        gmmByProducer = readSegment<uint32_t>(bytes, cursor, opCount);
        producerTileReadyCount = const_cast<uint32_t *>(
            readSegment<uint32_t>(bytes, cursor, opCount));
        return true;
    }
};

static_assert(std::is_trivially_copyable_v<SkipInactiveCtx>);

} // namespace triton_dist::callbacks
