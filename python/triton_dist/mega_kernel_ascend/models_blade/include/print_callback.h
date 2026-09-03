#pragma once

#include <cstring>
#include <cstdint>
#include <type_traits>
#include <vector>
#include "cb_ctx.h"

namespace triton_dist::callbacks {

struct PrintCtx: CbCtxBase {
    uint32_t totalTiles{0};

    size_t serializedSize() const {
        size_t cursor = CbCtxBase::serializedSize();
        cursor += sizeof(uint32_t);
        return cursor;
    }

    std::vector<uint8_t> serialize() const {
        for (uint32_t opId = 0; opId < opCount; ++opId) {
            const_cast<Op &>(ops[opId]).opPrepareImplIndex = 0;
        }
        for (uint32_t tileId = 0; tileId < totalTileCount; ++tileId) {
            const_cast<Tile &>(tiles[tileId]).tileReadyImplIndex = 0;
        }
        std::vector<uint8_t> blob = CbCtxBase::serialize();
        size_t cursor = CbCtxBase::serializedSize();
        blob.resize(serializedSize(), 0);
        std::memcpy(blob.data() + cursor, &totalTiles, sizeof(uint32_t));
        return blob;
    }

    bool deserialize(const void *rawCtx) {
        if (!CbCtxBase::deserialize(rawCtx)) {
            return false;
        }
        const auto *bytes = static_cast<const uint8_t*>(rawCtx);
        size_t cursor = CbCtxBase::serializedSize();
        totalTiles = *reinterpret_cast<const uint32_t*>(bytes + cursor);
        return true;
    }
};

static_assert(std::is_trivially_copyable_v<PrintCtx>,
    "PrintCtx must be trivially copyable");

} // namespace triton_dist::callbacks
