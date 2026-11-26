// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#pragma once
#include "planned_collective.h"
inline __aicore__ void tdGatherRanks(GM_ADDR inData, GM_ADDR outData, GM_ADDR shmemPtr, GM_ADDR flags,
        uint32_t len, uint32_t rank, uint32_t rankSize, uint32_t i, uint32_t numTokens) {
    int32_t generation = tdCommBegin(inData, shmemPtr, flags, len, rank, rankSize, i);
    auto *ready = reinterpret_cast<__gm__ int32_t *>(flags);
    shmem_signal_wait_until(ready + i * TD_COMM_STRIDE, ACLSHMEM_CMP_EQ, generation);
    // ---------------------------------------------------------------------------
    // Scatter rank-major shmem data into token-major output.
    //
    // Input  (shmem_ptr(shmemPtr, i), rank i's shmem chunk): [numTokens, vocabLocal] row-major,
    //   laid out contiguously as
    //     token0[vocabLocal] | token1[vocabLocal] | ... | token(numTokens-1)[vocabLocal]
    //   total bytes = len.
    //
    // Output (outData): [numTokens, vocabSize] row-major where vocabSize =
    //   vocabLocal * rankSize.  Rank i's vocabLocal slice for token t lives at
    //     outData + t * (vocabLocal * rankSize) + i * vocabLocal   (bytes).
    //
    // The old code did a single contiguous copy to `outData + i * len`, which is
    // the rank-major layout [rankSize, numTokens, vocabLocal].  For BS=1
    // (numTokens=1) both layouts coincide; for BS>1 they differ, scrambling
    // per-token logits across the batch (different reqs get different vocab
    // rows).  This produced large divergence from sglang under TP=4 BS>1.
    // ---------------------------------------------------------------------------
    uint32_t perTokenBytes = (numTokens > 0) ? (len / numTokens) : len; // vocabLocal * dtypeSize
    uint32_t outTokenStride = perTokenBytes * rankSize;                 // vocabSize  * dtypeSize

    AscendC::GlobalTensor<uint8_t> src;
    AscendC::GlobalTensor<uint8_t> dst;
    __gm__ uint8_t* srcBase = reinterpret_cast<__gm__ uint8_t*>(shmem_ptr(shmemPtr, i));
    __gm__ uint8_t* dstBase = reinterpret_cast<__gm__ uint8_t*>(outData);

    for (uint32_t t = 0; t < numTokens; ++t) {
        src.SetGlobalBuffer(srcBase + t * perTokenBytes);
        dst.SetGlobalBuffer(dstBase + t * outTokenStride + i * perTokenBytes);
        // perTokenBytes is vocabLocal*2 (bf16).  For Qwen3-30B vocab=151936,
        // vocabLocal=37984, perTokenBytes=75968 — well under the 90KB UB cap
        // inside tdCopyGMToGM, so it copies in a single pass.
        tdCopyGMToGM(dst, src, perTokenBytes, perTokenBytes);
    }
    tdCommEnd(flags, generation, rank, rankSize, i, rankSize);
}

inline __aicore__ void tdGatherRows(GM_ADDR input, GM_ADDR output, GM_ADDR stage, GM_ADDR flags,
        uint32_t rows, uint32_t columns, uint32_t tileRows, uint32_t elemBytes,
        uint32_t rank, uint32_t ranks, uint32_t tile, uint32_t tiles) {
    int32_t generation = tdCommBegin(input, stage, flags, rows * columns * elemBytes, rank, ranks, tile);
    auto *ready = reinterpret_cast<__gm__ int32_t *>(flags);
    uint32_t end = (tile + 1) * tileRows < rows ? (tile + 1) * tileRows : rows;
    for (uint32_t peer = 0; peer < ranks; ++peer) {
        shmem_signal_wait_until(ready + peer * TD_COMM_STRIDE, ACLSHMEM_CMP_EQ, generation);
        auto *remote = reinterpret_cast<__gm__ uint8_t *>(shmem_ptr(stage, peer));
        for (uint32_t row = tile * tileRows; row < end; ++row) {
            GlobalTensor<uint8_t> src, dst;
            src.SetGlobalBuffer(remote + row * columns * elemBytes);
            dst.SetGlobalBuffer(output + (row * ranks + peer) * columns * elemBytes);
            tdCopyGMToGM(dst, src, columns * elemBytes, columns * elemBytes);
        }
    }
    tdCommEnd(flags, generation, rank, ranks, tile, tiles);
}
