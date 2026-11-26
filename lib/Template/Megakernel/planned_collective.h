// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#pragma once
#include "kernel_operator.h"
#include "shmem.h"
using namespace AscendC;
// Source ping-pong GM copy. The corrected native protocol below is shared by
// planned collectives; it is not byte-compatible with source/vendor flags.
template<typename T, bool ReduceStage = false>
inline __aicore__ void tdCopyGMToGM(
    AscendC::GlobalTensor<T> dst,
    AscendC::GlobalTensor<T> src,
    int32_t elemNum,
    int32_t ubMoveNum
)
{
    // Preserve each source operator's DMA geometry: A5 AllReduce uses the
    // two UB halves; AllGather uses 90 KiB windows at offsets 0 / 96 KiB.
    const uint32_t bufferBytes = ReduceStage ? AscendC::GetUBSizeInBytes() / 2 : 90 * 1024;
    if (ubMoveNum > bufferBytes / sizeof(T)) {
        ubMoveNum = bufferBytes / sizeof(T);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

    constexpr int32_t BufferNum = 2;
    AscendC::LocalTensor<T> tmpBuffer1;
    tmpBuffer1.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    tmpBuffer1.address_.bufferAddr = 0;
    uint64_t tmpBufferOffset = ReduceStage ? AscendC::GetUBSizeInBytes() / 2 : 96 * 1024UL;
    AscendC::LocalTensor<T> tmpBuffer2;
    tmpBuffer2.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    tmpBuffer2.address_.bufferAddr = tmpBufferOffset;

    int pingpongId = 0;
    auto processCount = AscendC::DivCeil(elemNum, ubMoveNum);
    for (uint32_t processIndex = 0; processIndex < processCount; ++processIndex) {
        uint32_t curProcessNum = (processIndex == processCount - 1) ? elemNum - ubMoveNum * (processCount - 1) : ubMoveNum;
        AscendC::TEventID EVENT_ID = pingpongId == 0 ? EVENT_ID0 : EVENT_ID1;
        AscendC::LocalTensor<T> buf = pingpongId == 0 ? tmpBuffer1 : tmpBuffer2;
        auto processOffset = processIndex * ubMoveNum;

        auto inputOffset = processOffset;
        auto outputOffset = processOffset;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
        AscendC::DataCopyExtParams dataCopyParams(
            1,
            curProcessNum * sizeof(T),
            0,
            0,
            0
        );
        AscendC::DataCopyPadExtParams<T> padParams(false, 0, 0, 0);
        AscendC::DataCopyPad(buf, src[inputOffset], dataCopyParams, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID);
        AscendC::DataCopyPad(dst[outputOffset], buf, dataCopyParams);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
        pingpongId = (pingpongId + 1) % BufferNum;
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}


constexpr uint32_t TD_COMM_STRIDE = 16;
// Same fixed 256 int32 / 1024 B allocation as source A5 AllReduce. The used
// cachelines are [ready:ranks][read-done:ranks], for at most eight ranks.
// Only rank p writes ready[p] and read-done[p] on every peer. Word 1 of THIS
// rank's ready line is its local done counter: no remote rank writes that
// line, and local tiles wait for ready before incrementing the counter.
// Scalar reset/publish finishes before tiles can count; only atomic adds and
// bypass/poll reads touch that line until the next invocation resets it.
//
// read-done[rank] retains this rank's last generation. It changes only after
// every local tile has entered begin(), read that generation and finished its
// work, so all tiles derive the same next generation without an epoch line.
// This state belongs to the shared heap, preserving A/B/A graph replay.
// Start from zero or compatible v3 state; generations advance modulo 2^32.
template<bool ReduceStage = false>
inline __aicore__ int32_t tdCommBegin(GM_ADDR input, GM_ADDR stage, GM_ADDR flags,
        uint32_t bytes, uint32_t rank, uint32_t ranks, uint32_t tile) {
    auto *f = reinterpret_cast<__gm__ int32_t *>(flags);
    auto *ready = f + rank * TD_COMM_STRIDE;
    auto *previous = f + (ranks + rank) * TD_COMM_STRIDE;
    int32_t generation = static_cast<int32_t>(static_cast<uint32_t>(ReadGmByPassDCache(previous)) + 1u);
    if (tile == 0) {
        shmemx_signal_op(ready + 1, 0, ACLSHMEM_SIGNAL_SET, rank);
        GlobalTensor<uint8_t> src, dst;
        src.SetGlobalBuffer(input); dst.SetGlobalBuffer(stage);
        tdCopyGMToGM<uint8_t, ReduceStage>(dst, src, bytes, bytes);
        PipeBarrier<PIPE_ALL>();
        // Publishing only once also supports grids whose tile count != ranks.
        for (uint32_t peer = 0; peer < ranks; ++peer)
            shmemx_signal_op(ready, generation, ACLSHMEM_SIGNAL_SET, peer);
    }
    shmem_signal_wait_until(ready, ACLSHMEM_CMP_EQ, generation);
    return generation;
}
inline __aicore__ void tdCommEnd(GM_ADDR flags, int32_t generation,
        uint32_t rank, uint32_t ranks, uint32_t tile, uint32_t tiles) {
    auto *f = reinterpret_cast<__gm__ int32_t *>(flags);
    auto *localDone = f + rank * TD_COMM_STRIDE + 1;
    PipeBarrier<PIPE_ALL>();
    atomicAdd(localDone, 1);
    if (tile != 0) return; // Tile 0 remains live until the collective-wide join.
    shmem_signal_wait_until(localDone, ACLSHMEM_CMP_EQ, tiles);
    // No rank may reuse the shared stage before every rank has finished its
    // reads. This is a collective-local completion join, not a graph barrier.
    for (uint32_t peer = 0; peer < ranks; ++peer)
        shmemx_signal_op(f + (ranks + rank) * TD_COMM_STRIDE, generation, ACLSHMEM_SIGNAL_SET, peer);
    for (uint32_t peer = 0; peer < ranks; ++peer)
        shmem_signal_wait_until(f + (ranks + peer) * TD_COMM_STRIDE, ACLSHMEM_CMP_EQ, generation);
}
