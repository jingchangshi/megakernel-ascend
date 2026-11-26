// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#pragma once
#include "planned_collective.h"
constexpr uint32_t TD_REDUCE_FLAG_STRIDE = TD_COMM_STRIDE;
// Source A5 one-shot pipeline: ready-driven DMA, deterministic rank-order Add.
template <typename T>
inline __aicore__ void tdReduceBlockPrologue(
    GM_ADDR stageShmem,
    __gm__ int32_t *stageReadyFlags,
    int32_t generation,
    uint32_t blockElementOffset,
    uint32_t blockElements,
    uint32_t rank)
{
    AscendC::DataCopyExtParams copyParams(1, blockElements * sizeof(T), 0, 0, 0);
    AscendC::DataCopyPadExtParams<T> padParams(false, 0, 0, 0);

    // All PEs start accumulation from rank 0. Issue its DMA without waiting
    // for completion so the main loop can issue transfers for other ranks.
    __gm__ int32_t *rankZeroFlag = stageReadyFlags;
    __gm__ int32_t *rankZeroReady =
        reinterpret_cast<__gm__ int32_t *>(shmem_ptr(rankZeroFlag, rank));
    shmem_signal_wait_until(rankZeroReady, ACLSHMEM_CMP_EQ, generation);

    AscendC::LocalTensor<T> sumBuffer;
    sumBuffer.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    sumBuffer.address_.bufferAddr = static_cast<uint64_t>(0UL);

    __gm__ T *rankZeroStage =
        reinterpret_cast<__gm__ T *>(shmem_ptr(stageShmem, 0));
    AscendC::GlobalTensor<T> rankZeroInput;
    rankZeroInput.SetGlobalBuffer(rankZeroStage);
    AscendC::DataCopyPad(
        sumBuffer, rankZeroInput[blockElementOffset], copyParams, padParams);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(static_cast<AscendC::TEventID>(0));
}

template <typename T>
inline __aicore__ void tdReduceBlockMainloop(
    GM_ADDR stageShmem,
    __gm__ int32_t *stageReadyFlags,
    int32_t generation,
    uint32_t blockElementOffset,
    uint32_t blockElements,
    uint32_t ubSlotElements,
    uint32_t rank,
    uint32_t rankSize)
{
    AscendC::LocalTensor<T> sumBuffer;
    sumBuffer.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    sumBuffer.address_.bufferAddr = static_cast<uint64_t>(0UL);

    AscendC::DataCopyExtParams copyParams(1, blockElements * sizeof(T), 0, 0, 0);
    AscendC::DataCopyPadExtParams<T> padParams(false, 0, 0, 0);

    // The prologue has issued rank 0's DMA. Copy other ranks into separate UB
    // slots as they become ready; advance reduceRank in global rank order to
    // keep BF16 accumulation order consistent across PEs.
    uint32_t allRanksMask = (1u << rankSize) - 1u;
    uint32_t issuedRanksMask = 1u;
    for (uint32_t reduceRank = 0; reduceRank < rankSize; ++reduceRank) {
        uint32_t reduceRankMask = 1u << reduceRank;
        do {
            // While waiting to issue the current reduceRank, issue other ready ranks.
            // Once all DMAs are issued, stop reading ready flags and wait for
            // completion and accumulate in rank order.
            if (issuedRanksMask != allRanksMask) {
                for (uint32_t sourceRank = 1; sourceRank < rankSize; ++sourceRank) {
                    uint32_t sourceRankMask = 1u << sourceRank;
                    if ((issuedRanksMask & sourceRankMask) != 0) {
                        continue;
                    }

                    __gm__ int32_t *sourceFlag =
                        stageReadyFlags + sourceRank * TD_REDUCE_FLAG_STRIDE;
                    __gm__ int32_t *sourceReady =
                        reinterpret_cast<__gm__ int32_t *>(shmem_ptr(sourceFlag, rank));
                    if (!aclshmem_int32_test(sourceReady, ACLSHMEM_CMP_EQ, generation)) {
                        continue;
                    }

                    AscendC::LocalTensor<T> sourceSlot;
                    sourceSlot.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
                    sourceSlot.address_.bufferAddr =
                        static_cast<uint64_t>(sourceRank) * ubSlotElements * sizeof(T);

                    __gm__ T *remoteStage =
                        reinterpret_cast<__gm__ T *>(shmem_ptr(stageShmem, sourceRank));
                    AscendC::GlobalTensor<T> remote;
                    remote.SetGlobalBuffer(remoteStage);
                    AscendC::DataCopyPad(
                        sourceSlot, remote[blockElementOffset], copyParams, padParams);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(
                        static_cast<AscendC::TEventID>(sourceRank));
                    issuedRanksMask |= sourceRankMask;
                }
            }
        } while ((issuedRanksMask & reduceRankMask) == 0);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(
            static_cast<AscendC::TEventID>(reduceRank));
        if (reduceRank != 0) {
            AscendC::LocalTensor<T> sourceSlot;
            sourceSlot.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
            sourceSlot.address_.bufferAddr =
                static_cast<uint64_t>(reduceRank) * ubSlotElements * sizeof(T);
            AscendC::Add(sumBuffer, sumBuffer, sourceSlot, blockElements);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }
}

template <typename T>
inline __aicore__ void tdReduceBlockEpilogue(
    GM_ADDR outData,
    uint32_t blockElementOffset,
    uint32_t blockElements
    )
{
    AscendC::LocalTensor<T> sumBuffer;
    sumBuffer.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECIN);
    sumBuffer.address_.bufferAddr = static_cast<uint64_t>(0UL);

    AscendC::GlobalTensor<T> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(outData));

    AscendC::DataCopyExtParams copyParams(1, blockElements * sizeof(T), 0, 0, 0);
    AscendC::DataCopyPadExtParams<T> padParams(false, 0, 0, 0);

    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(0));
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(static_cast<AscendC::TEventID>(0));

    AscendC::DataCopyPad(output[blockElementOffset], sumBuffer, copyParams);
    AscendC::PipeBarrier<PIPE_MTE3>();
}


template<class T> inline __aicore__ void tdAllReduce(GM_ADDR input, GM_ADDR output,
        GM_ADDR stage, GM_ADDR flags, uint32_t elements, uint32_t start, uint32_t count,
        uint32_t rank, uint32_t ranks, uint32_t tile, uint32_t tiles) {
    int32_t generation = tdCommBegin<true>(input, stage, flags, elements * sizeof(T), rank, ranks, tile);
    uint32_t slot = (AscendC::GetUBSizeInBytes() / ranks / 32 * 32) / sizeof(T);
    auto *ready = reinterpret_cast<__gm__ int32_t *>(flags);
    for (uint32_t offset = 0; offset < count; offset += slot) {
        uint32_t block = count - offset < slot ? count - offset : slot;
        tdReduceBlockPrologue<T>(stage, ready, generation, start + offset, block, rank);
        tdReduceBlockMainloop<T>(stage, ready, generation, start + offset, block, slot, rank, ranks);
        tdReduceBlockEpilogue<T>(output, start + offset, block);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    tdCommEnd(flags, generation, rank, ranks, tile, tiles);
}
