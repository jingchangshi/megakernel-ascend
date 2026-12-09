#include <type_traits>

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/status.hpp"
#include "tla/layout.hpp"

#include "weight_quant_a8w4_grouped_mx_matmul_n_tiles.hpp"
#include "../../../../3rdparty/ascendc-ops/swiglu_group_quant/register/op_kernel/swiglu_group_quant_base.h"

using namespace Catlass;
using namespace tla;

namespace {

constexpr uint8_t FUSED_STAGE_SYNC_MODE = 4;
constexpr uint16_t FUSED_GATEUP_READY_FLAG = 12;
constexpr uint16_t FUSED_SECOND_AIV_FLAG_OFFSET = 16;
constexpr uint64_t MATMUL_N_TILES_FIELD_COUNT = 7;

struct W4A8GroupedSwigluNTilesBalancedConfig {
    using L1TileShape = Shape<Int<128>, Int<256>, Int<256>>;
    using L0TileShape = Shape<Int<128>, Int<256>, Int<128>>;
};

struct W4A8GroupedSwigluNTilesSmallMConfig {
    using L1TileShape = Shape<Int<16>, Int<256>, Int<256>>;
    using L0TileShape = Shape<Int<16>, Int<256>, Int<128>>;
};

template <typename L1Config>
__aicore__ inline void tiled_grouped_matmul_w4a8_n_tiles_paired_config_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args,
    uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint8_t* deviceA = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t* deviceB = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t* deviceGroupList = (__gm__ uint8_t*)(ios_ptr[2]);
    __gm__ uint8_t* deviceMxScaleA = (__gm__ uint8_t*)(ios_ptr[3]);
    __gm__ uint8_t* deviceMxScaleB = (__gm__ uint8_t*)(ios_ptr[4]);
    __gm__ uint8_t* deviceActiveExperts = (__gm__ uint8_t*)(ios_ptr[5]);
    // ios_ptr[6] (expert_depend) and ios_ptr[11] (expert) are graph-only ports.
    __gm__ uint8_t* deviceGateUp = (__gm__ uint8_t*)(ios_ptr[7]);

    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)args;
    const uint32_t m = static_cast<uint32_t>(args_ptr[0]);
    const uint32_t n = static_cast<uint32_t>(args_ptr[1]);
    const uint32_t k = static_cast<uint32_t>(args_ptr[2]);
    const uint32_t problemCount = static_cast<uint32_t>(args_ptr[3]);
    const uint32_t dispatchWorkers = static_cast<uint32_t>(args_ptr[4]);
    const uint32_t blockN = static_cast<uint32_t>(args_ptr[5]);
    const uint32_t rawPart = static_cast<uint32_t>(args_ptr[6]);
    const uint32_t numPartitions = (rawPart > 0) ? rawPart : 1U;
    const uint32_t mxScaleK = CeilDiv<MX_SCALE_GROUP_NUM>(k);

    GemmCoord problemShape{m, n, k};

    using ArchTag = Arch::Ascend950;
    constexpr bool enableUnitFlag = true;
    static constexpr uint32_t L1_SCALE_FACTOR_K = 16;
    static constexpr uint32_t L1A_STAGES = 2;
    static constexpr uint32_t L1B_STAGES = 2;
    static constexpr uint32_t L0A_STAGES = 2;
    static constexpr uint32_t L0B_STAGES = 2;
    static constexpr uint32_t L0C_STAGES = 1;

    using ElementA = float8_e4m3_t;
    using ElementB = float8_e4m3_t;
    using ElementPrologueB = float4_e2m1x2_t;
    using ElementMxScale = float8_e8m0_t;
    using ElementC = bfloat16_t;
    using ElementBias = void;
    using ElementGroupList = int64_t;

    using LayoutA = layout::RowMajor;
    using LayoutB = layout::nZ;
    using LayoutPrologueB = layout::Weight4BitnZ;
    using LayoutMxScaleB = layout::ColumnMajor;
    using LayoutC = layout::RowMajor;

    using L1TileShape = typename L1Config::L1TileShape;
    using L0TileShape = typename L1Config::L0TileShape;
    using PrologueSrcType = Gemm::GemmType<ElementPrologueB, LayoutPrologueB>;
    using PrologueDstType = Gemm::GemmType<ElementB, LayoutB>;

    using DispatchPolicyMmad = Gemm::MmadA8W4Mx<
        ArchTag, enableUnitFlag, false, L1_SCALE_FACTOR_K,
        L0C_STAGES, L1A_STAGES, L1B_STAGES, L0A_STAGES, L0B_STAGES>;
    using DispatchPolicyPrologue = Gemm::MxA8W4Prologue<ArchTag, L1B_STAGES>;

    auto layoutA = tla::MakeLayout<ElementA, LayoutA>(m, k);
    auto layoutPrologueB = tla::MakeLayout<ElementPrologueB, LayoutPrologueB>(k, n);
    auto layoutMxScaleA = tla::MakeMxScaleLayout<ElementMxScale, LayoutA, false>(m, mxScaleK);
    auto layoutMxScaleB = tla::MakeMxScaleLayout<ElementMxScale, LayoutMxScaleB, true>(mxScaleK, n);
    auto layoutC = tla::MakeLayout<ElementC, LayoutC>(m, n);

    using TileCopy = Gemm::Tile::PackedMxA8W4TileCopyTla<
        ArchTag, ElementA, LayoutA, ElementPrologueB, LayoutPrologueB,
        ElementB, LayoutB, ElementMxScale, decltype(layoutMxScaleA),
        ElementMxScale, decltype(layoutMxScaleB), ElementC, LayoutC,
        ElementBias, false, Gemm::Tile::ScaleGranularity::PER_TENSOR>;

    using BlockMmad = Gemm::Block::BlockMmadA8W4Mx<
        DispatchPolicyMmad, L1TileShape, L0TileShape,
        ElementA, ElementB, ElementC, ElementBias, TileCopy>;
    using BlockPrologue = Gemm::Block::BlockPrologue<
        DispatchPolicyPrologue, PrologueSrcType, PrologueDstType, L1TileShape, TileCopy>;
    using BlockEpilogue = void;
    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;
    using MatmulKernel = Gemm::Kernel::A8W4GroupedMxMatmulNTiles<
        BlockMmad, BlockPrologue, BlockEpilogue, BlockScheduler, ElementGroupList>;

    typename MatmulKernel::Params params{
        problemShape, problemCount,
        static_cast<uint32_t>(tId), static_cast<uint32_t>(tCnt),
        dispatchWorkers, blockN,
        deviceGroupList, deviceActiveExperts,
        deviceA, layoutA,
        deviceB, layoutPrologueB,
        deviceMxScaleA, layoutMxScaleA,
        deviceMxScaleB, layoutMxScaleB,
        deviceGateUp, layoutC, nullptr, numPartitions};

    MatmulKernel gemm_op;
    gemm_op.RunPairedGateUp(params);
}

__attribute__((noinline)) __aicore__
void tiled_grouped_matmul_w4a8_n_tiles_paired_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args,
    uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)args;
    const uint32_t m = static_cast<uint32_t>(args_ptr[0]);
    const uint32_t problemCount = static_cast<uint32_t>(args_ptr[3]);
    if (m <= 64 || (problemCount >= 16 && m <= problemCount * 16)) {
        tiled_grouped_matmul_w4a8_n_tiles_paired_config_impl<W4A8GroupedSwigluNTilesSmallMConfig>(
            ios, args, tId, tCnt);
    } else {
        tiled_grouped_matmul_w4a8_n_tiles_paired_config_impl<W4A8GroupedSwigluNTilesBalancedConfig>(
            ios, args, tId, tCnt);
    }
}

__aicore__ inline SwigluGroupQuantTilingData LoadSwigluNTilesTiling(__gm__ uint8_t* args)
{
    __gm__ SwigluGroupQuantTilingData* params =
        reinterpret_cast<__gm__ SwigluGroupQuantTilingData*>(
            args + MATMUL_N_TILES_FIELD_COUNT * sizeof(uint64_t));
    SwigluGroupQuantTilingData tiling;
    tiling.bs = params->bs;
    tiling.d = params->d;
    tiling.splitD = params->splitD;
    tiling.scaleCol = params->scaleCol;
    tiling.rowOfFormerBlock = params->rowOfFormerBlock;
    tiling.rowOfTailBlock = params->rowOfTailBlock;
    tiling.rowLoopOfFormerBlock = params->rowLoopOfFormerBlock;
    tiling.rowLoopOfTailBlock = params->rowLoopOfTailBlock;
    tiling.rowFactor = params->rowFactor;
    tiling.tailRowFactorOfFormerBlock = params->tailRowFactorOfFormerBlock;
    tiling.tailRowFactorOfTailBlock = params->tailRowFactorOfTailBlock;
    tiling.dLoop = params->dLoop;
    tiling.dFactor = params->dFactor;
    tiling.tailDFactor = params->tailDFactor;
    tiling.roundScale = params->roundScale;
    tiling.outputOrigin = params->outputOrigin;
    tiling.clampLimit = params->clampLimit;
    tiling.hasClampLimit = params->hasClampLimit;
    tiling.g = params->g;
    tiling.ubSize = params->ubSize;
    tiling.gLoop = params->gLoop;
    tiling.gFactor = params->gFactor;
    tiling.tailGFactor = params->tailGFactor;
    tiling.coreNum = params->coreNum;
    tiling.expertTileCount = params->expertTileCount;
    return tiling;
}

class SwigluMxQuantNTiles {
public:
    using T0 = bfloat16_t;
    using T1 = fp8_e4m3fn_t;
    using T2 = fp8_e8m0_t;

    __aicore__ inline SwigluMxQuantNTiles() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR groupIndex, GM_ADDR activeExperts,
        GM_ADDR y, GM_ADDR scale, GM_ADDR yOrigin,
        const SwigluGroupQuantTilingData* tilingDataPtr,
        AscendC::TPipe* pipePtr, uint32_t blockN)
    {
        pipe = pipePtr;
        tilingData = tilingDataPtr;
        xGm.SetGlobalBuffer((__gm__ T0*)x);
        yGm.SetGlobalBuffer((__gm__ T1*)y);
        scaleGm.SetGlobalBuffer((__gm__ T2*)scale);
        yOriginGm.SetGlobalBuffer((__gm__ T0*)yOrigin);
        groupIndexGm.SetGlobalBuffer((__gm__ int64_t*)groupIndex);
        activeExpertsGm.SetGlobalBuffer((__gm__ int32_t*)activeExperts);

        int64_t rawStepD = (static_cast<int64_t>(blockN) < tilingData->dFactor)
            ? static_cast<int64_t>(blockN)
            : tilingData->dFactor;
        stepDFactor_ = (rawStepD > 0) ? rawStepD : 256;
        // VFComputeMaxExpMXFP4 and VFComputeDataMXFP8OCP process 256 elements per loop.
        // When blockN < 256 (e.g. 128), size UB for >= 256 columns and step 1 row at a time
        // so adjacent rows never cross a halfScale row-alignment boundary inside one 256-elem pass.
        int64_t bufDFactor = (stepDFactor_ < 256) ? 256 : stepDFactor_;
        stepRowFactor_ = (stepDFactor_ < 256)
            ? 1
            : ((tilingData->rowFactor > 0) ? tilingData->rowFactor : 1);

        // VFComputeDataMXFP8OCP writes in 256-element (256 B) vector chunks.
        // Align each queue/buffer slot to 256 B and clamp stepRowFactor_ within
        // ubSize so odd half-widths (e.g. 320 * 42 = 13,440 B -> 53 * 256 = 13,568 B)
        // never overrun the local AIV output queue.
        const int64_t t0RowBytes =
            SwigluGroupQuant::RoundUp<T0>(bufDFactor) * static_cast<int64_t>(sizeof(T0));
        const int64_t t1RowBytes =
            SwigluGroupQuant::RoundUp<T1>(bufDFactor) * static_cast<int64_t>(sizeof(T1));
        const int64_t fp32RowBytes =
            SwigluGroupQuant::RoundUp<float>(bufDFactor) * static_cast<int64_t>(sizeof(float));
        const int64_t scaleColNum = SwigluGroupQuant::RoundUp<uint16_t>(
            SwigluGroupQuant::CeilDiv(bufDFactor, SwigluGroupQuant::MX_BLOCK_SIZE_MXFP4));
        const int64_t invScaleRowBytes = SwigluGroupQuant::RoundUp<float>(
            SwigluGroupQuant::CeilDiv(bufDFactor, SwigluGroupQuant::BLOCK_SIZE / sizeof(float))) *
            static_cast<int64_t>(sizeof(float));

        int64_t qT0Bytes = 0;
        int64_t qT1Bytes = 0;
        int64_t qScaleBytes = 0;
        int64_t fp32Bytes = 0;
        int64_t invScaleBytes = 0;
        while (true) {
            qT0Bytes = (((stepRowFactor_ * t0RowBytes) + 255) / 256) * 256;
            qT1Bytes = (((stepRowFactor_ * t1RowBytes) + 255) / 256) * 256;
            const int64_t rawScaleBytes =
                SwigluGroupQuant::RoundUp<T2>(stepRowFactor_ * scaleColNum) *
                static_cast<int64_t>(sizeof(T2));
            qScaleBytes = ((rawScaleBytes + 255) / 256) * 256;
            fp32Bytes = (((stepRowFactor_ * fp32RowBytes) + 255) / 256) * 256;
            const int64_t rawInvBytes = stepRowFactor_ * invScaleRowBytes;
            invScaleBytes = (rawInvBytes < 512) ? 512 : (((rawInvBytes + 255) / 256) * 256);
            const int64_t totalUbBytes = SwigluGroupQuant::DOUBLE_BUFFER_NUM *
                (3 * qT0Bytes + qT1Bytes + qScaleBytes) + fp32Bytes + invScaleBytes;
            if (stepRowFactor_ <= 1 || totalUbBytes <= tilingData->ubSize) {
                break;
            }
            --stepRowFactor_;
        }

        pipe->InitBufPool(tBufPool, tilingData->ubSize);
        tBufPool.InitBuffer(yOriginQue, SwigluGroupQuant::DOUBLE_BUFFER_NUM, qT0Bytes);
        tBufPool.InitBuffer(x0Que, SwigluGroupQuant::DOUBLE_BUFFER_NUM, qT0Bytes);
        tBufPool.InitBuffer(x1Que, SwigluGroupQuant::DOUBLE_BUFFER_NUM, qT0Bytes);
        tBufPool.InitBuffer(yQue, SwigluGroupQuant::DOUBLE_BUFFER_NUM, qT1Bytes);
        tBufPool.InitBuffer(scaleQue, SwigluGroupQuant::DOUBLE_BUFFER_NUM, qScaleBytes);
        tBufPool.InitBuffer(yFp32Buf, fp32Bytes);
        tBufPool.InitBuffer(invScaleBuf, invScaleBytes);

        yFp32Local = yFp32Buf.template Get<float>();
        invScaleLocal = invScaleBuf.template Get<float>();
        hasClampLimit_ = (tilingData->hasClampLimit == 1);
        clampLimit_ = tilingData->clampLimit;
        AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    }

    __aicore__ inline void ProcessPairedWindow(
        uint32_t problemCount, uint32_t totalM, uint32_t tileM,
        uint32_t dispatchWorkers, uint32_t blockN, uint32_t numPartitions, uint16_t tId)
    {
        if (dispatchWorkers == 0 || blockN == 0 || tilingData->splitD <= 0) {
            return;
        }
        const uint32_t P = (numPartitions > 0 && (dispatchWorkers % numPartitions) == 0)
            ? numPartitions : 1U;
        const uint32_t workersPerPart = dispatchWorkers / P;
        const uint32_t partId = static_cast<uint32_t>(tId) / workersPerPart;
        const uint32_t localTid = static_cast<uint32_t>(tId) % workersPerPart;
        const uint32_t halfN = static_cast<uint32_t>(tilingData->splitD);
        const uint32_t nPairs = (halfN + blockN - 1) / blockN;
        uint32_t activeCount = static_cast<uint32_t>(activeExpertsGm.GetValue(0));
        if (activeCount > problemCount) {
            activeCount = problemCount;
        }
        if (totalM <= tileM) {
            const uint32_t localActiveCount = (activeCount > partId)
                ? ((activeCount - 1U - partId) / P + 1U) : 0U;
            const uint32_t totalWork = localActiveCount * nPairs;
            for (uint32_t q = localTid; q < totalWork; q += workersPerPart) {
                const uint32_t ordinal = (q / nPairs) * P + partId;
                const uint32_t pairIdx = q % nPairs;
                const uint32_t groupIdx = static_cast<uint32_t>(activeExpertsGm.GetValue(ordinal + 1));
                if (groupIdx >= problemCount) {
                    continue;
                }
                const int64_t currentCum = groupIndexGm.GetValue(groupIdx);
                const int64_t prevCum = (groupIdx == 0) ? 0 : groupIndexGm.GetValue(groupIdx - 1);
                const int64_t curM = currentCum - prevCum;
                if (curM <= 0) {
                    continue;
                }
                const int64_t j0 = static_cast<int64_t>(pairIdx) * static_cast<int64_t>(blockN);
                const int64_t jEnd = (j0 + static_cast<int64_t>(blockN) < tilingData->splitD)
                    ? (j0 + static_cast<int64_t>(blockN))
                    : tilingData->splitD;
                const int64_t jLen = jEnd - j0;
                if (jLen <= 0) {
                    continue;
                }
                ProcessExpertWindowSubBlock(prevCum, curM, j0, jLen);
            }
        } else {
            uint32_t taskBase = 0;
            for (uint32_t ordinal = partId; ordinal < activeCount; ordinal += P) {
                const uint32_t groupIdx = static_cast<uint32_t>(activeExpertsGm.GetValue(ordinal + 1));
                if (groupIdx >= problemCount) {
                    continue;
                }
                const int64_t currentCum = groupIndexGm.GetValue(groupIdx);
                const int64_t prevCum = (groupIdx == 0) ? 0 : groupIndexGm.GetValue(groupIdx - 1);
                const int64_t curM = currentCum - prevCum;
                if (curM <= 0) {
                    continue;
                }
                const uint32_t uCurM = static_cast<uint32_t>(curM);
                const uint32_t mTiles = (uCurM + tileM - 1U) / tileM;
                const uint32_t expertTasks = mTiles * nPairs;
                const uint32_t rem = taskBase % workersPerPart;
                const uint32_t offset0 = (localTid >= rem) ? (localTid - rem) : (localTid + workersPerPart - rem);
                for (uint32_t localQ = offset0; localQ < expertTasks; localQ += workersPerPart) {
                    const uint32_t mTileIdx = localQ / nPairs;
                    const uint32_t pairIdx = localQ % nPairs;
                    const uint32_t mBegin = mTileIdx * tileM;
                    const int64_t mLen = static_cast<int64_t>((uCurM - mBegin < tileM) ? (uCurM - mBegin) : tileM);
                    const int64_t j0 = static_cast<int64_t>(pairIdx) * static_cast<int64_t>(blockN);
                    const int64_t jEnd = (j0 + static_cast<int64_t>(blockN) < tilingData->splitD)
                        ? (j0 + static_cast<int64_t>(blockN))
                        : tilingData->splitD;
                    const int64_t jLen = jEnd - j0;
                    if (mLen <= 0 || jLen <= 0) {
                        continue;
                    }
                    ProcessExpertWindowSubBlock(prevCum + static_cast<int64_t>(mBegin), mLen, j0, jLen);
                }
                taskBase += expertTasks;
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline void ProcessExpertWindowSubBlock(
        int64_t startRow, int64_t mLen, int64_t j0, int64_t jLen)
    {
        const int64_t subId = static_cast<int64_t>(AscendC::GetSubBlockIdx());
        const int64_t halfM = (mLen + 1) / 2;
        const int64_t subStart = (subId == 0) ? 0 : halfM;
        const int64_t subEnd = (subId == 0) ? halfM : mLen;
        if (subStart >= subEnd) {
            return;
        }
        ProcessExpertWindow(startRow + subStart, subEnd - subStart, j0, jLen);
    }
    __aicore__ inline void ProcessExpertWindow(
        int64_t startRow, int64_t rowOfExpert, int64_t j0, int64_t jLen)
    {
        const int64_t rowLoop = (rowOfExpert + stepRowFactor_ - 1) / stepRowFactor_;
        const int64_t tailRowFactor = (rowOfExpert % stepRowFactor_ == 0)
            ? stepRowFactor_
            : (rowOfExpert % stepRowFactor_);
        const int64_t dLoop = (jLen + stepDFactor_ - 1) / stepDFactor_;
        const int64_t tailDFactor = (jLen % stepDFactor_ == 0)
            ? stepDFactor_
            : (jLen % stepDFactor_);

        const int64_t x0GmBaseOffset = startRow * tilingData->d;
        const int64_t x1GmBaseOffset = x0GmBaseOffset + tilingData->splitD;
        const int64_t yGmBaseOffset = startRow * tilingData->splitD;
        const int64_t scaleGmBaseOffset = startRow * tilingData->scaleCol;

        for (int64_t rowOuterIdx = 0; rowOuterIdx < rowLoop; ++rowOuterIdx) {
            const int64_t curRowFactor = (rowOuterIdx == rowLoop - 1) ? tailRowFactor : stepRowFactor_;
            const int64_t rowBase = rowOuterIdx * stepRowFactor_;

            for (int64_t dLoopIdx = 0; dLoopIdx < dLoop; ++dLoopIdx) {
                const int64_t curDFactor = (dLoopIdx == dLoop - 1) ? tailDFactor : stepDFactor_;
                const int64_t colGlobal = j0 + dLoopIdx * stepDFactor_;
                const int64_t scaleDFactor = SwigluGroupQuant::CeilDiv(curDFactor, SwigluGroupQuant::PER_MX_FP16);
                const int64_t xOffset = rowBase * tilingData->d + colGlobal;

                x0Local = x0Que.template AllocTensor<T0>();
                SwigluGroupQuant::CopyIn(
                    xGm[x0GmBaseOffset + xOffset], x0Local, curRowFactor, curDFactor,
                    tilingData->d - curDFactor);
                x0Que.template EnQue(x0Local);
                x0Local = x0Que.template DeQue<T0>();

                x1Local = x1Que.template AllocTensor<T0>();
                SwigluGroupQuant::CopyIn(
                    xGm[x1GmBaseOffset + xOffset], x1Local, curRowFactor, curDFactor,
                    tilingData->d - curDFactor);
                x1Que.template EnQue(x1Local);
                x1Local = x1Que.template DeQue<T0>();

                yOriginLocal = yOriginQue.template AllocTensor<T0>();
                yLocal = yQue.template AllocTensor<T1>();
                scaleLocal = scaleQue.template AllocTensor<T2>();

                if (hasClampLimit_) {
                    SwigluGroupQuant::VFProcessSwigluMxFp8InvScale<T0, T1, true, true, false>(
                        yOriginLocal, yFp32Local, scaleLocal.template ReinterpretCast<uint8_t>(),
                        invScaleLocal, x0Local, x1Local, weightLocal,
                        clampLimit_, curRowFactor, curDFactor);
                } else {
                    SwigluGroupQuant::VFProcessSwigluMxFp8InvScale<T0, T1, false, true, false>(
                        yOriginLocal, yFp32Local, scaleLocal.template ReinterpretCast<uint8_t>(),
                        invScaleLocal, x0Local, x1Local, weightLocal,
                        clampLimit_, curRowFactor, curDFactor);
                }

                uint32_t scaleColAlign = SwigluGroupQuant::RoundUp<uint16_t>(
                    SwigluGroupQuant::CeilDiv(curDFactor, SwigluGroupQuant::MX_BLOCK_SIZE_MXFP4));
                AscendC::LocalTensor<uint16_t> ocpScratch =
                    invScaleLocal.template ReinterpretCast<uint16_t>();
                AscendC::LocalTensor<uint16_t> maxExpLocal = ocpScratch[0];
                AscendC::LocalTensor<uint16_t> halfScaleLocal =
                    ocpScratch[curRowFactor * scaleColAlign];
                AscendC::LocalTensor<uint16_t> mxScaleLocal =
                    scaleLocal.template ReinterpretCast<uint16_t>();

                SwigluGroupQuant::VFComputeMaxExpMXFP4<T0>(
                    yOriginLocal, maxExpLocal, curRowFactor, curDFactor);
                SwigluGroupQuant::VFComputeScaleMXFP4(
                    maxExpLocal, mxScaleLocal, halfScaleLocal,
                    curRowFactor, curDFactor,
                    SwigluGroupQuant::LOWER_BOUND_OF_MAX_EXP_FOR_E4M3);
                SwigluGroupQuant::VFComputeDataMXFP8OCP<T0, T1>(
                    yOriginLocal, halfScaleLocal, yLocal,
                    curRowFactor, curDFactor);

                x0Que.template FreeTensor(x0Local);
                x1Que.template FreeTensor(x1Local);

                const int64_t yOffset = rowBase * tilingData->splitD + colGlobal;
                yQue.template EnQue(yLocal);
                yLocal = yQue.template DeQue<T1>();
                SwigluGroupQuant::CopyOut(
                    yLocal, yGm[yGmBaseOffset + yOffset],
                    curRowFactor, curDFactor, tilingData->splitD - curDFactor);
                yQue.template FreeTensor(yLocal);

                const int64_t scaleOffset = rowBase * tilingData->scaleCol + colGlobal / SwigluGroupQuant::PER_MX_FP16;
                scaleQue.template EnQue(scaleLocal);
                scaleLocal = scaleQue.template DeQue<T2>();
                SwigluGroupQuant::CopyOut<T2, AscendC::PaddingMode::Compact>(
                    scaleLocal, scaleGm[scaleGmBaseOffset + scaleOffset],
                    curRowFactor, scaleDFactor, tilingData->scaleCol - scaleDFactor);
                scaleQue.template FreeTensor(scaleLocal);

                yOriginQue.template EnQue(yOriginLocal);
                yOriginLocal = yOriginQue.template DeQue<T0>();
                SwigluGroupQuant::CopyOut(
                    yOriginLocal, yOriginGm[yGmBaseOffset + yOffset],
                    curRowFactor, curDFactor, tilingData->splitD - curDFactor);
                yOriginQue.template FreeTensor(yOriginLocal);
            }
        }
    }

    AscendC::TPipe* pipe;
    const SwigluGroupQuantTilingData* tilingData;
    AscendC::GlobalTensor<T0> xGm;
    AscendC::GlobalTensor<T1> yGm;
    AscendC::GlobalTensor<T2> scaleGm;
    AscendC::GlobalTensor<T0> yOriginGm;
    AscendC::GlobalTensor<int64_t> groupIndexGm;
    AscendC::GlobalTensor<int32_t> activeExpertsGm;

    AscendC::TBufPool<AscendC::TPosition::VECCALC, SwigluGroupQuant::TBUF_POOL_NUM> tBufPool;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> x0Que;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> x1Que;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> yQue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> scaleQue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> yOriginQue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> yFp32Buf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> invScaleBuf;

    AscendC::LocalTensor<T0> x0Local;
    AscendC::LocalTensor<T0> x1Local;
    AscendC::LocalTensor<T1> yLocal;
    AscendC::LocalTensor<T2> scaleLocal;
    AscendC::LocalTensor<T0> yOriginLocal;
    AscendC::LocalTensor<float> yFp32Local;
    AscendC::LocalTensor<float> invScaleLocal;
    AscendC::LocalTensor<float> weightLocal;

    int64_t stepRowFactor_ = 1;
    int64_t stepDFactor_ = 256;
    bool hasClampLimit_ = false;
    float clampLimit_ = 0.0f;
};

} // namespace

extern "C" __attribute__((noinline)) __aicore__
void tiled_grouped_matmul_w4a8_swiglu_n_tiles_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args,
    uint16_t tId, uint16_t tCnt)
{
    tiled_grouped_matmul_w4a8_n_tiles_paired_impl(ios, args, tId, tCnt);

    if ASCEND_IS_AIC {
        AscendC::CrossCoreSetFlag<FUSED_STAGE_SYNC_MODE, PIPE_FIX>(
            FUSED_GATEUP_READY_FLAG);
        AscendC::CrossCoreSetFlag<FUSED_STAGE_SYNC_MODE, PIPE_FIX>(
            FUSED_GATEUP_READY_FLAG + FUSED_SECOND_AIV_FLAG_OFFSET);
        return;
    }
    if ASCEND_IS_AIV {
        AscendC::CrossCoreWaitFlag<FUSED_STAGE_SYNC_MODE, PIPE_V>(
            FUSED_GATEUP_READY_FLAG);

        __gm__ uint64_t* io = reinterpret_cast<__gm__ uint64_t*>(ios);
        GM_ADDR groupList = reinterpret_cast<GM_ADDR>(io[2]);
        GM_ADDR activeExperts = reinterpret_cast<GM_ADDR>(io[5]);
        GM_ADDR gateUp = reinterpret_cast<GM_ADDR>(io[7]);
        GM_ADDR y = reinterpret_cast<GM_ADDR>(io[8]);
        GM_ADDR yScale = reinterpret_cast<GM_ADDR>(io[9]);
        GM_ADDR yOrigin = reinterpret_cast<GM_ADDR>(io[10]);

        __gm__ uint64_t* args_ptr = reinterpret_cast<__gm__ uint64_t*>(args);
        const uint32_t totalM = static_cast<uint32_t>(args_ptr[0]);
        const uint32_t problemCount = static_cast<uint32_t>(args_ptr[3]);
        const uint32_t dispatchWorkers = static_cast<uint32_t>(args_ptr[4]);
        const uint32_t blockN = static_cast<uint32_t>(args_ptr[5]);
        const uint32_t rawPart = static_cast<uint32_t>(args_ptr[6]);
        const uint32_t numPartitions = (rawPart > 0) ? rawPart : 1U;
        const uint32_t tileM = (totalM <= 64 || (problemCount >= 16 && totalM <= problemCount * 16)) ? 16U : 128U;
        SwigluGroupQuantTilingData tiling = LoadSwigluNTilesTiling(args);

        AscendC::TPipe pipe;
        SwigluMxQuantNTiles op;
        op.Init(gateUp, groupList, activeExperts, y, yScale, yOrigin, &tiling, &pipe, blockN);
        op.ProcessPairedWindow(problemCount, totalM, tileM, dispatchWorkers, blockN, numPartitions, tId);
    }
}
