#ifndef TD_MEGAKERNEL_WEIGHT_QUANT_A8W4_GROUPED_MX_MATMUL_N_TILES_HPP
#define TD_MEGAKERNEL_WEIGHT_QUANT_A8W4_GROUPED_MX_MATMUL_N_TILES_HPP

#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Gemm::Kernel {

#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)

// Grouped A8W4 MX matmul that partitions active experts x output N blocks
// deterministically across fixed dispatch workers without host callback expansion.
template <class BlockMmad_, class BlockPrologue_, class BlockEpilogue_, class BlockScheduler_, class ElementGroupList_>
class A8W4GroupedMxMatmulNTiles {
public:
    using BlockMmad = BlockMmad_;
    using BlockPrologue = BlockPrologue_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementMxScaleA = typename BlockMmad::TileCopy::ElementMxScaleA;
    using LayoutMxScaleA = typename BlockMmad::TileCopy::LayoutMxScaleA;
    using ElementMxScaleB = typename BlockMmad::TileCopy::ElementMxScaleB;
    using LayoutMxScaleB = typename BlockMmad::TileCopy::LayoutMxScaleB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementBias = typename BlockMmad::ElementBias;
    using ElementPrologueB = typename BlockMmad::TileCopy::ElementPrologueB;
    using LayoutPrologueB = typename BlockMmad::TileCopy::LayoutPrologueB;
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;
    using LayoutTagL1B = typename BlockMmad::LayoutTagL1B;

    using BlockScheduler = BlockScheduler_;
    using ElementGroupList = ElementGroupList_;

    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});
    static constexpr uint32_t L1B_STAGES = 2;

    struct Params {
        GemmCoord problemShape;
        uint32_t problemCount;
        uint32_t tileId;
        uint32_t tileN;
        uint32_t dispatchWorkers;
        uint32_t blockN;
        GM_ADDR ptrGroupList;
        GM_ADDR ptrActiveExperts;
        GM_ADDR ptrA;
        LayoutA layoutA;
        GM_ADDR ptrB;
        LayoutPrologueB layoutPrologueB;
        GM_ADDR ptrMxScaleA;
        LayoutMxScaleA layoutMxScaleA;
        GM_ADDR ptrMxScaleB;
        LayoutMxScaleB layoutMxScaleB;
        GM_ADDR ptrC;
        LayoutC layoutC;
        GM_ADDR ptrBias;
        uint32_t numPartitions;

        CATLASS_HOST_DEVICE
        Params() {}

        CATLASS_HOST_DEVICE
        Params(
            GemmCoord const& problemShape_, uint32_t problemCount_,
            uint32_t tileId_, uint32_t tileN_, uint32_t dispatchWorkers_, uint32_t blockN_,
            GM_ADDR ptrGroupList_, GM_ADDR ptrActiveExperts_, GM_ADDR ptrA_,
            LayoutA layoutA_, GM_ADDR ptrB_, LayoutPrologueB layoutPrologueB_, GM_ADDR ptrMxScaleA_,
            LayoutMxScaleA layoutMxScaleA_, GM_ADDR ptrMxScaleB_, LayoutMxScaleB layoutMxScaleB_, GM_ADDR ptrC_,
            LayoutC layoutC_, GM_ADDR ptrBias_ = nullptr, uint32_t numPartitions_ = 1)
            : problemShape(problemShape_),
              problemCount(problemCount_),
              tileId(tileId_),
              tileN(tileN_),
              dispatchWorkers(dispatchWorkers_),
              blockN(blockN_),
              ptrGroupList(ptrGroupList_),
              ptrActiveExperts(ptrActiveExperts_),
              ptrA(ptrA_),
              layoutA(layoutA_),
              ptrB(ptrB_),
              layoutPrologueB(layoutPrologueB_),
              ptrMxScaleA(ptrMxScaleA_),
              layoutMxScaleA(layoutMxScaleA_),
              ptrMxScaleB(ptrMxScaleB_),
              layoutMxScaleB(layoutMxScaleB_),
              ptrC(ptrC_),
              layoutC(layoutC_),
              ptrBias(ptrBias_),
              numPartitions(numPartitions_ > 0 ? numPartitions_ : 1U) {}
    };

    CATLASS_DEVICE
    A8W4GroupedMxMatmulNTiles()
    {
        if constexpr (tla::detail::isRowMajor<LayoutC>::value) {
            AscendC::SetMMLayoutTransform(true);
        }
        if ASCEND_IS_AIC {
            for (uint32_t i = 0; i < L1B_STAGES; i++) {
                AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE1>(AIC_SYNC_AIV_FLAG + i);
                AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE1>(AIC_SYNC_AIV_FLAG + FLAG_ID_MAX + i);
            }
        }
    }

    CATLASS_DEVICE
    ~A8W4GroupedMxMatmulNTiles()
    {
        if ASCEND_IS_AIV {
            for (uint32_t i = 0; i < L1B_STAGES; i++) {
                AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_MTE3>(AIC_SYNC_AIV_FLAG + i);
            }
        }
    }

    template <class TensorC>
    CATLASS_DEVICE uint32_t RunAicBlocksWindowedM(
        Params const& params, BlockMmad& blockMmad, TensorC const& tensorC,
        uint32_t groupIdx, uint32_t prevCumsum,
        uint32_t mBegin, uint32_t mLen, uint32_t nBegin, uint32_t nLen)
    {
        if (groupIdx >= params.problemCount || mLen == 0 || nLen == 0) {
            return 0;
        }

        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ ElementA*)params.ptrA);
        if (CeilDiv(params.problemShape.n(), L1_TILE_N) == 1) {
            gmA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }

        const int64_t totalM = static_cast<int64_t>(prevCumsum) + static_cast<int64_t>(mBegin);
        const int64_t mxScaleAlignedK =
            static_cast<int64_t>(CeilDiv<MX_BASEK_FACTOR>(params.problemShape.k()) * MX_SCALE_COPY_GROUP_NUM);
        const int64_t gmGroupOffsetMxScaleA = totalM * mxScaleAlignedK;
        const int64_t gmGroupOffsetMxScaleB =
            static_cast<int64_t>(groupIdx) * mxScaleAlignedK * params.problemShape.n();

        auto tensorA = tla::MakeTensor(gmA, params.layoutA, Arch::PositionGM{});
        GemmCoord inGroupProblemShape{mLen, nLen, params.problemShape.k()};
        const auto tileM = GetTileM(mLen);
        auto layoutMxScaleA = tla::MakeMxScaleLayout<ElementMxScaleA, layout::RowMajor, false>(
            inGroupProblemShape.m(), CeilDiv<MX_SCALE_GROUP_NUM>(inGroupProblemShape.k()));
        BlockScheduler scheduler(inGroupProblemShape, MakeCoord(tileM, L1_TILE_N));
        const uint32_t blockCount = scheduler.GetCoreLoops();

        AscendC::GlobalTensor<ElementMxScaleB> gmMxScaleB;
        gmMxScaleB.SetGlobalBuffer((__gm__ ElementMxScaleB*)params.ptrMxScaleB + gmGroupOffsetMxScaleB);
        AscendC::GlobalTensor<ElementMxScaleA> gmMxScaleA;
        gmMxScaleA.SetGlobalBuffer((__gm__ ElementMxScaleA*)params.ptrMxScaleA + gmGroupOffsetMxScaleA);
        auto tensorMxScaleA = tla::MakeTensor(gmMxScaleA, layoutMxScaleA, Arch::PositionGM{});
        auto tensorMxScaleB = tla::MakeTensor(gmMxScaleB, params.layoutMxScaleB, Arch::PositionGM{});

        using GlobalTensorBiasType = std::conditional_t<std::is_void_v<ElementBias>, uint8_t, ElementBias>;
        AscendC::GlobalTensor<GlobalTensorBiasType> gmBias;
        auto tensorBias = tla::MakeTensor(gmBias, tla::MakeLayout(params.problemShape.n()), Arch::PositionGM{});

        for (uint32_t loopIdx = 0; loopIdx < blockCount; ++loopIdx) {
            GemmCoord blockCoord = scheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = scheduler.GetActualBlockShape(blockCoord);
            const uint32_t nOffset = nBegin + blockCoord.n() * L1_TILE_N;
            auto tensorBlockA = GetTile(
                tensorA, tla::MakeCoord(totalM + blockCoord.m() * tileM, blockCoord.k() * L1_TILE_K),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.k()));
            auto tensorBlockC = GetTile(
                tensorC, tla::MakeCoord(totalM + blockCoord.m() * tileM, nOffset),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));
            auto tensorBlockMxScaleA = GetTile(
                tensorMxScaleA,
                tla::MakeCoord(blockCoord.m() * tileM, blockCoord.k() * L1_TILE_K / MX_SCALE_GROUP_NUM),
                tla::MakeShape(actualBlockShape.m(), CeilDiv<MX_SCALE_GROUP_NUM>(actualBlockShape.k())));
            auto tensorBlockMxScaleB = GetTile(
                tensorMxScaleB,
                tla::MakeCoord(blockCoord.k() * L1_TILE_K / MX_SCALE_GROUP_NUM, nOffset),
                tla::MakeShape(CeilDiv<MX_SCALE_GROUP_NUM>(actualBlockShape.k()), actualBlockShape.n()));
            if constexpr (std::is_void_v<ElementBias>) {
                blockMmad(tensorBlockA, tensorBlockC, actualBlockShape, tensorBlockMxScaleA, tensorBlockMxScaleB);
            } else {
                auto tensorBlockBias = GetTile(
                    tensorBias, tla::MakeCoord(nOffset), tla::MakeShape(actualBlockShape.n()));
                blockMmad(
                    tensorBlockA, tensorBlockC, actualBlockShape, tensorBlockMxScaleA, tensorBlockMxScaleB,
                    tensorBlockBias);
            }
        }
        return blockCount;
    }

    CATLASS_DEVICE uint32_t RunAivBlocksWindowedM(
        Params const& params, BlockPrologue& blockPrologue,
        typename BlockPrologue::Params const& prologueParams,
        uint32_t groupIdx, uint32_t totalExpertM,
        uint32_t mLen, uint32_t nBegin, uint32_t nLen)
    {
        if (groupIdx >= params.problemCount || mLen == 0 || nLen == 0) {
            return 0;
        }

        const int64_t gmGroupOffsetB = static_cast<int64_t>(groupIdx) *
            static_cast<int64_t>(CeilDiv<2>(params.problemShape.k())) * params.problemShape.n();
        AscendC::GlobalTensor<ElementPrologueB> gmB;
        gmB.SetGlobalBuffer((__gm__ ElementPrologueB*)params.ptrB + gmGroupOffsetB);
        auto tensorGmB = tla::MakeTensor(gmB, params.layoutPrologueB, Arch::PositionGM{});

        GemmCoord inGroupProblemShape{mLen, nLen, params.problemShape.k()};
        const auto tileM = GetTileM(mLen);
        BlockScheduler scheduler(inGroupProblemShape, MakeCoord(tileM, L1_TILE_N));
        const uint32_t blockCount = scheduler.GetCoreLoops();
        gmB.SetL2CacheHint(CeilDiv(totalExpertM, L1_TILE_M) == 1
            ? AscendC::CacheMode::CACHE_MODE_DISABLE
            : AscendC::CacheMode::CACHE_MODE_NORMAL);

        for (uint32_t loopIdx = 0; loopIdx < blockCount; ++loopIdx) {
            GemmCoord blockCoord = scheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = scheduler.GetActualBlockShape(blockCoord);
            const uint32_t nOffset = nBegin + blockCoord.n() * L1_TILE_N;
            auto blockTensorB = GetTile(
                tensorGmB, tla::MakeCoord(blockCoord.k() * L1_TILE_K, nOffset),
                tla::MakeShape(actualBlockShape.k(), actualBlockShape.n()));
            blockPrologue(blockTensorB, actualBlockShape, prologueParams);
        }
        return blockCount;
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <class TensorC>
    CATLASS_DEVICE uint32_t RunAicBlocksWindowed(
        Params const& params, BlockMmad& blockMmad, TensorC const& tensorC,
        AscendC::GlobalTensor<ElementGroupList>& groupList,
        uint32_t groupIdx, uint32_t nBegin, uint32_t nLen)
    {
        if (groupIdx >= params.problemCount || nLen == 0) {
            return 0;
        }
        const uint32_t currentCumsum = groupList.GetValue(groupIdx);
        const uint32_t prevCumsum = (groupIdx == 0) ? 0 : groupList.GetValue(groupIdx - 1);
        const uint32_t currentM = currentCumsum - prevCumsum;
        if (currentM == 0) {
            return 0;
        }

        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ ElementA*)params.ptrA);
        if (CeilDiv(params.problemShape.n(), L1_TILE_N) == 1) {
            gmA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }

        const int64_t totalM = static_cast<int64_t>(prevCumsum);
        const int64_t mxScaleAlignedK =
            static_cast<int64_t>(CeilDiv<MX_BASEK_FACTOR>(params.problemShape.k()) * MX_SCALE_COPY_GROUP_NUM);
        const int64_t gmGroupOffsetMxScaleA = static_cast<int64_t>(prevCumsum) * mxScaleAlignedK;
        const int64_t gmGroupOffsetMxScaleB =
            static_cast<int64_t>(groupIdx) * mxScaleAlignedK * params.problemShape.n();

        auto tensorA = tla::MakeTensor(gmA, params.layoutA, Arch::PositionGM{});
        GemmCoord inGroupProblemShape{currentM, nLen, params.problemShape.k()};
        const auto tileM = GetTileM(currentM);
        auto layoutMxScaleA = tla::MakeMxScaleLayout<ElementMxScaleA, layout::RowMajor, false>(
            inGroupProblemShape.m(), CeilDiv<MX_SCALE_GROUP_NUM>(inGroupProblemShape.k()));
        BlockScheduler scheduler(inGroupProblemShape, MakeCoord(tileM, L1_TILE_N));
        const uint32_t blockCount = scheduler.GetCoreLoops();

        AscendC::GlobalTensor<ElementMxScaleB> gmMxScaleB;
        gmMxScaleB.SetGlobalBuffer((__gm__ ElementMxScaleB*)params.ptrMxScaleB + gmGroupOffsetMxScaleB);
        AscendC::GlobalTensor<ElementMxScaleA> gmMxScaleA;
        gmMxScaleA.SetGlobalBuffer((__gm__ ElementMxScaleA*)params.ptrMxScaleA + gmGroupOffsetMxScaleA);
        auto tensorMxScaleA = tla::MakeTensor(gmMxScaleA, layoutMxScaleA, Arch::PositionGM{});
        auto tensorMxScaleB = tla::MakeTensor(gmMxScaleB, params.layoutMxScaleB, Arch::PositionGM{});

        using GlobalTensorBiasType = std::conditional_t<std::is_void_v<ElementBias>, uint8_t, ElementBias>;
        AscendC::GlobalTensor<GlobalTensorBiasType> gmBias;
        auto tensorBias = tla::MakeTensor(gmBias, tla::MakeLayout(params.problemShape.n()), Arch::PositionGM{});

        for (uint32_t loopIdx = 0; loopIdx < blockCount; ++loopIdx) {
            GemmCoord blockCoord = scheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = scheduler.GetActualBlockShape(blockCoord);
            const uint32_t nOffset = nBegin + blockCoord.n() * L1_TILE_N;
            auto tensorBlockA = GetTile(
                tensorA, tla::MakeCoord(totalM + blockCoord.m() * tileM, blockCoord.k() * L1_TILE_K),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.k()));
            auto tensorBlockC = GetTile(
                tensorC, tla::MakeCoord(totalM + blockCoord.m() * tileM, nOffset),
                tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));
            auto tensorBlockMxScaleA = GetTile(
                tensorMxScaleA,
                tla::MakeCoord(blockCoord.m() * tileM, blockCoord.k() * L1_TILE_K / MX_SCALE_GROUP_NUM),
                tla::MakeShape(actualBlockShape.m(), CeilDiv<MX_SCALE_GROUP_NUM>(actualBlockShape.k())));
            auto tensorBlockMxScaleB = GetTile(
                tensorMxScaleB,
                tla::MakeCoord(blockCoord.k() * L1_TILE_K / MX_SCALE_GROUP_NUM, nOffset),
                tla::MakeShape(CeilDiv<MX_SCALE_GROUP_NUM>(actualBlockShape.k()), actualBlockShape.n()));
            if constexpr (std::is_void_v<ElementBias>) {
                blockMmad(tensorBlockA, tensorBlockC, actualBlockShape, tensorBlockMxScaleA, tensorBlockMxScaleB);
            } else {
                auto tensorBlockBias = GetTile(
                    tensorBias, tla::MakeCoord(nOffset), tla::MakeShape(actualBlockShape.n()));
                blockMmad(
                    tensorBlockA, tensorBlockC, actualBlockShape, tensorBlockMxScaleA, tensorBlockMxScaleB,
                    tensorBlockBias);
            }
        }
        return blockCount;
    }

    CATLASS_DEVICE uint32_t RunAivBlocksWindowed(
        Params const& params, BlockPrologue& blockPrologue,
        typename BlockPrologue::Params const& prologueParams,
        AscendC::GlobalTensor<ElementGroupList>& groupList,
        uint32_t groupIdx, uint32_t nBegin, uint32_t nLen)
    {
        if (groupIdx >= params.problemCount || nLen == 0) {
            return 0;
        }
        const uint32_t currentCumsum = groupList.GetValue(groupIdx);
        const uint32_t prevCumsum = (groupIdx == 0) ? 0 : groupList.GetValue(groupIdx - 1);
        const uint32_t currentM = currentCumsum - prevCumsum;
        if (currentM == 0) {
            return 0;
        }

        const int64_t gmGroupOffsetB = static_cast<int64_t>(groupIdx) *
            static_cast<int64_t>(CeilDiv<2>(params.problemShape.k())) * params.problemShape.n();
        AscendC::GlobalTensor<ElementPrologueB> gmB;
        gmB.SetGlobalBuffer((__gm__ ElementPrologueB*)params.ptrB + gmGroupOffsetB);
        auto tensorGmB = tla::MakeTensor(gmB, params.layoutPrologueB, Arch::PositionGM{});

        GemmCoord inGroupProblemShape{currentM, nLen, params.problemShape.k()};
        const auto tileM = GetTileM(currentM);
        BlockScheduler scheduler(inGroupProblemShape, MakeCoord(tileM, L1_TILE_N));
        const uint32_t blockCount = scheduler.GetCoreLoops();
        gmB.SetL2CacheHint(CeilDiv(currentM, tileM) == 1
            ? AscendC::CacheMode::CACHE_MODE_DISABLE
            : AscendC::CacheMode::CACHE_MODE_NORMAL);

        for (uint32_t loopIdx = 0; loopIdx < blockCount; ++loopIdx) {
            GemmCoord blockCoord = scheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = scheduler.GetActualBlockShape(blockCoord);
            const uint32_t nOffset = nBegin + blockCoord.n() * L1_TILE_N;
            auto blockTensorB = GetTile(
                tensorGmB, tla::MakeCoord(blockCoord.k() * L1_TILE_K, nOffset),
                tla::MakeShape(actualBlockShape.k(), actualBlockShape.n()));
            blockPrologue(blockTensorB, actualBlockShape, prologueParams);
        }
        return blockCount;
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void RunPairedGateUp(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        BlockMmad blockMmad(resource);
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer((__gm__ ElementC*)params.ptrC);
        auto tensorC = tla::MakeTensor(gmC, params.layoutC, Arch::PositionGM{});
        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer((__gm__ ElementGroupList*)params.ptrGroupList);
        AscendC::GlobalTensor<int32_t> activeExperts;
        activeExperts.SetGlobalBuffer((__gm__ int32_t*)params.ptrActiveExperts);

        const uint32_t dispatchWorkers = params.tileN;
        if (dispatchWorkers > 0 && params.blockN > 0 && params.problemShape.n() > 0) {
            const uint32_t P = (params.numPartitions > 0 && (dispatchWorkers % params.numPartitions) == 0)
                ? params.numPartitions : 1U;
            const uint32_t workersPerPart = dispatchWorkers / P;
            const uint32_t partId = params.tileId / workersPerPart;
            const uint32_t localTid = params.tileId % workersPerPart;
            const uint32_t nBlocks = CeilDiv(params.problemShape.n(), params.blockN);
            const uint32_t activeCount = Min(
                static_cast<uint32_t>(activeExperts.GetValue(0)), params.problemCount);
            if (params.problemShape.m() <= L1_TILE_M) {
                const uint32_t localActiveCount = (activeCount > partId)
                    ? ((activeCount - 1U - partId) / P + 1U) : 0U;
                const uint32_t totalWork = localActiveCount * nBlocks;
                for (uint32_t q = localTid; q < totalWork; q += workersPerPart) {
                    const uint32_t ordinal = (q / nBlocks) * P + partId;
                    const uint32_t nBlockIdx = q % nBlocks;
                    const uint32_t groupIdx = static_cast<uint32_t>(activeExperts.GetValue(ordinal + 1));
                    const uint32_t nBegin = nBlockIdx * params.blockN;
                    const uint32_t nEnd = Min(nBegin + params.blockN, params.problemShape.n());
                    if (nBegin >= nEnd) {
                        continue;
                    }
                    RunAicBlocksWindowed(params, blockMmad, tensorC, groupList, groupIdx, nBegin, nEnd - nBegin);
                }
            } else {
                uint32_t taskBase = 0;
                for (uint32_t ordinal = partId; ordinal < activeCount; ordinal += P) {
                    const uint32_t groupIdx = static_cast<uint32_t>(activeExperts.GetValue(ordinal + 1));
                    if (groupIdx >= params.problemCount) {
                        continue;
                    }
                    const uint32_t curCum = groupList.GetValue(groupIdx);
                    const uint32_t prevCum = (groupIdx == 0) ? 0U : groupList.GetValue(groupIdx - 1);
                    const uint32_t curM = curCum - prevCum;
                    if (curM == 0) {
                        continue;
                    }
                    const uint32_t mTiles = CeilDiv(curM, L1_TILE_M);
                    const uint32_t expertTasks = mTiles * nBlocks;
                    const uint32_t rem = taskBase % workersPerPart;
                    const uint32_t offset0 = (localTid >= rem) ? (localTid - rem) : (localTid + workersPerPart - rem);
                    for (uint32_t localQ = offset0; localQ < expertTasks; localQ += workersPerPart) {
                        const uint32_t mTileIdx = localQ / nBlocks;
                        const uint32_t nBlockIdx = localQ % nBlocks;
                        const uint32_t mBegin = mTileIdx * L1_TILE_M;
                        const uint32_t mLen = Min(L1_TILE_M, curM - mBegin);
                        const uint32_t nBegin = nBlockIdx * params.blockN;
                        const uint32_t nEnd = Min(nBegin + params.blockN, params.problemShape.n());
                        RunAicBlocksWindowedM(params, blockMmad, tensorC, groupIdx, prevCum, mBegin, mLen, nBegin, nEnd - nBegin);
                    }
                    taskBase += expertTasks;
                }
            }
        }

        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.template SynchronizeBlock<decltype(tensorC)>();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        using PrologueParams = typename BlockPrologue::Params;
        PrologueParams prologueParams{L1TileShape{}, params.layoutPrologueB, false, resource};
        BlockPrologue blockPrologue(prologueParams);
        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer((__gm__ ElementGroupList*)params.ptrGroupList);
        AscendC::GlobalTensor<int32_t> activeExperts;
        activeExperts.SetGlobalBuffer((__gm__ int32_t*)params.ptrActiveExperts);

        const uint32_t dispatchWorkers = params.tileN;
        if (dispatchWorkers > 0 && params.blockN > 0 && params.problemShape.n() > 0) {
            const uint32_t P = (params.numPartitions > 0 && (dispatchWorkers % params.numPartitions) == 0)
                ? params.numPartitions : 1U;
            const uint32_t workersPerPart = dispatchWorkers / P;
            const uint32_t partId = params.tileId / workersPerPart;
            const uint32_t localTid = params.tileId % workersPerPart;
            const uint32_t nBlocks = CeilDiv(params.problemShape.n(), params.blockN);
            const uint32_t activeCount = Min(
                static_cast<uint32_t>(activeExperts.GetValue(0)), params.problemCount);
            if (params.problemShape.m() <= L1_TILE_M) {
                const uint32_t localActiveCount = (activeCount > partId)
                    ? ((activeCount - 1U - partId) / P + 1U) : 0U;
                const uint32_t totalWork = localActiveCount * nBlocks;
                for (uint32_t q = localTid; q < totalWork; q += workersPerPart) {
                    const uint32_t ordinal = (q / nBlocks) * P + partId;
                    const uint32_t nBlockIdx = q % nBlocks;
                    const uint32_t groupIdx = static_cast<uint32_t>(activeExperts.GetValue(ordinal + 1));
                    const uint32_t nBegin = nBlockIdx * params.blockN;
                    const uint32_t nEnd = Min(nBegin + params.blockN, params.problemShape.n());
                    if (nBegin >= nEnd) {
                        continue;
                    }
                    RunAivBlocksWindowed(params, blockPrologue, prologueParams, groupList, groupIdx, nBegin, nEnd - nBegin);
                }
            } else {
                uint32_t taskBase = 0;
                for (uint32_t ordinal = partId; ordinal < activeCount; ordinal += P) {
                    const uint32_t groupIdx = static_cast<uint32_t>(activeExperts.GetValue(ordinal + 1));
                    if (groupIdx >= params.problemCount) {
                        continue;
                    }
                    const uint32_t curCum = groupList.GetValue(groupIdx);
                    const uint32_t prevCum = (groupIdx == 0) ? 0U : groupList.GetValue(groupIdx - 1);
                    const uint32_t curM = curCum - prevCum;
                    if (curM == 0) {
                        continue;
                    }
                    const uint32_t mTiles = CeilDiv(curM, L1_TILE_M);
                    const uint32_t expertTasks = mTiles * nBlocks;
                    const uint32_t rem = taskBase % workersPerPart;
                    const uint32_t offset0 = (localTid >= rem) ? (localTid - rem) : (localTid + workersPerPart - rem);
                    for (uint32_t localQ = offset0; localQ < expertTasks; localQ += workersPerPart) {
                        const uint32_t mTileIdx = localQ / nBlocks;
                        const uint32_t nBlockIdx = localQ % nBlocks;
                        const uint32_t mBegin = mTileIdx * L1_TILE_M;
                        const uint32_t mLen = Min(L1_TILE_M, curM - mBegin);
                        const uint32_t nBegin = nBlockIdx * params.blockN;
                        const uint32_t nEnd = Min(nBegin + params.blockN, params.problemShape.n());
                        RunAivBlocksWindowedM(params, blockPrologue, prologueParams, groupIdx, curM, mLen, nBegin, nEnd - nBegin);
                    }
                    taskBase += expertTasks;
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE void RunPairedGateUp<AscendC::AIC>(Params const& params)
    {
        BlockMmad blockMmad(resource);
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer((__gm__ ElementC*)params.ptrC);
        auto tensorC = tla::MakeTensor(gmC, params.layoutC, Arch::PositionGM{});
        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer((__gm__ ElementGroupList*)params.ptrGroupList);
        AscendC::GlobalTensor<int32_t> activeExperts;
        activeExperts.SetGlobalBuffer((__gm__ int32_t*)params.ptrActiveExperts);

        const uint32_t dispatchWorkers = params.tileN;
        const uint32_t halfN = params.problemShape.n() / 2;
        if (dispatchWorkers > 0 && params.blockN > 0 && halfN > 0) {
            const uint32_t P = (params.numPartitions > 0 && (dispatchWorkers % params.numPartitions) == 0)
                ? params.numPartitions : 1U;
            const uint32_t workersPerPart = dispatchWorkers / P;
            const uint32_t partId = params.tileId / workersPerPart;
            const uint32_t localTid = params.tileId % workersPerPart;
            const uint32_t nPairs = CeilDiv(halfN, params.blockN);
            const uint32_t activeCount = Min(
                static_cast<uint32_t>(activeExperts.GetValue(0)), params.problemCount);
            if (params.problemShape.m() <= L1_TILE_M) {
                const uint32_t localActiveCount = (activeCount > partId)
                    ? ((activeCount - 1U - partId) / P + 1U) : 0U;
                const uint32_t totalWork = localActiveCount * nPairs;
                for (uint32_t q = localTid; q < totalWork; q += workersPerPart) {
                    const uint32_t ordinal = (q / nPairs) * P + partId;
                    const uint32_t pairIdx = q % nPairs;
                    const uint32_t groupIdx = static_cast<uint32_t>(activeExperts.GetValue(ordinal + 1));
                    const uint32_t j0 = pairIdx * params.blockN;
                    const uint32_t jEnd = Min(j0 + params.blockN, halfN);
                    if (j0 >= jEnd) {
                        continue;
                    }
                    const uint32_t jLen = jEnd - j0;
                    RunAicBlocksWindowed(params, blockMmad, tensorC, groupList, groupIdx, j0, jLen);
                    RunAicBlocksWindowed(params, blockMmad, tensorC, groupList, groupIdx, halfN + j0, jLen);
                }
            } else {
                uint32_t taskBase = 0;
                for (uint32_t ordinal = partId; ordinal < activeCount; ordinal += P) {
                    const uint32_t groupIdx = static_cast<uint32_t>(activeExperts.GetValue(ordinal + 1));
                    if (groupIdx >= params.problemCount) {
                        continue;
                    }
                    const uint32_t curCum = groupList.GetValue(groupIdx);
                    const uint32_t prevCum = (groupIdx == 0) ? 0U : groupList.GetValue(groupIdx - 1);
                    const uint32_t curM = curCum - prevCum;
                    if (curM == 0) {
                        continue;
                    }
                    const uint32_t mTiles = CeilDiv(curM, L1_TILE_M);
                    const uint32_t expertTasks = mTiles * nPairs;
                    const uint32_t rem = taskBase % workersPerPart;
                    const uint32_t offset0 = (localTid >= rem) ? (localTid - rem) : (localTid + workersPerPart - rem);
                    for (uint32_t localQ = offset0; localQ < expertTasks; localQ += workersPerPart) {
                        const uint32_t mTileIdx = localQ / nPairs;
                        const uint32_t pairIdx = localQ % nPairs;
                        const uint32_t mBegin = mTileIdx * L1_TILE_M;
                        const uint32_t mLen = Min(L1_TILE_M, curM - mBegin);
                        const uint32_t j0 = pairIdx * params.blockN;
                        const uint32_t jEnd = Min(j0 + params.blockN, halfN);
                        const uint32_t jLen = jEnd - j0;
                        RunAicBlocksWindowedM(params, blockMmad, tensorC, groupIdx, prevCum, mBegin, mLen, j0, jLen);
                        RunAicBlocksWindowedM(params, blockMmad, tensorC, groupIdx, prevCum, mBegin, mLen, halfN + j0, jLen);
                    }
                    taskBase += expertTasks;
                }
            }
        }

        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.template SynchronizeBlock<decltype(tensorC)>();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE void RunPairedGateUp<AscendC::AIV>(Params const& params)
    {
        using PrologueParams = typename BlockPrologue::Params;
        PrologueParams prologueParams{L1TileShape{}, params.layoutPrologueB, false, resource};
        BlockPrologue blockPrologue(prologueParams);
        AscendC::GlobalTensor<ElementGroupList> groupList;
        groupList.SetGlobalBuffer((__gm__ ElementGroupList*)params.ptrGroupList);
        AscendC::GlobalTensor<int32_t> activeExperts;
        activeExperts.SetGlobalBuffer((__gm__ int32_t*)params.ptrActiveExperts);

        const uint32_t dispatchWorkers = params.tileN;
        const uint32_t halfN = params.problemShape.n() / 2;
        if (dispatchWorkers > 0 && params.blockN > 0 && halfN > 0) {
            const uint32_t P = (params.numPartitions > 0 && (dispatchWorkers % params.numPartitions) == 0)
                ? params.numPartitions : 1U;
            const uint32_t workersPerPart = dispatchWorkers / P;
            const uint32_t partId = params.tileId / workersPerPart;
            const uint32_t localTid = params.tileId % workersPerPart;
            const uint32_t nPairs = CeilDiv(halfN, params.blockN);
            const uint32_t activeCount = Min(
                static_cast<uint32_t>(activeExperts.GetValue(0)), params.problemCount);
            if (params.problemShape.m() <= L1_TILE_M) {
                const uint32_t localActiveCount = (activeCount > partId)
                    ? ((activeCount - 1U - partId) / P + 1U) : 0U;
                const uint32_t totalWork = localActiveCount * nPairs;
                for (uint32_t q = localTid; q < totalWork; q += workersPerPart) {
                    const uint32_t ordinal = (q / nPairs) * P + partId;
                    const uint32_t pairIdx = q % nPairs;
                    const uint32_t groupIdx = static_cast<uint32_t>(activeExperts.GetValue(ordinal + 1));
                    const uint32_t j0 = pairIdx * params.blockN;
                    const uint32_t jEnd = Min(j0 + params.blockN, halfN);
                    if (j0 >= jEnd) {
                        continue;
                    }
                    const uint32_t jLen = jEnd - j0;
                    RunAivBlocksWindowed(params, blockPrologue, prologueParams, groupList, groupIdx, j0, jLen);
                    RunAivBlocksWindowed(params, blockPrologue, prologueParams, groupList, groupIdx, halfN + j0, jLen);
                }
            } else {
                uint32_t taskBase = 0;
                for (uint32_t ordinal = partId; ordinal < activeCount; ordinal += P) {
                    const uint32_t groupIdx = static_cast<uint32_t>(activeExperts.GetValue(ordinal + 1));
                    if (groupIdx >= params.problemCount) {
                        continue;
                    }
                    const uint32_t curCum = groupList.GetValue(groupIdx);
                    const uint32_t prevCum = (groupIdx == 0) ? 0U : groupList.GetValue(groupIdx - 1);
                    const uint32_t curM = curCum - prevCum;
                    if (curM == 0) {
                        continue;
                    }
                    const uint32_t mTiles = CeilDiv(curM, L1_TILE_M);
                    const uint32_t expertTasks = mTiles * nPairs;
                    const uint32_t rem = taskBase % workersPerPart;
                    const uint32_t offset0 = (localTid >= rem) ? (localTid - rem) : (localTid + workersPerPart - rem);
                    for (uint32_t localQ = offset0; localQ < expertTasks; localQ += workersPerPart) {
                        const uint32_t mTileIdx = localQ / nPairs;
                        const uint32_t pairIdx = localQ % nPairs;
                        const uint32_t mBegin = mTileIdx * L1_TILE_M;
                        const uint32_t mLen = Min(L1_TILE_M, curM - mBegin);
                        const uint32_t j0 = pairIdx * params.blockN;
                        const uint32_t jEnd = Min(j0 + params.blockN, halfN);
                        const uint32_t jLen = jEnd - j0;
                        RunAivBlocksWindowedM(params, blockPrologue, prologueParams, groupIdx, curM, mLen, j0, jLen);
                        RunAivBlocksWindowedM(params, blockPrologue, prologueParams, groupIdx, curM, mLen, halfN + j0, jLen);
                    }
                    taskBase += expertTasks;
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    CATLASS_DEVICE
    uint32_t GetTileM(uint32_t mSize)
    {
        if (mSize <= L1_TILE_M) {
            return L1_TILE_M;
        }
        uint32_t tileNum = CeilDiv(mSize, L1_TILE_M);
        return CeilDiv((mSize / tileNum), TILE_M_ALIGNMENT) * TILE_M_ALIGNMENT;
    }

    Arch::Resource<ArchTag> resource;

    constexpr static uint8_t AIC_SYNC_AIV_MODE = 4;
    constexpr static uint16_t AIV_SYNC_AIC_FLAG = 6;
    constexpr static uint16_t AIC_SYNC_AIV_FLAG = 8;
    constexpr static uint16_t FLAG_ID_MAX = 16;
    constexpr static uint16_t TILE_M_ALIGNMENT = 16;
};

#endif // (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)

} // namespace Catlass::Gemm::Kernel

#endif // TD_MEGAKERNEL_WEIGHT_QUANT_A8W4_GROUPED_MX_MATMUL_N_TILES_HPP
