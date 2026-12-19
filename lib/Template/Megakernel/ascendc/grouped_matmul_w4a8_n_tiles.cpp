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

using namespace Catlass;
using namespace tla;

namespace {

struct W4A8GroupedNTilesBalancedConfig {
    using L1TileShape = Shape<Int<128>, Int<256>, Int<256>>;
    using L0TileShape = Shape<Int<128>, Int<256>, Int<128>>;
};

struct W4A8GroupedNTilesSmallMConfig {
    using L1TileShape = Shape<Int<16>, Int<256>, Int<256>>;
    using L0TileShape = Shape<Int<16>, Int<256>, Int<128>>;
};

template <typename L1Config>
__aicore__ inline void tiled_grouped_matmul_w4a8_n_tiles_config_impl(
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
    // ios_ptr[6] (expert_depend) and ios_ptr[8] (expert) are graph-only ports.
    __gm__ uint8_t* deviceC = (__gm__ uint8_t*)(ios_ptr[7]);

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
        deviceC, layoutC, nullptr, numPartitions};

    // Keep one kernel object alive across all work items so AIC posts and
    // AIV drains double-buffer synchronization tokens once per invocation.
    MatmulKernel gemm_op;
    gemm_op(params);
}

} // namespace

extern "C" __attribute__((noinline)) __aicore__
void tiled_grouped_matmul_w4a8_n_tiles_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args,
    uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)args;
    const uint32_t m = static_cast<uint32_t>(args_ptr[0]);
    const uint32_t problemCount = static_cast<uint32_t>(args_ptr[3]);
    if (m <= 64 || (problemCount >= 16 && m <= problemCount * 16)) {
        tiled_grouped_matmul_w4a8_n_tiles_config_impl<W4A8GroupedNTilesSmallMConfig>(
            ios, args, tId, tCnt);
    } else {
        tiled_grouped_matmul_w4a8_n_tiles_config_impl<W4A8GroupedNTilesBalancedConfig>(
            ios, args, tId, tCnt);
    }
}
