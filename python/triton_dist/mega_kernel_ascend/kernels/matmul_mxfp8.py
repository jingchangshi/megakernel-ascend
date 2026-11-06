# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Cube-only NZ matmul and contiguous-NK matmul."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

MX_BLOCK_SIZE = tl.constexpr(32)
MX_PAIR_ELEMS = tl.constexpr(64)
MX_SCALE_PAIR_DIM = tl.constexpr(2)


@triton.jit
def matmul_mxfp8_nz(
    ios, args, tileid, tilecnt,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Read each NZ N0=32 slab as a contiguous KN matrix on Cube.

    Within one slab GM NZ and row-major [K,32] have identical offsets.
    This avoids an NZ-to-NK tensor permutation entirely. The backend may
    use ND2NZ for that slab's L1 layout; this is not a raw multi-slab NZ DMA.
    Direct row-major scale loads let the backend select load_scale.
    """
    with al.scope(core_mode="cube"):
        tl.static_assert(BLOCK_SIZE_N == MX_BLOCK_SIZE,
                         "AIC NZ path requires BLOCK_SIZE_N=32")
        tl.static_assert(BLOCK_SIZE_K == MX_PAIR_ELEMS,
                         "AIC NZ path requires BLOCK_SIZE_K=64")
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0).to(tl.int64)
        N = tl.load(arg_ptr + 1).to(tl.int64)
        K = tl.load(arg_ptr + 2).to(tl.int64)
        TILE_M = tl.load(arg_ptr + 3)
        TILE_N = tl.load(arg_ptr + 4)
        NUM_TILES_N = tl.load(arg_ptr + 5)
        io_ptr = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        a_ptr = tl.load(io_ptr + 0).to(tl.pointer_type(tl.float8e4nv))
        b_ptr = tl.load(io_ptr + 1).to(tl.pointer_type(tl.float8e4nv))
        sa_ptr = tl.load(io_ptr + 2).to(tl.pointer_type(tl.uint8))
        sb_ptr = tl.load(io_ptr + 3).to(tl.pointer_type(tl.uint8))
        c_ptr = tl.load(io_ptr + 4).to(tl.pointer_type(tl.float32))
        pid_m = tileid // NUM_TILES_N
        pid_n = tileid % NUM_TILES_N
        scale_extent = tl.cdiv(K, MX_PAIR_ELEMS) * MX_SCALE_PAIR_DIM
        m_end = tl.minimum(TILE_M, M - pid_m * TILE_M)
        n_end = tl.minimum(TILE_N, N - pid_n * TILE_N)
        if tileid < tilecnt:
            for mi in tl.range(0, m_end, BLOCK_SIZE_M):
                rows = pid_m * TILE_M + mi + tl.arange(0, BLOCK_SIZE_M)
                row_mask = (rows < M) & (rows < (pid_m + 1) * TILE_M)
                for ni in tl.range(0, n_end, BLOCK_SIZE_N):
                    first_n = pid_n * TILE_N + ni
                    lanes = tl.arange(0, BLOCK_SIZE_N)
                    cols = first_n + lanes
                    col_mask = (cols < N) & (cols < (pid_n + 1) * TILE_N)
                    accumulator = tl.full((BLOCK_SIZE_M, BLOCK_SIZE_N), 0, tl.float32)
                    for ki in tl.range(0, K, BLOCK_SIZE_K):
                        ks = ki + tl.arange(0, BLOCK_SIZE_K)
                        a = tl.load(a_ptr + rows[:, None] * K + ks[None, :],
                                    row_mask[:, None], other=0.0)
                        b = tl.load(
                            b_ptr + (first_n // MX_BLOCK_SIZE) * K * MX_BLOCK_SIZE
                            + ks[:, None] * MX_BLOCK_SIZE + lanes[None, :])
                        sk = ki // MX_BLOCK_SIZE + tl.arange(0, MX_SCALE_PAIR_DIM)
                        sa = tl.load(sa_ptr + rows[:, None] * scale_extent + sk[None, :],
                                     row_mask[:, None], other=0)
                        sb = tl.load(
                            sb_ptr + cols[:, None] * scale_extent + sk[None, :])
                        accumulator = tl.dot_scaled(
                            a, sa, "e4m3", b, sb, "e4m3", acc=accumulator)
                    tl.store(c_ptr + rows[:, None] * N + cols[None, :], accumulator,
                             row_mask[:, None] & col_mask[None, :])


@triton.jit
def matmul_mxfp8_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    WEIGHT_NK: tl.constexpr,
    WEIGHT_NZ: tl.constexpr,
    OUTPUT_BF16: tl.constexpr,
):
    tl.static_assert(BLOCK_SIZE_M % 16 == 0)
    tl.static_assert(BLOCK_SIZE_N % MX_BLOCK_SIZE == 0)
    tl.static_assert(BLOCK_SIZE_K % MX_PAIR_ELEMS == 0)
    tl.static_assert(WEIGHT_NZ != WEIGHT_NK,
                     "MXFP8 requires exactly one weight layout")
    tl.static_assert(OUTPUT_BF16 == WEIGHT_NK,
                     "MXFP8 NZ writes FP32 and contiguous NK writes BF16")

    if WEIGHT_NZ:
        matmul_mxfp8_nz(ios, args, tileid, tilecnt,
                        BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K)
    elif WEIGHT_NK:
        matmul_mxfp8_colmajor_compute(ios, args, tileid, tilecnt,
                                    BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
                                    OUTPUT_BF16)


@triton.jit
def matmul_mxfp8_colmajor_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    OUTPUT_BF16: tl.constexpr,
):
    """Compute one outer MN tile from contiguous [N,K] weight."""
    tl.static_assert(BLOCK_SIZE_K % 64 == 0,
                     "MXFP8 BLOCK_SIZE_K must be a multiple of 64")
    with al.scope(core_mode="cube"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        K = tl.load(arg_ptr + 2)
        TILE_M = tl.load(arg_ptr + 3)
        TILE_N = tl.load(arg_ptr + 4)
        NUM_TILES_N = tl.load(arg_ptr + 5)

        io_ptr = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        a_ptr = tl.load(io_ptr + 0).to(tl.pointer_type(tl.float8e4nv))
        weight_ptr = tl.load(io_ptr + 1).to(tl.pointer_type(tl.float8e4nv))

        a_scale_ptr = tl.load(io_ptr + 2).to(tl.pointer_type(tl.uint8))
        weight_scale_ptr = tl.load(io_ptr + 3).to(tl.pointer_type(tl.uint8))
        if OUTPUT_BF16:
            out_ptr = tl.load(io_ptr + 4).to(tl.pointer_type(tl.bfloat16))
        else:
            out_ptr = tl.load(io_ptr + 4).to(tl.pointer_type(tl.float32))

        SCALE_GROUP_SIZE: tl.constexpr = 32
        SCALE_BLOCK_K: tl.constexpr = BLOCK_SIZE_K // SCALE_GROUP_SIZE

        scale_k_groups = (K + SCALE_GROUP_SIZE - 1) // SCALE_GROUP_SIZE
        scale_k_extent = ((scale_k_groups + 1) // 2) * 2

        pid_m = tileid // NUM_TILES_N
        pid_n = tileid % NUM_TILES_N
        for m_inner in tl.range(0, TILE_M, BLOCK_SIZE_M):
            offs_m = pid_m * TILE_M + m_inner + tl.arange(0, BLOCK_SIZE_M)
            m_mask = (offs_m < M) & (offs_m < (pid_m + 1) * TILE_M)
            for n_inner in tl.range(0, TILE_N, BLOCK_SIZE_N):
                offs_n = pid_n * TILE_N + n_inner + tl.arange(0, BLOCK_SIZE_N)
                n_mask = (offs_n < N) & (offs_n < (pid_n + 1) * TILE_N)

                accumulator = tl.zeros(
                    (BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                for k in tl.range(0, K, BLOCK_SIZE_K):
                    offs_k = k + tl.arange(0, BLOCK_SIZE_K)
                    k_mask = offs_k < K
                    scale_k = (
                        k // SCALE_GROUP_SIZE
                        + tl.arange(0, SCALE_BLOCK_K))
                    scale_k_mask = scale_k < scale_k_groups
                    a = tl.load(
                        a_ptr + offs_m[:, None] * K + offs_k[None, :],
                        mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                    a_scale = tl.load(
                        a_scale_ptr + offs_m[:, None] * scale_k_extent
                        + scale_k[None, :],
                        mask=m_mask[:, None] & scale_k_mask[None, :],
                        other=127)
                    weight = tl.load(
                        weight_ptr + offs_n[:, None] * K
                        + offs_k[None, :],
                        mask=n_mask[:, None] & k_mask[None, :],
                        other=0.0)
                    b = weight.T
                    b_scale = tl.load(
                        weight_scale_ptr + offs_n[:, None] * scale_k_extent
                        + scale_k[None, :],
                        mask=n_mask[:, None] & scale_k_mask[None, :],
                        other=127)

                    accumulator = tl.dot_scaled(
                        a, a_scale, "e4m3", b, b_scale, "e4m3",
                        acc=accumulator, out_dtype=tl.float32)

                out_offsets = offs_m[:, None] * N + offs_n[None, :]
                result = accumulator.to(tl.bfloat16) if OUTPUT_BF16 else accumulator
                tl.store(out_ptr + out_offsets, result,
                         mask=m_mask[:, None] & n_mask[None, :])
