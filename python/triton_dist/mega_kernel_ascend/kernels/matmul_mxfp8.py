# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Cube-only NZ matmul and contiguous-NK matmul."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton.extension.buffer.language as bl

MX_BLOCK_SIZE = tl.constexpr(32)
MX_PAIR_ELEMS = tl.constexpr(64)


@triton.jit
def _colmajor_tile_coord(tileid, M, N, TILE_M, TILE_N):
    """Use the native three-column/row serpentine block traversal."""
    rows = tl.cdiv(M, TILE_M)
    cols = tl.cdiv(N, TILE_N)
    if M > N:
        group = tileid // (3 * cols)
        local = tileid % (3 * cols)
        height = tl.minimum(3, rows - 3 * group)
        mi = 3 * group + local % height
        ni = local // height
        ni = tl.where(group % 2 != 0, cols - ni - 1, ni)
    else:
        group = tileid // (3 * rows)
        local = tileid % (3 * rows)
        width = tl.minimum(3, cols - 3 * group)
        mi = local // width
        ni = 3 * group + local % width
        mi = tl.where(group % 2 != 0, rows - mi - 1, mi)
    return mi, ni


@triton.jit
def matmul_mxfp8_nz_two_level(
    ios, args, tileid, tilecnt,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    L1_BLOCK_SIZE_K: tl.constexpr,
):
    """Keep one wide K window resident in L1 for several L0 dots.

    Each physical slab has row-major [K,32] offsets.  A wide GM-to-L1 load is
    split into static ``BLOCK_SIZE_K`` L1 subviews, preserving the physical NZ
    layout without a Vector/UB conversion.
    """
    with al.scope(core_mode="cube"):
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
        scale_extent = tl.cdiv(K, MX_BLOCK_SIZE)
        SCALE_BLOCK_K: tl.constexpr = BLOCK_SIZE_K // MX_BLOCK_SIZE
        m_end = tl.minimum(TILE_M, M - pid_m * TILE_M)
        n_end = tl.minimum(TILE_N, N - pid_n * TILE_N)
        if tileid < tilecnt:
            for mi in tl.range(0, m_end, BLOCK_SIZE_M):
                rows = pid_m * TILE_M + mi + tl.arange(0, BLOCK_SIZE_M)
                row_mask = (rows < M) & (rows < (pid_m + 1) * TILE_M)
                for ni in tl.range(0, n_end, BLOCK_SIZE_N):
                    first_n = pid_n * TILE_N + ni
                    lanes = tl.arange(0, MX_BLOCK_SIZE)
                    cols0 = first_n + lanes
                    cols1 = first_n + MX_BLOCK_SIZE + lanes
                    tile_limit = (pid_n + 1) * TILE_N
                    col_mask0 = (cols0 < N) & (cols0 < tile_limit)
                    col_mask1 = (cols1 < N) & (cols1 < tile_limit)
                    acc0 = tl.full((BLOCK_SIZE_M, MX_BLOCK_SIZE), 0, tl.float32)
                    acc1 = tl.full((BLOCK_SIZE_M, MX_BLOCK_SIZE), 0, tl.float32)
                    for l1_k in tl.range(0, K, L1_BLOCK_SIZE_K):
                        ks = l1_k + tl.arange(0, L1_BLOCK_SIZE_K)
                        k_mask = ks < K
                        a = tl.load(a_ptr + rows[:, None] * K + ks[None, :],
                                    row_mask[:, None] & k_mask[None, :], other=0.0)
                        slab_base = first_n // MX_BLOCK_SIZE
                        b0 = tl.load(
                            b_ptr + (slab_base + 0) * K * MX_BLOCK_SIZE
                            + ks[:, None] * MX_BLOCK_SIZE + lanes[None, :],
                            mask=k_mask[:, None] & col_mask0[None, :], other=0.0)
                        b1 = tl.load(
                            b_ptr + (slab_base + 1) * K * MX_BLOCK_SIZE
                            + ks[:, None] * MX_BLOCK_SIZE + lanes[None, :],
                            mask=k_mask[:, None] & col_mask1[None, :], other=0.0)
                        a_l1 = bl.to_buffer(a, al.ascend_address_space.L1)
                        b0_l1 = bl.to_buffer(b0, al.ascend_address_space.L1)
                        b1_l1 = bl.to_buffer(b1, al.ascend_address_space.L1)
                        for l0_k in tl.static_range(
                                0, L1_BLOCK_SIZE_K, BLOCK_SIZE_K):
                            scale_k = l0_k // MX_BLOCK_SIZE
                            a_l0 = bl.subview(
                                a_l1, [0, l0_k],
                                [BLOCK_SIZE_M, BLOCK_SIZE_K], [1, 1])
                            b0_l0 = bl.subview(
                                b0_l1, [l0_k, 0],
                                [BLOCK_SIZE_K, MX_BLOCK_SIZE], [1, 1])
                            b1_l0 = bl.subview(
                                b1_l1, [l0_k, 0],
                                [BLOCK_SIZE_K, MX_BLOCK_SIZE], [1, 1])
                            sk = (l1_k // MX_BLOCK_SIZE + scale_k
                                  + tl.arange(0, SCALE_BLOCK_K))
                            scale_mask = sk < scale_extent
                            sa_l0 = tl.load(
                                sa_ptr + rows[:, None] * scale_extent
                                + sk[None, :],
                                row_mask[:, None] & scale_mask[None, :],
                                other=127)
                            sb0_l0 = tl.load(
                                sb_ptr + cols0[:, None] * scale_extent
                                + sk[None, :],
                                mask=col_mask0[:, None]
                                & scale_mask[None, :], other=127)
                            sb1_l0 = tl.load(
                                sb_ptr + cols1[:, None] * scale_extent
                                + sk[None, :],
                                mask=col_mask1[:, None]
                                & scale_mask[None, :], other=127)
                            acc0 = tl.dot_scaled(
                                bl.to_tensor(a_l0), sa_l0, "e4m3",
                                bl.to_tensor(b0_l0), sb0_l0, "e4m3",
                                acc=acc0)
                            acc1 = tl.dot_scaled(
                                bl.to_tensor(a_l0), sa_l0, "e4m3",
                                bl.to_tensor(b1_l0), sb1_l0, "e4m3",
                                acc=acc1)
                    tl.store(c_ptr + rows[:, None] * N + cols0[None, :], acc0,
                             row_mask[:, None] & col_mask0[None, :])
                    tl.store(c_ptr + rows[:, None] * N + cols1[None, :], acc1,
                             row_mask[:, None] & col_mask1[None, :])


@triton.jit
def matmul_mxfp8_nz_single_level(
    ios, args, tileid, tilecnt,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Original narrow-K path for non-L1-aligned shapes."""
    with al.scope(core_mode="cube"):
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
        scale_extent = tl.cdiv(K, MX_BLOCK_SIZE)
        SCALE_BLOCK_K: tl.constexpr = BLOCK_SIZE_K // MX_BLOCK_SIZE
        m_end = tl.minimum(TILE_M, M - pid_m * TILE_M)
        n_end = tl.minimum(TILE_N, N - pid_n * TILE_N)
        if tileid < tilecnt:
            for mi in tl.range(0, m_end, BLOCK_SIZE_M):
                rows = pid_m * TILE_M + mi + tl.arange(0, BLOCK_SIZE_M)
                row_mask = (rows < M) & (rows < (pid_m + 1) * TILE_M)
                for ni in tl.range(0, n_end, BLOCK_SIZE_N):
                    first_n = pid_n * TILE_N + ni
                    lanes = tl.arange(0, MX_BLOCK_SIZE)
                    cols0 = first_n + lanes
                    cols1 = first_n + MX_BLOCK_SIZE + lanes
                    cols2 = first_n + 2 * MX_BLOCK_SIZE + lanes
                    cols3 = first_n + 3 * MX_BLOCK_SIZE + lanes
                    tile_limit = (pid_n + 1) * TILE_N
                    masks = (
                        (cols0 < N) & (cols0 < tile_limit),
                        (cols1 < N) & (cols1 < tile_limit),
                        (cols2 < N) & (cols2 < tile_limit),
                        (cols3 < N) & (cols3 < tile_limit),
                    )
                    acc0 = tl.full((BLOCK_SIZE_M, MX_BLOCK_SIZE), 0, tl.float32)
                    acc1 = tl.full((BLOCK_SIZE_M, MX_BLOCK_SIZE), 0, tl.float32)
                    acc2 = tl.full((BLOCK_SIZE_M, MX_BLOCK_SIZE), 0, tl.float32)
                    acc3 = tl.full((BLOCK_SIZE_M, MX_BLOCK_SIZE), 0, tl.float32)
                    for ki in tl.range(0, K, BLOCK_SIZE_K):
                        ks = ki + tl.arange(0, BLOCK_SIZE_K)
                        k_mask = ks < K
                        a = tl.load(
                            a_ptr + rows[:, None] * K + ks[None, :],
                            row_mask[:, None] & k_mask[None, :], other=0.0)
                        slab = first_n // MX_BLOCK_SIZE
                        b0 = tl.load(b_ptr + (slab + 0) * K * MX_BLOCK_SIZE
                                     + ks[:, None] * MX_BLOCK_SIZE + lanes[None, :],
                                     k_mask[:, None] & masks[0][None, :], other=0.0)
                        b1 = tl.load(b_ptr + (slab + 1) * K * MX_BLOCK_SIZE
                                     + ks[:, None] * MX_BLOCK_SIZE + lanes[None, :],
                                     k_mask[:, None] & masks[1][None, :], other=0.0)
                        b2 = tl.load(b_ptr + (slab + 2) * K * MX_BLOCK_SIZE
                                     + ks[:, None] * MX_BLOCK_SIZE + lanes[None, :],
                                     k_mask[:, None] & masks[2][None, :], other=0.0)
                        b3 = tl.load(b_ptr + (slab + 3) * K * MX_BLOCK_SIZE
                                     + ks[:, None] * MX_BLOCK_SIZE + lanes[None, :],
                                     k_mask[:, None] & masks[3][None, :], other=0.0)
                        sk = ki // MX_BLOCK_SIZE + tl.arange(0, SCALE_BLOCK_K)
                        scale_mask = sk < scale_extent
                        sa = tl.load(sa_ptr + rows[:, None] * scale_extent + sk[None, :],
                                     row_mask[:, None] & scale_mask[None, :], other=127)
                        sb0 = tl.load(sb_ptr + cols0[:, None] * scale_extent + sk[None, :],
                                      masks[0][:, None] & scale_mask[None, :], other=127)
                        sb1 = tl.load(sb_ptr + cols1[:, None] * scale_extent + sk[None, :],
                                      masks[1][:, None] & scale_mask[None, :], other=127)
                        sb2 = tl.load(sb_ptr + cols2[:, None] * scale_extent + sk[None, :],
                                      masks[2][:, None] & scale_mask[None, :], other=127)
                        sb3 = tl.load(sb_ptr + cols3[:, None] * scale_extent + sk[None, :],
                                      masks[3][:, None] & scale_mask[None, :], other=127)
                        acc0 = tl.dot_scaled(a, sa, "e4m3", b0, sb0, "e4m3", acc=acc0)
                        acc1 = tl.dot_scaled(a, sa, "e4m3", b1, sb1, "e4m3", acc=acc1)
                        acc2 = tl.dot_scaled(a, sa, "e4m3", b2, sb2, "e4m3", acc=acc2)
                        acc3 = tl.dot_scaled(a, sa, "e4m3", b3, sb3, "e4m3", acc=acc3)
                    tl.store(c_ptr + rows[:, None] * N + cols0[None, :], acc0,
                             row_mask[:, None] & masks[0][None, :])
                    tl.store(c_ptr + rows[:, None] * N + cols1[None, :], acc1,
                             row_mask[:, None] & masks[1][None, :])
                    tl.store(c_ptr + rows[:, None] * N + cols2[None, :], acc2,
                             row_mask[:, None] & masks[2][None, :])
                    tl.store(c_ptr + rows[:, None] * N + cols3[None, :], acc3,
                             row_mask[:, None] & masks[3][None, :])


@triton.jit
def matmul_mxfp8_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    L1_BLOCK_SIZE_K: tl.constexpr,
    USE_TWO_LEVEL_K: tl.constexpr,
    WEIGHT_NK: tl.constexpr,
    WEIGHT_NZ: tl.constexpr,
    OUTPUT_BF16: tl.constexpr,
):
    tl.static_assert(BLOCK_SIZE_M % 16 == 0)
    tl.static_assert(BLOCK_SIZE_N % MX_BLOCK_SIZE == 0)
    tl.static_assert(BLOCK_SIZE_K % MX_PAIR_ELEMS == 0)
    tl.static_assert(L1_BLOCK_SIZE_K % BLOCK_SIZE_K == 0)
    tl.static_assert(USE_TWO_LEVEL_K == 0 or USE_TWO_LEVEL_K == 1)
    tl.static_assert(WEIGHT_NZ != WEIGHT_NK,
                     "MXFP8 requires exactly one weight layout")
    tl.static_assert(OUTPUT_BF16 == WEIGHT_NK,
                     "MXFP8 NZ writes FP32 and contiguous NK writes BF16")

    if WEIGHT_NZ:
        if USE_TWO_LEVEL_K:
            matmul_mxfp8_nz_two_level(
                ios, args, tileid, tilecnt,
                BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
                L1_BLOCK_SIZE_K)
        else:
            matmul_mxfp8_nz_single_level(
                ios, args, tileid, tilecnt,
                BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K)
    elif WEIGHT_NK:
        matmul_mxfp8_colmajor_compute(ios, args, tileid, tilecnt,
                                    BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
                                    L1_BLOCK_SIZE_K, USE_TWO_LEVEL_K,
                                    OUTPUT_BF16)


@triton.jit
def matmul_mxfp8_colmajor_two_level(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    L1_BLOCK_SIZE_K: tl.constexpr,
    OUTPUT_BF16: tl.constexpr,
):
    """Compute one outer MN tile from contiguous [N,K] weight."""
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
        L1_SCALE_BLOCK_K: tl.constexpr = L1_BLOCK_SIZE_K // SCALE_GROUP_SIZE
        SCALE_BLOCK_K: tl.constexpr = BLOCK_SIZE_K // SCALE_GROUP_SIZE

        scale_k_groups = (K + SCALE_GROUP_SIZE - 1) // SCALE_GROUP_SIZE
        scale_k_extent = ((scale_k_groups + 1) // 2) * 2

        pid_m, pid_n = _colmajor_tile_coord(tileid, M, N, TILE_M, TILE_N)
        for m_inner in tl.range(0, TILE_M, BLOCK_SIZE_M):
            offs_m = pid_m * TILE_M + m_inner + tl.arange(0, BLOCK_SIZE_M)
            m_mask = (offs_m < M) & (offs_m < (pid_m + 1) * TILE_M)
            for n_inner in tl.range(0, TILE_N, BLOCK_SIZE_N):
                offs_n = pid_n * TILE_N + n_inner + tl.arange(0, BLOCK_SIZE_N)
                n_mask = (offs_n < N) & (offs_n < (pid_n + 1) * TILE_N)

                accumulator = tl.zeros(
                    (BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                for k in tl.range(0, K, L1_BLOCK_SIZE_K):
                    offs_k = k + tl.arange(0, L1_BLOCK_SIZE_K)
                    k_mask = offs_k < K
                    scale_k = (
                        k // SCALE_GROUP_SIZE
                        + tl.arange(0, L1_SCALE_BLOCK_K))
                    scale_k_mask = scale_k < scale_k_groups
                    a = tl.load(
                        a_ptr + offs_m[:, None] * K + offs_k[None, :],
                        mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                    a_scale = tl.load(
                        a_scale_ptr + offs_m[:, None] * scale_k_extent
                        + scale_k[None, :],
                        mask=m_mask[:, None] & scale_k_mask[None, :],
                        other=127)
                    # The physical weight is [N, K], while dot_scaled wants
                    # its RHS in [K, N] order. Describe that transB view to
                    # the loader directly so it does not infer a permuted
                    # GM load and insert the implicit-transpose path.
                    b_ptr = tl.make_block_ptr(
                        base=weight_ptr,
                        shape=(K, N),
                        strides=(1, K),
                        offsets=(k, pid_n * TILE_N + n_inner),
                        block_shape=(L1_BLOCK_SIZE_K, BLOCK_SIZE_N),
                        order=(0, 1),
                    )
                    b = tl.load(
                        b_ptr,
                        boundary_check=(0, 1),
                        padding_option="zero")
                    b_scale = tl.load(
                        weight_scale_ptr + offs_n[:, None] * scale_k_extent
                        + scale_k[None, :],
                        mask=n_mask[:, None] & scale_k_mask[None, :],
                        other=127)

                    a_l1 = bl.to_buffer(a, al.ascend_address_space.L1)
                    b_l1 = bl.to_buffer(b, al.ascend_address_space.L1)
                    a_scale_l1 = bl.to_buffer(
                        a_scale, al.ascend_address_space.L1)
                    b_scale_l1 = bl.to_buffer(
                        b_scale, al.ascend_address_space.L1)
                    for l0_k in tl.static_range(
                            0, L1_BLOCK_SIZE_K, BLOCK_SIZE_K):
                        scale_k0 = l0_k // SCALE_GROUP_SIZE
                        a_l0 = bl.subview(
                            a_l1, [0, l0_k],
                            [BLOCK_SIZE_M, BLOCK_SIZE_K], [1, 1])
                        b_l0 = bl.subview(
                            b_l1, [l0_k, 0],
                            [BLOCK_SIZE_K, BLOCK_SIZE_N], [1, 1])
                        a_scale_l0 = bl.subview(
                            a_scale_l1, [0, scale_k0],
                            [BLOCK_SIZE_M, SCALE_BLOCK_K], [1, 1])
                        b_scale_l0 = bl.subview(
                            b_scale_l1, [0, scale_k0],
                            [BLOCK_SIZE_N, SCALE_BLOCK_K], [1, 1])
                        accumulator = tl.dot_scaled(
                            bl.to_tensor(a_l0), bl.to_tensor(a_scale_l0), "e4m3",
                            bl.to_tensor(b_l0), bl.to_tensor(b_scale_l0), "e4m3",
                            acc=accumulator, out_dtype=tl.float32)

                out_offsets = offs_m[:, None] * N + offs_n[None, :]
                result = accumulator.to(tl.bfloat16) if OUTPUT_BF16 else accumulator
                tl.store(out_ptr + out_offsets, result,
                         mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def matmul_mxfp8_colmajor_single_level(
    ios, args, tileid, tilecnt,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr, OUTPUT_BF16: tl.constexpr,
):
    """Original narrow-K colmajor path for non-L1-aligned shapes."""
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
        pid_m, pid_n = _colmajor_tile_coord(tileid, M, N, TILE_M, TILE_N)
        active_m = tl.minimum(TILE_M, M - pid_m * TILE_M)
        active_n = tl.minimum(TILE_N, N - pid_n * TILE_N)
        for m_inner in tl.range(0, active_m, BLOCK_SIZE_M):
            offs_m = pid_m * TILE_M + m_inner + tl.arange(0, BLOCK_SIZE_M)
            m_mask = (offs_m < M) & (offs_m < (pid_m + 1) * TILE_M)
            for n_inner in tl.range(0, active_n, BLOCK_SIZE_N):
                offs_n = pid_n * TILE_N + n_inner + tl.arange(0, BLOCK_SIZE_N)
                n_mask = (offs_n < N) & (offs_n < (pid_n + 1) * TILE_N)
                accumulator = tl.zeros(
                    (BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                for k in tl.range(0, K, BLOCK_SIZE_K):
                    offs_k = k + tl.arange(0, BLOCK_SIZE_K)
                    k_mask = offs_k < K
                    scale_k = (k // SCALE_GROUP_SIZE
                               + tl.arange(0, SCALE_BLOCK_K))
                    scale_k_mask = scale_k < scale_k_groups
                    a = tl.load(
                        a_ptr + offs_m[:, None] * K + offs_k[None, :],
                        mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                    a_scale = tl.load(
                        a_scale_ptr + offs_m[:, None] * scale_k_extent
                        + scale_k[None, :],
                        mask=m_mask[:, None] & scale_k_mask[None, :], other=127)
                    b_ptr = tl.make_block_ptr(
                        base=weight_ptr, shape=(K, N), strides=(1, K),
                        offsets=(k, pid_n * TILE_N + n_inner),
                        block_shape=(BLOCK_SIZE_K, BLOCK_SIZE_N), order=(0, 1))
                    b = tl.load(
                        b_ptr, boundary_check=(0, 1), padding_option="zero")
                    b_scale = tl.load(
                        weight_scale_ptr + offs_n[:, None] * scale_k_extent
                        + scale_k[None, :],
                        mask=n_mask[:, None] & scale_k_mask[None, :], other=127)
                    accumulator = tl.dot_scaled(
                        a, a_scale, "e4m3", b, b_scale, "e4m3",
                        acc=accumulator, out_dtype=tl.float32)
                out_offsets = offs_m[:, None] * N + offs_n[None, :]
                result = accumulator.to(tl.bfloat16) if OUTPUT_BF16 else accumulator
                tl.store(out_ptr + out_offsets, result,
                         mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _colmajor_mxfp8_grouped_n(
    ios, args, tileid, tilecnt,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr, OUTPUT_BF16: tl.constexpr,
    N_ACCUMULATORS: tl.constexpr,
):
    """Share each A/AScale transfer across adjacent inner N accumulators."""
    with al.scope(core_mode="cube"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        K = tl.load(arg_ptr + 2)
        TILE_M = tl.load(arg_ptr + 3)
        TILE_N = tl.load(arg_ptr + 4)
        io_ptr = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        a_ptr = tl.load(io_ptr + 0).to(tl.pointer_type(tl.float8e4nv))
        weight_ptr = tl.load(io_ptr + 1).to(tl.pointer_type(tl.float8e4nv))
        a_scale_ptr = tl.load(io_ptr + 2).to(tl.pointer_type(tl.uint8))
        weight_scale_ptr = tl.load(io_ptr + 3).to(tl.pointer_type(tl.uint8))
        if OUTPUT_BF16:
            out_ptr = tl.load(io_ptr + 4).to(tl.pointer_type(tl.bfloat16))
        else:
            out_ptr = tl.load(io_ptr + 4).to(tl.pointer_type(tl.float32))
        SCALE_BLOCK_K: tl.constexpr = BLOCK_SIZE_K // 32
        scale_groups = tl.cdiv(K, 32)
        scale_extent = tl.cdiv(scale_groups, 2) * 2
        pid_m, pid_n = _colmajor_tile_coord(tileid, M, N, TILE_M, TILE_N)
        active_m = tl.minimum(TILE_M, M - pid_m * TILE_M)
        active_n = tl.minimum(TILE_N, N - pid_n * TILE_N)
        for m_inner in tl.range(0, active_m, BLOCK_SIZE_M):
            offs_m = pid_m * TILE_M + m_inner + tl.arange(0, BLOCK_SIZE_M)
            m_mask = (offs_m < M) & (offs_m < (pid_m + 1) * TILE_M)
            for n_inner in tl.range(0, active_n, N_ACCUMULATORS * BLOCK_SIZE_N):
                acc0 = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                acc1 = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                acc2 = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                acc3 = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                for k in tl.range(0, K, BLOCK_SIZE_K):
                    offs_k = k + tl.arange(0, BLOCK_SIZE_K)
                    scales_k = k // 32 + tl.arange(0, SCALE_BLOCK_K)
                    a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :],
                                mask=m_mask[:, None] & (offs_k[None, :] < K), other=0.0)
                    a_scale = tl.load(a_scale_ptr + offs_m[:, None] * scale_extent + scales_k[None, :],
                                      mask=m_mask[:, None] & (scales_k[None, :] < scale_groups), other=127)
                    for group in tl.static_range(N_ACCUMULATORS):
                        col = pid_n * TILE_N + n_inner + group * BLOCK_SIZE_N
                        offs_n = col + tl.arange(0, BLOCK_SIZE_N)
                        b_ptr = tl.make_block_ptr(
                            base=weight_ptr, shape=(K, N), strides=(1, K),
                            offsets=(k, col), block_shape=(BLOCK_SIZE_K, BLOCK_SIZE_N), order=(0, 1))
                        b = tl.load(b_ptr, boundary_check=(0, 1), padding_option="zero")
                        b_scale = tl.load(weight_scale_ptr + offs_n[:, None] * scale_extent + scales_k[None, :],
                                          mask=(offs_n[:, None] < N) & (scales_k[None, :] < scale_groups), other=127)
                        if group == 0:
                            acc0 = tl.dot_scaled(a, a_scale, "e4m3", b, b_scale, "e4m3", acc=acc0, out_dtype=tl.float32)
                        elif group == 1:
                            acc1 = tl.dot_scaled(a, a_scale, "e4m3", b, b_scale, "e4m3", acc=acc1, out_dtype=tl.float32)
                        elif group == 2:
                            acc2 = tl.dot_scaled(a, a_scale, "e4m3", b, b_scale, "e4m3", acc=acc2, out_dtype=tl.float32)
                        else:
                            acc3 = tl.dot_scaled(a, a_scale, "e4m3", b, b_scale, "e4m3", acc=acc3, out_dtype=tl.float32)
                for group in tl.static_range(N_ACCUMULATORS):
                    offs_n = pid_n * TILE_N + n_inner + group * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
                    n_mask = (offs_n < N) & (offs_n < (pid_n + 1) * TILE_N)
                    if group == 0:
                        result = acc0
                    elif group == 1:
                        result = acc1
                    elif group == 2:
                        result = acc2
                    else:
                        result = acc3
                    if OUTPUT_BF16:
                        result = result.to(tl.bfloat16)
                    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result,
                             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def matmul_mxfp8_colmajor_compute(
    ios, args, tileid, tilecnt,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr, L1_BLOCK_SIZE_K: tl.constexpr,
    USE_TWO_LEVEL_K: tl.constexpr, OUTPUT_BF16: tl.constexpr,
):
    """Compile-time dispatch between aligned two-level and tail-safe paths."""
    if USE_TWO_LEVEL_K:
        matmul_mxfp8_colmajor_two_level(
            ios, args, tileid, tilecnt,
            BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
            L1_BLOCK_SIZE_K, OUTPUT_BF16)
    else:
        with al.scope(core_mode="cube"):
            arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
            tile_n = tl.load(arg_ptr + 4)
            if tile_n == 3 * BLOCK_SIZE_N:
                _colmajor_mxfp8_grouped_n(
                    ios, args, tileid, tilecnt, BLOCK_SIZE_M, BLOCK_SIZE_N,
                    BLOCK_SIZE_K, OUTPUT_BF16, 3)
            elif tile_n == 4 * BLOCK_SIZE_N:
                _colmajor_mxfp8_grouped_n(
                    ios, args, tileid, tilecnt, BLOCK_SIZE_M, BLOCK_SIZE_N,
                    BLOCK_SIZE_K, OUTPUT_BF16, 4)
            else:
                matmul_mxfp8_colmajor_single_level(
                    ios, args, tileid, tilecnt,
                    BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, OUTPUT_BF16)
