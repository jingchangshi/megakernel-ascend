# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""MXFP8 matrix multiplication computes for the Ascend megakernel."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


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
    """Compute one outer MN tile from a contiguous KN or NK weight."""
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
        # Scale tensors carry raw E8M0 bytes.  Use uint8 pointers so values
        # above 127 keep their bit pattern regardless of public dtype.
        a_scale_ptr = tl.load(io_ptr + 2).to(tl.pointer_type(tl.uint8))
        weight_scale_ptr = tl.load(io_ptr + 3).to(tl.pointer_type(tl.uint8))
        if OUTPUT_BF16:
            out_ptr = tl.load(io_ptr + 4).to(tl.pointer_type(tl.bfloat16))
        else:
            out_ptr = tl.load(io_ptr + 4).to(tl.pointer_type(tl.float32))

        SCALE_GROUP_SIZE: tl.constexpr = 32
        SCALE_BLOCK_K: tl.constexpr = BLOCK_SIZE_K // SCALE_GROUP_SIZE
        # MXFP8 has one E8M0 value for each (possibly partial) group of 32
        # logical K elements.  The physical scale row is padded to an even
        # number of groups for the Cube dotscale path.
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
                    if WEIGHT_NZ:
                        n_block = offs_n // 32
                        n_lane = offs_n % 32
                        k_block = offs_k // 16
                        k_lane = offs_k % 16
                        nz_stride_k = 16 * 32
                        nz_stride_n = (K // 16) * nz_stride_k
                        weight_offsets = (
                            n_block[None, :] * nz_stride_n
                            + k_block[:, None] * nz_stride_k
                            + k_lane[:, None] * 32
                            + n_lane[None, :]
                        )
                        weight = tl.load(
                            weight_ptr + weight_offsets,
                            mask=n_mask[None, :] & k_mask[:, None],
                            other=0.0)
                        b = weight
                    elif WEIGHT_NK:
                        weight = tl.load(
                            weight_ptr + offs_n[:, None] * K
                            + offs_k[None, :],
                            mask=n_mask[:, None] & k_mask[None, :],
                            other=0.0)
                        b = weight.T
                    else:
                        b = tl.load(
                            weight_ptr + offs_k[:, None] * N
                            + offs_n[None, :],
                            mask=k_mask[:, None] & n_mask[None, :],
                            other=0.0)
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
