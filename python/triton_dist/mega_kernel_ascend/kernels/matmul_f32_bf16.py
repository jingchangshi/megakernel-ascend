# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Ascend Cube matmul for FP32 inputs with BF16 output."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def matmul_f32_bf16_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Compute ``A[M,K] @ B[K,N]`` with FP32 inputs and BF16 output."""
    with al.scope(core_mode="cube"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        K = tl.load(arg_ptr + 2)
        TILE_M = tl.load(arg_ptr + 3)
        TILE_N = tl.load(arg_ptr + 4)
        NUM_TILES_N = tl.load(arg_ptr + 5)

        a_ptr = tl.load(
            ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        ).to(tl.pointer_type(tl.float32))
        b_ptr = tl.load(
            (ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))
        ).to(tl.pointer_type(tl.float32))
        out_ptr = tl.load(
            (ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))
        ).to(tl.pointer_type(tl.bfloat16))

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
                    a = tl.load(
                        a_ptr + offs_m[:, None] * K + offs_k[None, :],
                        mask=m_mask[:, None] & k_mask[None, :],
                        other=0.0,
                    )
                    b = tl.load(
                        b_ptr + offs_k[:, None] * N + offs_n[None, :],
                        mask=k_mask[:, None] & n_mask[None, :],
                        other=0.0,
                    )
                    accumulator += tl.dot(a, b, out_dtype=tl.float32)
                out_offsets = offs_m[:, None] * N + offs_n[None, :]
                tl.store(
                    out_ptr + out_offsets,
                    accumulator.to(tl.bfloat16),
                    mask=m_mask[:, None] & n_mask[None, :],
                )
