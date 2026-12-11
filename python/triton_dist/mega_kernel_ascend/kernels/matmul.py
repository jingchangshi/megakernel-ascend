# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named matmul compute for blade megakernel (one Graph node -> one op_id branch).
# Constexpr params are filled in by the matching ``codegen_<op>`` in
# ``models_blade/tasks/linear.py``; keep the two in sync.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def matmul_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Runtime-shaped outer tile with constexpr inner L0 blocks."""
    with al.scope(core_mode="cube"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        K = tl.load(arg_ptr + 2)
        TILE_M = tl.load(arg_ptr + 3)
        TILE_N = tl.load(arg_ptr + 4)
        NUM_TILES_N = tl.load(arg_ptr + 5)
        a_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        b_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        out_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))

        pid_m = tileid // NUM_TILES_N
        pid_n = tileid % NUM_TILES_N
        for m_inner in tl.range(0, TILE_M, BLOCK_SIZE_M):
            offs_m = pid_m * TILE_M + m_inner + tl.arange(0, BLOCK_SIZE_M)
            m_mask = (offs_m < M) & (offs_m < (pid_m + 1) * TILE_M)
            for n_inner in tl.range(0, TILE_N, BLOCK_SIZE_N):
                offs_n = pid_n * TILE_N + n_inner + tl.arange(0, BLOCK_SIZE_N)
                n_mask = (offs_n < N) & (offs_n < (pid_n + 1) * TILE_N)
                accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                for k in tl.range(0, K, BLOCK_SIZE_K):
                    offs_k = k + tl.arange(0, BLOCK_SIZE_K)
                    k_mask = offs_k < K
                    a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :],
                                mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                    b = tl.load(b_ptr + offs_k[:, None] * N + offs_n[None, :],
                                mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                    accumulator += tl.dot(a, b)
                tl.extra.cann.extension.compile_hint(accumulator, "matmul_at_least_once")
                out_offsets = offs_m[:, None] * N + offs_n[None, :]
                tl.store(out_ptr + out_offsets, accumulator.to(tl.bfloat16),
                        mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def matmul_colmajor_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """One tile of A[M,K] @ W[N,K].T with column-major weights."""
    with al.scope(core_mode="cube"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        K = tl.load(arg_ptr + 2)
        TILE_M = tl.load(arg_ptr + 3)
        TILE_N = tl.load(arg_ptr + 4)
        NUM_TILES_N = tl.load(arg_ptr + 5)
        a_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        weight_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        out_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))

        pid_m = tileid // NUM_TILES_N
        pid_n = tileid % NUM_TILES_N
        active_m = tl.minimum(TILE_M, M - pid_m * TILE_M)
        active_n = tl.minimum(TILE_N, N - pid_n * TILE_N)
        for m_inner in tl.range(0, active_m, BLOCK_SIZE_M):
            offs_m = pid_m * TILE_M + m_inner + tl.arange(0, BLOCK_SIZE_M)
            m_mask = (offs_m < M) & (offs_m < (pid_m + 1) * TILE_M)
            for n_inner in tl.range(0, active_n, BLOCK_SIZE_N):
                offs_n = pid_n * TILE_N + n_inner + tl.arange(0, BLOCK_SIZE_N)
                n_mask = (offs_n < N) & (offs_n < (pid_n + 1) * TILE_N)
                accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                for k in tl.range(0, K, BLOCK_SIZE_K):
                    offs_k = k + tl.arange(0, BLOCK_SIZE_K)
                    k_mask = offs_k < K
                    a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :],
                                mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                    weight = tl.load(weight_ptr + offs_n[:, None] * K + offs_k[None, :],
                                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
                    accumulator = tl.dot(a, weight.T, acc=accumulator)
                tl.extra.cann.extension.compile_hint(accumulator, "matmul_at_least_once")
                out_offsets = offs_m[:, None] * N + offs_n[None, :]
                tl.store(out_ptr + out_offsets, accumulator.to(tl.bfloat16),
                        mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def matmul_transpose_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    M_SIZE: tl.constexpr, N_SIZE: tl.constexpr, K_SIZE: tl.constexpr, BATCH_SIZE: tl.constexpr,
):
    """Batched matmul whose batch axis is interleaved between row and column.

    A is [M, BATCH, K] and C is [M, BATCH, N], so stepping one row crosses
    every batch; B keeps the plain [BATCH, K, N] layout. That is the Ascend C
    kernel's ``transA/transC`` trick: the per-head matrices are addressed
    through strides, so nothing is transposed in memory.

    Workers traverse batch/M/N blocks in grid strides with the Catlass
    three-block swizzle. Adjacent row panels share one accumulator tile.
    """
    with al.scope(core_mode="cube"):
        M: tl.constexpr = M_SIZE
        N: tl.constexpr = N_SIZE
        K: tl.constexpr = K_SIZE
        BATCH: tl.constexpr = BATCH_SIZE
        a_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        b_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        out_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))

        mr = tl.cdiv(M, BLOCK_SIZE_M)
        nc = tl.cdiv(N, BLOCK_SIZE_N)
        per_batch = mr * nc
        for job in range(tileid.to(tl.int32), BATCH * per_batch, tilecnt.to(tl.int32)):
            batch_id = job // per_batch
            inner = job % per_batch
            if M > N:
                group = inner // (3 * nc)
                local = inner % (3 * nc)
                height = tl.minimum(3, mr - group * 3)
                pid_m = group * 3 + local % height
                c = local // height
                pid_n = tl.where(group % 2 != 0, nc - c - 1, c)
            else:
                group = inner // (3 * mr)
                local = inner % (3 * mr)
                width = tl.minimum(3, nc - group * 3)
                r = local // width
                pid_m = tl.where(group % 2 != 0, mr - r - 1, r)
                pid_n = group * 3 + local % width
            # Row strides cross the whole batch axis for the interleaved operands;
            # each batch starts one row-slice in.
            lda = BATCH * K
            ldc = BATCH * N
            a_base = batch_id * K
            b_base = batch_id * K * N
            c_base = batch_id * N

            offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            m_mask = offs_m < M
            n_mask = offs_n < N
            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
            for k in tl.range(0, K, BLOCK_SIZE_K):
                offs_k = k + tl.arange(0, BLOCK_SIZE_K)
                k_mask = offs_k < K
                a = tl.load(a_ptr + a_base + offs_m[:, None] * lda + offs_k[None, :],
                            mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                b = tl.load(b_ptr + b_base + offs_k[:, None] * N + offs_n[None, :],
                            mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                accumulator = tl.dot(a, b, accumulator)
            tl.extra.cann.extension.compile_hint(accumulator, "matmul_at_least_once")
            out_offsets = c_base + offs_m[:, None] * ldc + offs_n[None, :]
            tl.store(out_ptr + out_offsets, accumulator.to(tl.bfloat16),
                    mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def matmul_lmhead_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """One independent M/N vocabulary window, including masked edge blocks."""
    with al.scope(core_mode="cube"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        K = tl.load(arg_ptr + 2)
        TILE_M = tl.load(arg_ptr + 3)
        TILE_N = tl.load(arg_ptr + 4)
        NUM_TILES_N = tl.load(arg_ptr + 5)
        a_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        b_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        c_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))

        pid_m = tileid // NUM_TILES_N
        pid_n = tileid % NUM_TILES_N
        active_m = tl.minimum(TILE_M, M - pid_m * TILE_M)
        active_n = tl.minimum(TILE_N, N - pid_n * TILE_N)
        for m_inner in tl.range(0, active_m, BLOCK_SIZE_M):
            offs_m = pid_m * TILE_M + m_inner + tl.arange(0, BLOCK_SIZE_M)
            m_mask = (offs_m < M) & (offs_m < (pid_m + 1) * TILE_M)
            for n_inner in tl.range(0, active_n, BLOCK_SIZE_N):
                offs_n = pid_n * TILE_N + n_inner + tl.arange(0, BLOCK_SIZE_N)
                n_mask = (offs_n < N) & (offs_n < (pid_n + 1) * TILE_N)
                accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                for k in tl.range(0, K, BLOCK_SIZE_K):
                    offs_k = k + tl.arange(0, BLOCK_SIZE_K)
                    k_mask = offs_k < K
                    a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :],
                                mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                    b = tl.load(b_ptr + offs_n[:, None] * K + offs_k[None, :],
                                mask=n_mask[:, None] & k_mask[None, :], other=0.0).T
                    # Carry FP32 C across K blocks, matching AscendC Mmad.
                    accumulator = tl.dot(a, b, acc=accumulator)
                tl.extra.cann.extension.compile_hint(accumulator, "matmul_at_least_once")
                out_offsets = offs_m[:, None] * N + offs_n[None, :]
                tl.store(c_ptr + out_offsets, accumulator.to(tl.bfloat16),
                        mask=m_mask[:, None] & n_mask[None, :])
