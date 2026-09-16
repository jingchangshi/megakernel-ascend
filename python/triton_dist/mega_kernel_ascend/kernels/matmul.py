# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named matmul compute for blade megakernel (one Graph node -> one op_id branch).
# Constexpr params are filled in by the matching ``codegen_<op>`` in
# ``models_blade/tasks/linear.py``; keep the two in sync.

import triton
import triton.language as tl


@triton.jit
def matmul_compute(ios, args, tileid, tilecnt, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                   BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
                   BLOCK_SIZE_K: tl.constexpr):
    """Blade matmul tile compute. Call site is emitted by ``codegen_linear``.

    Shared by Matmul / linear / fc1 / fc2 / qkv_proj / o_proj
    """
    a_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
    b_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
    out_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))

    TILE_M = tl.load(args.to(tl.pointer_type(tl.int32)))
    TILE_N = tl.load((args + 4).to(tl.pointer_type(tl.int32)))

    # tileid indexes the TILE grid, not the BLOCK grid.
    num_pid_n = tl.cdiv(N, TILE_N)
    pid_m = tileid // num_pid_n
    pid_n = tileid % num_pid_n
    tile_row0 = pid_m * TILE_M
    tile_col0 = pid_n * TILE_N

    for i in range(0, TILE_M, BLOCK_SIZE_M):
        row_offs = tile_row0 + i + tl.arange(0, BLOCK_SIZE_M)
        # Second bound stops a block from spilling into the next tile's rows
        # when TILE_M is not a multiple of BLOCK_SIZE_M.
        row_mask = (row_offs < M) & (row_offs < tile_row0 + TILE_M)

        for j in range(0, TILE_N, BLOCK_SIZE_N):
            col_offs = tile_col0 + j + tl.arange(0, BLOCK_SIZE_N)
            col_mask = (col_offs < N) & (col_offs < tile_col0 + TILE_N)

            acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

            for k in range(0, K, BLOCK_SIZE_K):
                k_offs = k + tl.arange(0, BLOCK_SIZE_K)
                k_mask = k_offs < K

                a_mask = row_mask[:, None] & k_mask[None, :]
                b_mask = k_mask[:, None] & col_mask[None, :]

                a = tl.load(a_ptr + row_offs[:, None] * K + k_offs[None, :], mask=a_mask, other=0.0)
                b = tl.load(b_ptr + k_offs[:, None] * N + col_offs[None, :], mask=b_mask, other=0.0)

                acc += tl.dot(a, b)

            tl.extra.cann.extension.compile_hint(acc, "matmul_at_least_once")

            tl.store(out_ptr + row_offs[:, None] * N + col_offs[None, :], acc.to(tl.bfloat16),
                     mask=row_mask[:, None] & col_mask[None, :])


@triton.jit
def matmul_lmhead_compute(
    ios, 
    args, 
    tileid, 
    tilecnt, 
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, 
    TM: tl.constexpr, TN: tl.constexpr, tilesN: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr
):
    """
    Matmul Kernel using 2D Tile ID scheduling.
    Each tileid maps to a specific (pid_m, pid_n) block.
    Computes: Output[M, N] = A[M, K] @ B[K, N]
    """
    
    a_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
    b_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
    c_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))

    tile_m = tileid // tilesN
    tile_n = tileid % tilesN
    row_start = tile_m * TM
    col_start = tile_n * TN

    for i in range(0, TM, BLOCK_SIZE_M):
        row_offs = row_start + i + tl.arange(0, BLOCK_SIZE_M)
        row_mask = (row_offs < M) & (row_offs < row_start + TM)
        for j in range(0, TN, BLOCK_SIZE_N):
            col_offs = col_start + j + tl.arange(0, BLOCK_SIZE_N)
            col_mask = (col_offs < (col_start + TN)) & (col_offs < N)
            mask = row_mask[:, None] & col_mask[None, :]

            acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

            for k in range(0, K, BLOCK_SIZE_K):
                k_offs = k + tl.arange(0, BLOCK_SIZE_K)
                k_mask = k_offs < K

                a_mask = row_mask[:, None] & k_mask[None, :]
                b_mask = k_mask[:, None] & col_mask[None, :]

                a = tl.load(a_ptr + row_offs[:, None] * K + k_offs[None, :], mask=a_mask, other=0.0)
                b = tl.load(b_ptr + k_offs[:, None] * N + col_offs[None, :], mask=b_mask, other=0.0)

                acc += tl.dot(a, b)

            tl.store(c_ptr + row_offs[:, None] * N + col_offs[None, :], acc.to(tl.bfloat16), mask=mask)