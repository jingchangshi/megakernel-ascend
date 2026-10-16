# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""A8W4 MX batched matmul for the Blade megakernel."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton.extension.buffer.language as bl


@triton.jit
def _e2m1_to_e4m3(code):
    """Expand one E2M1 nibble to an exactly representable E4M3 value."""
    # E2M1 magnitudes 0..7 encode 0,.5,1,1.5,2,3,4,6. Their E4M3
    # bytes are 00,30,38,3c,40,44,48,4c. Preserve the sign bit, including -0.
    magnitude = code & 7
    bits = tl.where(magnitude < 2, magnitude * 0x30,
                    0x30 + (magnitude << 2)) | ((code & 8) << 4)
    return bits.to(tl.uint8).to(tl.float8e4nv, bitcast=True)


@triton.jit
def batchmatmul_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Vector prepares Weight4BitnZ and E8M0 scales; Cube performs MX matmul."""
    tl.static_assert(BLOCK_SIZE_M % 16 == 0)
    tl.static_assert(BLOCK_SIZE_N % 32 == 0)
    tl.static_assert(BLOCK_SIZE_K % 64 == 0)
    arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
    BATCH = tl.load(arg_ptr + 0).to(tl.int64)
    M = tl.load(arg_ptr + 1).to(tl.int64)
    N = tl.load(arg_ptr + 2).to(tl.int64)
    K = tl.load(arg_ptr + 3).to(tl.int64)
    K_PAD = tl.load(arg_ptr + 4).to(tl.int64)
    N_PAD = tl.load(arg_ptr + 5).to(tl.int64)
    SCALE_K = tl.load(arg_ptr + 6).to(tl.int64)
    TILE_M = tl.load(arg_ptr + 7)
    TILE_N = tl.load(arg_ptr + 8)
    NUM_TILES_M = tl.load(arg_ptr + 9).to(tl.int64)
    NUM_TILES_N = tl.load(arg_ptr + 10).to(tl.int64)
    io_ptr = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
    a_ptr = tl.load(io_ptr + 0).to(tl.pointer_type(tl.float8e4nv))
    b_ptr = tl.load(io_ptr + 1).to(tl.pointer_type(tl.uint8))
    scale_a_ptr = tl.load(io_ptr + 2).to(tl.pointer_type(tl.uint8))
    scale_b_ptr = tl.load(io_ptr + 3).to(tl.pointer_type(tl.uint8))
    out_ptr = tl.load(io_ptr + 4).to(tl.pointer_type(tl.bfloat16))
    tiles_per_batch = NUM_TILES_M * NUM_TILES_N
    batch = tileid.to(tl.int64) // tiles_per_batch
    tile_in_batch = tileid.to(tl.int64) % tiles_per_batch
    pid_m = tile_in_batch // NUM_TILES_N
    pid_n = tile_in_batch % NUM_TILES_N
    task_valid = (tileid < tilecnt) & (batch < BATCH)
    num_scale_groups = tl.cdiv(K, 32)

    # As in grouped_matmul_w4a8, Vector copies NZ tensors from UB into L1.
    # Event 0 grants Cube access; event 1 lets Vector reuse all three buffers.
    b_l1 = bl.alloc(tl.float8e4nv, [BLOCK_SIZE_K, BLOCK_SIZE_N], al.ascend_address_space.L1)
    a_scale_l1 = bl.alloc(tl.uint8, [BLOCK_SIZE_M, BLOCK_SIZE_K // 32], al.ascend_address_space.L1)
    b_scale_l1 = bl.alloc(tl.uint8, [BLOCK_SIZE_N, BLOCK_SIZE_K // 32], al.ascend_address_space.L1)
    with al.scope(core_mode="cube"):
        al.sync_block_set("cube", "vector", 1, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3)

    for m_inner in tl.range(0, TILE_M, BLOCK_SIZE_M):
        first_row = pid_m * TILE_M + m_inner
        for n_inner in tl.range(0, TILE_N, BLOCK_SIZE_N):
            first_col = pid_n * TILE_N + n_inner
            with al.scope(core_mode="vector"):
                for k_start in tl.range(0, K, BLOCK_SIZE_K):
                    al.sync_block_wait("cube", "vector", 1, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3)
                    # Both AIVs participate in the handshake; only AIV0 writes L1.
                    if al.sub_vec_id() == 0:
                        k_blocks = (k_start >> 5) + tl.arange(0, BLOCK_SIZE_K // 32).to(tl.int64)
                        packed_cols = (first_col << 4) + tl.arange(0, BLOCK_SIZE_N * 16).to(tl.int64)
                        b_offsets = (batch * K_PAD * N_PAD // 2
                                     + k_blocks[:, None] * (N_PAD << 4)
                                     + packed_cols[None, :])
                        packed = tl.load(
                            b_ptr + b_offsets,
                            mask=task_valid & (k_blocks[:, None] < K_PAD // 32)
                            & (packed_cols[None, :] < (N_PAD << 4)), other=0)
                        nibble = tl.join(packed & 15, packed >> 4)
                        nibble = nibble.reshape(BLOCK_SIZE_K // 32, BLOCK_SIZE_N // 16, 16, 32)
                        nibble = nibble.trans(0, 3, 1, 2).reshape(BLOCK_SIZE_K, BLOCK_SIZE_N)
                        weight = _e2m1_to_e4m3(nibble)
                        weight_nz = weight.reshape(BLOCK_SIZE_K, BLOCK_SIZE_N // 32, 32).trans(1, 0, 2)
                        weight_nz = weight_nz.reshape(BLOCK_SIZE_K, BLOCK_SIZE_N)
                        al.copy(bl.to_buffer(weight_nz, al.ascend_address_space.UB), b_l1)

                        rows = first_row + tl.arange(0, BLOCK_SIZE_M)
                        cols = first_col + tl.arange(0, BLOCK_SIZE_N)
                        row_mask = task_valid & (rows < M) & (rows < (pid_m + 1) * TILE_M)
                        col_mask = (cols < N) & (cols < (pid_n + 1) * TILE_N)
                        scale_ks = k_start // 32 + tl.arange(0, BLOCK_SIZE_K // 32)
                        scale_a = tl.load(
                            scale_a_ptr + (batch * M + rows[:, None]) * SCALE_K + scale_ks[None, :],
                            mask=row_mask[:, None] & (scale_ks[None, :] < num_scale_groups), other=127)
                        scale_b = tl.load(
                            scale_b_ptr + (batch * N + cols[:, None]) * SCALE_K + scale_ks[None, :],
                            mask=task_valid & col_mask[:, None]
                            & (scale_ks[None, :] < num_scale_groups), other=127)
                        # E8M0 pairs use [rows/16, K/64, row_inner, pair_inner].
                        scale_a_nz = scale_a.reshape(BLOCK_SIZE_M // 16, 16, BLOCK_SIZE_K // 64, 2)
                        scale_a_nz = scale_a_nz.trans(0, 2, 1, 3).reshape(BLOCK_SIZE_M, BLOCK_SIZE_K // 32)
                        scale_b_nz = scale_b.reshape(BLOCK_SIZE_N // 16, 16, BLOCK_SIZE_K // 64, 2)
                        scale_b_nz = scale_b_nz.trans(0, 2, 1, 3).reshape(BLOCK_SIZE_N, BLOCK_SIZE_K // 32)
                        al.copy(bl.to_buffer(scale_a_nz, al.ascend_address_space.UB), a_scale_l1)
                        al.copy(bl.to_buffer(scale_b_nz, al.ascend_address_space.UB), b_scale_l1)
                    al.sync_block_set("vector", "cube", 0, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1)

            with al.scope(core_mode="cube"):
                accumulator = tl.full((BLOCK_SIZE_M, BLOCK_SIZE_N), 0, tl.float32)
                for k_start in tl.range(0, K, BLOCK_SIZE_K):
                    rows = first_row + tl.arange(0, BLOCK_SIZE_M)
                    ks = k_start + tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
                    row_mask = task_valid & (rows < M) & (rows < (pid_m + 1) * TILE_M)
                    a = tl.load(a_ptr + (batch * M + rows[:, None]) * K + ks[None, :],
                                mask=row_mask[:, None] & (ks[None, :] < K), other=0.0)
                    al.sync_block_wait("vector", "cube", 0, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1)
                    accumulator = tl.dot_scaled(
                        a, bl.to_tensor(a_scale_l1), "e4m3",
                        bl.to_tensor(b_l1), bl.to_tensor(b_scale_l1), "e4m3",
                        acc=accumulator)
                    al.sync_block_set("cube", "vector", 1, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3)
                rows = first_row + tl.arange(0, BLOCK_SIZE_M)
                cols = first_col + tl.arange(0, BLOCK_SIZE_N)
                row_mask = task_valid & (rows < M) & (rows < (pid_m + 1) * TILE_M)
                col_mask = (cols < N) & (cols < (pid_n + 1) * TILE_N)
                tl.store(out_ptr + (batch * M + rows[:, None]) * N + cols[None, :],
                         accumulator.to(tl.bfloat16), mask=row_mask[:, None] & col_mask[None, :])
    with al.scope(core_mode="vector"):
        # Drain the last free-buffer signal before another task reuses event 1.
        al.sync_block_wait("cube", "vector", 1, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3)
