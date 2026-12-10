# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade Triton implementation of the Ascend-C matmul_rope operator."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

# TODO：C/V紧耦合数据拷贝，不走GM
@triton.jit
def matmul_rope_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
):
    # Ascend-C first casts each FP32 Qc slice to a BF16 GM workspace on the
    # vector pipe, then the Cube pipe consumes that workspace.  Keep the
    # cross-pipe handoff explicit to match the reference execution path.
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        NUM_HEADS = tl.load(arg_ptr + 1)
        MATMUL_K = tl.load(arg_ptr + 3)
        ROPE_K = tl.load(arg_ptr + 4)
        TILE_M = tl.load(arg_ptr + 5)
        TILE_HEADS = tl.load(arg_ptr + 6)
        NUM_TILES_HEADS = tl.load(arg_ptr + 7)
        io_ptr = ios.to(tl.uint64)
        x_ptr = tl.load(io_ptr.to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.float32))
        workspace_ptr = tl.load((io_ptr + 32).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.bfloat16))
        token_tile = tileid // NUM_TILES_HEADS
        head_tile = tileid % NUM_TILES_HEADS
        token_start = token_tile * TILE_M
        head_start = head_tile * TILE_HEADS
        active_m = tl.minimum(TILE_M, M - token_start)
        active_heads = tl.minimum(TILE_HEADS, NUM_HEADS - head_start)
        input_head_stride = MATMUL_K + ROPE_K
        # Cast a full projection row per transfer and give each companion
        # disjoint heads. Both companions still publish the Cube handoff.
        CAST_K: tl.constexpr = 256
        for head_inner in tl.range(al.sub_vec_id().to(tl.int32), active_heads, 2):
            head = head_start + head_inner
            head_mask = (tileid < tilecnt) & (head < NUM_HEADS)
            for m_inner in tl.range(0, active_m, BLOCK_SIZE_M):
                rows = token_start + m_inner + tl.arange(0, BLOCK_SIZE_M)
                active_rows = ((rows < M) & (rows < token_start + TILE_M)) & head_mask
                for k_inner in tl.range(0, MATMUL_K, CAST_K):
                    cols_k = k_inner + tl.arange(0, CAST_K)
                    k_mask = cols_k < MATMUL_K
                    x_offsets = (
                        rows[:, None] * NUM_HEADS * input_head_stride
                        + head * input_head_stride + cols_k[None, :]
                    )
                    workspace_offsets = (
                        rows[:, None] * NUM_HEADS * MATMUL_K
                        + head * MATMUL_K + cols_k[None, :]
                    )
                    x = tl.load(
                        x_ptr + x_offsets,
                        mask=active_rows[:, None] & k_mask[None, :],
                        other=0.0,
                    )
                    tl.store(
                        workspace_ptr + workspace_offsets,
                        x.to(tl.bfloat16),
                        mask=active_rows[:, None] & k_mask[None, :],
                    )
        al.sync_block_set("vector", "cube", 0,
                          al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE2)

    with al.scope(core_mode="cube"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        NUM_HEADS = tl.load(arg_ptr + 1)
        MATMUL_N = tl.load(arg_ptr + 2)
        MATMUL_K = tl.load(arg_ptr + 3)
        ROPE_K = tl.load(arg_ptr + 4)
        TILE_M = tl.load(arg_ptr + 5)
        TILE_HEADS = tl.load(arg_ptr + 6)
        NUM_TILES_HEADS = tl.load(arg_ptr + 7)

        io_ptr = ios.to(tl.uint64)
        weight_ptr = tl.load((io_ptr + 8).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.bfloat16))
        workspace_ptr = tl.load((io_ptr + 32).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.bfloat16))
        output_ptr = tl.load((io_ptr + 40).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.bfloat16))

        al.sync_block_wait("vector", "cube", 0,
                           al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE2)

        token_tile = tileid // NUM_TILES_HEADS
        head_tile = tileid % NUM_TILES_HEADS
        token_start = token_tile * TILE_M
        head_start = head_tile * TILE_HEADS
        active_m = tl.minimum(TILE_M, M - token_start)
        active_heads = tl.minimum(TILE_HEADS, NUM_HEADS - head_start)
        input_head_stride = MATMUL_K + ROPE_K
        output_head_stride = MATMUL_N + ROPE_K

        for head_inner in tl.range(0, active_heads):
            head = head_start + head_inner
            head_mask = (tileid < tilecnt) & (head < NUM_HEADS)
            for m_inner in tl.range(0, active_m, BLOCK_SIZE_M):
                rows = token_start + m_inner + tl.arange(0, BLOCK_SIZE_M)
                row_mask = (rows < M) & (rows < token_start + TILE_M)
                active_rows = row_mask & head_mask

                # The GLM projection is exactly two Cube-N tiles wide. Keep
                # both accumulators live so the workspace A panel is loaded
                # once per K step instead of once for each N half.
                if MATMUL_N == BLOCK_SIZE_N * 2:
                    cols0 = tl.arange(0, BLOCK_SIZE_N)
                    cols1 = BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
                    n_mask0 = cols0 < MATMUL_N
                    n_mask1 = cols1 < MATMUL_N
                    acc0 = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                    acc1 = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                    for k_inner in tl.range(0, MATMUL_K, BLOCK_SIZE_K):
                        cols_k = k_inner + tl.arange(0, BLOCK_SIZE_K)
                        k_mask = cols_k < MATMUL_K
                        x = tl.load(
                            workspace_ptr + rows[:, None] * NUM_HEADS * MATMUL_K
                            + head * MATMUL_K + cols_k[None, :],
                            mask=active_rows[:, None] & k_mask[None, :],
                            other=0.0,
                        )
                        w0 = tl.load(
                            weight_ptr + head * MATMUL_K * MATMUL_N
                            + cols_k[:, None] * MATMUL_N + cols0[None, :],
                            mask=head_mask & k_mask[:, None] & n_mask0[None, :],
                            other=0.0,
                        )
                        w1 = tl.load(
                            weight_ptr + head * MATMUL_K * MATMUL_N
                            + cols_k[:, None] * MATMUL_N + cols1[None, :],
                            mask=head_mask & k_mask[:, None] & n_mask1[None, :],
                            other=0.0,
                        )
                        acc0 = tl.dot(x, w0, acc=acc0)
                        acc1 = tl.dot(x, w1, acc=acc1)
                    tl.extra.cann.extension.compile_hint(acc0, "matmul_at_least_once")
                    tl.extra.cann.extension.compile_hint(acc1, "matmul_at_least_once")
                    out0 = output_ptr + rows[:, None] * NUM_HEADS * output_head_stride + head * output_head_stride + cols0[None, :]
                    out1 = output_ptr + rows[:, None] * NUM_HEADS * output_head_stride + head * output_head_stride + cols1[None, :]
                    tl.store(out0, acc0.to(tl.bfloat16), mask=active_rows[:, None] & n_mask0[None, :])
                    tl.store(out1, acc1.to(tl.bfloat16), mask=active_rows[:, None] & n_mask1[None, :])
                else:
                  for n_inner in tl.range(0, MATMUL_N, BLOCK_SIZE_N):
                    cols_n = n_inner + tl.arange(0, BLOCK_SIZE_N)
                    n_mask = cols_n < MATMUL_N
                    accumulator = tl.zeros(
                        (BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                    for k_inner in tl.range(0, MATMUL_K, BLOCK_SIZE_K):
                        cols_k = k_inner + tl.arange(0, BLOCK_SIZE_K)
                        k_mask = cols_k < MATMUL_K
                        weight_offsets = (
                            head * MATMUL_K * MATMUL_N
                            + cols_k[:, None] * MATMUL_N
                            + cols_n[None, :]
                        )
                        x = tl.load(
                            workspace_ptr + rows[:, None] * NUM_HEADS * MATMUL_K
                            + head * MATMUL_K + cols_k[None, :],
                            mask=active_rows[:, None] & k_mask[None, :],
                            other=0.0,
                        )
                        weight = tl.load(
                            weight_ptr + weight_offsets,
                            mask=head_mask & k_mask[:, None] & n_mask[None, :],
                            other=0.0,
                        )
                        accumulator = tl.dot(x, weight, acc=accumulator)
                    tl.extra.cann.extension.compile_hint(
                        accumulator, "matmul_at_least_once")
                    output_offsets = (
                        rows[:, None] * NUM_HEADS * output_head_stride
                        + head * output_head_stride
                        + cols_n[None, :]
                    )
                    tl.store(
                        output_ptr + output_offsets,
                        accumulator.to(tl.bfloat16),
                        mask=active_rows[:, None] & n_mask[None, :],
                    )
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        NUM_HEADS = tl.load(arg_ptr + 1)
        MATMUL_N = tl.load(arg_ptr + 2)
        MATMUL_K = tl.load(arg_ptr + 3)
        ROPE_K = tl.load(arg_ptr + 4)
        TILE_M = tl.load(arg_ptr + 5)
        TILE_HEADS = tl.load(arg_ptr + 6)
        NUM_TILES_HEADS = tl.load(arg_ptr + 7)

        io_ptr = ios.to(tl.uint64)
        x_ptr = tl.load(io_ptr.to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.float32))
        sin_ptr = tl.load((io_ptr + 16).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.bfloat16))
        cos_ptr = tl.load((io_ptr + 24).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.bfloat16))
        output_ptr = tl.load((io_ptr + 40).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.bfloat16))

        token_tile = tileid // NUM_TILES_HEADS
        head_tile = tileid % NUM_TILES_HEADS
        token_start = token_tile * TILE_M
        head_start = head_tile * TILE_HEADS
        active_m = tl.minimum(TILE_M, M - token_start)
        active_heads = tl.minimum(TILE_HEADS, NUM_HEADS - head_start)
        input_head_stride = MATMUL_K + ROPE_K
        output_head_stride = MATMUL_N + ROPE_K

        for head_inner in tl.range(al.sub_vec_id().to(tl.int32), active_heads, 2):
            head = head_start + head_inner
            head_mask = (tileid < tilecnt) & (head < NUM_HEADS)
            for m_inner in tl.range(0, active_m, BLOCK_SIZE_M):
                rows = token_start + m_inner + tl.arange(0, BLOCK_SIZE_M)
                row_mask = (rows < M) & (rows < token_start + TILE_M)
                active_rows = row_mask & head_mask
                half_rope = ROPE_K // 2

                for rope_inner in tl.range(0, half_rope, BLOCK_ROPE // 2):
                    pair = rope_inner + tl.arange(0, BLOCK_ROPE // 2)
                    pair_mask = pair < half_rope
                    input_base = (
                        rows[:, None] * NUM_HEADS * input_head_stride
                        + head * input_head_stride + MATMUL_K
                    )
                    # Keep GM transfers contiguous; split/interleave in registers.
                    rope_cols = 2 * rope_inner + tl.arange(0, BLOCK_ROPE)
                    rotary = tl.load(
                        x_ptr + input_base + rope_cols[None, :],
                        mask=active_rows[:, None] & (rope_cols[None, :] < ROPE_K),
                        other=0.0).to(tl.bfloat16).to(tl.float32)
                    even, odd = tl.split(tl.reshape(
                        rotary, (BLOCK_SIZE_M, BLOCK_ROPE // 2, 2)))
                    coeff_base = rows[:, None] * ROPE_K
                    cos_first = tl.load(
                        cos_ptr + coeff_base + pair[None, :],
                        mask=active_rows[:, None] & pair_mask[None, :],
                        other=0.0).to(tl.float32)
                    sin_first = tl.load(
                        sin_ptr + coeff_base + pair[None, :],
                        mask=active_rows[:, None] & pair_mask[None, :],
                        other=0.0).to(tl.float32)
                    cos_second = tl.load(
                        cos_ptr + coeff_base + half_rope + pair[None, :],
                        mask=active_rows[:, None] & pair_mask[None, :],
                        other=0.0).to(tl.float32)
                    sin_second = tl.load(
                        sin_ptr + coeff_base + half_rope + pair[None, :],
                        mask=active_rows[:, None] & pair_mask[None, :],
                        other=0.0).to(tl.float32)

                    out_base = (
                        rows[:, None] * NUM_HEADS * output_head_stride
                        + head * output_head_stride + MATMUL_N
                    )
                    first = even * cos_first - odd * sin_first
                    second = odd * cos_second + even * sin_second
                    tl.store(
                        output_ptr + out_base + rope_cols[None, :],
                        tl.interleave(first, second).to(tl.bfloat16),
                        mask=active_rows[:, None] & (rope_cols[None, :] < ROPE_K))
