import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton.extension.buffer.language as bl


@triton.jit
def grouped_matmul_w4a8_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Compute one scheduler task's output blocks for MX W4A8 grouped matmul.

    ios points to:
    - A (FP8 E4M3),
    - packed B (uint8),
    - cumulative group row endpoints (int64),
    - A scales (E8M0 bytes),
    - B scales (E8M0 bytes),
    - active experts (int32 [count, expert_id...]),
    - expert_depend (graph dependency only),
    - C (BF16),
    - expert (graph completion output only).

    args points to five uint64 values: M, N, K, num_groups, expert_tile_count.

    A and C are row-major with all groups concatenated along M.
    B is packed Weight4BitnZ: two adjacent K values per byte. Its logical
    FP4 shape is [num_groups, K // 32, N // 16, 16, 32].
    Scales have shapes [M, ceil(K / 64), 2] and [num_groups, N, ceil(K / 64), 2].

    """

    pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.uint64))
    device_a = tl.load(pointers + 0).to(tl.pointer_type(tl.float8e4nv))
    device_b = tl.load(pointers + 1).to(tl.pointer_type(tl.uint8))
    group_list = tl.load(pointers + 2).to(tl.pointer_type(tl.int64))
    mx_scale_a = tl.load(pointers + 3).to(tl.pointer_type(tl.uint8))
    mx_scale_b = tl.load(pointers + 4).to(tl.pointer_type(tl.uint8))
    active_experts = tl.load(pointers + 5).to(tl.pointer_type(tl.int32))
    device_c = tl.load(pointers + 7).to(tl.pointer_type(tl.bfloat16))
    # Slots 6 and 8 carry scheduler dependencies.

    args_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.uint64))
    M = tl.load(args_ptr + 0).to(tl.int64)
    N = tl.load(args_ptr + 1).to(tl.int64)
    K = tl.load(args_ptr + 2).to(tl.int64)
    num_groups = tl.load(args_ptr + 3).to(tl.int64)

    task_id = tileid.to(tl.int64)
    task_count = tilecnt.to(tl.int64)
    active_count = tl.minimum(tl.load(active_experts).to(tl.int64), num_groups)
    num_n_blocks = tl.cdiv(N, BLOCK_SIZE_N)
    num_k_scales = tl.cdiv(K, 32)
    # Pad each scale row to a pair of E8M0 bytes.
    scale_row_stride = (tl.cdiv(K, 64) * 2).to(tl.int64)

    # Reusable L1 storage for one K tile of unpacked weights and both scales.
    # b_l1 is declared 2D, but Vector packs its contents in Cube's NZ order:
    # [BLOCK_SIZE_N // 32, BLOCK_SIZE_K // 32, 32, 32].
    # Event 0: Vector finished all three L1 writes; Cube may read the buffers.
    # Event 1: Cube finished reading; Vector may overwrite the buffers.
    b_l1 = bl.alloc(tl.float8e4nv, [BLOCK_SIZE_K, BLOCK_SIZE_N], al.ascend_address_space.L1)
    a_scale_l1 = bl.alloc(tl.uint8, [BLOCK_SIZE_M, BLOCK_SIZE_K // 32], al.ascend_address_space.L1)
    b_scale_l1 = bl.alloc(tl.uint8, [BLOCK_SIZE_N, BLOCK_SIZE_K // 32], al.ascend_address_space.L1)
    with al.scope(core_mode="cube"):
        # The buffers are initially free. Let Vector's first event-1 wait proceed.
        al.sync_block_set("cube", "vector", 1, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3)

    # Distribute active experts across scheduler tasks.
    for ordinal in range(task_id, active_count, task_count):
        cur_group = tl.load(active_experts + ordinal + 1).to(tl.int64)
        if (cur_group >= 0) & (cur_group < num_groups):
            row_end = tl.load(group_list + cur_group)
            previous_end = tl.load(group_list + tl.maximum(cur_group - 1, 0))
            row_start = tl.where(cur_group > 0, previous_end, 0)
            group_m = row_end - row_start
            num_m_blocks = tl.cdiv(group_m, BLOCK_SIZE_M)
            total_output_blocks = num_n_blocks * num_m_blocks
            for local_block in range(total_output_blocks):
                # locate the tile coord (w.r.t to cur group)
                tile_row = local_block // num_n_blocks
                tile_col = local_block % num_n_blocks
                # locate the row/col coord (w.r.t. to cur group)
                first_row = tile_row * BLOCK_SIZE_M
                first_col = tile_col * BLOCK_SIZE_N
                with al.scope(core_mode="vector"):
                    for k_start in range(0, K, BLOCK_SIZE_K):
                        al.sync_block_wait(
                            "cube", "vector", 1, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3
                        )
                        # One sub-block owns the shared L1 write; both signal/wait.
                        if al.sub_vec_id() == 0:
                            cols = first_col + tl.arange(0, BLOCK_SIZE_N)
                            # View packed NZ as [K/32, N*16] bytes for a regular 2D load.
                            # Each row holds N runs of 16 bytes (32 adjacent K values).
                            # Loading in storage order avoids a per-element address gather.
                            k_blocks = (k_start >> 5) + tl.arange(
                                0, BLOCK_SIZE_K // 32
                            ).to(tl.int64)
                            packed_cols = (first_col << 4) + tl.arange(
                                0, BLOCK_SIZE_N * 16
                            ).to(tl.int64)
                            b_byte_offsets = (
                                cur_group * K * N // 2
                                + k_blocks[:, None] * (N << 4)
                                + packed_cols[None, :]
                            )
                            packed_b = tl.load(
                                device_b + b_byte_offsets,
                                mask=(k_blocks[:, None] < (K >> 5))
                                & (packed_cols[None, :] < (N << 4)),
                                other=0,
                            )
                            # Low/high nibbles become adjacent K values; restore [K,N].
                            b_fp4_bits = tl.join(packed_b & 15, packed_b >> 4)
                            b_fp4_bits = b_fp4_bits.reshape(
                                BLOCK_SIZE_K // 32, BLOCK_SIZE_N // 16, 16, 32
                            )
                            b_fp4_bits = b_fp4_bits.trans(0, 3, 1, 2).reshape(
                                BLOCK_SIZE_K, BLOCK_SIZE_N
                            )
                            # Exact E2M1 -> E4M3 encoding, including signed zero.
                            b_fp4_bits = b_fp4_bits.to(tl.uint32)
                            magnitude = b_fp4_bits & 7
                            magnitude_bits = tl.where(
                                magnitude == 0,
                                0,
                                tl.where(magnitude == 1, 0x30, (magnitude << 2) + 0x30),
                            )
                            b_fp8_bits = ((b_fp4_bits & 0x8) << 4) | magnitude_bits
                            b_fp8 = b_fp8_bits.to(tl.uint8).to(
                                tl.float8e4nv, bitcast=True
                            )
                            # Cube reads RHS in [N/32, K/32, K_inner, N_inner] order.
                            b_nz = b_fp8.reshape(
                                BLOCK_SIZE_K, BLOCK_SIZE_N // 32, 32
                            ).trans(1, 0, 2)
                            b_nz = b_nz.reshape(BLOCK_SIZE_K, BLOCK_SIZE_N)
                            al.copy(
                                bl.to_buffer(b_nz, al.ascend_address_space.UB), b_l1
                            )
                            rows_in_group = first_row + tl.arange(0, BLOCK_SIZE_M)
                            rows_in_buffer = row_start + rows_in_group
                            valid_rows = (rows_in_group < group_m) & (
                                rows_in_buffer < M
                            )
                            scale_ks = k_start // 32 + tl.arange(0, BLOCK_SIZE_K // 32)
                            a_scale_ptrs = (
                                mx_scale_a
                                + rows_in_buffer[:, None] * scale_row_stride
                                + scale_ks[None, :]
                            )
                            a_scales = tl.load(
                                a_scale_ptrs,
                                mask=valid_rows[:, None]
                                & (scale_ks[None, :] < num_k_scales),
                                other=127,
                            )
                            # dot_scaled expects RHS scales in [N, K / 32] order.
                            b_scale_rows = cur_group * N.to(tl.int64) + cols
                            b_scale_ptrs = (
                                mx_scale_b
                                + b_scale_rows[:, None] * scale_row_stride
                                + scale_ks[None, :]
                            )
                            b_scales = tl.load(
                                b_scale_ptrs,
                                mask=(cols[:, None] < N)
                                & (scale_ks[None, :] < num_k_scales),
                                other=127,
                            )
                            # E8M0 pairs use [rows/16, K/64, row_inner, pair_inner].
                            a_scale_nz = a_scales.reshape(
                                BLOCK_SIZE_M // 16, 16, BLOCK_SIZE_K // 64, 2
                            )
                            a_scale_nz = a_scale_nz.trans(0, 2, 1, 3).reshape(
                                BLOCK_SIZE_M, BLOCK_SIZE_K // 32
                            )
                            b_scale_nz = b_scales.reshape(
                                BLOCK_SIZE_N // 16, 16, BLOCK_SIZE_K // 64, 2
                            )
                            b_scale_nz = b_scale_nz.trans(0, 2, 1, 3).reshape(
                                BLOCK_SIZE_N, BLOCK_SIZE_K // 32
                            )
                            al.copy(
                                bl.to_buffer(a_scale_nz, al.ascend_address_space.UB),
                                a_scale_l1,
                            )
                            al.copy(
                                bl.to_buffer(b_scale_nz, al.ascend_address_space.UB),
                                b_scale_l1,
                            )
                        al.sync_block_set(
                            "vector", "cube", 0, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1
                        )

                with al.scope(core_mode="cube"):
                    acc = tl.full((BLOCK_SIZE_M, BLOCK_SIZE_N), 0, tl.float32)
                    for k_start in range(0, K, BLOCK_SIZE_K):
                        ks = k_start + tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
                        cols = first_col + tl.arange(0, BLOCK_SIZE_N)
                        rows_in_group = first_row + tl.arange(0, BLOCK_SIZE_M)
                        rows_in_buffer = row_start + rows_in_group
                        valid_rows = (rows_in_group < group_m) & (rows_in_buffer < M)
                        a_ptrs = device_a + rows_in_buffer[:, None] * K + ks[None, :]
                        a = tl.load(
                            a_ptrs,
                            mask=valid_rows[:, None] & (ks[None, :] < K),
                            other=0.0,
                        )
                        al.sync_block_wait(
                            "vector", "cube", 0, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1
                        )
                        acc = tl.dot_scaled(
                            a,
                            bl.to_tensor(a_scale_l1),
                            "e4m3",
                            bl.to_tensor(b_l1),
                            bl.to_tensor(b_scale_l1),
                            "e4m3",
                            acc=acc,
                        )
                        al.sync_block_set(
                            "cube", "vector", 1, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3
                        )
                    cols = first_col + tl.arange(0, BLOCK_SIZE_N)
                    rows_in_group = first_row + tl.arange(0, BLOCK_SIZE_M)
                    rows_in_buffer = row_start + rows_in_group
                    valid_rows = (rows_in_group < group_m) & (rows_in_buffer < M)
                    c_ptrs = device_c + rows_in_buffer[:, None] * N + cols[None, :]
                    tl.store(
                        c_ptrs,
                        acc.to(tl.bfloat16),
                        mask=valid_rows[:, None] & (cols[None, :] < N),
                    )
    with al.scope(core_mode="vector"):
        # Consume the final event-1 signal before another task reuses this ID.
        # For a task with no output tiles, this consumes the initial signal.
        al.sync_block_wait("cube", "vector", 1, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3)
