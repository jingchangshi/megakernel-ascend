import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton.extension.buffer.language as bl


@triton.jit
def _load_scales(ptr, rows, valid_rows, scale_ks, row_stride, num_scales):
    return tl.load(
        ptr + rows[:, None] * row_stride + scale_ks[None, :],
        mask=valid_rows[:, None] & (scale_ks[None, :] < num_scales),
        other=127,
    )


@triton.jit
def _stage_scale_pairs(scales, dest, ROWS: tl.constexpr, BLOCK_K: tl.constexpr):
    # L1 order for MX scales is [row/16, K/64, row_inner, pair_inner].
    pairs = scales.reshape(ROWS // 16, 16, BLOCK_K // 64, 2)
    nz = pairs.trans(0, 2, 1, 3).reshape(ROWS, BLOCK_K // 32)
    al.copy(bl.to_buffer(nz, al.ascend_address_space.UB), dest)


@triton.jit
def grouped_matmul_w4a8_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    FULL_SCALE_PAIRS: tl.constexpr = False,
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

    # NZ weights are already in [K/32, N, 32] order after unpacking.
    # The RHS transpose on Cube consumes this layout directly.
    b_l1 = bl.alloc(tl.float8e4nv, [BLOCK_SIZE_N, BLOCK_SIZE_K], al.ascend_address_space.L1)
    if not FULL_SCALE_PAIRS:
        # An odd number of K scales leaves an unused byte in the final pair.
        # Pack it as the neutral exponent before the Cube reads it.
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
                    # Exact E2M1 -> E4M3 bit patterns, including signed zero.
                    codes = tl.arange(0, 16)
                    magnitude = codes & 7
                    fp8_codes = (((codes & 8) << 4) | tl.where(
                        magnitude > 1, 0x30 + (magnitude << 2), magnitude * 0x30
                    )).to(tl.uint16)
                    for k_start in range(0, K, BLOCK_SIZE_K):
                        al.sync_block_wait(
                            "cube", "vector", 1, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3
                        )
                        # Each Vector sub-block expands half the packed K blocks in storage order.
                        subblock = al.sub_vec_id()
                        k_blocks = (
                            k_start // 32 + subblock * (BLOCK_SIZE_K // 64)
                            + tl.arange(0, BLOCK_SIZE_K // 64).to(tl.int64)
                        )
                        packed_cols = first_col * 16 + tl.arange(0, BLOCK_SIZE_N * 16).to(tl.int64)
                        offsets = (
                            cur_group * K * N // 2
                            + k_blocks[:, None] * (N * 16)
                            + packed_cols[None, :]
                        )
                        packed = tl.load(
                            device_b + offsets,
                            mask=(k_blocks[:, None] < K // 32) & (packed_cols[None, :] < N * 16),
                            other=0,
                        )
                        # Each byte supplies adjacent E2M1 values, low nibble first.
                        # Widen for the local vector gather. The input in GM stays byte-packed.
                        lanes = tl.arange(0, BLOCK_SIZE_N * BLOCK_SIZE_K // 2)
                        pairs = tl.gather(
                            packed.reshape(BLOCK_SIZE_N * BLOCK_SIZE_K // 4).to(tl.uint16), lanes // 2, 0
                        )
                        nibbles = (pairs >> ((lanes & 1) * 4).to(tl.uint8)) & 15
                        fp8 = tl.gather(fp8_codes, nibbles.to(tl.int32), 0).to(tl.uint8)
                        half_tile = fp8.to(tl.float8e4nv, bitcast=True).reshape(BLOCK_SIZE_N // 2, BLOCK_SIZE_K)
                        dest = bl.subview(
                            b_l1, [subblock * (BLOCK_SIZE_N // 2), 0], [BLOCK_SIZE_N // 2, BLOCK_SIZE_K], [1, 1]
                        )
                        al.copy(bl.to_buffer(half_tile, al.ascend_address_space.UB), dest)
                        if not FULL_SCALE_PAIRS:
                            if subblock == 0:
                                cols = first_col + tl.arange(0, BLOCK_SIZE_N)
                                rows_in_group = first_row + tl.arange(0, BLOCK_SIZE_M)
                                rows_in_buffer = row_start + rows_in_group
                                valid_rows = (rows_in_group < group_m) & (
                                    rows_in_buffer < M
                                )
                                scale_ks = k_start // 32 + tl.arange(0, BLOCK_SIZE_K // 32)
                                a_scales = _load_scales(
                                    mx_scale_a, rows_in_buffer, valid_rows, scale_ks, scale_row_stride, num_k_scales
                                )
                                b_scales = _load_scales(
                                    mx_scale_b, cur_group * N + cols, cols < N, scale_ks, scale_row_stride, num_k_scales
                                )
                                _stage_scale_pairs(a_scales, a_scale_l1, BLOCK_SIZE_M, BLOCK_SIZE_K)
                                _stage_scale_pairs(b_scales, b_scale_l1, BLOCK_SIZE_N, BLOCK_SIZE_K)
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
                        if FULL_SCALE_PAIRS:
                            # Cube can load complete E8M0 pairs directly from GM.
                            scale_ks = k_start // 32 + tl.arange(0, BLOCK_SIZE_K // 32)
                            a_scales = _load_scales(
                                mx_scale_a, rows_in_buffer, valid_rows, scale_ks, scale_row_stride, num_k_scales
                            )
                            b_scales = _load_scales(
                                mx_scale_b, cur_group * N + cols, cols < N, scale_ks, scale_row_stride, num_k_scales
                            )
                        else:
                            a_scales = bl.to_tensor(a_scale_l1)
                            b_scales = bl.to_tensor(b_scale_l1)
                        al.sync_block_wait(
                            "vector", "cube", 0, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1
                        )
                        acc = tl.dot_scaled(
                            a,
                            a_scales,
                            "e4m3",
                            tl.trans(bl.to_tensor(b_l1)),
                            b_scales,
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
