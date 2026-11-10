# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""MX W4A8 grouped matmul, SwiGLU and MX E4M3 quantization on Ascend 950.

The tensor interface follows AscendC's fused gate/up operator, with cumulative
group endpoints and an active-expert list as in PR #342. The epilogue
follows CANN grouped_matmul_swiglu_quant_v2's MXFP4 weight-NZ path: FP32
accumulation, BF16-rounded SwiGLU, then exponent-based MX32 quantization.
"""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton.extension.buffer.language as bl


@triton.jit
def _load_fp4_nz(weight, group, first_col, k_start, N, K, valid_n,
                 BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                 WEIGHT_PACKED_K: tl.constexpr):
    """Decode physical NZ rows selected by weight_layout, not tensor shape.

    AscendC's K/64-shaped storage descriptor contains K/32 bytes and uses
    WEIGHT_PACKED_K=16. Genuine K/64 fractals explicitly select 32.
    """
    # Keep GM accesses rectangular, like the passing base matmul. Per-lane
    # division/modulo obscures that layout and lowers to indirect SIMT loads.
    k_blocks = (k_start // (WEIGHT_PACKED_K * 2)
                + tl.arange(0, BLOCK_K // (WEIGHT_PACKED_K * 2)).to(tl.int64))
    packed_cols = (first_col * WEIGHT_PACKED_K
                   + tl.arange(0, BLOCK_N * WEIGHT_PACKED_K).to(tl.int64))
    offsets = (group * K * N // 2
               + k_blocks[:, None] * (N * WEIGHT_PACKED_K)
               + packed_cols[None, :])
    packed = tl.load(
        weight + offsets,
        mask=(k_blocks[:, None] < K // (WEIGHT_PACKED_K * 2))
        & (tl.arange(0, BLOCK_N * WEIGHT_PACKED_K)[None, :]
           < valid_n * WEIGHT_PACKED_K), other=0,
    )
    if WEIGHT_PACKED_K == 32:
        # [K/64, N, two K/32 halves, 16 bytes] -> canonical K/32 rows.
        # Reorder registers after the contiguous load, not GM addresses.
        packed = packed.reshape(BLOCK_K // 64, BLOCK_N, 2, 16).trans(
            0, 2, 1, 3).reshape(BLOCK_K // 32, BLOCK_N * 16)
    codes = tl.join(packed & 15, packed >> 4)
    codes = codes.reshape(BLOCK_K // 32, BLOCK_N // 16, 16, 32)
    codes = codes.trans(0, 3, 1, 2).reshape(BLOCK_K, BLOCK_N).to(tl.uint32)
    magnitude = codes & 7
    bits = tl.where(magnitude == 0, 0,
                    tl.where(magnitude == 1, 0x30, (magnitude << 2) + 0x30))
    fp8 = (((codes & 8) << 4) | bits).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
    return fp8.reshape(BLOCK_K, BLOCK_N // 32, 32).trans(1, 0, 2).reshape(BLOCK_K, BLOCK_N)


@triton.jit
def _load_mx_scale_nz(scale, rows, valid_rows, k_start, K, stride,
                      BLOCK_ROWS: tl.constexpr, BLOCK_K: tl.constexpr):
    scale_ks = k_start // 32 + tl.arange(0, BLOCK_K // 32)
    values = tl.load(scale + rows[:, None] * stride + scale_ks[None, :],
                     mask=valid_rows[:, None] & (scale_ks[None, :] < tl.cdiv(K, 32)),
                     other=127)
    # MX instructions consume pairs: [row/16, K/64, row_inner, pair_inner].
    return values.reshape(BLOCK_ROWS // 16, 16, BLOCK_K // 64, 2).trans(
        0, 2, 1, 3).reshape(BLOCK_ROWS, BLOCK_K // 32)


@triton.jit
def _swiglu_mx_quant(gate, up, mask, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Return E4M3 values, paired E8M0 scale bytes and the BF16 SwiGLU result."""
    # Native fused gate/up writes BF16 projections before its vector stage.
    # Preserve that rounding boundary even when keeping the values in UB.
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    value = (gate / (1.0 + tl.exp(-gate))) * up
    value = tl.where(mask, value, 0.0).to(tl.bfloat16)
    # Unlike swiglu_group_quant, this path uses floor(log2(amax)) - 8,
    # after BF16 rounding, and saturates values above the E4M3 finite range.
    exponents = (value.to(tl.uint16, bitcast=True).to(tl.int32) >> 7) & 255
    exponent = tl.max(exponents.reshape(BLOCK_M, BLOCK_N // 32, 32), axis=2)
    scale = tl.where(exponent == 255, 255, tl.maximum(exponent - 8, 0))
    # Form the inverse as FP32 bits. Exponent-zero BF16 groups (including
    # all-subnormal groups) quantize to zero; a nonfinite group gets NaNs.
    inverse_bits = tl.where(exponent == 0, 0,
                            tl.where(exponent == 255, 0x7fc00000, (254 - scale) << 23))
    inverse = inverse_bits.to(tl.int32).to(tl.float32, bitcast=True)
    grouped = value.to(tl.float32).reshape(BLOCK_M, BLOCK_N // 32, 32)
    scaled = (grouped * inverse[:, :, None]).to(tl.bfloat16).to(tl.float32)
    # Preserve NaNs while explicitly requesting the reference's satfinite cast.
    clipped = tl.where(scaled == scaled, tl.minimum(tl.maximum(scaled, -448.0), 448.0), scaled)
    quantized = clipped.to(tl.float8e4nv).reshape(BLOCK_M, BLOCK_N)
    return quantized, scale.to(tl.uint8), value


@triton.jit
def grouped_matmul_w4a8_swiglu_quant_compute(
    ios, args, tileid, tilecnt,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    WEIGHT_PACKED_K: tl.constexpr = 16,
):
    """One repeated worker over grouped M tiles and paired projection tiles.

    Inputs: X, packed W, group_list, scale_a, scale_b, active_experts,
    expert_depend. Outputs: gate_up, Y, Y_scale, Y_origin, expert.
    Slots 6 and 11 are scheduler dependency placeholders, with no data access.
    Args: four uint64 values [M, N, K, numGroups], where N is the full
    projection width and BLOCK_SIZE_N is a tile of the N/2 output width.
    group_list contains nondecreasing cumulative row endpoints, at most M.
    active_experts is INT32 [count, expert_id...], with unique valid IDs.
    Inactive groups and trailing capacity are untouched. Scale rows are padded
    to pairs of E8M0 bytes. SwiGLU uses BF16-rounded gate/up projections,
    evaluates in FP32 and rounds to BF16 in Y_origin before quantization.

    Events 0/1 protect Vector->L1->Cube weight and input-scale transfers;
    events 2/3 protect Cube->UB->Vector projection transfers. Both vector
    sub-blocks participate in every handshake, including workers with no work.
    """
    pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.uint64))
    x = tl.load(pointers).to(tl.pointer_type(tl.float8e4nv))
    weight = tl.load(pointers + 1).to(tl.pointer_type(tl.uint8))
    group_list = tl.load(pointers + 2).to(tl.pointer_type(tl.int64))
    scale_a = tl.load(pointers + 3).to(tl.pointer_type(tl.uint8))
    scale_b = tl.load(pointers + 4).to(tl.pointer_type(tl.uint8))
    active_experts = tl.load(pointers + 5).to(tl.pointer_type(tl.int32))
    gate_up = tl.load(pointers + 7).to(tl.pointer_type(tl.bfloat16))
    output = tl.load(pointers + 8).to(tl.pointer_type(tl.float8e4nv))
    output_scale = tl.load(pointers + 9).to(tl.pointer_type(tl.uint8))
    output_origin = tl.load(pointers + 10).to(tl.pointer_type(tl.bfloat16))
    params = args.to(tl.uint64).to(tl.pointer_type(tl.uint64))
    M = tl.load(params).to(tl.int64)
    N = tl.load(params + 1).to(tl.int64)
    K = tl.load(params + 2).to(tl.int64)
    num_groups = tl.load(params + 3).to(tl.int64)
    half_n = N // 2
    scale_stride = tl.cdiv(K, 64) * 2
    output_scale_stride = tl.cdiv(half_n, 64) * 2
    num_n_blocks = tl.cdiv(half_n, BLOCK_SIZE_N)
    task_id = tileid.to(tl.int64)
    task_count = tilecnt.to(tl.int64)
    active_count = tl.minimum(tl.maximum(tl.load(active_experts).to(tl.int64), 0), num_groups)

    gate_l1 = bl.alloc(tl.float8e4nv, [BLOCK_SIZE_K, BLOCK_SIZE_N], al.ascend_address_space.L1)
    up_l1 = bl.alloc(tl.float8e4nv, [BLOCK_SIZE_K, BLOCK_SIZE_N], al.ascend_address_space.L1)
    a_scale_l1 = bl.alloc(tl.uint8, [BLOCK_SIZE_M, BLOCK_SIZE_K // 32], al.ascend_address_space.L1)
    gate_scale_l1 = bl.alloc(tl.uint8, [BLOCK_SIZE_N, BLOCK_SIZE_K // 32], al.ascend_address_space.L1)
    up_scale_l1 = bl.alloc(tl.uint8, [BLOCK_SIZE_N, BLOCK_SIZE_K // 32], al.ascend_address_space.L1)
    gate_ub = bl.alloc(tl.float32, [BLOCK_SIZE_M // 2, BLOCK_SIZE_N], al.ascend_address_space.UB)
    up_ub = bl.alloc(tl.float32, [BLOCK_SIZE_M // 2, BLOCK_SIZE_N], al.ascend_address_space.UB)
    with al.scope(core_mode="cube"):
        al.sync_block_set("cube", "vector", 1, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3)
    with al.scope(core_mode="vector"):
        al.sync_block_set("vector", "cube", 3, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX)

    start_task = tl.full((), 0, tl.int64)
    for ordinal in range(active_count):
        group = tl.load(active_experts + ordinal + 1).to(tl.int64)
        valid_group = (group >= 0) & (group < num_groups)
        row_end = tl.load(group_list + group, mask=valid_group, other=0)
        row_start = tl.load(group_list + tl.maximum(group - 1, 0),
                            mask=valid_group & (group > 0), other=0)
        group_m = row_end - row_start
        total_blocks = tl.cdiv(group_m, BLOCK_SIZE_M) * num_n_blocks
        first_block = (task_id + task_count - start_task) % task_count
        for block in range(first_block, total_blocks, task_count):
            first_row = (block // num_n_blocks) * BLOCK_SIZE_M
            first_col = (block % num_n_blocks) * BLOCK_SIZE_N
            with al.scope(core_mode="vector"):
                for k_start in range(0, K, BLOCK_SIZE_K):
                    al.sync_block_wait("cube", "vector", 1, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3)
                    if al.sub_vec_id() == 0:
                        gate_w = _load_fp4_nz(weight, group, first_col, k_start, N, K,
                                              half_n - first_col, BLOCK_SIZE_N, BLOCK_SIZE_K,
                                            WEIGHT_PACKED_K)
                        al.copy(bl.to_buffer(gate_w, al.ascend_address_space.UB), gate_l1)
                        up_w = _load_fp4_nz(weight, group, half_n + first_col, k_start, N, K,
                                            half_n - first_col, BLOCK_SIZE_N, BLOCK_SIZE_K,
                                            WEIGHT_PACKED_K)
                        al.copy(bl.to_buffer(up_w, al.ascend_address_space.UB), up_l1)
                        local_rows = first_row + tl.arange(0, BLOCK_SIZE_M)
                        rows = row_start + local_rows
                        valid_rows = (local_rows < group_m) & (rows < M)
                        sa = _load_mx_scale_nz(scale_a, rows, valid_rows, k_start, K,
                                               scale_stride, BLOCK_SIZE_M, BLOCK_SIZE_K)
                        al.copy(bl.to_buffer(sa, al.ascend_address_space.UB), a_scale_l1)
                        cols = first_col + tl.arange(0, BLOCK_SIZE_N)
                        sg = _load_mx_scale_nz(scale_b, group * N + cols, cols < half_n,
                                               k_start, K, scale_stride, BLOCK_SIZE_N, BLOCK_SIZE_K)
                        al.copy(bl.to_buffer(sg, al.ascend_address_space.UB), gate_scale_l1)
                        su = _load_mx_scale_nz(scale_b, group * N + half_n + cols, cols < half_n,
                                               k_start, K, scale_stride, BLOCK_SIZE_N, BLOCK_SIZE_K)
                        al.copy(bl.to_buffer(su, al.ascend_address_space.UB), up_scale_l1)
                    al.sync_block_set("vector", "cube", 0, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1)

            with al.scope(core_mode="cube"):
                gate_acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), tl.float32)
                up_acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), tl.float32)
                for k_start in range(0, K, BLOCK_SIZE_K):
                    ks = k_start + tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
                    local_rows = first_row + tl.arange(0, BLOCK_SIZE_M)
                    rows = row_start + local_rows
                    valid_rows = (local_rows < group_m) & (rows < M)
                    a = tl.load(x + rows[:, None] * K + ks[None, :],
                                mask=valid_rows[:, None] & (ks[None, :] < K), other=0.0)
                    al.sync_block_wait("vector", "cube", 0, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1)
                    gate_acc = tl.dot_scaled(a, bl.to_tensor(a_scale_l1), "e4m3",
                                             bl.to_tensor(gate_l1), bl.to_tensor(gate_scale_l1), "e4m3",
                                             acc=gate_acc)
                    up_acc = tl.dot_scaled(a, bl.to_tensor(a_scale_l1), "e4m3",
                                           bl.to_tensor(up_l1), bl.to_tensor(up_scale_l1), "e4m3",
                                           acc=up_acc)
                    al.sync_block_set("cube", "vector", 1, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3)
                al.sync_block_wait("vector", "cube", 3, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX)
                al.fixpipe(gate_acc, gate_ub, dual_dst_mode=al.FixpipeDualDstMode.ROW_SPLIT)
                al.fixpipe(up_acc, up_ub, dual_dst_mode=al.FixpipeDualDstMode.ROW_SPLIT)
                al.sync_block_set("cube", "vector", 2, al.PIPE.PIPE_FIX, al.PIPE.PIPE_V)

            with al.scope(core_mode="vector"):
                al.sync_block_wait("cube", "vector", 2, al.PIPE.PIPE_FIX, al.PIPE.PIPE_V)
                local_rows = (first_row + al.sub_vec_id() * (BLOCK_SIZE_M // 2)
                              + tl.arange(0, BLOCK_SIZE_M // 2))
                rows = row_start + local_rows
                valid_rows = (local_rows < group_m) & (rows < M)
                cols = first_col + tl.arange(0, BLOCK_SIZE_N)
                mask = valid_rows[:, None] & (cols[None, :] < half_n)
                gate = bl.to_tensor(gate_ub)
                up = bl.to_tensor(up_ub)
                tl.store(gate_up + rows[:, None] * N + cols[None, :],
                         gate.to(tl.bfloat16), mask=mask)
                tl.store(gate_up + rows[:, None] * N + half_n + cols[None, :],
                         up.to(tl.bfloat16), mask=mask)
                quantized, scales, origin = _swiglu_mx_quant(
                    gate, up, mask,
                    BLOCK_SIZE_M // 2, BLOCK_SIZE_N)
                tl.store(output + rows[:, None] * half_n + cols[None, :], quantized, mask=mask)
                tl.store(output_origin + rows[:, None] * half_n + cols[None, :], origin, mask=mask)
                scale_cols = first_col // 32 + tl.arange(0, BLOCK_SIZE_N // 32)
                # Include the padded second scale byte: its masked group is all zero.
                tl.store(output_scale + rows[:, None] * output_scale_stride + scale_cols[None, :],
                         scales, mask=valid_rows[:, None] & (scale_cols[None, :] < output_scale_stride))
                al.sync_block_set("vector", "cube", 3, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX)
        start_task = (start_task + total_blocks) % task_count

    # Drain both reusable-buffer credits before the next scheduler task.
    with al.scope(core_mode="vector"):
        al.sync_block_wait("cube", "vector", 1, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3)
    with al.scope(core_mode="cube"):
        al.sync_block_wait("vector", "cube", 3, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX)
