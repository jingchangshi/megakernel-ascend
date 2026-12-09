# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Cube-only NZ matmul and contiguous-NK matmul."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton.extension.buffer.language as bl
import triton.language.extra.tla as tla

MX_BLOCK_SIZE = tl.constexpr(32)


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


@tl.core.builtin
def _load_mxfp8_nz(src, dst, _semantic=None):
    """Copy already-NZ weight slabs directly from GM to L1, without conversion."""
    _semantic.builder.create_hivm_load(src.handle, dst.handle)


@tla.jit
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
    K_TAIL: tl.constexpr,
    M_SIZE: tl.constexpr,
    N_SIZE: tl.constexpr,
    K_SIZE: tl.constexpr,
):
    """NZ/FP32 MX matmul using upstream L1-to-Cube microscaling transfers."""
    tl.static_assert(WEIGHT_NZ and not WEIGHT_NK and not OUTPUT_BF16)
    tl.static_assert(BLOCK_SIZE_M % 16 == 0)
    tl.static_assert(BLOCK_SIZE_N % 32 == 0)
    tl.static_assert(BLOCK_SIZE_K % 64 == 0)
    tl.static_assert(L1_BLOCK_SIZE_K % BLOCK_SIZE_K == 0)
    with tla.scope.cube():
        ap = args.to(tl.pointer_type(tl.int32))
        m = M_SIZE
        n = N_SIZE
        k = K_SIZE
        tm = tl.load(ap + 3)
        tn = tl.load(ap + 4)
        tiles_n = tl.load(ap + 5)
        ip = ios.to(tl.pointer_type(tl.int64))
        x = tl.load(ip).to(tl.pointer_type(tl.float8e4nv))
        w = tl.load(ip + 1).to(tl.pointer_type(tl.float8e4nv))
        xs = tl.load(ip + 2).to(tl.pointer_type(tl.uint8))
        ws = tl.load(ip + 3).to(tl.pointer_type(tl.uint8))
        y = tl.load(ip + 4).to(tl.pointer_type(tl.float32))
        row0 = (tileid // tiles_n).to(tl.int64) * tm
        col0 = (tileid % tiles_n).to(tl.int64) * tn
        row_end = tl.minimum(m, row0 + tm)
        col_end = tl.minimum(n, col0 + tn)
        scale_stride = tl.cdiv(k, 64) * 2
        # MMADMX owns the L1-to-L0 slicing and its internal ping/pong buffers.
        a_l1 = tla.alloc((L1_BLOCK_SIZE_K // 32, BLOCK_SIZE_M // 16, 16, 32), tl.float8e4nv, 'l1')
        b_l1 = tla.alloc((BLOCK_SIZE_N // 32, L1_BLOCK_SIZE_K // 16, 16, 32), tl.float8e4nv, 'l1')
        sa_l1 = tla.alloc((BLOCK_SIZE_M // 16, L1_BLOCK_SIZE_K // 64, 16, 2), tl.uint8, 'l1')
        sb_l1 = tla.alloc((BLOCK_SIZE_N // 16, L1_BLOCK_SIZE_K // 64, 16, 2), tl.uint8, 'l1')
        if K_SIZE > L1_BLOCK_SIZE_K:
            tla.annotate_multi_buffer(a_l1, 2)
        if K_SIZE > L1_BLOCK_SIZE_K:
            tla.annotate_multi_buffer(b_l1, 2)
        if K_SIZE > L1_BLOCK_SIZE_K:
            tla.annotate_multi_buffer(sa_l1, 2)
        if K_SIZE > L1_BLOCK_SIZE_K:
            tla.annotate_multi_buffer(sb_l1, 2)
        acc = tla.alloc((BLOCK_SIZE_N // 16, BLOCK_SIZE_M // 16, 16, 16), tl.float32, 'l0c')
        for row in range(row0, row_end, BLOCK_SIZE_M):
            if M_SIZE <= BLOCK_SIZE_M:
                active_m: tl.constexpr = M_SIZE
            elif M_SIZE % BLOCK_SIZE_M == 0:
                active_m: tl.constexpr = BLOCK_SIZE_M
            else:
                active_m = tl.minimum(BLOCK_SIZE_M, row_end - row)
            for col in range(col0, col_end, BLOCK_SIZE_N):
                if N_SIZE % BLOCK_SIZE_N == 0:
                    active_n: tl.constexpr = BLOCK_SIZE_N
                else:
                    active_n = tl.minimum(BLOCK_SIZE_N, col_end - col)
                # Keep initialization out of the steady-state loop so the
                # compiler can pipeline its loads and accumulating MMADMX.
                for phase in tl.static_range(2):
                    for ki in range(0 if phase == 0 else L1_BLOCK_SIZE_K,
                                    min(K_SIZE, L1_BLOCK_SIZE_K) if phase == 0 else K_SIZE,
                                    L1_BLOCK_SIZE_K):
                        if K_TAIL == 0:
                            active_k: tl.constexpr = L1_BLOCK_SIZE_K
                        else:
                            active_k = tl.minimum(L1_BLOCK_SIZE_K, k - ki)
                        a_gm = tla.view(x + row * k + ki, (active_m, active_k), strides=(k, 1))
                        tla.load_gm_to_l1(a_gm, a_l1)
                        b_gm = tla.view(w + (col // 32) * k * 32 + ki * 32,
                                        (active_n // 32, active_k * 32), strides=(k * 32, 1))
                        b_dma = tla.reshape(b_l1, (BLOCK_SIZE_N // 32, L1_BLOCK_SIZE_K * 32))
                        # The tail occupies a prefix of each NZ slab; retain
                        # the full slab pitch expected by the native MMADMX.
                        b_active = tla.subview(b_dma, (0, 0), (active_n // 32, active_k * 32))
                        _load_mxfp8_nz(b_gm, b_active)
                        sa_gm = tla.view(xs + row * scale_stride + ki // 32,
                                         (active_m, active_k // 32), strides=(scale_stride, 1))
                        sb_gm = tla.view(ws + col * scale_stride + ki // 32,
                                         (active_n, active_k // 32), strides=(scale_stride, 1))
                        tla.load_gm_to_l1_mx_scale(sa_gm, sa_l1)
                        tla.load_gm_to_l1_mx_scale(sb_gm, sb_l1)
                        if K_TAIL > 0 and ki + L1_BLOCK_SIZE_K > k:
                            if phase == 0:
                                tla.cube.mmad_mx(a_l1, b_l1, sa_l1, sb_l1, acc, real_k=K_TAIL, clear_accum=True)
                            else:
                                tla.cube.mmad_mx(a_l1, b_l1, sa_l1, sb_l1, acc, real_k=K_TAIL)
                        else:
                            if phase == 0:
                                tla.cube.mmad_mx(a_l1, b_l1, sa_l1, sb_l1, acc, clear_accum=True)
                            else:
                                tla.cube.mmad_mx(a_l1, b_l1, sa_l1, sb_l1, acc)
                dst = tla.view(y + row * n + col, (active_m, active_n), strides=(n, 1))
                tla.store_l0c_to_gm(acc, dst, tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND))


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
