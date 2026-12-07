# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named matmul compute for blade megakernel (one Graph node -> one op_id branch).
# Constexpr params are filled in by the matching ``codegen_<op>`` in
# ``models_blade/tasks/linear.py``; keep the two in sync.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton.extension.buffer.language as bl


@triton.jit
def _add_rms_norm_resident(
    x1_ptr, x2_ptr, gamma, y_ptr, x_out_ptr, rstd_out_ptr,
    row_base, row_end, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    EPSILON: tl.constexpr, REDUCE_GROUPS: tl.constexpr,
):
    rows = row_base + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < row_end) & (cols[None, :] < N)
    offsets = rows[:, None].to(tl.int64) * N + cols[None, :]
    x1 = tl.load(x1_ptr + offsets, mask=mask, other=0).to(tl.float32)
    x2 = tl.load(x2_ptr + offsets, mask=mask, other=0).to(tl.float32)
    z = x1 + x2
    tl.store(x_out_ptr + offsets, z.to(tl.bfloat16), mask=mask)
    scaled = (z * z) * (1.0 / N)
    accumulated = tl.zeros([BLOCK_M, 64], tl.float32)
    scaled_buffer = bl.to_buffer(scaled, al.ascend_address_space.UB)
    for group in tl.static_range(REDUCE_GROUPS):
        part = bl.to_tensor(bl.subview(
            scaled_buffer, [0, group * 64], [BLOCK_M, 64], [1, 1]), writable=False)
        accumulated = accumulated + part
    mean_sq = tl.sum(accumulated, axis=1)
    lanes = tl.arange(0, 64)
    variance = tl.where(lanes[None, :] == 0, mean_sq[:, None] + EPSILON, 1.0)
    inverse = 1.0 / tl.sqrt(variance)
    rstd = tl.sum(tl.where(lanes[None, :] == 0, inverse, 0.0), axis=1)
    tl.store(rstd_out_ptr + rows, rstd, mask=rows < row_end)
    y = (z * rstd[:, None]) * gamma[None, :]
    tl.store(y_ptr + offsets, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _add_rms_norm_block(
    x1_ptr, x2_ptr, gamma_ptr, y_ptr, x_out_ptr, rstd_out_ptr,
    row_base, row_end, N, REDUCTION_MODE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    EPSILON: tl.constexpr,
):
    CHUNK: tl.constexpr = BLOCK_N
    rows = row_base + tl.arange(0, BLOCK_M)
    row_mask = rows < row_end
    lanes = tl.arange(0, CHUNK)
    base = rows.to(tl.int64) * N
    sum_sq = tl.full([BLOCK_M], 0.0, tl.float32)
    REDUCE_N: tl.constexpr = 64 if REDUCTION_MODE == 2 else CHUNK
    lane_sums = tl.zeros([BLOCK_M, REDUCE_N], dtype=tl.float32)
    for col in tl.range(0, N, CHUNK):
        cols = col + lanes
        mask = row_mask[:, None] & (cols[None, :] < N)
        offs = base[:, None] + cols[None, :]
        x1 = tl.load(x1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        z = x1 + x2
        tl.store(x_out_ptr + offs, z.to(tl.bfloat16), mask=mask)
        square = z * z
        if REDUCTION_MODE == 1:
            sum_sq = sum_sq + tl.sum(square, axis=1)
        elif REDUCTION_MODE == 2:
            scaled_square = square * (1.0 / N)
            # Wider transfers retain the native sequence of additions for
            # each of the 64 reduction lanes.
            groups = tl.reshape(scaled_square, [BLOCK_M, CHUNK // 64, 64])
            for group in tl.static_range(CHUNK // 64):
                indices = tl.full([BLOCK_M, 1, 64], group, tl.int32)
                part = tl.reshape(tl.gather(groups, indices, axis=1), [BLOCK_M, 64])
                lane_sums = lane_sums + part
        else:
            lane_sums = lane_sums + square
    if REDUCTION_MODE == 1:
        rstd = tl.zeros([BLOCK_M], tl.float32)
        row_lanes = tl.arange(0, BLOCK_M)
        for index in tl.static_range(BLOCK_M):
            row_sum = tl.sum(tl.where(row_lanes == index, sum_sq, 0.0), axis=0)
            mean_sq = row_sum / N
            row_rstd = 1.0 / tl.sqrt(mean_sq + EPSILON)
            rstd = tl.where(row_lanes == index, row_rstd, rstd)
    else:
        mean_sq = tl.sum(lane_sums, axis=1)
        if REDUCTION_MODE == 0:
            mean_sq = mean_sq * (1.0 / N)
        reduction_lanes = tl.arange(0, REDUCE_N)
        variance = tl.where(reduction_lanes[None, :] == 0, mean_sq[:, None] + EPSILON, 1.0)
        inverse = 1.0 / tl.sqrt(variance)
        rstd = tl.sum(tl.where(reduction_lanes[None, :] == 0, inverse, 0.0), axis=1)
    tl.store(rstd_out_ptr + rows, rstd, mask=row_mask)
    for col in tl.range(0, N, CHUNK):
        cols = col + lanes
        mask = row_mask[:, None] & (cols[None, :] < N)
        offs = base[:, None] + cols[None, :]
        x1 = tl.load(x1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gamma = tl.load(gamma_ptr + cols, mask=cols < N, other=0.0).to(tl.float32)
        z = x1 + x2
        normalized = z * rstd[:, None]
        y = normalized * gamma[None, :]
        tl.store(y_ptr + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit
def add_rms_norm_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EPSILON: tl.constexpr,
    REDUCTION_MODE: tl.constexpr,
    RESIDENT_GROUPS: tl.constexpr = 0,
):
    """Fused add + RMS normalization compute kernel (Ascend C compatible).

    Computes:
        y = (x1 + x2) * rstd * gamma

    where:
        rstd = 1 / sqrt(mean((x1 + x2)^2) + EPSILON)

    Args:
        ios: pointer to IO tensor array [x1, x2, gamma, y, x, rstd]
        args: pointer to tiling data
        tileid: current tile/block index
        tilecnt: total number of tiles/blocks
        M/N and TILE_ROWS are loaded from the runtime packed args slot.
        BLOCK_M: resident row block size
        BLOCK_N: selected column chunk for the reduction mode
        REDUCTION_MODE: shape-selected accumulation and division order
        EPSILON: RMS normalization epsilon
    """
    # Keep the validated small-row reduction order while allowing wider
    # chunks for the accumulator-based modes used by larger prefill batches.
    tl.static_assert(REDUCTION_MODE != 1 or BLOCK_N == 64)
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        TILE_ROWS = tl.load(arg_ptr + 2)

        # Load tensor pointers from ios array
        x1_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        x2_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        gamma_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        y_ptr = tl.load((ios.to(tl.uint64) + 24).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        x_out_ptr = tl.load((ios.to(tl.uint64) + 32).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        rstd_out_ptr = tl.load((ios.to(tl.uint64) + 40).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.float32))

        row_start = tileid * TILE_ROWS
        row_end = tl.minimum(row_start + TILE_ROWS, M)
        if REDUCTION_MODE == 2 and RESIDENT_GROUPS > 0:
            gamma_cols = tl.arange(0, BLOCK_N)
            gamma = tl.load(gamma_ptr + gamma_cols, mask=gamma_cols < N, other=0).to(tl.float32)

        for row_base in tl.range(row_start, row_end, BLOCK_M):
            if REDUCTION_MODE == 2 and RESIDENT_GROUPS > 0:
                if N <= BLOCK_N:
                    _add_rms_norm_resident(
                        x1_ptr, x2_ptr, gamma, y_ptr, x_out_ptr,
                        rstd_out_ptr, row_base, row_end, N,
                        BLOCK_M, BLOCK_N, EPSILON, RESIDENT_GROUPS)
                else:
                    _add_rms_norm_block(
                        x1_ptr, x2_ptr, gamma_ptr, y_ptr, x_out_ptr,
                        rstd_out_ptr, row_base, row_end, N, REDUCTION_MODE,
                        BLOCK_M, BLOCK_N, EPSILON)
            else:
                _add_rms_norm_block(
                    x1_ptr, x2_ptr, gamma_ptr, y_ptr, x_out_ptr,
                    rstd_out_ptr, row_base, row_end, N, REDUCTION_MODE,
                    BLOCK_M, BLOCK_N, EPSILON)


@triton.jit
def rms_norm_rope_scatter_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_T: tl.constexpr,
    EPSILON: tl.constexpr,
):
    """Fused MLA rms_norm + rope scattered into a paged kv cache.

    One activation row holds ``[kv | kr]``: the leading ``RMS_HEAD`` fp32
    columns are normalized and quantized to E4M3, the trailing ``ROPE_HEAD``
    fp32 columns are rotated and written as bf16. Both land in the cache row
    that ``CacheIndex`` names for that source row, whose byte layout is::

        [0, RMS_HEAD)                     E4M3 kv
        [RMS_HEAD, SCALE_OFF)             bf16 kr
        [SCALE_OFF, SCALE_OFF + 4*tiles)  fp32 quant scale, one per BLOCK_N

    Ascend C splits that work across two consecutive core ids, so a Blade
    dispatch pairs two tiles per row window: ``tileid // 2`` picks the window
    and ``tileid % 2`` picks the half. The halves touch disjoint columns of
    the activation and disjoint bytes of the cache row.

    Rows are walked one at a time rather than in a compiled row block. Each
    row lands in whichever cache slot ``CacheIndex`` names for it, so a row
    block would have to build a vector of unrelated base addresses and store
    through it. Reading the slot as a scalar keeps every cache write a
    contiguous run at a computed base, which is what the Ascend C kernel
    does as well: it loops over rows and copies each one out on its own.

    Args:
        ios: pointer to [x, gamma, sin, cos, kv_cache, cache_index,
            kv_cache_update]. ``kv_cache`` is the in-place alias of the
            output and is never read.
        args: ROW, RMS_HEAD, ROPE_HEAD, TILE_ROWS, D_TILE.
        tileid: paired tile index; ``tileid % 2`` selects norm or rope.
        tilecnt: total paired tiles, always ``2 * cdiv(ROW, TILE_ROWS)``.
        BLOCK_N: compiled column block of the norm half. It doubles as the
            quant tile width, so one column block reduces to one scale and
            the cache row holds ``cdiv(RMS_HEAD, BLOCK_N)`` scales.
        BLOCK_R: compiled block over the whole rope width; its halves
            index the de-interleaved pairs.
        BLOCK_T: compiled bound on the quant tiles one cache row holds, so
            a row's scales leave as one contiguous run.
        EPSILON: rms epsilon, added after the mean like Ascend C does.
    """
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        ROW = tl.load(arg_ptr + 0)
        RMS_HEAD = tl.load(arg_ptr + 1)
        ROPE_HEAD = tl.load(arg_ptr + 2)
        TILE_ROWS = tl.load(arg_ptr + 3)
        D_TILE = tl.load(arg_ptr + 4)

        width = RMS_HEAD + ROPE_HEAD
        scale_off = RMS_HEAD + ROPE_HEAD * 2

        base = ios.to(tl.uint64)
        x_ptr = tl.load(base.to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.float32))
        gamma_ptr = tl.load((base + 8).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.bfloat16))
        sin_ptr = tl.load((base + 16).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.bfloat16))
        cos_ptr = tl.load((base + 24).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.bfloat16))
        # ios + 32 is the cache input; it aliases the output and is never read.
        index_ptr = tl.load((base + 40).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.int64))
        cache = tl.load((base + 48).to(tl.pointer_type(tl.int64))).to(tl.uint64)

        # Three views of one cache row, each based at its own byte offset so
        # a slot index scales by the pitch measured in that view's elements.
        kv_ptr = cache.to(tl.pointer_type(tl.float8e4nv))
        kr_ptr = (cache + RMS_HEAD.to(tl.uint64)).to(
            tl.pointer_type(tl.bfloat16))
        scale_ptr = (cache + scale_off.to(tl.uint64)).to(
            tl.pointer_type(tl.float32))
        kr_pitch = D_TILE // 2
        scale_pitch = D_TILE // 4

        row_block = tileid // 2
        is_rope = tileid % 2
        row_start = row_block.to(tl.int64) * TILE_ROWS
        row_end = tl.minimum(row_start + TILE_ROWS, ROW)

        if is_rope == 0:
            avg_factor = 1.0 / RMS_HEAD.to(tl.float32)
            tile_offs = tl.arange(0, BLOCK_T)
            num_tiles = (RMS_HEAD + BLOCK_N - 1) // BLOCK_N
            tile_mask = tile_offs < num_tiles
            for row in tl.range(row_start, row_end):
                # A scalar slot, so every write below is a contiguous run at
                # a computed base rather than a vector of base addresses.
                slot = tl.load(index_ptr + row)
                x_row = x_ptr + row * width

                sum_sq = tl.zeros([BLOCK_N], dtype=tl.float32)
                for col in tl.range(0, RMS_HEAD, BLOCK_N):
                    cols = col + tl.arange(0, BLOCK_N)
                    mask = cols < RMS_HEAD
                    x = (
                        tl.load(x_row + cols, mask=mask, other=0.0)
                        .to(tl.bfloat16)
                        .to(tl.float32)
                    )
                    sum_sq += x * x

                # Ascend C takes sqrt then divides; mirror that rather than
                # multiplying by a reciprocal, which rounds differently.
                denom = tl.sqrt(tl.sum(sum_sq) * avg_factor + EPSILON)

                # A row's scales are collected here and stored once below,
                # because they sit contiguously in the cache row.
                scales = tl.zeros([BLOCK_T], dtype=tl.float32)
                kv_row = kv_ptr + slot * D_TILE
                for col in tl.range(0, RMS_HEAD, BLOCK_N):
                    cols = col + tl.arange(0, BLOCK_N)
                    mask = cols < RMS_HEAD
                    x = (
                        tl.load(x_row + cols, mask=mask, other=0.0)
                        .to(tl.bfloat16)
                        .to(tl.float32)
                    )
                    gamma = tl.load(gamma_ptr + cols, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    y = ((x / denom) * gamma).to(tl.bfloat16).to(tl.float32)

                    # One scale per column block, clamped exactly like the
                    # per-tile quantizer so an all-zero tile stays finite.
                    amax = tl.maximum(tl.max(tl.abs(y)), 1e-4)
                    # FP32-rounded 1/448 (FP8 E4M3 maximum finite value). Multiply
                    # by the reciprocal to match AscendC Muls rounding, not division.
                    alpha = tl.full((), 0.0022321429569274187, tl.float32)
                    scale = amax * alpha
                    tl.store(kv_row + cols,
                             (y / scale).to(tl.float8e4nv), mask=mask)
                    scales = tl.where(tile_offs == col // BLOCK_N,
                                      scale, scales)

                tl.store(scale_ptr + slot * scale_pitch + tile_offs,
                         scales, mask=tile_mask)
        else:
            half = ROPE_HEAD // 2
            # BLOCK_R spans the whole rope width; its halves index the
            # de-interleaved pairs and the cache row's two output halves.
            HALF_R: tl.constexpr = BLOCK_R // 2
            offs = tl.arange(0, BLOCK_R)
            half_offs = tl.arange(0, HALF_R)
            span_mask = offs < ROPE_HEAD
            mask = half_offs < half
            for row in tl.range(row_start, row_end):
                slot = tl.load(index_ptr + row)

                # Read the interleaved rope span contiguously and split the
                # pairs apart, rather than gathering every other element: a
                # strided lane index spans twice the block it is sized for.
                span = (
                    tl.load(
                        x_ptr + row * width + RMS_HEAD + offs, mask=span_mask, other=0.0
                    )
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                even, odd = tl.split(tl.reshape(span, (HALF_R, 2)))

                # Half-width lanes from here on, so no load reaches past the
                # end of a cos or sin row.
                c_row = row * ROPE_HEAD
                cos_lo = tl.load(cos_ptr + c_row + half_offs,
                                 mask=mask, other=0.0).to(tl.float32)
                cos_hi = tl.load(cos_ptr + c_row + half + half_offs,
                                 mask=mask, other=0.0).to(tl.float32)
                sin_lo = tl.load(sin_ptr + c_row + half_offs,
                                 mask=mask, other=0.0).to(tl.float32)
                sin_hi = tl.load(sin_ptr + c_row + half + half_offs,
                                 mask=mask, other=0.0).to(tl.float32)

                # Ascend C folds the minus sign into the low half of sin and
                # adds; subtracting from the unmodified sin is the same value.
                out_lo = (even * cos_lo - odd * sin_lo).to(tl.bfloat16)
                out_hi = (odd * cos_hi + even * sin_hi).to(tl.bfloat16)

                # Match SplitHalfToInterleavedBf16 in the AscendC reference.
                rotated = tl.reshape(tl.join(out_lo, out_hi), (BLOCK_R,))
                kr_row = kr_ptr + slot * kr_pitch
                tl.store(kr_row + offs, rotated, mask=span_mask)


@triton.jit
def indexer_rope_compute(ios, args, tileid, tilecnt, BLOCK_N: tl.constexpr):
    """Interleaved BF16 RoPE: head=128, rotary prefix=64, compact cache=64.

    ABI: M,QH,KH,QS,KS,CS,QOS,KOS,P,TILE_ROWS (int32 element strides).
    Load contiguous ranges and rearrange pairs on chip. Repeated cache
    indices and XOR partner addresses lower to SIMT indirect loads, which
    faulted in the A5 mixed megakernel reproducer.
    """
    tl.static_assert(BLOCK_N == 128)
    with al.scope(core_mode="vector"):
        ap = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(ap + 0)
        QH = tl.load(ap + 1)
        KH = tl.load(ap + 2)
        QS = tl.load(ap + 3).to(tl.int64)
        KS = tl.load(ap + 4).to(tl.int64)
        CS = tl.load(ap + 5).to(tl.int64)
        QOS = tl.load(ap + 6).to(tl.int64)
        KOS = tl.load(ap + 7).to(tl.int64)
        P = tl.load(ap + 8)
        TILE_ROWS = tl.load(ap + 9)
        ip = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        pos_ptr = tl.load(ip + 0).to(tl.pointer_type(tl.int64))
        q_ptr = tl.load(ip + 1).to(tl.pointer_type(tl.bfloat16))
        k_ptr = tl.load(ip + 2).to(tl.pointer_type(tl.bfloat16))
        cache_ptr = tl.load(ip + 3).to(tl.pointer_type(tl.bfloat16))
        qo_ptr = tl.load(ip + 4).to(tl.pointer_type(tl.bfloat16))
        ko_ptr = tl.load(ip + 5).to(tl.pointer_type(tl.bfloat16))
        pairs = tl.arange(0, 32)
        cols = tl.arange(0, 64)
        start = tileid.to(tl.int64) * TILE_ROWS
        end = tl.minimum(start + TILE_ROWS, M)
        for row in tl.range(start, end):
            position = tl.load(pos_ptr + row)
            valid = (position >= 0) & (position < P)
            cos = tl.load(cache_ptr + position * CS + pairs,
                          mask=valid, other=0).to(tl.float32)
            sin = tl.load(cache_ptr + position * CS + 32 + pairs,
                          mask=valid, other=0).to(tl.float32)
            for head in tl.range(0, QH):
                h = head.to(tl.int64)
                offset = row * QS + h * 128
                raw = tl.load(q_ptr + offset + cols, mask=valid, other=0)
                nope = tl.load(q_ptr + offset + 64 + cols, mask=valid, other=0)
                even, odd = tl.split(tl.reshape(raw.to(tl.float32), (32, 2)))
                out_even = even * cos - odd * sin
                out_odd = odd * cos + even * sin
                result = tl.reshape(tl.join(out_even, out_odd), (64,)).to(tl.bfloat16)
                out_offset = row * QOS + h * 128
                tl.store(qo_ptr + out_offset + cols, result, mask=valid)
                tl.store(qo_ptr + out_offset + 64 + cols, nope, mask=valid)
            for head in tl.range(0, KH):
                h = head.to(tl.int64)
                offset = row * KS + h * 128
                raw = tl.load(k_ptr + offset + cols, mask=valid, other=0)
                nope = tl.load(k_ptr + offset + 64 + cols, mask=valid, other=0)
                even, odd = tl.split(tl.reshape(raw.to(tl.float32), (32, 2)))
                out_even = even * cos - odd * sin
                out_odd = odd * cos + even * sin
                result = tl.reshape(tl.join(out_even, out_odd), (64,)).to(tl.bfloat16)
                out_offset = row * KOS + h * 128
                tl.store(ko_ptr + out_offset + cols, result, mask=valid)
                tl.store(ko_ptr + out_offset + 64 + cols, nope, mask=valid)


@triton.jit
def _rms_ptr(ios, slot: tl.constexpr, dtype: tl.constexpr):
    return tl.load((ios.to(tl.uint64) + slot * 8).to(tl.pointer_type(tl.int64))).to(
        tl.pointer_type(dtype)
    )


@triton.jit
def rms_norm_compute(
    ios,
    args,
    tileid,
    tilecnt,
    DTYPE: tl.constexpr,
    EPSILON: tl.constexpr,
    WRITE_RSTD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CACHE_N: tl.constexpr,
):
    with al.scope(core_mode="vector"):
        p = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M, N, TILE_ROWS = tl.load(p), tl.load(p + 1), tl.load(p + 2)
        STRIDE, OFFSET, HEADS = tl.load(p + 3), tl.load(p + 4), tl.load(p + 5)
        x, gamma, y = (
            _rms_ptr(ios, 0, DTYPE),
            _rms_ptr(ios, 1, DTYPE),
            _rms_ptr(ios, 2, DTYPE),
        )
        if WRITE_RSTD:
            rstd_out = _rms_ptr(ios, 3, tl.float32)
        features = tl.arange(0, BLOCK_N)
        avg_factor = 1.0 / N.to(tl.float32)
        # Python tiling sets tilecnt = ceil_div(M, TILE_ROWS); these are
        # logical tasks, not physical cores. Their row intervals cover [0,M).
        first = tileid.to(tl.int64) * TILE_ROWS
        for row in tl.range(first, tl.minimum(first + TILE_ROWS, M)):
            # STRIDE is between tokens; heads are adjacent within a token.
            source_row = OFFSET.to(tl.int64) + (row // HEADS) * STRIDE + (row % HEADS) * N
            mean_square = tl.full((), 0.0, tl.float32)
            if CACHE_N:
                # Codegen enables caching only when gamma.numel() == N <=
                # BLOCK_N, so the cached row and the output loop both fit.
                cached = tl.load(x + source_row + features, features < N, other=0.0).to(
                    tl.float32
                )
                mean_square = tl.sum((cached * cached) * avg_factor, axis=0)
            else:
                # Reduce once after accumulating the column lanes. Adding
                # rounded chunk sums can shift long rows across BF16 midpoints.
                partial_sum = tl.full((BLOCK_N,), 0.0, tl.float32)
                for start in tl.range(0, N, BLOCK_N):
                    cols = start + features
                    value = tl.load(x + source_row + cols, cols < N, other=0.0).to(
                        tl.float32
                    )
                    partial_sum += (value * value) * avg_factor
                mean_square = tl.sum(partial_sum, axis=0)
            rstd = 1.0 / tl.sqrt(mean_square + EPSILON)
            if WRITE_RSTD:
                tl.store(rstd_out + row, rstd)
            for start in tl.range(0, N, BLOCK_N):
                cols = start + features
                if CACHE_N:
                    value = cached
                else:
                    value = tl.load(x + source_row + cols, cols < N, other=0.0).to(
                        tl.float32
                    )
                weight = tl.load(gamma + cols, cols < N, other=0.0)
                normalized = value * rstd
                if DTYPE.is_fp16():
                    # AscendC half path rounds x*rstd before multiplying gamma.
                    result = normalized.to(tl.float16) * weight
                else:
                    # BF16 and FP32 keep x*rstd*gamma in FP32 until the store.
                    result = normalized * weight.to(tl.float32)
                tl.store(y + row * N + cols, result.to(DTYPE), cols < N)
