# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Quant Lightning Indexer compute for the Blade megakernel."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton.extension.buffer.language as bl
import triton.language.extra.tla as tla
from triton.language.core import builtin


@triton.jit
def _qli_round_score(score):
    # Native ReduceSumFinalize uses CAST_ROUND: finite BF16 midpoints
    # round away from zero. A one-bin change here changes TopK membership.
    bits = score.to(tl.uint32, bitcast=True)
    midpoint = (bits & 0xffff) == 0x8000
    finite = (bits & 0x7fffffff) < 0x7f800000
    bits = tl.where(midpoint & finite, bits + 1, bits)
    return bits.to(tl.float32, bitcast=True).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _qli_score_codes(scores, COMPACT: tl.constexpr):
    bits = scores.to(tl.int32, bitcast=True)
    magnitude = bits & 0x7fffffff
    bits = tl.where(magnitude == 0, 0, bits)
    ordered = bits ^ ((bits >> 31) & 0x7fffffff)
    if COMPACT:
        codes = ((ordered >> 16) + 32768).to(tl.uint32)
    else:
        codes = ordered.to(tl.uint32) ^ 0x80000000
    return tl.where(magnitude <= 0x7f800000, codes, 0)


@triton.jit
def _qli_bin16(counts, rank, zero):
    lanes = tl.arange(0, 16) + zero
    prefix = counts
    for shift in tl.static_range(4):
        step = 1 << shift
        prefix += tl.where(lanes >= step, tl.gather(prefix, tl.maximum(lanes - step, 0), 0), 0)
    selected = tl.min(tl.where(prefix >= rank, lanes, 15), 0)
    return selected, tl.sum(tl.where(lanes < selected, counts, 0), 0)


@triton.jit
def _qli_histogram_bin(counts, rank, zero):
    groups = tl.sum(tl.reshape(counts, (16, 16)), 1)
    group, preceding = _qli_bin16(groups, rank, zero)
    local = tl.gather(counts, group * 16 + tl.arange(0, 16), 0)
    lane, before_lane = _qli_bin16(local, rank - preceding, zero)
    return group * 16 + lane, preceding + before_lane


@builtin
def _qli_tla_ub(buf, _semantic=None):
    """Alias a BL allocation in a TLA SIMD scope of an ordinary TD export."""
    from triton._C.libtriton.ascend import ir
    from triton.language.extra.tla.builder import setup_unified_builder

    builder = _semantic.builder
    if not hasattr(builder, "create_simd_ave_vsqz"):
        setup_unified_builder(builder, ir.tla_builder(buf.handle.get_context(), builder.options.arch))
    return tla.buffer(buf.handle, tla.buffer_type(tuple(buf.shape), buf.dtype, "ub"))


@triton.jit
def _qli_stage_merge(scores, keys, old_codes, history_count, start, end, zero, COMPACT: tl.constexpr):
    CODE: tl.constexpr = tl.uint16 if COMPACT else tl.uint32
    history = tl.cdiv(history_count, 256) * 256
    lanes = tl.arange(0, 256) + zero
    for block in tl.range(0, history, 256):
        previous = tl.gather(bl.to_tensor(old_codes), block + lanes, 0)
        dst = bl.subview(keys, (block // 16, 0), (16, 16), (1, 1))
        values = tl.where(block + lanes < history_count, previous, 0).to(CODE)
        al.copy(bl.to_buffer(tl.reshape(values, (16, 16)), al.ascend_address_space.UB), dst)
    for block in tl.range(0, end - start, 256):
        offsets = start + block + lanes
        values = tl.load(scores + offsets, offsets < end, other=0)
        if COMPACT:
            vals = values
        else:
            vals = tl.where(offsets < end, _qli_score_codes(values, False), 0)
        dst = bl.subview(keys, ((history + block) // 16, 0), (16, 16), (1, 1))
        al.copy(bl.to_buffer(tl.reshape(vals.to(CODE), (16, 16)), al.ascend_address_space.UB), dst)
    return history


@triton.jit
def _qli_threshold(keys, first, available, count, zero, COMPACT: tl.constexpr):
    lanes = tl.arange(0, 256) + zero
    threshold = zero.to(tl.uint32)
    remaining = count
    eligible = zero
    BYTES: tl.constexpr = 2 if COMPACT else 4
    for byte in tl.static_range(BYTES - 1, -1, -1):
        counts = tl.full((256,), zero, tl.int32)
        for block in tl.range(0, available, 256):
            src = bl.subview(keys, ((first + block) // 16, 0), (16, 16), (1, 1))
            vals = tl.reshape(bl.to_tensor(src), (256,)).to(tl.uint32)
            valid = (vals != 0) & (block + lanes < available)
            if byte < BYTES - 1:
                valid &= (vals >> (8 * (byte + 1))) == (threshold >> (8 * (byte + 1)))
            bins = tl.where(valid, 255 - ((vals >> (8 * byte)) & 255), 0).to(tl.int32)
            counts += tl.histogram(bins, 256) - tl.where(lanes == 0, tl.sum((~valid).to(tl.int32), 0), 0)
        if byte == BYTES - 1:
            eligible = tl.minimum(count, tl.sum(counts, 0))
            remaining = eligible
        bucket, before = _qli_histogram_bin(counts, tl.maximum(1, remaining), zero)
        threshold |= (255 - bucket).to(tl.uint32) << (8 * byte)
        remaining -= before
    return threshold, eligible


@triton.jit
def _qli_collect(scores, output, keys, first, old_ids, old_codes, new_ids, new_codes,
                 history_count, start, end, count, zero, COMPACT: tl.constexpr,
                 MERGING: tl.constexpr, FINAL: tl.constexpr):
    # Keep the GM transfer and the TLA SIMD collection in the same JIT helper.
    if MERGING:
        history = _qli_stage_merge(scores, keys, old_codes, history_count, start, end, zero, COMPACT)
        available = history + end - start
    else:
        history = zero
        available = end
    threshold, eligible = _qli_threshold(keys, first, available, count, zero, COMPACT)

    # A register contains 64 indices. Select both streams with the same mask.
    # Only intermediate merges carry score codes forward to the next chunk.
    codes = tla.reshape(_qli_tla_ub(keys), (keys.shape[0] * 16,))
    old_ids = _qli_tla_ub(old_ids)
    dst_ids = _qli_tla_ub(new_ids)
    dst_codes = _qli_tla_ub(new_codes)
    tally = tla.alloc((1,), tl.int32, space="ub")
    written = zero
    for phase in tl.static_range(2):
        for part in tl.static_range(2 if MERGING else 1):
            if MERGING and part == 0:
                begin, end = zero, history
            else:
                begin, end = history, available
            for pos in tl.range(begin, end, 64):
                if written < eligible:
                    with tla.scope.simd():
                        if COMPACT:
                            half = tla.simd.vlds(codes[first + pos], dist="UNPK_B16")
                            vals = tla.simd.vunpack(half, tl.uint32, part=tla.simd.PART.EVEN)
                        else:
                            vals = tla.simd.vlds(codes[first + pos])
                        valid = tla.simd.tail_mask(tl.minimum(64, available - pos))
                        valid = tla.simd.vcmps(vals, 0, valid, op=tla.simd.CMP.NE)
                        if phase == 0:
                            hits = tla.simd.vcmps(vals, threshold, valid, op=tla.simd.CMP.UGT)
                        else:
                            hits = tla.simd.vcmps(vals, threshold, valid, op=tla.simd.CMP.EQ)
                        if MERGING and part == 0:
                            indices = tla.simd.vlds(old_ids[pos])
                        else:
                            indices = tla.simd.vci(start + pos - history)
                        size = tla.simd.vcadd(tla.simd.vdup(1, tl.int32), hits)
                        # A normal UB vector store needs an aligned address. Rotate the
                        # packed lanes into the two aligned registers touched by this append.
                        base = (written // 64) * 64
                        offset = written - base
                        lane = tla.simd.vci(-offset)
                        source = tla.simd.vand(lane, tla.simd.vdup(63, tl.int32))
                        order = tla.simd.vbitcast(source, "uint32")
                        packed_ids = tla.simd.vselr(tla.simd.vsqz(indices, hits), order)
                        if not FINAL:
                            packed_codes = tla.simd.vselr(tla.simd.vsqz(vals, hits), order)
                        in_range = tla.simd.vcmp(source, tla.simd.vdupv(size), op=tla.simd.CMP.LT)
                        active = tla.simd.vcmps(source, eligible - written, in_range, op=tla.simd.CMP.LT)
                        first_mask = tla.simd.vcmps(lane, 0, active, op=tla.simd.CMP.GE)
                        tla.simd.vsts(dst_ids[base], packed_ids, mask=first_mask)
                        if not FINAL:
                            tla.simd.vsts(dst_codes[base], packed_codes, mask=first_mask)
                        if base + 64 < eligible:
                            next_mask = tla.simd.vcmps(lane, 0, active, op=tla.simd.CMP.LT)
                            tla.simd.vsts(dst_ids[base + 64], packed_ids, mask=next_mask)
                            if not FINAL:
                                tla.simd.vsts(dst_codes[base + 64], packed_codes, mask=next_mask)
                        tla.simd.vsts(tally[0], size, dist="ONEPT_B32")
                        tla.simd.membar("VST_LD")
                    written = tl.minimum(eligible, written + tla.load_scalar(tally))
    with tla.scope.simd():
        tla.simd.membar("VST_VLD")
    if FINAL:
        lanes = tl.arange(0, new_ids.shape[0])
        ids = bl.to_tensor(new_ids)
        tl.store(output + lanes, tl.where(lanes < written, ids, 0x7fffffff), mask=lanes < count)
    return written


@triton.jit
def _qli_topk(scores, local_codes, local_row, output, visible, count, zero, KEEP: tl.constexpr,
              CAP: tl.constexpr, LOCAL_CAP: tl.constexpr, COMPACT: tl.constexpr):
    ids_b = bl.alloc(tl.int32, [KEEP], al.ascend_address_space.UB)
    if LOCAL_CAP:
        # These keys were encoded at score production. No staging or merge history.
        _qli_collect(scores, output, local_codes, local_row * LOCAL_CAP, ids_b, None, ids_b, ids_b,
                    zero, zero, visible, count, zero, True, False, True)
    else:
        CHUNK: tl.constexpr = 16384 if COMPACT else 6144
        CODE: tl.constexpr = tl.uint16 if COMPACT else tl.uint32
        # CAP bounds S2 only when smaller than CHUNK. Otherwise streaming is required.
        NEW: tl.constexpr = min(CHUNK, CAP)
        EXTENT: tl.constexpr = NEW + (KEEP if CAP >= CHUNK else 0)
        keys = bl.alloc(CODE, [EXTENT // 16, 16], al.ascend_address_space.UB)
        ids_a = bl.alloc(tl.int32, [KEEP], al.ascend_address_space.UB)
        codes_a = bl.alloc(tl.uint32, [KEEP], al.ascend_address_space.UB)
        codes_b = bl.alloc(tl.uint32, [KEEP], al.ascend_address_space.UB)
        history_count = zero
        final_start = ((visible - 1) // CHUNK) * CHUNK
        for start in tl.range(0, final_start, CHUNK):
            if (start // CHUNK) % 2 == 0:
                history_count = _qli_collect(scores, output, keys, zero, ids_a, codes_a, ids_b, codes_b,
                                            history_count, start, start + CHUNK, count, zero, COMPACT, True, False)
            else:
                history_count = _qli_collect(scores, output, keys, zero, ids_b, codes_b, ids_a, codes_a,
                                            history_count, start, start + CHUNK, count, zero, COMPACT, True, False)
        if (final_start // CHUNK) % 2 == 0:
            _qli_collect(scores, output, keys, zero, ids_a, codes_a, ids_b, codes_b,
                        history_count, final_start, visible, count, zero, COMPACT, True, True)
        else:
            _qli_collect(scores, output, keys, zero, ids_b, codes_b, ids_a, codes_a,
                        history_count, final_start, visible, count, zero, COMPACT, True, True)


@triton.jit
def _qli_visible(actual_q, actual_k, query, s2, mode):
    return tl.maximum(0, tl.minimum(s2, tl.where(mode == 3, actual_k - actual_q + query + 1, actual_k)))


@triton.jit
def _qli_accumulate(slot, head, factors, factor_index, acc, BLOCK_S2: tl.constexpr, IS_INT8: tl.constexpr):
    src = bl.subview(slot, (head, 0), (1, BLOCK_S2), (1, 1))
    value = tl.maximum(tl.reshape(bl.to_tensor(src), (BLOCK_S2,)).to(tl.float32), 0.0)
    if IS_INT8:
        value = (value * (1.0 / 1024.0)).to(tl.float16).to(tl.float32)
    factor = tl.gather(factors, tl.broadcast_to(factor_index, (1,)), 0)
    return tl.fma(value, factor, acc)


@triton.jit
def _qli_prepare_factors(
    factors_ub, weight_ptr, query_scale_ptr, row_base, split, valid_rows, HEADS: tl.constexpr,
    HALF_ROWS: tl.constexpr, BLOCK_G: tl.constexpr, IS_INT8: tl.constexpr, UB: tl.constexpr,
):
    sub = al.sub_vec_id().to(tl.int32)
    for r in tl.static_range(HALF_ROWS):
        row_offset = sub * split + r
        heads = tl.arange(0, BLOCK_G)
        valid = (r < split) & (row_offset < valid_rows) & (heads < HEADS)
        off = (row_base + row_offset) * HEADS + heads
        factors = (tl.load(weight_ptr + off, valid, other=0).to(tl.float32) *
                   tl.load(query_scale_ptr + off, valid, other=0).to(tl.float32))
        if IS_INT8:
            factors = factors.to(tl.float16).to(tl.float32)
        dest = bl.subview(factors_ub, (r * BLOCK_G,), (BLOCK_G,), (1,))
        al.copy(bl.to_buffer(factors, UB), dest)
    for flag in tl.static_range(2):
        al.sync_block_set("vector", "cube", 2 + flag, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX)


@triton.jit
def _qli_produce_qk(
    query_ptr, key_ptr, block_table_ptr, qk_ub, row_base, leading, valid_rows, chunks, last_visible,
    batch, D, S2, MAX_BLOCKS, BLOCK_SIZE, HEADS: tl.constexpr, QUERY_ROWS: tl.constexpr,
    HALF_ROWS: tl.constexpr, BLOCK_G: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_S2: tl.constexpr,
    QK_ZERO: tl.constexpr, ACC_DTYPE: tl.constexpr, IS_PA: tl.constexpr,
):
    m = tl.arange(0, QUERY_ROWS * BLOCK_G)
    d = tl.arange(0, BLOCK_D)
    q = tl.load(query_ptr + (row_base * HEADS + m - leading)[:, None] * D + d[None, :],
                ((m >= leading) & (m < leading + valid_rows * HEADS))[:, None], other=QK_ZERO)
    q_l1 = bl.to_buffer(q, al.ascend_address_space.L1)
    for chunk in tl.range(0, chunks):
        start = chunk * BLOCK_S2
        parity = chunk % 2
        slot = bl.subview(qk_ub, (parity * HALF_ROWS * BLOCK_G, 0),
                          (HALF_ROWS * BLOCK_G, BLOCK_S2), (1, 1))
        n = tl.arange(0, BLOCK_S2)
        if IS_PA:
            # BLOCK_S2 divides the page width, including non-power-of-two pages.
            page = tl.load(block_table_ptr + batch * MAX_BLOCKS + start // BLOCK_SIZE)
            token = page.to(tl.int64) * BLOCK_SIZE + start % BLOCK_SIZE
        else:
            token = batch.to(tl.int64) * S2 + start
        key = tl.load(key_ptr + (token + n[:, None]) * D + d[None, :],
                      (start + n < last_visible)[:, None], other=QK_ZERO)
        dot = tl.dot(bl.to_tensor(q_l1), tl.trans(key), out_dtype=ACC_DTYPE)
        al.sync_block_wait("vector", "cube", 2 + parity, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX)
        al.fixpipe(dot, slot, dual_dst_mode=al.FixpipeDualDstMode.ROW_SPLIT)
        al.sync_block_set("cube", "vector", parity, al.PIPE.PIPE_FIX, al.PIPE.PIPE_V)
    for flag in tl.static_range(2):
        al.sync_block_wait("vector", "cube", 2 + flag, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX)


@triton.jit
def _qli_consume_qk(
    key_scale_ptr, block_table_ptr, workspace_ptr, encoded_ptr, qk_ub, factors_ub, local_codes,
    row_base, group_start, split, leading, valid_rows, chunks, last_visible, batch, actual_q, actual_k,
    S2, SPARSE_MODE, SPARSE_COUNT, BLOCK_SIZE, MAX_BLOCKS,
    BLOCK_S2: tl.constexpr, BLOCK_G: tl.constexpr, HALF_ROWS: tl.constexpr, HEADS: tl.constexpr,
    IS_PA: tl.constexpr, IS_INT8: tl.constexpr, LOCAL_CAP: tl.constexpr, ENCODED_STRIDE: tl.constexpr,
    UB: tl.constexpr, INDICES_ONLY: tl.constexpr,
):
    for chunk in tl.range(0, chunks):
        start = chunk * BLOCK_S2
        n = start + tl.arange(0, BLOCK_S2)
        if IS_PA:
            # BLOCK_S2 divides the page width, so this tile reads one contiguous scale slice.
            page = tl.load(block_table_ptr + batch * MAX_BLOCKS + start // BLOCK_SIZE)
            scale_start = page.to(tl.int64) * BLOCK_SIZE + start % BLOCK_SIZE
        else:
            scale_start = batch.to(tl.int64) * S2 + start
        scale = tl.load(key_scale_ptr + scale_start + tl.arange(0, BLOCK_S2),
                        n < last_visible, other=0).to(tl.float32)
        parity = chunk % 2
        slot = bl.subview(qk_ub, (parity * HALF_ROWS * BLOCK_G, 0),
                          (HALF_ROWS * BLOCK_G, BLOCK_S2), (1, 1))
        al.sync_block_wait("cube", "vector", parity, al.PIPE.PIPE_FIX, al.PIPE.PIPE_V)
        sub = al.sub_vec_id().to(tl.int32)
        owned = tl.minimum(split, valid_rows - sub * split)
        ub_head = tl.where(sub == 0, leading, 0)
        factors = bl.to_tensor(factors_ub)
        sum0 = tl.full((BLOCK_S2,), 0.0, tl.float32)
        sum1 = tl.full((BLOCK_S2,), 0.0, tl.float32)
        if owned == 2:
            if not INDICES_ONLY and not IS_INT8 and BLOCK_S2 >= 64:
                # One VF accumulates paired FP8 rows in head order. Broadcast
                # each UB factor directly into a 64-lane FP32 register.
                matrix = _qli_tla_ub(qk_ub)
                weights = _qli_tla_ub(factors_ub)
                row0_buf = bl.alloc(tl.float32, [BLOCK_S2], UB)
                row1_buf = bl.alloc(tl.float32, [BLOCK_S2], UB)
                row0 = _qli_tla_ub(row0_buf)
                row1 = _qli_tla_ub(row1_buf)
                first_head = parity * HALF_ROWS * BLOCK_G + ub_head
                with tla.scope.simd():
                    for part in tl.static_range(BLOCK_S2 // 64):
                        acc0 = tla.simd.vdup(0.0, tl.float32)
                        acc1 = tla.simd.vdup(0.0, tl.float32)
                        for h in range(HEADS):
                            w0 = tla.simd.vlds(weights[h], dist="BRC_B32")
                            w1 = tla.simd.vlds(weights[BLOCK_G + h], dist="BRC_B32")
                            x0 = tla.simd.vlds(matrix[first_head + h, part * 64])
                            x1 = tla.simd.vlds(matrix[first_head + HEADS + h, part * 64])
                            acc0 = tla.simd.vmula(acc0, tla.simd.vmaxs(x0, 0.0), w0)
                            acc1 = tla.simd.vmula(acc1, tla.simd.vmaxs(x1, 0.0), w1)
                        tla.simd.vsts(row0[part * 64], acc0, dist="NORM_B32")
                        tla.simd.vsts(row1[part * 64], acc1, dist="NORM_B32")
                    tla.simd.membar("VST_VLD")
                sum0 = bl.to_tensor(row0_buf, writable=False)
                sum1 = bl.to_tensor(row1_buf, writable=False)
            else:
                for h in tl.range(0, HEADS):
                    sum0 = _qli_accumulate(slot, ub_head + h, factors, h, sum0, BLOCK_S2, IS_INT8)
                    sum1 = _qli_accumulate(slot, ub_head + HEADS + h, factors, BLOCK_G + h,
                                           sum1, BLOCK_S2, IS_INT8)
        elif owned == 1:
            for h in tl.range(0, HEADS, 2):
                sum0 = _qli_accumulate(slot, ub_head + h, factors, h, sum0, BLOCK_S2, IS_INT8)
                sum1 = _qli_accumulate(slot, ub_head + h + 1, factors, h + 1, sum1, BLOCK_S2, IS_INT8)
            sum0 += sum1
        al.sync_block_set("vector", "cube", 2 + parity, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX)
        for r in tl.static_range(HALF_ROWS):
            if r < owned:
                off = sub * split + r
                row = row_base + off
                visible = _qli_visible(actual_q, actual_k, group_start + off, S2, SPARSE_MODE)
                if r == 0:
                    score = sum0 * scale
                else:
                    score = sum1 * scale
                if not IS_INT8:
                    score = _qli_round_score(score)
                    if visible >= SPARSE_COUNT:
                        codes = _qli_score_codes(score, True).to(tl.uint16)
                        if LOCAL_CAP:
                            dest = bl.subview(local_codes, ((r * LOCAL_CAP + start) // 16, 0),
                                              (BLOCK_S2 // 16, 16), (1, 1))
                            al.copy(bl.to_buffer(tl.reshape(codes, (BLOCK_S2 // 16, 16)), UB), dest)
                        else:
                            tl.store(encoded_ptr + row * ENCODED_STRIDE + n, codes, n < visible)
                if not INDICES_ONLY:
                    tl.store(workspace_ptr + row * S2 + n, tl.where(n < visible, score, -float("inf")), n < S2)
                elif IS_INT8:
                    tl.store(workspace_ptr + row * S2 + n, score, n < visible)


@triton.jit
def _qli_write_indices(
    output_ptr, workspace_ptr, encoded_ptr, local_codes, row_base, group_start, split, valid_rows,
    actual_q, actual_k, S2, SPARSE_MODE, SPARSE_COUNT, tail_start, HALF_ROWS: tl.constexpr,
    BLOCK_TOPK_KEEP: tl.constexpr, BLOCK_TOPK: tl.constexpr, IS_INT8: tl.constexpr,
    LOCAL_CAP: tl.constexpr, ENCODED_STRIDE: tl.constexpr,
    INDICES_ONLY: tl.constexpr,
):
    sub = al.sub_vec_id().to(tl.int32)
    for r in tl.static_range(HALF_ROWS):
        off = sub * split + r
        if (r < split) & (off < valid_rows):
            row = row_base + off
            visible = _qli_visible(actual_q, actual_k, group_start + off, S2, SPARSE_MODE)
            if not INDICES_ONLY:
                for start in tl.range(tail_start, S2, 4096):
                    n = start + tl.arange(0, 4096)
                    tl.store(workspace_ptr + row * S2 + n, -float("inf"), n < S2)
            indices = output_ptr + row * SPARSE_COUNT
            if visible < SPARSE_COUNT:
                lane = tl.arange(0, BLOCK_TOPK_KEEP)
                tl.store(indices + lane, tl.where(lane < visible, lane, -1), lane < SPARSE_COUNT)
            else:
                if not IS_INT8 and not LOCAL_CAP:
                    scores = encoded_ptr + row * ENCODED_STRIDE
                else:
                    scores = workspace_ptr + row * S2
                _qli_topk(scores, local_codes, r, indices, visible, SPARSE_COUNT,
                          tl.minimum(S2, 0), BLOCK_TOPK_KEEP, BLOCK_TOPK,
                          LOCAL_CAP, not IS_INT8)


@triton.jit
def quant_lightning_indexer_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_S2: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_TOPK_KEEP: tl.constexpr,
    QK_DTYPE: tl.constexpr,
    WEIGHT_DTYPE: tl.constexpr,
    SCALE_DTYPE: tl.constexpr,
    IS_INT8: tl.constexpr,
    IS_PA: tl.constexpr,
    ENCODED_STRIDE: tl.constexpr,
    QUERY_ROWS: tl.constexpr,
    HEADS: tl.constexpr,
    INDICES_ONLY: tl.constexpr = False,
):
    """Compute one or more complete ``(batch, query)`` TopK rows per tile.

    Cube computes K @ Q.T; Vector applies the native rounding and weights.
    Scores are materialized in the caller-provided FP32 workspace in S2
    blocks. FP8 scoring also produces the 16-bit keys used by TopK.
    Long rows select candidates with byte histograms and publish greater-than-
    cutoff indices before ties, retaining source candidate order in each merge.
    Rows with fewer visible keys than K write sequential indices and pad with -1.
    """
    arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
    B = tl.load(arg_ptr + 0)
    S1 = tl.load(arg_ptr + 1)
    G = tl.load(arg_ptr + 2)
    D = tl.load(arg_ptr + 3)
    S2 = tl.load(arg_ptr + 4)
    SPARSE_COUNT = tl.load(arg_ptr + 5)
    SPARSE_MODE = tl.load(arg_ptr + 6)
    BLOCK_SIZE = tl.load(arg_ptr + 8)
    MAX_BLOCKS = tl.load(arg_ptr + 9)
    TILE_ROWS = tl.load(arg_ptr + 10)

    base = ios.to(tl.uint64)
    query_ptr = tl.load(base.to(tl.pointer_type(tl.int64))).to(
        tl.pointer_type(QK_DTYPE))
    key_ptr = tl.load((base + 8).to(tl.pointer_type(tl.int64))).to(
        tl.pointer_type(QK_DTYPE))
    weight_ptr = tl.load((base + 16).to(tl.pointer_type(tl.int64))).to(
        tl.pointer_type(WEIGHT_DTYPE))
    query_scale_ptr = tl.load((base + 24).to(tl.pointer_type(tl.int64))).to(
        tl.pointer_type(SCALE_DTYPE))
    key_scale_ptr = tl.load((base + 32).to(tl.pointer_type(tl.int64))).to(
        tl.pointer_type(SCALE_DTYPE))
    actual_q_ptr = tl.load((base + 40).to(tl.pointer_type(tl.int64))).to(
        tl.pointer_type(tl.int32))
    actual_k_ptr = tl.load((base + 48).to(tl.pointer_type(tl.int64))).to(
        tl.pointer_type(tl.int32))
    block_table_ptr = tl.load((base + 56).to(tl.pointer_type(tl.int64))).to(
        tl.pointer_type(tl.int32))
    output_ptr = tl.load((base + 64).to(tl.pointer_type(tl.int64))).to(
        tl.pointer_type(tl.int32))
    workspace_ptr = tl.load((base + 72).to(tl.pointer_type(tl.int64))).to(
        tl.pointer_type(tl.float32))

    ACC_DTYPE: tl.constexpr = tl.int32 if IS_INT8 else tl.float32
    QK_ZERO: tl.constexpr = 0 if IS_INT8 else 0.0
    HALF_ROWS: tl.constexpr = QUERY_ROWS // 2
    UB: tl.constexpr = al.ascend_address_space.UB
    LOCAL_CAP: tl.constexpr = BLOCK_TOPK if not IS_INT8 and BLOCK_TOPK <= 4096 else 0
    qk_ub = bl.alloc(ACC_DTYPE, [2 * HALF_ROWS * BLOCK_G, BLOCK_S2], UB)
    factors_ub = bl.alloc(tl.float32, [HALF_ROWS * BLOCK_G], UB)
    # Small FP8 rows keep encoded keys on chip from scoring through selection.
    local_codes = bl.alloc(tl.uint16, [max(1, HALF_ROWS * LOCAL_CAP // 16), 16], UB)
    encoded_ptr = tl.load((base + 88).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.uint16))
    tiles_per_batch = tl.cdiv(S1, TILE_ROWS)
    batch = tileid // tiles_per_batch
    first = ((tileid % tiles_per_batch) * TILE_ROWS).to(tl.int32)
    actual_q = tl.minimum(tl.load(actual_q_ptr + batch), S1)
    actual_k = tl.load(actual_k_ptr + batch)
    tile_end = tl.minimum(first + TILE_ROWS, actual_q)
    for group_start in tl.range(first, tile_end, QUERY_ROWS):
        valid_rows = tl.minimum(tile_end - group_start, QUERY_ROWS)
        split = tl.cdiv(valid_rows, 2)
        leading = HALF_ROWS * BLOCK_G - split * HEADS
        row_base = batch.to(tl.int64) * S1 + group_start
        last_visible = _qli_visible(actual_q, actual_k, group_start + valid_rows - 1, S2, SPARSE_MODE)
        # Visibility increases across causal rows. All rows in this window
        # emit sequential indices when its last row has fewer than K keys.
        if not INDICES_ONLY or last_visible >= SPARSE_COUNT:
            chunks = tl.cdiv(last_visible, BLOCK_S2)
            with al.scope(core_mode="vector"):
                _qli_prepare_factors(
                    factors_ub, weight_ptr, query_scale_ptr, row_base, split, valid_rows, HEADS, HALF_ROWS,
                    BLOCK_G, IS_INT8, UB,
                )
            with al.scope(core_mode="cube"):
                _qli_produce_qk(
                    query_ptr, key_ptr, block_table_ptr, qk_ub, row_base, leading, valid_rows, chunks,
                    last_visible, batch, D, S2, MAX_BLOCKS, BLOCK_SIZE, HEADS, QUERY_ROWS, HALF_ROWS,
                    BLOCK_G, BLOCK_D, BLOCK_S2, QK_ZERO, ACC_DTYPE, IS_PA,
                )
            with al.scope(core_mode="vector"):
                _qli_consume_qk(
                    key_scale_ptr, block_table_ptr, workspace_ptr, encoded_ptr, qk_ub, factors_ub,
                    local_codes, row_base, group_start, split, leading, valid_rows, chunks, last_visible,
                    batch, actual_q, actual_k, S2, SPARSE_MODE, SPARSE_COUNT, BLOCK_SIZE, MAX_BLOCKS,
                    BLOCK_S2, BLOCK_G, HALF_ROWS, HEADS, IS_PA, IS_INT8, LOCAL_CAP,
                    ENCODED_STRIDE, UB, INDICES_ONLY,
                )
        with al.scope(core_mode="vector"):
            _qli_write_indices(
                output_ptr, workspace_ptr, encoded_ptr, local_codes, row_base, group_start, split,
                valid_rows, actual_q, actual_k, S2, SPARSE_MODE, SPARSE_COUNT, tl.cdiv(last_visible, BLOCK_S2) * BLOCK_S2, HALF_ROWS,
                BLOCK_TOPK_KEEP, BLOCK_TOPK, IS_INT8, LOCAL_CAP, ENCODED_STRIDE, INDICES_ONLY,
            )
