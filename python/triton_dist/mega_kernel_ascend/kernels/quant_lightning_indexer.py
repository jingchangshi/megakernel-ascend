# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Quant Lightning Indexer compute for the Blade megakernel."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def _qli_head_score(qk_ptr, weight_ptr, query_scale_ptr, row, offsets, group,
                    G, BLOCK_S2: tl.constexpr, BLOCK_G: tl.constexpr,
                    IS_INT8: tl.constexpr):
    head_qk = tl.load(
        qk_ptr + row * BLOCK_S2 * BLOCK_G + offsets * BLOCK_G + group
    ).to(tl.float32)
    if IS_INT8:
        head_qk = tl.maximum(head_qk * (1.0 / 1024.0), 0.0)
        head_qk = head_qk.to(tl.float16).to(tl.float32)
    else:
        head_qk = tl.maximum(head_qk, 0.0)
    weight = tl.load(weight_ptr + row * G + group).to(tl.float32)
    query_scale = tl.load(query_scale_ptr + row * G + group).to(tl.float32)
    weighted_scale = weight * query_scale
    if IS_INT8:
        # Keep the FP16 rounding boundary in Vector arithmetic, before the
        # weighted QK product, rather than in a scalar multiply/cast chain.
        weighted_scale = tl.broadcast_to(weighted_scale, head_qk.shape)
        weighted_scale = weighted_scale.to(tl.float16).to(tl.float32)
    return weighted_scale * head_qk


@triton.jit
def _qli_topk_keys(score_ptr, start, lanes, visible_s2, COMPACT: tl.constexpr):
    indices = start + lanes
    valid = indices < visible_s2
    scores = tl.load(score_ptr + indices, mask=valid, other=-float("inf"))
    bits = scores.to(tl.int32, bitcast=True)
    magnitude = bits & 0x7fffffff
    bits = tl.where(magnitude == 0, 0, bits)
    ordered = bits ^ ((bits >> 31) & 0x7fffffff)
    valid = valid & (magnitude <= 0x7f800000)
    if COMPACT:
        # FP8 input scores have already been rounded to BF16. Their upper
        # 16 bits retain the complete score order, leaving 16 for the index.
        keys = (ordered & -65536) | (65535 - indices.to(tl.int32))
        return tl.where(valid, keys, -2147483648)
    else:
        keys = (ordered.to(tl.int64) << 32) | (0x7fffffff - indices)
        return tl.where(valid, keys, -9223372036854775807 - 1)


@triton.jit
def _qli_select_block(score_ptr, visible_s2, upper, BLOCK: tl.constexpr,
                      FILTER: tl.constexpr, COMPACT: tl.constexpr):
    lanes = tl.arange(0, BLOCK)
    first = _qli_topk_keys(score_ptr, tl.full((), 0, tl.int64), lanes, visible_s2, COMPACT)
    if FILTER:
        first = tl.where(first < upper, first, -2147483648 if COMPACT else -9223372036854775807 - 1)
    best = al.sort(first, descending=True)
    for start in tl.range(tl.full((), BLOCK, tl.int64), visible_s2.to(tl.int64), BLOCK):
        incoming = _qli_topk_keys(score_ptr, start, lanes, visible_s2, COMPACT)
        if FILTER:
            incoming = tl.where(incoming < upper, incoming,
                                -2147483648 if COMPACT else -9223372036854775807 - 1)
        # Merge two runs in UB. Only the upper half can enter this output block.
        union = tl.reshape(tl.join(best, incoming), (2 * BLOCK,))
        ordered = al.sort(union, descending=True)
        best, _ = tl.split(tl.trans(tl.reshape(ordered, (2, BLOCK))))
    return best


@triton.jit
def _qli_indices(keys, COMPACT: tl.constexpr):
    if COMPACT:
        return tl.where(keys == -2147483648, 0x7fffffff, 65535 - (keys & 65535))
    else:
        return 0x7fffffff - (keys & 0x7fffffff).to(tl.int32)


@triton.jit
def _qli_block_topk(score_ptr, output_ptr, visible_s2, count, KEEP: tl.constexpr,
                    COMPACT: tl.constexpr):
    # Keep at most 256 winners live so all merge sorts have the same UB bound.
    BLOCK: tl.constexpr = 256
    lanes = tl.arange(0, BLOCK)
    best = _qli_select_block(score_ptr, visible_s2, 0, BLOCK, False, COMPACT)
    tl.store(output_ptr + lanes, _qli_indices(best, COMPACT), mask=lanes < count)
    if KEEP > BLOCK:
        upper = tl.min(best, axis=0)
        for rank in tl.range(BLOCK, count, BLOCK):
            winners = _qli_select_block(score_ptr, visible_s2, upper, BLOCK, True, COMPACT)
            tl.store(output_ptr + rank + lanes, _qli_indices(winners, COMPACT), mask=rank + lanes < count)
            upper = tl.min(winners, axis=0)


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
):
    """Compute one or more complete ``(batch, query)`` TopK rows per tile.

    Cube computes K @ Q.T; Vector applies the native rounding and weights.
    Scores are materialized in the caller-provided FP32 workspace in S2
    blocks and copied to initialized, padded GM storage for full TopK loads.
    Long rows merge sorted candidate blocks. Ties retain the earliest logical
    indices. Inactive query rows are left untouched.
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
    qk_workspace_ptr = tl.load((base + 80).to(tl.pointer_type(tl.int64))).to(
        tl.pointer_type(ACC_DTYPE))
    score_workspace_ptr = tl.load((base + 88).to(tl.pointer_type(tl.int64))).to(
        tl.pointer_type(tl.float32))
    score_stride = tl.cdiv(S2.to(tl.int64), BLOCK_S2) * BLOCK_S2

    row_start = tileid.to(tl.int64) * TILE_ROWS
    rows_in_tile = tl.minimum(TILE_ROWS, B.to(tl.int64) * S1 - row_start)
    for row_offset in tl.range(0, rows_in_tile):
        row = (row_start + row_offset).to(tl.int64)
        row_valid = (tileid < tilecnt) & (row < B.to(tl.int64) * S1)
        batch = row // S1
        s1_index = (row % S1).to(tl.int32)
        # Keep MIX control loads scalar, like grouped_matmul_w4a8. A scalar
        # mask/other lowers to tensor<1> select/extract before splitting cores.
        actual_q = tl.load(actual_q_ptr + batch)
        if row_valid & (s1_index < actual_q):
            actual_k = tl.load(actual_k_ptr + batch)
            causal_s2 = actual_k - actual_q + s1_index + 1
            causal_s2 = tl.maximum(causal_s2, 0)
            causal_s2 = tl.minimum(causal_s2, actual_k)
            visible_s2 = tl.where(SPARSE_MODE == 3, causal_s2, actual_k)
            visible_s2 = tl.maximum(0, tl.minimum(visible_s2, S2))

            # Each row owns one reusable INT32/FP32 GM QK tile. Both AIVs
            # consume disjoint halves. Event 0 publishes Cube's GM stores;
            # event 1 prevents Cube from overwriting unread QK values;
            # event 2 publishes completed scores before the owner's TopK loads.
            with al.scope(core_mode="vector"):
                # Both AIVs initialize disjoint complete blocks, including
                # physical padding. TopK's consumer never needs a masked load.
                pad_lanes = tl.arange(0, BLOCK_S2)
                padding = tl.full((BLOCK_S2,), -float("inf"), tl.float32)
                for pad_start in tl.range(al.sub_vec_id() * BLOCK_S2,
                                          score_stride, 2 * BLOCK_S2):
                    tl.store(score_workspace_ptr + row * score_stride + pad_start + pad_lanes,
                             padding)
                al.sync_block_set("vector", "cube", 1, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_FIX)

            if IS_PA:
                chunks_per_page = tl.cdiv(BLOCK_SIZE, BLOCK_S2)
                score_chunks = MAX_BLOCKS * chunks_per_page
            else:
                score_chunks = tl.cdiv(S2, BLOCK_S2)
            for chunk in tl.range(0, score_chunks):
                if IS_PA:
                    # Keep each Cube K load within one affine physical page.
                    logical_block = chunk // chunks_per_page
                    page_offset = (chunk % chunks_per_page) * BLOCK_S2
                    chunk_start = logical_block * BLOCK_SIZE + page_offset
                    physical_block = tl.load(
                        block_table_ptr + batch * MAX_BLOCKS + logical_block)
                    token_base = physical_block.to(tl.int64) * BLOCK_SIZE + page_offset
                    chunk_size = tl.minimum(BLOCK_S2, BLOCK_SIZE - page_offset)
                else:
                    chunk_start = chunk * BLOCK_S2
                    token_base = batch * S2 + chunk_start
                    chunk_size = BLOCK_S2

                if chunk_start < visible_s2:
                    with al.scope(core_mode="cube"):
                        key_rows = tl.arange(0, BLOCK_S2)
                        heads = tl.arange(0, BLOCK_G)
                        d = tl.arange(0, BLOCK_D)
                        key_mask = (key_rows < chunk_size) & (chunk_start + key_rows < visible_s2)
                        key_offsets = (token_base + key_rows[:, None]) * D + d[None, :]
                        query_offsets = (row * G + heads[:, None]) * D + d[None, :]
                        if IS_INT8:
                            k = tl.load(key_ptr + key_offsets,
                                        mask=key_mask[:, None] & (d[None, :] < D), other=0)
                            q = tl.load(query_ptr + query_offsets,
                                        mask=(heads[:, None] < G) & (d[None, :] < D), other=0)
                            dot = tl.dot(k, tl.trans(q), out_dtype=tl.int32)
                        else:
                            k = tl.load(key_ptr + key_offsets,
                                        mask=key_mask[:, None] & (d[None, :] < D), other=0.0)
                            q = tl.load(query_ptr + query_offsets,
                                        mask=(heads[:, None] < G) & (d[None, :] < D), other=0.0)
                            dot = tl.dot(k, tl.trans(q), out_dtype=tl.float32)
                        al.sync_block_wait("vector", "cube", 1, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_FIX)
                        qk_offsets = (row * BLOCK_S2 * BLOCK_G
                                      + key_rows[:, None] * BLOCK_G + heads[None, :])
                        # Use the same Cube-to-GM tl.store path as matmul and
                        # grouped_matmul_w4a8, without an explicit fixpipe op.
                        tl.store(qk_workspace_ptr + qk_offsets, dot)
                        al.sync_block_set("cube", "vector", 0, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)

                with al.scope(core_mode="vector"):
                    offsets = al.sub_vec_id() * (BLOCK_S2 // 2) + tl.arange(0, BLOCK_S2 // 2)
                    s2 = chunk_start + offsets
                    storage_mask = (offsets < chunk_size) & (s2 < S2)
                    s2_mask = storage_mask & (s2 < visible_s2)
                    score = tl.full((BLOCK_S2 // 2,), -float("inf"), tl.float32)
                    if chunk_start < visible_s2:
                        al.sync_block_wait("cube", "vector", 0, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
                        # Load each head directly, without a 2D gather. Seed
                        # the accumulator from head 0 and retain head order.
                        reduced = _qli_head_score(
                            qk_workspace_ptr, weight_ptr, query_scale_ptr,
                            row, offsets, 0, G, BLOCK_S2, BLOCK_G, IS_INT8)
                        for group in tl.range(1, G):
                            reduced += _qli_head_score(
                                qk_workspace_ptr, weight_ptr, query_scale_ptr,
                                row, offsets, group, G, BLOCK_S2, BLOCK_G, IS_INT8)
                        key_scale = tl.load(key_scale_ptr + token_base + offsets,
                                            mask=s2_mask, other=0.0).to(tl.float32)
                        score = reduced * key_scale
                        if not IS_INT8:
                            score = score.to(tl.bfloat16).to(tl.float32)
                    tl.store(workspace_ptr + row * S2 + s2,
                             tl.where(s2_mask, score, -float("inf")), mask=storage_mask)
                    tl.store(score_workspace_ptr + row * score_stride + s2,
                             tl.where(s2_mask, score, -float("inf")), mask=storage_mask)
                    if chunk_start < visible_s2:
                        al.sync_block_set("vector", "cube", 1, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_FIX)

            # Drain the GM-buffer release from both AIVs and publish row completion.
            # The owner must see both halves of GM scores before starting TopK.
            # With no visible keys this consumes the initial release instead.
            with al.scope(core_mode="cube"):
                al.sync_block_wait("vector", "cube", 1, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_FIX)
                al.sync_block_set("cube", "vector", 2, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
            with al.scope(core_mode="vector"):
                al.sync_block_wait("cube", "vector", 2, al.PIPE.PIPE_FIX, al.PIPE.PIPE_MTE2)
                if al.sub_vec_id() == 0:
                    if visible_s2 < SPARSE_COUNT:
                        # Match AscendC CreateVecIndex for rows shorter than K.
                        for out_start in tl.range(0, SPARSE_COUNT, BLOCK_S2):
                            out_col = out_start + tl.arange(0, BLOCK_S2)
                            indices = tl.where(out_col < visible_s2, out_col, -1)
                            tl.store(output_ptr + row * SPARSE_COUNT + out_col, indices,
                                     mask=out_col < SPARSE_COUNT)
                    else:
                        scores = score_workspace_ptr + row * score_stride
                        indices = output_ptr + row * SPARSE_COUNT
                        if not IS_INT8 and visible_s2 <= 256:
                            lanes = tl.arange(0, 256)
                            keys = _qli_topk_keys(scores, 0, lanes, visible_s2, True)
                            # A BF16 score and an 8-bit tie break fit exactly in FP32.
                            small = ((keys >> 16) << 8) | (keys & 255)
                            ranked = al.sort(small.to(tl.float32), descending=True).to(tl.int32)
                            ids = tl.where(ranked == -8388608, 0x7fffffff, 255 - (ranked & 255))
                            tl.store(indices + lanes, ids, mask=lanes < SPARSE_COUNT)
                        elif not IS_INT8 and visible_s2 <= 65536:
                            _qli_block_topk(scores, indices, visible_s2, SPARSE_COUNT,
                                            BLOCK_TOPK_KEEP, True)
                        else:
                            _qli_block_topk(scores, indices, visible_s2, SPARSE_COUNT,
                                            BLOCK_TOPK_KEEP, False)
