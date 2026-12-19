# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Staged and streaming KV-quant sparse FlashAttention Blade computes.

The staged path gathers packed KV and uses GM workspaces for QK scores,
softmax weights, and the FP32 PV accumulator. The streaming path keeps
scores and probabilities on chip and can gather short KV rows directly to L1.
"""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton.extension.buffer.language as bl


LATENT_DIM = tl.constexpr(512)
ROPE_DIM = tl.constexpr(64)
QUERY_DIM = tl.constexpr(576)
PACKED_K_DIM = tl.constexpr(656)
ROPE_BYTE_OFFSET = tl.constexpr(512)
SCALE_BYTE_OFFSET = tl.constexpr(640)
SCALE_GROUP = tl.constexpr(128)


@triton.jit
def _cast_pv_dtype(values, QUERY_DTYPE: tl.constexpr):
    if QUERY_DTYPE == tl.bfloat16:
        # AscendC uses CAST_ROUND for the exponent weights and the final PV
        # output. Move finite BF16 midpoints one FP32 ULP away from zero.
        bits = values.to(tl.uint32, bitcast=True)
        midpoint = (bits & 0xFFFF) == 0x8000
        finite = (bits & 0x7FFFFFFF) < 0x7F800000
        bits = tl.where(midpoint & finite, bits + 1, bits)
        values = bits.to(tl.float32, bitcast=True)
    return values.to(QUERY_DTYPE)


@triton.jit
def _valid_sparse_prefix_count(sparse_ptr, row_base, sparse_count):
    """Return N for a reused TopK row whose suffix is padded with -1."""
    begin = 0
    end = sparse_count
    # 16 iterations cover all supported TopK capacities (up to 2**16).
    for _ in tl.static_range(0, 16):
        active = begin < end
        middle = begin + (end - begin) // 2
        value = tl.load(
            sparse_ptr + row_base + middle,
            mask=active & (middle < sparse_count),
            other=-1,
        )
        begin = tl.where(active & (value >= 0), middle + 1, begin)
        end = tl.where(active & (value < 0), middle, end)
    return begin


@triton.jit
def _dequant_quantized_latent(
    key_address,
    record,
    BLOCK_D: tl.constexpr,
    QUERY_DTYPE: tl.constexpr,
    KV_DTYPE: tl.constexpr,
    KV_IS_HIFLOAT8: tl.constexpr,
):
    """Load one packed quantized latent row and apply its FP32 scales."""
    dims = tl.arange(0, BLOCK_D)
    record_address = key_address + record.to(tl.uint64) * PACKED_K_DIM
    if KV_IS_HIFLOAT8:
        # The Ascend C correctness cases encode only HiFloat8 +1/-1 using
        # 0x08/0x88. Decode those bytes explicitly because Triton does not
        # currently expose a native HiFloat8 scalar type.
        quant_ptr = record_address.to(tl.pointer_type(tl.uint8))
        quant_bits = tl.load(quant_ptr + dims)
        quant = tl.where(
            quant_bits == 0x88,
            -1.0,
            tl.where(quant_bits == 0x08, 1.0, 0.0),
        )
    else:
        quant_ptr = record_address.to(tl.pointer_type(KV_DTYPE))
        quant = tl.load(quant_ptr + dims).to(tl.float32)
    scale_ptr = (record_address + SCALE_BYTE_OFFSET).to(
        tl.pointer_type(tl.float32)
    )
    scale = tl.load(scale_ptr + dims // SCALE_GROUP)
    # The reference rounds each dequantized value to the query datatype
    # before using it in either QK or PV.
    return (quant * scale).to(QUERY_DTYPE).to(tl.float32)


@triton.jit
def kv_quant_sparse_prepare_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_D: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
    QUERY_DTYPE: tl.constexpr,
    KV_DTYPE: tl.constexpr,
    KV_IS_HIFLOAT8: tl.constexpr,
    USE_VALID_PREFIX: tl.constexpr = False,
    KV_IS_PA: tl.constexpr = False,
    IO_INDICES: tl.constexpr = (0, 1, 2, 3),
    BLOCK_TABLE_INDEX: tl.constexpr = 4,
    PA_ARG_INDICES: tl.constexpr = (6, 7),
    live_count=0,
    LIVE_KV_ONLY: tl.constexpr = False,
):
    """AIV stage: gather sparse packed-KV records in the query dtype."""
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        q_seq = tl.load(arg_ptr + 1)
        kv_capacity = tl.load(arg_ptr + 2)
        sparse_count = tl.load(arg_ptr + 3)
        tile_records = tl.load(arg_ptr + 4)
        record_blocks = tl.load(arg_ptr + 5)
        pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        key_address = tl.load(pointers + IO_INDICES[0]).to(tl.uint64)
        sparse_ptr = tl.load(pointers + IO_INDICES[1]).to(tl.pointer_type(tl.int32))
        selected_k_ptr = tl.load(pointers + IO_INDICES[2]).to(tl.pointer_type(QUERY_DTYPE))
        selected_v_ptr = tl.load(pointers + IO_INDICES[3]).to(tl.pointer_type(QUERY_DTYPE))
        if KV_IS_PA:
            block_size = tl.load(arg_ptr + PA_ARG_INDICES[0])
            max_blocks = tl.load(arg_ptr + PA_ARG_INDICES[1])
            block_table_ptr = tl.load(pointers + BLOCK_TABLE_INDEX).to(
                tl.pointer_type(tl.int32)
            )

        sparse_block = tileid % record_blocks
        query_linear = tileid // record_blocks
        batch_idx = query_linear // q_seq
        if USE_VALID_PREFIX:
            valid_sparse_count = _valid_sparse_prefix_count(
                sparse_ptr, query_linear * sparse_count, sparse_count
            )
        else:
            valid_sparse_count = sparse_count
        record_count = tile_records
        if LIVE_KV_ONLY:
            record_count = tl.minimum(
                tile_records, live_count - sparse_block * tile_records
            )
        for record_offset in tl.range(0, record_count):
            sparse_idx = sparse_block * tile_records + record_offset
            active = (tileid < tilecnt) & (sparse_idx < valid_sparse_count)
            token = tl.load(
                sparse_ptr + query_linear * sparse_count + sparse_idx,
                mask=active,
                other=0,
            )
            if KV_IS_PA:
                logical_block = token // block_size
                offset_in_block = token % block_size
                physical_block = tl.load(
                    block_table_ptr + batch_idx * max_blocks + logical_block,
                    mask=active,
                    other=0,
                )
                record = physical_block.to(tl.int64) * block_size + offset_in_block
            else:
                record = batch_idx.to(tl.int64) * kv_capacity + token
            latent_dims = tl.arange(0, BLOCK_D)
            latent = _dequant_quantized_latent(
                key_address,
                record,
                BLOCK_D=BLOCK_D,
                QUERY_DTYPE=QUERY_DTYPE,
                KV_DTYPE=KV_DTYPE,
                KV_IS_HIFLOAT8=KV_IS_HIFLOAT8,
            ).to(QUERY_DTYPE)
            selected_k_base = (
                (query_linear * sparse_count + sparse_idx) * QUERY_DIM
            ).to(tl.int64)
            selected_v_base = (
                (query_linear * sparse_count + sparse_idx) * LATENT_DIM
            ).to(tl.int64)
            tl.store(
                selected_k_ptr + selected_k_base + latent_dims,
                latent,
                mask=active,
            )
            tl.store(
                selected_v_ptr + selected_v_base + latent_dims,
                latent,
                mask=active,
            )

            rope_dims = tl.arange(0, BLOCK_ROPE)
            record_address = key_address + record.to(tl.uint64) * PACKED_K_DIM
            rope_ptr = (record_address + ROPE_BYTE_OFFSET).to(
                tl.pointer_type(QUERY_DTYPE)
            )
            tl.store(
                selected_k_ptr + selected_k_base + LATENT_DIM + rope_dims,
                tl.load(rope_ptr + rope_dims),
                mask=active,
            )


@triton.jit
def kv_quant_sparse_qk_cube_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    QUERY_DTYPE: tl.constexpr,
    SPARSE_INDICES_INDEX: tl.constexpr = -1,
    IO_INDICES: tl.constexpr = (0, 1, 2),
    ARG_INDICES: tl.constexpr = (0, 1, 2, 3, 4, 5, 6),
):
    """AIC stage: calculate Q @ selected_K.T using Cube ``tl.dot``."""
    with al.scope(core_mode="cube"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        heads = tl.load(arg_ptr + ARG_INDICES[2])
        sparse_count = tl.load(arg_ptr + ARG_INDICES[3])
        head_blocks = tl.load(arg_ptr + ARG_INDICES[4])
        sparse_blocks = tl.load(arg_ptr + ARG_INDICES[5])
        tile_sparse = tl.load(arg_ptr + ARG_INDICES[6])
        pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        query_ptr = tl.load(pointers + IO_INDICES[0]).to(tl.pointer_type(QUERY_DTYPE))
        selected_k_ptr = tl.load(pointers + IO_INDICES[1]).to(tl.pointer_type(QUERY_DTYPE))
        scores_ptr = tl.load(pointers + IO_INDICES[2]).to(tl.pointer_type(tl.float32))
        if SPARSE_INDICES_INDEX >= 0:
            sparse_ptr = tl.load(
                pointers + SPARSE_INDICES_INDEX
            ).to(tl.pointer_type(tl.int32))

        sparse_block = tileid % sparse_blocks
        head_block = (tileid // sparse_blocks) % head_blocks
        query_linear = tileid // (sparse_blocks * head_blocks)
        if SPARSE_INDICES_INDEX >= 0:
            valid_sparse_count = _valid_sparse_prefix_count(
                sparse_ptr, query_linear * sparse_count, sparse_count
            )
        else:
            valid_sparse_count = sparse_count
        tile_m = tl.minimum(heads - head_block * BLOCK_M, BLOCK_M)
        tile_n = tl.minimum(
            tl.maximum(valid_sparse_count - sparse_block * tile_sparse, 0),
            tile_sparse,
        )
        for m_inner in tl.range(0, tile_m, BLOCK_M):
            offs_m = head_block * BLOCK_M + m_inner + tl.arange(0, BLOCK_M)
            m_mask = offs_m < heads
            for n_inner in tl.range(0, tile_n, BLOCK_N):
                offs_n = sparse_block * tile_sparse + n_inner + tl.arange(0, BLOCK_N)
                n_mask = offs_n < valid_sparse_count
                accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for k_start in tl.range(0, QUERY_DIM, BLOCK_K):
                    offs_k = k_start + tl.arange(0, BLOCK_K)
                    k_mask = offs_k < QUERY_DIM
                    query = tl.load(
                        query_ptr
                        + (query_linear * heads + offs_m[:, None]) * QUERY_DIM
                        + offs_k[None, :],
                        mask=m_mask[:, None] & k_mask[None, :],
                        other=0.0,
                    ).to(QUERY_DTYPE)
                    selected_k = tl.load(
                        selected_k_ptr
                        + (query_linear * sparse_count + offs_n[:, None]) * QUERY_DIM
                        + offs_k[None, :],
                        mask=n_mask[:, None] & k_mask[None, :],
                        other=0.0,
                    ).to(QUERY_DTYPE)
                    accumulator += tl.dot(query, selected_k.T, out_dtype=tl.float32)
                tl.extra.cann.extension.compile_hint(accumulator, "matmul_at_least_once")
                score_offsets = (
                    (query_linear * heads + offs_m[:, None]) * sparse_count
                    + offs_n[None, :]
                )
                tl.store(
                    scores_ptr + score_offsets,
                    accumulator,
                    mask=(tileid < tilecnt) & m_mask[:, None] & n_mask[None, :],
                )


@triton.jit
def kv_quant_sparse_softmax_compute(
    ios,
    args,
    tileid,
    tilecnt,
    SOFTMAX_SCALE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    QUERY_DTYPE: tl.constexpr,
    SPARSE_INDICES_INDEX: tl.constexpr = -1,
    STATS_INDEX: tl.constexpr = -1,
    EXP_INDEX: tl.constexpr = -1,
    ONLINE_STATS: tl.constexpr = False,
    IO_INDICES: tl.constexpr = (0, 1, 2),
    ARG_INDICES: tl.constexpr = (0, 1, 2, 3, 4),
):
    """AIV stage: stable softmax, rounded to the query dtype for PV."""
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        q_seq = tl.load(arg_ptr + ARG_INDICES[1])
        heads = tl.load(arg_ptr + ARG_INDICES[2])
        sparse_count = tl.load(arg_ptr + ARG_INDICES[3])
        pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        scores_ptr = tl.load(pointers + IO_INDICES[0]).to(tl.pointer_type(tl.float32))
        actual_kv_ptr = tl.load(pointers + IO_INDICES[1]).to(tl.pointer_type(tl.int32))
        probabilities_ptr = tl.load(pointers + IO_INDICES[2]).to(
            tl.pointer_type(QUERY_DTYPE)
        )
        if SPARSE_INDICES_INDEX >= 0:
            sparse_ptr = tl.load(
                pointers + SPARSE_INDICES_INDEX
            ).to(tl.pointer_type(tl.int32))
        if ONLINE_STATS:
            stats_ptr = tl.load(pointers + STATS_INDEX).to(
                tl.pointer_type(tl.float32)
            )
            exp_ptr = tl.load(pointers + EXP_INDEX).to(
                tl.pointer_type(QUERY_DTYPE)
            )
        sparse_mode = tl.load(arg_ptr + ARG_INDICES[4])
        query_linear = tileid // heads
        query_idx = query_linear % q_seq
        batch_idx = query_linear // q_seq
        if SPARSE_INDICES_INDEX >= 0:
            valid_sparse_count = _valid_sparse_prefix_count(
                sparse_ptr, query_linear * sparse_count, sparse_count
            )
        else:
            valid_sparse_count = sparse_count
        actual_kv = tl.load(actual_kv_ptr + batch_idx)
        causal_count = tl.maximum(
            0, tl.minimum(valid_sparse_count, actual_kv - q_seq + query_idx + 1)
        )
        noncausal_count = tl.maximum(0, tl.minimum(valid_sparse_count, actual_kv))
        effective_count = tl.where(sparse_mode == 3, causal_count, noncausal_count)
        row_base = tileid * sparse_count
        lanes = tl.arange(0, BLOCK_S)

        if ONLINE_STATS:
            stats_chunks = (sparse_count + BLOCK_S - 1) // BLOCK_S
            stats_base = (query_linear * heads + (tileid % heads)) * stats_chunks * 2
            row_max = -float("inf")
            for chunk in tl.range(0, stats_chunks):
                chunk_start = chunk * BLOCK_S
                valid_mask = (chunk_start + lanes < effective_count)
                scores = tl.load(
                    scores_ptr + row_base + chunk_start + lanes,
                    mask=valid_mask,
                    other=0.0,
                ).to(tl.float32) * SOFTMAX_SCALE
                scores = tl.where(valid_mask, scores, -float("inf"))
                chunk_count = tl.maximum(
                    0, tl.minimum(effective_count - chunk_start, BLOCK_S)
                )
                chunk_max = tl.max(scores, axis=0)
                chunk_max = tl.where(chunk_count > 0, chunk_max, 0.0)
                exp_scores = tl.where(
                    valid_mask, tl.exp(scores - chunk_max), 0.0
                )
                chunk_sum = tl.sum(exp_scores, axis=0)
                tl.store(stats_ptr + stats_base + chunk * 2, chunk_max)
                tl.store(stats_ptr + stats_base + chunk * 2 + 1, chunk_sum)
                row_max = tl.maximum(
                    row_max,
                    tl.where(chunk_sum > 0.0, chunk_max, -float("inf")),
                )

            safe_row_max = tl.where(row_max == -float("inf"), 0.0, row_max)
            row_sum = 0.0
            for chunk in tl.range(0, stats_chunks):
                chunk_max = tl.load(stats_ptr + stats_base + chunk * 2)
                chunk_sum = tl.load(stats_ptr + stats_base + chunk * 2 + 1)
                row_sum += tl.where(
                    chunk_sum > 0.0,
                    tl.exp(chunk_max - safe_row_max) * chunk_sum,
                    0.0,
                )
            has_values = row_sum > 0.0
            safe_row_sum = tl.where(has_values, row_sum, 1.0)
            for chunk in tl.range(0, stats_chunks):
                chunk_start = chunk * BLOCK_S
                valid_mask = (chunk_start + lanes < effective_count)
                storage_mask = (chunk_start + lanes < sparse_count)
                chunk_max = tl.load(stats_ptr + stats_base + chunk * 2)
                scores = tl.load(
                    scores_ptr + row_base + chunk_start + lanes,
                    mask=valid_mask,
                    other=0.0,
                ).to(tl.float32) * SOFTMAX_SCALE
                scores = tl.where(valid_mask, scores, -float("inf"))
                exp_scores = tl.where(
                    valid_mask, tl.exp(scores - chunk_max), 0.0
                )
                global_exp = tl.where(
                    has_values,
                    exp_scores * tl.exp(chunk_max - safe_row_max),
                    0.0,
                )
                tl.store(
                    exp_ptr + row_base + chunk_start + lanes,
                    _cast_pv_dtype(exp_scores, QUERY_DTYPE),
                    mask=(tileid < tilecnt) & storage_mask,
                )
                tl.store(
                    probabilities_ptr + row_base + chunk_start + lanes,
                    (global_exp / safe_row_sum).to(QUERY_DTYPE),
                    mask=(tileid < tilecnt) & storage_mask,
                )
            return

        max_score = -float("inf")
        for sparse_start in tl.range(0, sparse_count, BLOCK_S):
            valid_mask = sparse_start + lanes < effective_count
            scores = tl.load(
                scores_ptr + row_base + sparse_start + lanes,
                mask=valid_mask,
                other=0.0,
            ).to(tl.float32) * SOFTMAX_SCALE
            scores = tl.where(valid_mask, scores, -float("inf"))
            max_score = tl.maximum(max_score, tl.max(scores, axis=0))
        max_score = tl.where(effective_count > 0, max_score, 0.0)
        exp_sum = 0.0
        for sparse_start in tl.range(0, sparse_count, BLOCK_S):
            valid_mask = sparse_start + lanes < effective_count
            scores = tl.load(
                scores_ptr + row_base + sparse_start + lanes,
                mask=valid_mask,
                other=0.0,
            ).to(tl.float32) * SOFTMAX_SCALE
            scores = tl.where(valid_mask, scores, -float("inf"))
            exp_sum += tl.sum(tl.exp(scores - max_score), axis=0)
        safe_exp_sum = tl.where(exp_sum > 0.0, exp_sum, 1.0)
        for sparse_start in tl.range(0, sparse_count, BLOCK_S):
            storage_mask = sparse_start + lanes < sparse_count
            valid_mask = sparse_start + lanes < effective_count
            scores = tl.load(
                scores_ptr + row_base + sparse_start + lanes,
                mask=valid_mask,
                other=0.0,
            ).to(tl.float32) * SOFTMAX_SCALE
            scores = tl.where(valid_mask, scores, -float("inf"))
            probabilities = tl.where(
                valid_mask,
                tl.exp(scores - max_score) / safe_exp_sum,
                0.0,
            ).to(QUERY_DTYPE)
            tl.store(
                probabilities_ptr + row_base + sparse_start + lanes,
                probabilities,
                mask=(tileid < tilecnt) & storage_mask,
            )


@triton.jit
def kv_quant_sparse_softmax_normal_compute(
    ios,
    args,
    tileid,
    tilecnt,
    SOFTMAX_SCALE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    QUERY_DTYPE: tl.constexpr,
    SPARSE_INDICES_INDEX: tl.constexpr = -1,
    IO_INDICES: tl.constexpr = (0, 1, 2),
    ARG_INDICES: tl.constexpr = (0, 1, 2, 3, 4),
):
    """Stable softmax path without the optional online-statistics branch."""
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        q_seq = tl.load(arg_ptr + ARG_INDICES[1])
        heads = tl.load(arg_ptr + ARG_INDICES[2])
        sparse_count = tl.load(arg_ptr + ARG_INDICES[3])
        sparse_mode = tl.load(arg_ptr + ARG_INDICES[4])
        pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        scores_ptr = tl.load(pointers + IO_INDICES[0]).to(
            tl.pointer_type(tl.float32)
        )
        actual_kv_ptr = tl.load(pointers + IO_INDICES[1]).to(
            tl.pointer_type(tl.int32)
        )
        probabilities_ptr = tl.load(pointers + IO_INDICES[2]).to(
            tl.pointer_type(QUERY_DTYPE)
        )
        if SPARSE_INDICES_INDEX >= 0:
            sparse_ptr = tl.load(pointers + SPARSE_INDICES_INDEX).to(
                tl.pointer_type(tl.int32)
            )
        query_linear = tileid // heads
        query_idx = query_linear % q_seq
        batch_idx = query_linear // q_seq
        if SPARSE_INDICES_INDEX >= 0:
            valid_sparse_count = _valid_sparse_prefix_count(
                sparse_ptr, query_linear * sparse_count, sparse_count
            )
        else:
            valid_sparse_count = sparse_count
        actual_kv = tl.load(actual_kv_ptr + batch_idx)
        causal_count = tl.maximum(
            0, tl.minimum(valid_sparse_count, actual_kv - q_seq + query_idx + 1)
        )
        noncausal_count = tl.maximum(0, tl.minimum(valid_sparse_count, actual_kv))
        effective_count = tl.where(
            sparse_mode == 3, causal_count, noncausal_count
        )
        row_base = tileid * sparse_count
        lanes = tl.arange(0, BLOCK_S)
        max_score = -float("inf")
        for sparse_start in tl.range(0, sparse_count, BLOCK_S):
            valid_mask = sparse_start + lanes < effective_count
            scores = tl.load(
                scores_ptr + row_base + sparse_start + lanes,
                mask=valid_mask,
                other=0.0,
            ).to(tl.float32) * SOFTMAX_SCALE
            scores = tl.where(valid_mask, scores, -float("inf"))
            max_score = tl.maximum(max_score, tl.max(scores, axis=0))
        max_score = tl.where(effective_count > 0, max_score, 0.0)
        exp_sum = 0.0
        for sparse_start in tl.range(0, sparse_count, BLOCK_S):
            valid_mask = sparse_start + lanes < effective_count
            scores = tl.load(
                scores_ptr + row_base + sparse_start + lanes,
                mask=valid_mask,
                other=0.0,
            ).to(tl.float32) * SOFTMAX_SCALE
            scores = tl.where(valid_mask, scores, -float("inf"))
            exp_sum += tl.sum(tl.exp(scores - max_score), axis=0)
        safe_exp_sum = tl.where(exp_sum > 0.0, exp_sum, 1.0)
        for sparse_start in tl.range(0, sparse_count, BLOCK_S):
            storage_mask = sparse_start + lanes < sparse_count
            valid_mask = sparse_start + lanes < effective_count
            scores = tl.load(
                scores_ptr + row_base + sparse_start + lanes,
                mask=valid_mask,
                other=0.0,
            ).to(tl.float32) * SOFTMAX_SCALE
            scores = tl.where(valid_mask, scores, -float("inf"))
            probabilities = tl.where(
                valid_mask,
                tl.exp(scores - max_score) / safe_exp_sum,
                0.0,
            ).to(QUERY_DTYPE)
            tl.store(
                probabilities_ptr + row_base + sparse_start + lanes,
                probabilities,
                mask=(tileid < tilecnt) & storage_mask,
            )


@triton.jit
def kv_quant_sparse_softmax_online_compute(
    ios,
    args,
    tileid,
    tilecnt,
    SOFTMAX_SCALE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    QUERY_DTYPE: tl.constexpr,
    SPARSE_INDICES_INDEX: tl.constexpr = -1,
    STATS_INDEX: tl.constexpr = -1,
    EXP_INDEX: tl.constexpr = -1,
    IO_INDICES: tl.constexpr = (0, 1, 2),
    ARG_INDICES: tl.constexpr = (0, 1, 2, 3, 4),
):
    """Golden-compatible online softmax without a constexpr mode branch."""
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        q_seq = tl.load(arg_ptr + ARG_INDICES[1])
        heads = tl.load(arg_ptr + ARG_INDICES[2])
        sparse_count = tl.load(arg_ptr + ARG_INDICES[3])
        sparse_mode = tl.load(arg_ptr + ARG_INDICES[4])
        pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        scores_ptr = tl.load(pointers + IO_INDICES[0]).to(
            tl.pointer_type(tl.float32)
        )
        actual_kv_ptr = tl.load(pointers + IO_INDICES[1]).to(
            tl.pointer_type(tl.int32)
        )
        probabilities_ptr = tl.load(pointers + IO_INDICES[2]).to(
            tl.pointer_type(QUERY_DTYPE)
        )
        stats_ptr = tl.load(pointers + STATS_INDEX).to(
            tl.pointer_type(tl.float32)
        )
        exp_ptr = tl.load(pointers + EXP_INDEX).to(
            tl.pointer_type(QUERY_DTYPE)
        )
        if SPARSE_INDICES_INDEX >= 0:
            sparse_ptr = tl.load(pointers + SPARSE_INDICES_INDEX).to(
                tl.pointer_type(tl.int32)
            )
        query_linear = tileid // heads
        query_idx = query_linear % q_seq
        batch_idx = query_linear // q_seq
        if SPARSE_INDICES_INDEX >= 0:
            valid_sparse_count = _valid_sparse_prefix_count(
                sparse_ptr, query_linear * sparse_count, sparse_count
            )
        else:
            valid_sparse_count = sparse_count
        actual_kv = tl.load(actual_kv_ptr + batch_idx)
        causal_count = tl.maximum(
            0, tl.minimum(valid_sparse_count, actual_kv - q_seq + query_idx + 1)
        )
        noncausal_count = tl.maximum(0, tl.minimum(valid_sparse_count, actual_kv))
        effective_count = tl.where(
            sparse_mode == 3, causal_count, noncausal_count
        )
        row_base = tileid * sparse_count
        lanes = tl.arange(0, BLOCK_S)
        stats_chunks = (sparse_count + BLOCK_S - 1) // BLOCK_S
        stats_base = (query_linear * heads + (tileid % heads)) * stats_chunks * 2
        row_max = -float("inf")
        for chunk in tl.range(0, stats_chunks):
            chunk_start = chunk * BLOCK_S
            valid_mask = chunk_start + lanes < effective_count
            scores = tl.load(
                scores_ptr + row_base + chunk_start + lanes,
                mask=valid_mask,
                other=0.0,
            ).to(tl.float32) * SOFTMAX_SCALE
            scores = tl.where(valid_mask, scores, -float("inf"))
            chunk_count = tl.maximum(
                0, tl.minimum(effective_count - chunk_start, BLOCK_S)
            )
            chunk_max = tl.max(scores, axis=0)
            chunk_max = tl.where(chunk_count > 0, chunk_max, 0.0)
            exp_scores = tl.where(
                valid_mask, tl.exp(scores - chunk_max), 0.0
            )
            chunk_sum = tl.sum(exp_scores, axis=0)
            tl.store(stats_ptr + stats_base + chunk * 2, chunk_max)
            tl.store(stats_ptr + stats_base + chunk * 2 + 1, chunk_sum)
            row_max = tl.maximum(
                row_max,
                tl.where(chunk_sum > 0.0, chunk_max, -float("inf")),
            )
        safe_row_max = tl.where(row_max == -float("inf"), 0.0, row_max)
        row_sum = 0.0
        for chunk in tl.range(0, stats_chunks):
            chunk_max = tl.load(stats_ptr + stats_base + chunk * 2)
            chunk_sum = tl.load(stats_ptr + stats_base + chunk * 2 + 1)
            row_sum += tl.where(
                chunk_sum > 0.0,
                tl.exp(chunk_max - safe_row_max) * chunk_sum,
                0.0,
            )
        has_values = row_sum > 0.0
        safe_row_sum = tl.where(has_values, row_sum, 1.0)
        for chunk in tl.range(0, stats_chunks):
            chunk_start = chunk * BLOCK_S
            valid_mask = chunk_start + lanes < effective_count
            storage_mask = chunk_start + lanes < sparse_count
            chunk_max = tl.load(stats_ptr + stats_base + chunk * 2)
            scores = tl.load(
                scores_ptr + row_base + chunk_start + lanes,
                mask=valid_mask,
                other=0.0,
            ).to(tl.float32) * SOFTMAX_SCALE
            scores = tl.where(valid_mask, scores, -float("inf"))
            exp_scores = tl.where(
                valid_mask, tl.exp(scores - chunk_max), 0.0
            )
            global_exp = tl.where(
                has_values,
                exp_scores * tl.exp(chunk_max - safe_row_max),
                0.0,
            )
            # AscendC rounds each chunk's exponentials to the query dtype
            # before applying the cross-chunk correction.  Preserve that
            # ordering for the Cube PV stage; normalization is intentionally
            # deferred until after the FP32 PV accumulation.
            rounded_exp = _cast_pv_dtype(exp_scores, QUERY_DTYPE)
            pv_weights = (
                rounded_exp.to(tl.float32)
                * tl.exp(chunk_max - safe_row_max)
            ).to(QUERY_DTYPE)
            tl.store(
                exp_ptr + row_base + chunk_start + lanes,
                pv_weights,
                mask=(tileid < tilecnt) & storage_mask,
            )
            tl.store(
                probabilities_ptr + row_base + chunk_start + lanes,
                (global_exp / safe_row_sum).to(QUERY_DTYPE),
                mask=(tileid < tilecnt) & storage_mask,
            )


@triton.jit
def kv_quant_sparse_pv_cube_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    QUERY_DTYPE: tl.constexpr,
    OUTPUT_DTYPE: tl.constexpr,
    SPARSE_INDICES_INDEX: tl.constexpr = -1,
    STATS_INDEX: tl.constexpr = -1,
    EXP_INDEX: tl.constexpr = -1,
    ONLINE_STATS: tl.constexpr = False,
    BLOCK_S: tl.constexpr = 128,
    IO_INDICES: tl.constexpr = (0, 1, 2),
    ARG_INDICES: tl.constexpr = (0, 1, 2, 3, 4, 5),
):
    """AIC stage: calculate softmax(QK) @ selected_V using Cube ``tl.dot``."""
    with al.scope(core_mode="cube"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        heads = tl.load(arg_ptr + ARG_INDICES[2])
        sparse_count = tl.load(arg_ptr + ARG_INDICES[3])
        head_blocks = tl.load(arg_ptr + ARG_INDICES[4])
        output_blocks = tl.load(arg_ptr + ARG_INDICES[5])
        pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        probabilities_ptr = tl.load(pointers + IO_INDICES[0]).to(
            tl.pointer_type(QUERY_DTYPE)
        )
        selected_v_ptr = tl.load(pointers + IO_INDICES[1]).to(tl.pointer_type(QUERY_DTYPE))
        output_ptr = tl.load(pointers + IO_INDICES[2]).to(tl.pointer_type(OUTPUT_DTYPE))
        if SPARSE_INDICES_INDEX >= 0:
            sparse_ptr = tl.load(
                pointers + SPARSE_INDICES_INDEX
            ).to(tl.pointer_type(tl.int32))
        if ONLINE_STATS:
            stats_ptr = tl.load(pointers + STATS_INDEX).to(
                tl.pointer_type(tl.float32)
            )
            exp_ptr = tl.load(pointers + EXP_INDEX).to(
                tl.pointer_type(QUERY_DTYPE)
            )

        output_block = tileid % output_blocks
        head_block = (tileid // output_blocks) % head_blocks
        query_linear = tileid // (output_blocks * head_blocks)
        if SPARSE_INDICES_INDEX >= 0:
            valid_sparse_count = _valid_sparse_prefix_count(
                sparse_ptr, query_linear * sparse_count, sparse_count
            )
        else:
            valid_sparse_count = sparse_count

        if ONLINE_STATS:
            stats_chunks = (sparse_count + BLOCK_S - 1) // BLOCK_S
            stats_row_base = (
                query_linear * heads + head_block * BLOCK_M
                + tl.arange(0, BLOCK_M)
            ) * stats_chunks * 2
            row_max = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
            m_mask_stats = (
                head_block * BLOCK_M + tl.arange(0, BLOCK_M)
            ) < heads
            for chunk in tl.range(0, stats_chunks):
                chunk_max = tl.load(
                    stats_ptr + stats_row_base + chunk * 2,
                    mask=m_mask_stats,
                    other=0.0,
                )
                chunk_sum = tl.load(
                    stats_ptr + stats_row_base + chunk * 2 + 1,
                    mask=m_mask_stats,
                    other=0.0,
                )
                row_max = tl.maximum(
                    row_max,
                    tl.where(chunk_sum > 0.0, chunk_max, -float("inf")),
                )
            safe_row_max = tl.where(row_max == -float("inf"), 0.0, row_max)
            row_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for chunk in tl.range(0, stats_chunks):
                chunk_max = tl.load(
                    stats_ptr + stats_row_base + chunk * 2,
                    mask=m_mask_stats,
                    other=0.0,
                )
                chunk_sum = tl.load(
                    stats_ptr + stats_row_base + chunk * 2 + 1,
                    mask=m_mask_stats,
                    other=0.0,
                )
                row_sum += tl.where(
                    chunk_sum > 0.0,
                    tl.exp(chunk_max - safe_row_max) * chunk_sum,
                    0.0,
                )
            has_values = row_sum > 0.0
            safe_row_sum = tl.where(has_values, row_sum, 1.0)
        tile_m = tl.minimum(heads - head_block * BLOCK_M, BLOCK_M)
        tile_n = tl.minimum(LATENT_DIM - output_block * BLOCK_N, BLOCK_N)
        for m_inner in tl.range(0, tile_m, BLOCK_M):
            offs_m = head_block * BLOCK_M + m_inner + tl.arange(0, BLOCK_M)
            m_mask = offs_m < heads
            for n_inner in tl.range(0, tile_n, BLOCK_N):
                offs_n = output_block * BLOCK_N + n_inner + tl.arange(0, BLOCK_N)
                n_mask = offs_n < LATENT_DIM
                accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for sparse_start in tl.range(0, sparse_count, BLOCK_K):
                    offs_k = sparse_start + tl.arange(0, BLOCK_K)
                    k_mask = offs_k < valid_sparse_count
                    if ONLINE_STATS:
                        probabilities = tl.load(
                            exp_ptr
                            + (query_linear * heads + offs_m[:, None]) * sparse_count
                            + offs_k[None, :],
                            mask=m_mask[:, None] & k_mask[None, :],
                            other=0.0,
                        )
                    else:
                        probabilities = tl.load(
                            probabilities_ptr
                            + (query_linear * heads + offs_m[:, None]) * sparse_count
                            + offs_k[None, :],
                            mask=m_mask[:, None] & k_mask[None, :],
                            other=0.0,
                        )
                    selected_v = tl.load(
                        selected_v_ptr
                        + (query_linear * sparse_count + offs_k[:, None]) * LATENT_DIM
                        + offs_n[None, :],
                        mask=k_mask[:, None] & n_mask[None, :],
                        other=0.0,
                    )
                    partial = tl.dot(probabilities, selected_v, out_dtype=tl.float32)
                    if ONLINE_STATS:
                        chunk = sparse_start // BLOCK_S
                        chunk_max = tl.load(
                            stats_ptr + stats_row_base + chunk * 2,
                            mask=m_mask_stats,
                            other=0.0,
                        )
                        chunk_sum = tl.load(
                            stats_ptr + stats_row_base + chunk * 2 + 1,
                            mask=m_mask_stats,
                            other=0.0,
                        )
                        factor = tl.where(
                            has_values & (chunk_sum > 0.0),
                            tl.exp(chunk_max - safe_row_max),
                            0.0,
                        )
                        accumulator += partial * factor[:, None]
                    else:
                        accumulator += partial
                tl.extra.cann.extension.compile_hint(accumulator, "matmul_at_least_once")
                if ONLINE_STATS:
                    accumulator = accumulator / safe_row_sum[:, None]
                output_offsets = (
                    (query_linear * heads + offs_m[:, None]) * LATENT_DIM
                    + offs_n[None, :]
                )
                tl.store(
                    output_ptr + output_offsets,
                    accumulator.to(OUTPUT_DTYPE),
                    mask=(tileid < tilecnt) & m_mask[:, None] & n_mask[None, :],
                )


@triton.jit
def kv_quant_sparse_pv_cube_online_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    QUERY_DTYPE: tl.constexpr,
    SPARSE_INDICES_INDEX: tl.constexpr = -1,
    STATS_INDEX: tl.constexpr = -1,
    EXP_INDEX: tl.constexpr = -1,
    BLOCK_S: tl.constexpr = 128,
    IO_INDICES: tl.constexpr = (0, 1, 2),
    ARG_INDICES: tl.constexpr = (0, 1, 2, 3, 4, 5),
):
    """Online PV path without the optional constexpr mode branch."""
    with al.scope(core_mode="cube"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        heads = tl.load(arg_ptr + ARG_INDICES[2])
        sparse_count = tl.load(arg_ptr + ARG_INDICES[3])
        head_blocks = tl.load(arg_ptr + ARG_INDICES[4])
        output_blocks = tl.load(arg_ptr + ARG_INDICES[5])
        pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        selected_v_ptr = tl.load(pointers + IO_INDICES[1]).to(
            tl.pointer_type(QUERY_DTYPE)
        )
        output_ptr = tl.load(pointers + IO_INDICES[2]).to(
            tl.pointer_type(QUERY_DTYPE)
        )
        if SPARSE_INDICES_INDEX >= 0:
            sparse_ptr = tl.load(pointers + SPARSE_INDICES_INDEX).to(
                tl.pointer_type(tl.int32)
            )
        stats_ptr = tl.load(pointers + STATS_INDEX).to(
            tl.pointer_type(tl.float32)
        )
        exp_ptr = tl.load(pointers + EXP_INDEX).to(
            tl.pointer_type(QUERY_DTYPE)
        )
        output_block = tileid % output_blocks
        head_block = (tileid // output_blocks) % head_blocks
        query_linear = tileid // (output_blocks * head_blocks)
        if SPARSE_INDICES_INDEX >= 0:
            valid_sparse_count = _valid_sparse_prefix_count(
                sparse_ptr, query_linear * sparse_count, sparse_count
            )
        else:
            valid_sparse_count = sparse_count
        stats_chunks = (sparse_count + BLOCK_S - 1) // BLOCK_S
        stats_row_base = (
            query_linear * heads + head_block * BLOCK_M + tl.arange(0, BLOCK_M)
        ) * stats_chunks * 2
        row_max = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        m_mask_stats = head_block * BLOCK_M + tl.arange(0, BLOCK_M) < heads
        for chunk in tl.static_range(0, 16):
            chunk_active = chunk < stats_chunks
            chunk_max = tl.load(
                stats_ptr + stats_row_base + chunk * 2,
                mask=m_mask_stats & chunk_active,
                other=0.0,
            )
            chunk_sum = tl.load(
                stats_ptr + stats_row_base + chunk * 2 + 1,
                mask=m_mask_stats & chunk_active,
                other=0.0,
            )
            row_max = tl.maximum(
                row_max,
                tl.where(chunk_active & (chunk_sum > 0.0), chunk_max, -float("inf")),
            )
        safe_row_max = tl.where(row_max == -float("inf"), 0.0, row_max)
        row_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for chunk in tl.static_range(0, 16):
            chunk_active = chunk < stats_chunks
            chunk_max = tl.load(
                stats_ptr + stats_row_base + chunk * 2,
                mask=m_mask_stats & chunk_active,
                other=0.0,
            )
            chunk_sum = tl.load(
                stats_ptr + stats_row_base + chunk * 2 + 1,
                mask=m_mask_stats & chunk_active,
                other=0.0,
            )
            row_sum += tl.where(
                chunk_active & (chunk_sum > 0.0),
                tl.exp(chunk_max - safe_row_max) * chunk_sum,
                0.0,
            )
        safe_row_sum = tl.where(row_sum > 0.0, row_sum, 1.0)
        tile_m = tl.minimum(heads - head_block * BLOCK_M, BLOCK_M)
        tile_n = tl.minimum(LATENT_DIM - output_block * BLOCK_N, BLOCK_N)
        for m_inner in tl.range(0, tile_m, BLOCK_M):
            offs_m = head_block * BLOCK_M + m_inner + tl.arange(0, BLOCK_M)
            m_mask = offs_m < heads
            for n_inner in tl.range(0, tile_n, BLOCK_N):
                offs_n = output_block * BLOCK_N + n_inner + tl.arange(0, BLOCK_N)
                n_mask = offs_n < LATENT_DIM
                accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for chunk in tl.static_range(0, 16):
                    chunk_start = chunk * BLOCK_S
                    chunk_active = chunk < stats_chunks
                    block_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                    chunk_max = tl.load(
                        stats_ptr + stats_row_base + chunk * 2,
                        mask=m_mask_stats & chunk_active,
                        other=0.0,
                    )
                    chunk_sum = tl.load(
                        stats_ptr + stats_row_base + chunk * 2 + 1,
                        mask=m_mask_stats & chunk_active,
                        other=0.0,
                    )
                    factor = tl.where(
                        chunk_active & (chunk_sum > 0.0),
                        tl.exp(chunk_max - safe_row_max),
                        0.0,
                    )
                    for block_offset in tl.static_range(0, BLOCK_S, BLOCK_K):
                        sparse_start = chunk_start + block_offset
                        offs_k = sparse_start + tl.arange(0, BLOCK_K)
                        k_mask = (
                            (offs_k < valid_sparse_count)
                            & (offs_k < chunk_start + BLOCK_S)
                            & chunk_active
                        )
                        probabilities = tl.load(
                            exp_ptr
                            + (query_linear * heads + offs_m[:, None]) * sparse_count
                            + offs_k[None, :],
                            mask=m_mask[:, None] & k_mask[None, :],
                            other=0.0,
                        )
                        probabilities = (probabilities * factor[:, None]).to(
                            QUERY_DTYPE
                        )
                        selected_v = tl.load(
                            selected_v_ptr
                            + (query_linear * sparse_count + offs_k[:, None]) * LATENT_DIM
                            + offs_n[None, :],
                            mask=k_mask[:, None] & n_mask[None, :],
                            other=0.0,
                        )
                        block_acc += tl.dot(
                            probabilities, selected_v, out_dtype=tl.float32
                        )
                    accumulator += block_acc
                tl.extra.cann.extension.compile_hint(accumulator, "matmul_at_least_once")
                accumulator = accumulator / safe_row_sum[:, None]
                output_offsets = (
                    (query_linear * heads + offs_m[:, None]) * LATENT_DIM
                    + offs_n[None, :]
                )
                tl.store(
                    output_ptr + output_offsets,
                    accumulator.to(QUERY_DTYPE),
                    mask=(tileid < tilecnt) & m_mask[:, None] & n_mask[None, :],
                )


@triton.jit
def kv_quant_sparse_pv_normalize_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_S: tl.constexpr,
    QUERY_DTYPE: tl.constexpr,
    STATS_INDEX: tl.constexpr,
    ACCUMULATOR_INDEX: tl.constexpr,
    OUTPUT_INDEX: tl.constexpr,
    ARG_INDICES: tl.constexpr = (0, 1, 2, 3),
):
    """Vector stage: normalize an FP32 online-PV accumulator and cast it."""
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        heads = tl.load(arg_ptr + ARG_INDICES[2])
        sparse_count = tl.load(arg_ptr + ARG_INDICES[3])
        pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        stats_ptr = tl.load(pointers + STATS_INDEX).to(
            tl.pointer_type(tl.float32)
        )
        accumulator_ptr = tl.load(pointers + ACCUMULATOR_INDEX).to(
            tl.pointer_type(tl.float32)
        )
        output_ptr = tl.load(pointers + OUTPUT_INDEX).to(
            tl.pointer_type(QUERY_DTYPE)
        )

        query_linear = tileid // heads
        head = tileid % heads
        stats_chunks = (sparse_count + BLOCK_S - 1) // BLOCK_S
        stats_base = (query_linear * heads + head) * stats_chunks * 2

        row_max = -float("inf")
        for chunk in tl.range(0, stats_chunks):
            chunk_max = tl.load(stats_ptr + stats_base + chunk * 2)
            chunk_sum = tl.load(stats_ptr + stats_base + chunk * 2 + 1)
            row_max = tl.maximum(
                row_max,
                tl.where(chunk_sum > 0.0, chunk_max, -float("inf")),
            )
        safe_row_max = tl.where(row_max == -float("inf"), 0.0, row_max)

        row_sum = 0.0
        for chunk in tl.range(0, stats_chunks):
            chunk_max = tl.load(stats_ptr + stats_base + chunk * 2)
            chunk_sum = tl.load(stats_ptr + stats_base + chunk * 2 + 1)
            row_sum += tl.where(
                chunk_sum > 0.0,
                tl.exp(chunk_max - safe_row_max) * chunk_sum,
                0.0,
            )
        safe_row_sum = tl.where(row_sum > 0.0, row_sum, 1.0)

        row_base = (query_linear * heads + head) * LATENT_DIM
        for output_start in tl.static_range(0, LATENT_DIM, 128):
            lanes = output_start + tl.arange(0, 128)
            values = tl.load(accumulator_ptr + row_base + lanes)
            tl.store(
                output_ptr + row_base + lanes,
                _cast_pv_dtype(values / safe_row_sum, QUERY_DTYPE),
                mask=tileid < tilecnt,
            )


@triton.jit
def kv_quant_sparse_flash_attention_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_D: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
    QUERY_DTYPE: tl.constexpr,
    KV_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    PV_BLOCK_M: tl.constexpr,
    PV_BLOCK_N: tl.constexpr,
    PV_BLOCK_K: tl.constexpr,
    KV_IS_HIFLOAT8: tl.constexpr,
    KV_IS_PA: tl.constexpr,
):
    """Shallow V0/C1/V1/C2 fusion using existing computes and GM intermediates.

    Each tile owns one query token. Blade inputs precede outputs:
      ios: [key, sparse_indices, query, actual_seq_lengths_kv, block_table,
            selected_k, selected_v, scores, probabilities, softmax_stats,
            exp_workspace, pv_accumulator, attention_out].
      INT32 args: [B, S1, KV_CAPACITY, SPARSE_COUNT, TILE_RECORDS,
                   RECORD_BLOCKS, N1, HEAD_BLOCKS, SPARSE_BLOCKS, SPARSE_MODE,
                   PV_HEAD_BLOCKS, OUTPUT_BLOCKS, TILE_SPARSE, BLOCK_SIZE,
                   MAX_BLOCKS].
    Scores remain unscaled FP32 QK.  Vector writes rounded online weights,
    Cube accumulates weighted V in FP32, and Vector performs final normalization.
    """
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        record_blocks = tl.load(arg_ptr + 5)
        prepare_count = tilecnt * record_blocks
        # Partition record blocks between the two Vector workers.
        for record_block in tl.range(al.sub_vec_id(), record_blocks, 2):
            kv_quant_sparse_prepare_compute(
                ios, args, tileid * record_blocks + record_block, prepare_count,
                BLOCK_D=BLOCK_D, BLOCK_ROPE=BLOCK_ROPE,
                QUERY_DTYPE=QUERY_DTYPE, KV_DTYPE=KV_DTYPE,
                KV_IS_HIFLOAT8=KV_IS_HIFLOAT8, KV_IS_PA=KV_IS_PA,
                USE_VALID_PREFIX=True,
                IO_INDICES=(0, 1, 5, 6), BLOCK_TABLE_INDEX=4,
                PA_ARG_INDICES=(13, 14),
            )
        al.sync_block_set("vector", "cube", 0)
    with al.scope(core_mode="cube"):
        al.sync_block_wait("vector", "cube", 0)
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        head_blocks = tl.load(arg_ptr + 7)
        sparse_blocks = tl.load(arg_ptr + 8)
        score_tiles = head_blocks * sparse_blocks
        for score_tile in tl.range(0, score_tiles):
            kv_quant_sparse_qk_cube_compute(
                ios, args, tileid * score_tiles + score_tile,
                tilecnt * score_tiles,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
                QUERY_DTYPE=QUERY_DTYPE,
                SPARSE_INDICES_INDEX=1,
                IO_INDICES=(2, 5, 7), ARG_INDICES=(0, 1, 6, 3, 7, 8, 12),
            )
        al.sync_block_set("cube", "vector", 1)
    with al.scope(core_mode="vector"):
        al.sync_block_wait("cube", "vector", 1)
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        heads = tl.load(arg_ptr + 6)
        for head in tl.range(al.sub_vec_id(), heads, 2):
            kv_quant_sparse_softmax_online_compute(
                ios, args, tileid * heads + head, tilecnt * heads,
                SOFTMAX_SCALE=SOFTMAX_SCALE, BLOCK_S=BLOCK_S,
                QUERY_DTYPE=QUERY_DTYPE,
                SPARSE_INDICES_INDEX=1,
                STATS_INDEX=9, EXP_INDEX=10,
                IO_INDICES=(7, 3, 8, 9, 10),
                ARG_INDICES=(0, 1, 6, 3, 9),
            )
        al.sync_block_set("vector", "cube", 2)
    with al.scope(core_mode="cube"):
        al.sync_block_wait("vector", "cube", 2)
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        head_blocks = tl.load(arg_ptr + 10)
        output_blocks = tl.load(arg_ptr + 11)
        output_tiles = head_blocks * output_blocks
        for output_tile in tl.range(0, output_tiles):
            kv_quant_sparse_pv_cube_compute(
                ios, args, tileid * output_tiles + output_tile,
                tilecnt * output_tiles, BLOCK_M=PV_BLOCK_M,
                BLOCK_N=PV_BLOCK_N, BLOCK_K=PV_BLOCK_K,
                QUERY_DTYPE=QUERY_DTYPE, OUTPUT_DTYPE=tl.float32,
                SPARSE_INDICES_INDEX=1,
                IO_INDICES=(10, 6, 11),
                ARG_INDICES=(0, 1, 6, 3, 10, 11),
            )
        al.sync_block_set("cube", "vector", 3)
    with al.scope(core_mode="vector"):
        al.sync_block_wait("cube", "vector", 3)
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        heads = tl.load(arg_ptr + 6)
        for head in tl.range(al.sub_vec_id(), heads, 2):
            kv_quant_sparse_pv_normalize_compute(
                ios, args, tileid * heads + head, tilecnt * heads,
                BLOCK_S=BLOCK_S, QUERY_DTYPE=QUERY_DTYPE,
                STATS_INDEX=9, ACCUMULATOR_INDEX=11, OUTPUT_INDEX=12,
                ARG_INDICES=(0, 1, 6, 3),
            )


@triton.jit
def _accumulate_streaming_l1_qk(
    query_ptr, query_linear, heads, qk_heads, qk_head_mask, kv_l1,
    accumulator, FEATURE_OFFSET: tl.constexpr, WIDTH: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    for k_start in tl.range(0, WIDTH, BLOCK_K):
        k_offsets = FEATURE_OFFSET + k_start + tl.arange(0, BLOCK_K)
        query = tl.load(
            query_ptr
            + (query_linear * heads + qk_heads[:, None]) * QUERY_DIM
            + k_offsets[None, :],
            mask=qk_head_mask[:, None],
            other=0.0,
        )
        # This logical feature slice maps to whole zN fractals in L1.
        panel = bl.subview(kv_l1, [0, k_start], [BLOCK_N, BLOCK_K], [1, 1])
        selected_k = bl.to_tensor(panel, writable=False)
        accumulator += tl.dot(query, selected_k.T)
    return accumulator


@triton.jit
def _streaming_qk_tile(
    query_ptr, selected_k_ptr, query_linear, heads, qk_heads, qk_head_mask,
    sparse_count, sparse_offsets, sparse_mask, latent_l1, rope_l1, score_ub,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    KV_ON_L1: tl.constexpr,
):
    qk_accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if KV_ON_L1:
        qk_accumulator = _accumulate_streaming_l1_qk(
            query_ptr, query_linear, heads, qk_heads, qk_head_mask, latent_l1,
            qk_accumulator, 0, LATENT_DIM, BLOCK_N, 128,
        )
        qk_accumulator = _accumulate_streaming_l1_qk(
            query_ptr, query_linear, heads, qk_heads, qk_head_mask, rope_l1,
            qk_accumulator, LATENT_DIM, ROPE_DIM, BLOCK_N, 64,
        )
    else:
        for k_start in tl.range(0, QUERY_DIM, BLOCK_K):
            k_offsets = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offsets < QUERY_DIM
            query = tl.load(
                query_ptr
                + (query_linear * heads + qk_heads[:, None]) * QUERY_DIM
                + k_offsets[None, :],
                mask=qk_head_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            selected_k = tl.load(
                selected_k_ptr
                + (query_linear * sparse_count + sparse_offsets[:, None])
                * QUERY_DIM
                + k_offsets[None, :],
                mask=sparse_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            qk_accumulator += tl.dot(query, selected_k.T)
    tl.extra.cann.extension.compile_hint(
        qk_accumulator, "matmul_at_least_once"
    )
    al.fixpipe(
        qk_accumulator,
        score_ub,
        dual_dst_mode=al.FixpipeDualDstMode.ROW_SPLIT,
    )


@triton.jit
def _streaming_select_row(values, is_head):
    # Keep the selected row's FP32 bits and zero the other rows.
    bits = values.to(tl.int32, bitcast=True) & -is_head.to(tl.int32)
    return tl.sum(bits.to(tl.float32, bitcast=True), axis=0)


@triton.jit
def _streaming_chunk_max(scores, head_lanes, PV_BLOCK_M: tl.constexpr):
    # Keep reductions scalar per head to avoid a missing A5 rank-one fill.
    state = tl.zeros((PV_BLOCK_M, 1), dtype=tl.float32)
    for head_lane in tl.static_range(0, PV_BLOCK_M):
        is_head = head_lanes == head_lane
        lane_scores = _streaming_select_row(scores, is_head)
        maximum = tl.max(lane_scores, axis=0)
        maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
        state = tl.where(is_head, maximum, state)
    return state


@triton.jit
def _streaming_accumulate_denominator(
    exp_scores, correction, previous_sum, sparse_start, head_lanes,
    PV_BLOCK_M: tl.constexpr,
):
    state = tl.zeros((PV_BLOCK_M, 1), dtype=tl.float32)
    for head_lane in tl.static_range(0, PV_BLOCK_M):
        is_head = head_lanes == head_lane
        chunk_sum = tl.sum(_streaming_select_row(exp_scores, is_head), axis=0)
        chunk_scale = tl.sum(_streaming_select_row(correction, is_head), axis=0)
        if sparse_start == 0:
            running_sum = 0.0
        else:
            running_sum = tl.sum(_streaming_select_row(previous_sum, is_head), axis=0)
        contribution = tl.where(chunk_sum > 0.0, chunk_scale * chunk_sum, 0.0)
        state = tl.where(is_head, running_sum + contribution, state)
    return state


@triton.jit
def _store_streaming_pv_accumulator(
    accumulator_ptr, accumulator_0, accumulator_1, query_linear, heads,
    qk_head_block, output_offsets, output_mask, tileid, tilecnt,
    BLOCK_M: tl.constexpr, PV_BLOCK_M: tl.constexpr,
):
    head_offsets_0 = (
        qk_head_block * BLOCK_M + tl.arange(0, PV_BLOCK_M)
    )
    head_offsets_1 = head_offsets_0 + PV_BLOCK_M
    tl.extra.cann.extension.compile_hint(
        accumulator_0, "matmul_at_least_once"
    )
    tl.extra.cann.extension.compile_hint(
        accumulator_1, "matmul_at_least_once"
    )
    tl.store(
        accumulator_ptr
        + (query_linear * heads + head_offsets_0[:, None])
        * LATENT_DIM
        + output_offsets[None, :],
        accumulator_0,
        mask=(tileid < tilecnt)
        & (head_offsets_0[:, None] < heads)
        & output_mask[None, :],
    )
    tl.store(
        accumulator_ptr
        + (query_linear * heads + head_offsets_1[:, None])
        * LATENT_DIM
        + output_offsets[None, :],
        accumulator_1,
        mask=(tileid < tilecnt)
        & (head_offsets_1[:, None] < heads)
        & output_mask[None, :],
    )


@triton.jit
def kv_quant_sparse_streaming_attention_compute(
    ios,
    args,
    tileid,
    tilecnt,
    effective_count,
    latent_l1,
    rope_l1,
    use_l1,
    SOFTMAX_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PV_BLOCK_M: tl.constexpr,
    PV_BLOCK_N: tl.constexpr,
    PV_BLOCK_K: tl.constexpr,
    QUERY_DTYPE: tl.constexpr,
    QUERY_INDEX: tl.constexpr = 2,
    SELECTED_K_INDEX: tl.constexpr = 5,
    SELECTED_V_INDEX: tl.constexpr = 6,
    PV_WORKSPACE_INDEX: tl.constexpr = 9,
    OUTPUT_INDEX: tl.constexpr = 10,
    ARG_INDICES: tl.constexpr = (3, 6, 11),
    COMPACT_128: tl.constexpr = False,
):
    """Stream QK -> online softmax -> PV without QK or P GM traffic.

    Fixpipe splits the QK rows equally between the two Vector workers.
    Pass 1 streams QK to derive the final softmax maximum. Pass 2
    recomputes each QK block, accumulates the FP32 denominator, and publishes
    the rounded, rescaled weights in L1 for Cube PV. Both QK and P stay on
    chip. Vector divides the FP32 PV accumulator before casting the output.

    Compact tiles reduce each UB score row directly in a single pass. Cube
    reuses the packed weights across PV panels and splits each FP32 panel
    into the Vector workers' UB for normalization and final casting.

    The caller-owned score and probability workspaces remain in the ABI but
    this path neither reads nor writes them.
    """
    tl.static_assert(BLOCK_M == 2 * PV_BLOCK_M)
    tl.static_assert(BLOCK_N == PV_BLOCK_K)
    tl.static_assert(BLOCK_N == 16 or BLOCK_N == 32 or BLOCK_N == 64 or BLOCK_N == 128)
    COMPACT_PV: tl.constexpr = BLOCK_N < 128 or COMPACT_128
    tl.static_assert(PV_BLOCK_N == 128 or COMPACT_PV)
    tl.static_assert(LATENT_DIM % PV_BLOCK_N == 0)
    COMPACT_H8: tl.constexpr = COMPACT_128 and BLOCK_N == 128 and BLOCK_M == 8
    tl.static_assert(PV_BLOCK_M % 16 == 0 or COMPACT_H8)

    score_ub = bl.alloc(
        tl.float32, [PV_BLOCK_M, BLOCK_N], al.ascend_address_space.UB
    )
    if COMPACT_PV:
        # The Cube consumes only eight heads in the H8 path, with a physical
        # 16-row zN fractal for each 16-key block of the probability operand.
        P_L1_ROWS: tl.constexpr = 16 if COMPACT_H8 else BLOCK_M
        probability_l1 = bl.alloc(
            QUERY_DTYPE, [P_L1_ROWS, PV_BLOCK_K], al.ascend_address_space.L1
        )
        pv_ub = bl.alloc(
            tl.float32, [PV_BLOCK_M, PV_BLOCK_N], al.ascend_address_space.UB
        )
    else:
        running_max_ub = bl.alloc(
            tl.float32, [PV_BLOCK_M, 1], al.ascend_address_space.UB
        )
        running_sum_ub = bl.alloc(
            tl.float32, [PV_BLOCK_M, 1], al.ascend_address_space.UB
        )
        probability_l1_0 = bl.alloc(
            QUERY_DTYPE, [PV_BLOCK_M, PV_BLOCK_K], al.ascend_address_space.L1
        )
        probability_l1_1 = bl.alloc(
            QUERY_DTYPE, [PV_BLOCK_M, PV_BLOCK_K], al.ascend_address_space.L1
        )

    arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
    sparse_count = tl.load(arg_ptr + ARG_INDICES[0])
    heads = tl.load(arg_ptr + ARG_INDICES[1])
    if COMPACT_PV:
        output_blocks = LATENT_DIM // PV_BLOCK_N
    else:
        output_blocks = tl.load(arg_ptr + ARG_INDICES[2])

    pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
    query_ptr = tl.load(pointers + QUERY_INDEX).to(
        tl.pointer_type(QUERY_DTYPE)
    )
    selected_k_ptr = tl.load(pointers + SELECTED_K_INDEX).to(
        tl.pointer_type(QUERY_DTYPE)
    )
    selected_v_ptr = tl.load(pointers + SELECTED_V_INDEX).to(
        tl.pointer_type(QUERY_DTYPE)
    )
    if COMPACT_PV:
        output_ptr = tl.load(pointers + OUTPUT_INDEX).to(tl.pointer_type(QUERY_DTYPE))
    else:
        accumulator_ptr = tl.load(pointers + PV_WORKSPACE_INDEX).to(
            tl.pointer_type(tl.float32)
        )
        # Keep 512-wide Cube rows aligned. Denominators follow the accumulator plane.
        query_count = tl.load(arg_ptr).to(tl.int64) * tl.load(arg_ptr + 1)
        denominator_ptr = accumulator_ptr + query_count * heads * LATENT_DIM

    query_linear = tileid
    # Match the sparse loop bounds on Cube and Vector. Keep one masked
    # iteration for empty rows so the PV accumulators produce zero output.
    sparse_limit = tl.maximum(effective_count, 1)
    single_sparse_block = effective_count <= BLOCK_N
    score_output_blocks = tl.where(single_sparse_block, 1, output_blocks)
    qk_head_blocks = tl.cdiv(heads, BLOCK_M)

    # Event 4 releases the per-worker UB to Cube. Event 5 publishes QK,
    # then each compact PV panel after Vector publishes P. Events 6 and 7
    # release and publish the L1 probability tile, respectively.
    with al.scope(core_mode="vector"):
        al.sync_block_set(
            "vector", "cube", 4, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX
        )
        for qk_head_block in tl.range(0, qk_head_blocks):
            local_head_base = (
                qk_head_block * BLOCK_M
                + al.sub_vec_id() * PV_BLOCK_M
            )
            local_heads = local_head_base + tl.arange(0, PV_BLOCK_M)
            local_head_mask = local_heads < heads
            if COMPACT_PV:
                al.sync_block_wait(
                    "cube", "vector", 5, al.PIPE.PIPE_FIX, al.PIPE.PIPE_V
                )
                head_valid = (tileid < tilecnt) & local_head_mask[:, None]
                key_lanes = tl.arange(0, BLOCK_N)
                valid = head_valid & (key_lanes[None, :] < effective_count)
                scores = bl.to_tensor(score_ub, writable=False) * SOFTMAX_SCALE
                masked_scores = tl.where(valid, scores, -float("inf"))
                row_max = tl.max(masked_scores, axis=1, keep_dims=True)
                # Empty rows use a finite shift and produce all-zero weights.
                row_max = tl.where(head_valid & (effective_count > 0), row_max, 0.0)
                weights = tl.exp(masked_scores - row_max)
                if COMPACT_128:
                    even, odd = tl.split(weights.reshape(PV_BLOCK_M, 64, 2))
                    row_sum = tl.sum(even + odd, axis=1, keep_dims=True)
                else:
                    row_sum = tl.sum(weights, axis=1, keep_dims=True)
                pv_weights = _cast_pv_dtype(weights, QUERY_DTYPE)

                al.sync_block_wait(
                    "cube", "vector", 6, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3
                )
                if COMPACT_H8:
                    # Workers write heads 0–3 and 4–7 of each 16-row fractal.
                    # Each key fractal spans two rows of the ND carrier.
                    # The workers fill disjoint halves of each even row.
                    packed_weights = (
                        pv_weights.reshape(PV_BLOCK_M, PV_BLOCK_K // 16, 16)
                        .trans(1, 0, 2)
                        .reshape(PV_BLOCK_K // 16, PV_BLOCK_M * 16)
                    )
                    probability_half = bl.subview(
                        probability_l1, [0, al.sub_vec_id() * PV_BLOCK_M * 16],
                        [PV_BLOCK_K // 16, PV_BLOCK_M * 16], [2, 1],
                    )
                    al.copy(
                        bl.to_buffer(packed_weights, al.ascend_address_space.UB),
                        probability_half,
                    )
                elif BLOCK_N == 16:
                    # One key fractal is already laid out in head-row order.
                    probability_half = bl.subview(
                        probability_l1, [al.sub_vec_id() * PV_BLOCK_M, 0],
                        [PV_BLOCK_M, PV_BLOCK_K], [1, 1],
                    )
                    al.copy(
                        bl.to_buffer(pv_weights, al.ascend_address_space.UB),
                        probability_half,
                    )
                else:
                    packed_weights = (
                        pv_weights.reshape(PV_BLOCK_M // 16, 16, PV_BLOCK_K // 16, 16)
                        .trans(2, 0, 1, 3)
                        .reshape(PV_BLOCK_M, PV_BLOCK_K)
                    )
                    weights_ub = bl.to_buffer(packed_weights, al.ascend_address_space.UB)
                    # In zN, both workers' head rows are adjacent within
                    # each 16-key fractal.
                    FRACTAL_ROWS: tl.constexpr = PV_BLOCK_M * 16 // PV_BLOCK_K
                    if COMPACT_128:
                        tl.static_assert(PV_BLOCK_K == 128 and FRACTAL_ROWS == 2)
                        # Copy one physical row position across all eight key
                        # fractals, then copy the other row position.
                        worker_row = al.sub_vec_id() * FRACTAL_ROWS
                        for row in tl.static_range(FRACTAL_ROWS):
                            source_row = tl.full((), row, tl.int32)
                            source = bl.subview(
                                weights_ub, [source_row, 0],
                                [PV_BLOCK_K // 16, PV_BLOCK_K], [FRACTAL_ROWS, 1],
                            )
                            destination = bl.subview(
                                probability_l1, [worker_row + row, 0],
                                [PV_BLOCK_K // 16, PV_BLOCK_K], [2 * FRACTAL_ROWS, 1],
                            )
                            al.copy(source, destination)
                    else:
                        for fractal in tl.static_range(PV_BLOCK_K // 16):
                            source = bl.subview(
                                weights_ub, [fractal * FRACTAL_ROWS, 0],
                                [FRACTAL_ROWS, PV_BLOCK_K], [1, 1],
                            )
                            destination = bl.subview(
                                probability_l1, [(2 * fractal + al.sub_vec_id()) * FRACTAL_ROWS, 0],
                                [FRACTAL_ROWS, PV_BLOCK_K], [1, 1],
                            )
                            al.copy(source, destination)
                al.sync_block_set(
                    "vector", "cube", 7, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1
                )
                safe_sum = tl.where(row_sum > 0.0, row_sum, 1.0)
                head_rows = query_linear * heads + local_heads[:, None]
                for output_block in tl.range(0, output_blocks):
                    al.sync_block_wait(
                        "cube", "vector", 5, al.PIPE.PIPE_FIX, al.PIPE.PIPE_V
                    )
                    pv = bl.to_tensor(pv_ub, writable=False)
                    output = _cast_pv_dtype(pv / safe_sum, QUERY_DTYPE)
                    output_offsets = output_block * PV_BLOCK_N + tl.arange(0, PV_BLOCK_N)
                    tl.store(
                        output_ptr + head_rows * LATENT_DIM + output_offsets[None, :],
                        output, mask=head_valid,
                    )
                    # Release UB for the next PV panel or the next group's QK.
                    al.sync_block_set(
                        "vector", "cube", 4, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX
                    )
            else:
                head_lanes = tl.arange(0, PV_BLOCK_M)[:, None]
                for output_block in tl.range(0, score_output_blocks):
                    for sparse_start in tl.range(0, sparse_limit, BLOCK_N):
                        al.sync_block_wait(
                            "cube", "vector", 5,
                            al.PIPE.PIPE_FIX, al.PIPE.PIPE_V,
                        )
                        sparse_offsets = sparse_start + tl.arange(0, BLOCK_N)
                        valid = (
                            (tileid < tilecnt)
                            & local_head_mask[:, None]
                            & (sparse_offsets[None, :] < effective_count)
                        )
                        scores = bl.to_tensor(score_ub).to(tl.float32) * SOFTMAX_SCALE
                        scores = tl.where(valid, scores, -float("inf"))
                        chunk_max = _streaming_chunk_max(
                            scores, head_lanes, PV_BLOCK_M
                        )
                        if sparse_start != 0:
                            chunk_max = tl.maximum(
                                chunk_max, bl.to_tensor(running_max_ub, writable=False)
                            )
                        al.copy(
                            bl.to_buffer(chunk_max, al.ascend_address_space.UB),
                            running_max_ub,
                        )
                        if not single_sparse_block:
                            al.sync_block_set(
                                "vector", "cube", 4,
                                al.PIPE.PIPE_V, al.PIPE.PIPE_FIX,
                            )

                    # For one sparse block, UB still holds the scores from pass
                    # 1. Otherwise Cube recomputes each block before PV.
                    for sparse_start in tl.range(0, sparse_limit, BLOCK_N):
                        if not single_sparse_block:
                            al.sync_block_wait(
                                "cube", "vector", 5,
                                al.PIPE.PIPE_FIX, al.PIPE.PIPE_V,
                            )
                        sparse_offsets = sparse_start + tl.arange(0, BLOCK_N)
                        valid = (
                            (tileid < tilecnt)
                            & local_head_mask[:, None]
                            & (sparse_offsets[None, :] < effective_count)
                        )
                        scores = bl.to_tensor(score_ub).to(tl.float32) * SOFTMAX_SCALE
                        scores = tl.where(valid, scores, -float("inf"))
                        final_max = bl.to_tensor(running_max_ub, writable=False)
                        chunk_max = final_max
                        if not single_sparse_block:
                            chunk_max = _streaming_chunk_max(
                                scores, head_lanes, PV_BLOCK_M
                            )
                        exp_scores = tl.exp(scores - chunk_max)
                        correction = tl.exp(chunk_max - final_max)
                        # Round local exponentials before the cross-chunk scale.
                        rounded_exp = _cast_pv_dtype(exp_scores, QUERY_DTYPE).to(tl.float32)
                        pv_weights = (rounded_exp * correction).to(QUERY_DTYPE)
                        if output_block == 0:
                            denominator = _streaming_accumulate_denominator(
                                exp_scores, correction,
                                bl.to_tensor(running_sum_ub, writable=False),
                                sparse_start, head_lanes, PV_BLOCK_M,
                            )
                            if sparse_start + BLOCK_N >= sparse_limit:
                                head_rows = query_linear * heads + local_heads[:, None]
                                tl.store(
                                    denominator_ptr + head_rows, denominator,
                                    mask=(tileid < tilecnt) & local_head_mask[:, None],
                                )
                            else:
                                al.copy(
                                    bl.to_buffer(denominator, al.ascend_address_space.UB),
                                    running_sum_ub,
                                )
                        # Pack the weight tile in the Cube L1 operand's zN order.
                        pv_weights = (
                            pv_weights.reshape(
                                PV_BLOCK_M // 16, 16, PV_BLOCK_K // 16, 16
                            )
                            .trans(2, 0, 1, 3)
                            .reshape(PV_BLOCK_M, PV_BLOCK_K)
                        )
                        al.sync_block_set(
                            "vector", "cube", 4,
                            al.PIPE.PIPE_V, al.PIPE.PIPE_FIX,
                        )
                        al.sync_block_wait(
                            "cube", "vector", 6,
                            al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3,
                        )
                        if al.sub_vec_id() == 0:
                            al.copy(
                                bl.to_buffer(
                                    pv_weights, al.ascend_address_space.UB
                                ),
                                probability_l1_0,
                            )
                        else:
                            al.copy(
                                bl.to_buffer(
                                    pv_weights, al.ascend_address_space.UB
                                ),
                                probability_l1_1,
                            )
                        al.sync_block_set(
                            "vector", "cube", 7,
                            al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1,
                        )
        # Consume the final probability-buffer release before reusing IDs.
        al.sync_block_wait(
            "cube", "vector", 6, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3
        )

    with al.scope(core_mode="cube"):
        al.sync_block_set(
            "cube", "vector", 6, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3
        )
        for qk_head_block in tl.range(0, qk_head_blocks):
            qk_heads = qk_head_block * BLOCK_M + tl.arange(0, BLOCK_M)
            qk_head_mask = qk_heads < heads
            for output_block in tl.range(0, output_blocks):
                output_offsets = (
                    output_block * PV_BLOCK_N + tl.arange(0, PV_BLOCK_N)
                )
                output_mask = output_offsets < LATENT_DIM

                # Pass 1: stream QK so Vector can derive the final maximum
                # for every local head.
                if output_block < score_output_blocks:
                    for sparse_start in tl.range(0, sparse_limit, BLOCK_N):
                        al.sync_block_wait(
                            "vector", "cube", 4,
                            al.PIPE.PIPE_V, al.PIPE.PIPE_FIX,
                        )
                        sparse_offsets = sparse_start + tl.arange(0, BLOCK_N)
                        sparse_mask = sparse_offsets < effective_count
                        if use_l1:
                            _streaming_qk_tile(
                                query_ptr, selected_k_ptr, query_linear, heads, qk_heads, qk_head_mask,
                                sparse_count, sparse_offsets, sparse_mask, latent_l1, rope_l1, score_ub,
                                BLOCK_M, BLOCK_N, BLOCK_K, True,
                            )
                        else:
                            _streaming_qk_tile(
                                query_ptr, selected_k_ptr, query_linear, heads, qk_heads, qk_head_mask,
                                sparse_count, sparse_offsets, sparse_mask, latent_l1, rope_l1, score_ub,
                                BLOCK_M, BLOCK_N, BLOCK_K, False,
                            )
                        al.sync_block_set(
                            "cube", "vector", 5,
                            al.PIPE.PIPE_FIX, al.PIPE.PIPE_V,
                        )

                # Stream each long-row block through QK and PV. A short
                # row publishes P once and keeps it live across output blocks.
                if COMPACT_PV:
                    if output_block == 0:
                        al.sync_block_wait(
                            "vector", "cube", 7, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1
                        )
                    if PV_BLOCK_N == LATENT_DIM:
                        v_panel = latent_l1
                    else:
                        v_panel = bl.subview(
                            latent_l1, [0, output_block * PV_BLOCK_N],
                            [BLOCK_N, PV_BLOCK_N], [1, 1],
                        )
                    if COMPACT_H8:
                        p_panel = bl.subview(
                            probability_l1, [0, 0], [BLOCK_M, PV_BLOCK_K], [1, 1],
                        )
                    else:
                        p_panel = probability_l1
                    accumulator = tl.dot(
                        bl.to_tensor(p_panel, writable=False),
                        bl.to_tensor(v_panel, writable=False),
                    )
                    if output_block == output_blocks - 1:
                        al.sync_block_set(
                            "cube", "vector", 6, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3
                        )
                    if output_block != 0:
                        al.sync_block_wait(
                            "vector", "cube", 4, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX
                        )
                    al.fixpipe(
                        accumulator, pv_ub,
                        dual_dst_mode=al.FixpipeDualDstMode.ROW_SPLIT,
                    )
                    al.sync_block_set(
                        "cube", "vector", 5, al.PIPE.PIPE_FIX, al.PIPE.PIPE_V
                    )
                elif use_l1:
                    if output_block == 0:
                        al.sync_block_wait(
                            "vector", "cube", 7, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1
                        )
                    v_panel = bl.subview(
                        latent_l1, [0, output_block * PV_BLOCK_N],
                        [BLOCK_N, PV_BLOCK_N], [1, 1],
                    )
                    selected_v = bl.to_tensor(v_panel, writable=False)
                    accumulator_0 = tl.dot(bl.to_tensor(probability_l1_0), selected_v)
                    accumulator_1 = tl.dot(bl.to_tensor(probability_l1_1), selected_v)
                    if output_block == output_blocks - 1:
                        al.sync_block_set(
                            "cube", "vector", 6, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3
                        )
                    _store_streaming_pv_accumulator(
                        accumulator_ptr, accumulator_0, accumulator_1, query_linear, heads,
                        qk_head_block, output_offsets, output_mask, tileid, tilecnt,
                        BLOCK_M, PV_BLOCK_M,
                    )
                else:
                    accumulator_0 = tl.zeros(
                        (PV_BLOCK_M, PV_BLOCK_N), dtype=tl.float32
                    )
                    accumulator_1 = tl.zeros(
                        (PV_BLOCK_M, PV_BLOCK_N), dtype=tl.float32
                    )
                    for sparse_start in tl.range(0, sparse_limit, BLOCK_N):
                        sparse_offsets = sparse_start + tl.arange(0, BLOCK_N)
                        sparse_mask = sparse_offsets < effective_count
                        if not single_sparse_block:
                            al.sync_block_wait(
                                "vector", "cube", 4,
                                al.PIPE.PIPE_V, al.PIPE.PIPE_FIX,
                            )
                            _streaming_qk_tile(
                                query_ptr, selected_k_ptr, query_linear, heads, qk_heads, qk_head_mask,
                                sparse_count, sparse_offsets, sparse_mask, latent_l1, rope_l1, score_ub,
                                BLOCK_M, BLOCK_N, BLOCK_K, False,
                            )
                            al.sync_block_set(
                                "cube", "vector", 5,
                                al.PIPE.PIPE_FIX, al.PIPE.PIPE_V,
                            )
                        if output_block < score_output_blocks:
                            al.sync_block_wait(
                                "vector", "cube", 7,
                                al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1,
                            )
                        selected_v = tl.load(
                            selected_v_ptr
                            + (query_linear * sparse_count
                               + sparse_offsets[:, None])
                            * LATENT_DIM
                            + output_offsets[None, :],
                            mask=sparse_mask[:, None] & output_mask[None, :],
                            other=0.0,
                        )
                        accumulator_0 += tl.dot(
                            bl.to_tensor(probability_l1_0), selected_v
                        )
                        accumulator_1 += tl.dot(
                            bl.to_tensor(probability_l1_1), selected_v
                        )
                        if not single_sparse_block or output_block == output_blocks - 1:
                            al.sync_block_set(
                                "cube", "vector", 6,
                                al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3,
                            )

                    _store_streaming_pv_accumulator(
                        accumulator_ptr, accumulator_0, accumulator_1, query_linear, heads,
                        qk_head_block, output_offsets, output_mask, tileid, tilecnt,
                        BLOCK_M, PV_BLOCK_M,
                    )
        # Consume the final UB release before reusing event IDs.
        al.sync_block_wait(
            "vector", "cube", 4, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX
        )


@triton.jit
def _live_sparse_prefix_count(row_ptr, limit):
    """Clip a TopK row with a contiguous negative padding suffix."""
    count = limit
    if limit > 0:
        # Fresh indexer output normally fills the causal prefix.
        if tl.load(row_ptr + limit - 1) < 0:
            begin = 0
            end = limit - 1
            while begin < end:
                middle = begin + (end - begin) // 2
                token = tl.load(row_ptr + middle)
                begin = tl.where(token >= 0, middle + 1, begin)
                end = tl.where(token < 0, middle, end)
            count = begin
    return count


@triton.jit
def _load_four_paged_keys(key_address, first_record):
    """Read four consecutive packed FP8 records and arrange their 16-wide L1 slabs."""
    records = first_record + tl.arange(0, 4)
    quant_ptr = key_address.to(tl.pointer_type(tl.float8e4nv))
    scale_ptr = (key_address + SCALE_BYTE_OFFSET).to(tl.pointer_type(tl.float32))
    rope_ptr = (key_address + ROPE_BYTE_OFFSET).to(tl.pointer_type(tl.bfloat16))
    # Use a separate strided load for each field. Strides are in elements.
    quant = tl.load(quant_ptr + records[:, None] * PACKED_K_DIM + tl.arange(0, LATENT_DIM)[None, :])
    scales = tl.load(
        scale_ptr + records[:, None] * (PACKED_K_DIM // 4) + tl.arange(0, LATENT_DIM // SCALE_GROUP)[None, :]
    )
    rope = tl.load(rope_ptr + records[:, None] * (PACKED_K_DIM // 2) + tl.arange(0, ROPE_DIM)[None, :])
    groups = quant.to(tl.float32).reshape(4, LATENT_DIM // SCALE_GROUP, SCALE_GROUP)
    latent = (groups * scales[:, :, None]).to(tl.bfloat16)
    latent = latent.reshape(4, LATENT_DIM // 16, 16).trans(1, 0, 2).reshape(LATENT_DIM // 16, 64)
    rope = rope.reshape(4, ROPE_DIM // 16, 16).trans(1, 0, 2).reshape(ROPE_DIM // 16, 64)
    return latent, rope


@triton.jit
def _prepare_sparse_kv_l1(
    ios, arg_ptr, tileid, effective_count, latent_l1, rope_l1,
    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_ROPE: tl.constexpr,
    QUERY_DTYPE: tl.constexpr, KV_DTYPE: tl.constexpr,
    KV_IS_HIFLOAT8: tl.constexpr, KV_IS_PA: tl.constexpr,
    BALANCE_LIVE_KEYS: tl.constexpr = False,
):
    # Cube views these allocations in zN order. Vector writes the same
    # physical addresses as strided ND buffer views.
    HALF_ROWS: tl.constexpr = BLOCK_N // 2
    LATENT_ROWS_PER_LINE: tl.constexpr = BLOCK_D // 16
    ROPE_ROWS_PER_LINE: tl.constexpr = BLOCK_ROPE // 16
    LATENT_LINE_STRIDE: tl.constexpr = BLOCK_N // LATENT_ROWS_PER_LINE
    ROPE_LINE_STRIDE: tl.constexpr = BLOCK_N // ROPE_ROWS_PER_LINE
    LATENT_HALF_LINES: tl.constexpr = HALF_ROWS // LATENT_ROWS_PER_LINE
    ROPE_HALF_LINES: tl.constexpr = HALF_ROWS // ROPE_ROWS_PER_LINE

    worker = al.sub_vec_id()
    row_start = worker * HALF_ROWS
    clear_half = True
    if BALANCE_LIVE_KEYS:
        tl.static_assert(BLOCK_N == 128)
        # Compact 128-key tiles have 65–128 live keys. The first 64 slots
        # will all be overwritten. Only worker 1 owns the padded suffix.
        clear_half = (worker != 0) & (effective_count < BLOCK_N)
    if clear_half:
        if BLOCK_N == 16:
            latent_zero = tl.full((BLOCK_D // 32, HALF_ROWS * 16), 0, tl.int16).to(
                QUERY_DTYPE, bitcast=True
            )
            latent_zero_ub = bl.to_buffer(latent_zero, al.ascend_address_space.UB)
            for slab in tl.static_range(2):
                latent_half = bl.subview(
                    latent_l1, [0, row_start * 16 + slab * BLOCK_N * 16],
                    [BLOCK_D // 32, HALF_ROWS * 16], [1, 1],
                )
                al.copy(latent_zero_ub, latent_half)
        elif BLOCK_N == 32:
            # Both workers share one latent line and own disjoint key columns.
            latent_zero = tl.full((BLOCK_D // 16, HALF_ROWS * 16), 0, tl.int16).to(
                QUERY_DTYPE, bitcast=True
            )
            latent_half = bl.subview(
                latent_l1, [0, row_start * 16],
                [BLOCK_D // 16, HALF_ROWS * 16], [1, 1],
            )
            al.copy(bl.to_buffer(latent_zero, al.ascend_address_space.UB), latent_half)
        else:
            latent_zero = tl.full((BLOCK_D // 16, BLOCK_D), 0, tl.int16).to(
                QUERY_DTYPE, bitcast=True
            )
            latent_zero_ub = bl.to_buffer(latent_zero, al.ascend_address_space.UB)
            for line in tl.static_range(LATENT_HALF_LINES):
                latent_half = bl.subview(
                    latent_l1, [worker * LATENT_HALF_LINES + line, 0],
                    [BLOCK_D // 16, BLOCK_D], [LATENT_LINE_STRIDE, 1],
                )
                al.copy(latent_zero_ub, latent_half)
        rope_zero = tl.full((ROPE_HALF_LINES, BLOCK_ROPE), 0, tl.int16).to(
            QUERY_DTYPE, bitcast=True
        )
        rope_zero_ub = bl.to_buffer(rope_zero, al.ascend_address_space.UB)
        for feature in tl.range(0, BLOCK_ROPE // 16):
            rope_half = bl.subview(
                rope_l1, [feature * ROPE_LINE_STRIDE + worker * ROPE_HALF_LINES, 0],
                [ROPE_HALF_LINES, BLOCK_ROPE], [1, 1],
            )
            al.copy(rope_zero_ub, rope_half)

    q_seq = tl.load(arg_ptr + 1)
    kv_capacity = tl.load(arg_ptr + 2)
    sparse_count = tl.load(arg_ptr + 3)
    pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
    key_address = tl.load(pointers).to(tl.uint64)
    sparse_ptr = tl.load(pointers + 1).to(tl.pointer_type(tl.int32))
    batch_idx = tileid // q_seq
    if KV_IS_PA:
        block_size = tl.load(arg_ptr + 13)
        max_blocks = tl.load(arg_ptr + 14)
        table = tl.load(pointers + 4).to(tl.pointer_type(tl.int32))

    if BALANCE_LIVE_KEYS:
        split = tl.cdiv(effective_count, 2)
        row_start = tl.where(worker == 0, 0, split)
        row_end = tl.where(worker == 0, split, effective_count)
    else:
        row_end = tl.minimum(effective_count, row_start + HALF_ROWS)

    # The GLM indexer emits 0..live-1 below TopK during fresh prefill.
    # Shuffled rows and rows spanning pages still need per-key translation.
    if (BLOCK_N == 32 or BLOCK_N == 64 or BALANCE_LIVE_KEYS) and KV_IS_PA and (
        QUERY_DTYPE == tl.bfloat16 and KV_DTYPE == tl.float8e4nv and not KV_IS_HIFLOAT8
    ):
        if (tl.load(arg_ptr + 6) == 8) & (effective_count <= block_size):
            lanes = tl.arange(0, BLOCK_N)
            ids = tl.load(sparse_ptr + tileid * sparse_count + lanes, lanes < effective_count, other=-1)
            mismatch = tl.where((lanes < effective_count) & (ids != lanes), 1, 0)
            if tl.sum(mismatch, 0) == 0:
                page = tl.load(table + batch_idx * max_blocks)
                first_record = page.to(tl.int64) * block_size
                if BALANCE_LIVE_KEYS:
                    # Only worker 1 clears padding. Rounding the split up to
                    # four keeps worker 0 within its first 64 live slots.
                    split = tl.cdiv(effective_count, 8) * 4
                    row_start = tl.where(worker == 0, 0, split)
                    row_end = tl.where(worker == 0, split, effective_count)
                # Shorter tiles keep each worker within the half it cleared.
                # Leave up to three keys to the common single-row loop.
                stop = tl.maximum(row_start, row_end // 4 * 4)
                for start in tl.range(row_start, stop, 4):
                    latent_group, rope_group = _load_four_paged_keys(key_address, first_record + start)
                    latent_dst = bl.subview(
                        latent_l1, [start // LATENT_ROWS_PER_LINE, (start % LATENT_ROWS_PER_LINE) * 16],
                        [BLOCK_D // 16, 64], [LATENT_LINE_STRIDE, 1],
                    )
                    rope_dst = bl.subview(
                        rope_l1, [start // ROPE_ROWS_PER_LINE, 0],
                        [BLOCK_ROPE // 16, 64], [ROPE_LINE_STRIDE, 1],
                    )
                    al.copy(bl.to_buffer(latent_group, al.ascend_address_space.UB), latent_dst)
                    al.copy(bl.to_buffer(rope_group, al.ascend_address_space.UB), rope_dst)
                row_start = stop

    for row in tl.range(row_start, row_end):
        token = tl.load(sparse_ptr + tileid * sparse_count + row)
        if KV_IS_PA:
            physical_block = tl.load(table + batch_idx * max_blocks + token // block_size)
            record = physical_block.to(tl.int64) * block_size + token % block_size
        else:
            record = batch_idx.to(tl.int64) * kv_capacity + token
        latent = _dequant_quantized_latent(
            key_address, record, BLOCK_D, QUERY_DTYPE, KV_DTYPE, KV_IS_HIFLOAT8,
        ).to(QUERY_DTYPE)
        latent_ub = bl.to_buffer(
            latent.reshape(BLOCK_D // 16, 16), al.ascend_address_space.UB
        )
        if BLOCK_N == 16:
            # A physical row holds two consecutive zN feature slabs.
            # The buffer API requires a tensor offset for a strided subview.
            source_start = tl.full((), 0, tl.int32)
            for slab in tl.static_range(2):
                latent_src = bl.subview(
                    latent_ub, [source_start + slab, 0], [BLOCK_D // 32, 16], [2, 1]
                )
                latent_dst = bl.subview(
                    latent_l1, [0, row * 16 + slab * BLOCK_N * 16],
                    [BLOCK_D // 32, 16], [1, 1],
                )
                al.copy(latent_src, latent_dst)
        else:
            latent_panel = bl.subview(
                latent_l1, [row // LATENT_ROWS_PER_LINE, (row % LATENT_ROWS_PER_LINE) * 16],
                [BLOCK_D // 16, 16], [LATENT_LINE_STRIDE, 1],
            )
            al.copy(latent_ub, latent_panel)
        record_address = key_address + record.to(tl.uint64) * PACKED_K_DIM
        rope_ptr = (record_address + ROPE_BYTE_OFFSET).to(tl.pointer_type(QUERY_DTYPE))
        rope = tl.load(rope_ptr + tl.arange(0, BLOCK_ROPE))
        rope_panel = bl.subview(
            rope_l1, [row // ROPE_ROWS_PER_LINE, (row % ROPE_ROWS_PER_LINE) * 16],
            [BLOCK_ROPE // 16, 16], [ROPE_LINE_STRIDE, 1],
        )
        al.copy(
            bl.to_buffer(rope.reshape(BLOCK_ROPE // 16, 16), al.ascend_address_space.UB),
            rope_panel,
        )


@triton.jit
def kv_quant_sparse_flash_attention_streaming_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_D: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
    QUERY_DTYPE: tl.constexpr,
    KV_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    PV_BLOCK_M: tl.constexpr,
    PV_BLOCK_N: tl.constexpr,
    PV_BLOCK_K: tl.constexpr,
    KV_IS_HIFLOAT8: tl.constexpr,
    KV_IS_PA: tl.constexpr,
    LIVE_KV_ONLY: tl.constexpr = False,
    DIRECT_L1_KV: tl.constexpr = False,
    SHORT_CUBE_KV: tl.constexpr = False,
):
    """V0/C1 fusion followed by streaming QK/softmax/PV deep fusion.

    Each tile owns one query token. Blade inputs precede outputs:
      ios: [key, sparse_indices, query, actual_seq_lengths_kv, block_table,
            selected_k, selected_v, scores, probabilities,
            pv_workspace, attention_out].
      INT32 args: [B, S1, KV_CAPACITY, SPARSE_COUNT, TILE_RECORDS,
                   RECORD_BLOCKS, N1, HEAD_BLOCKS, SPARSE_BLOCKS, SPARSE_MODE,
                   PV_HEAD_BLOCKS, OUTPUT_BLOCKS, TILE_SPARSE, BLOCK_SIZE,
                   MAX_BLOCKS].
    The score and probability IO slots are retained for ABI compatibility.
    The FP32 workspace holds aligned accumulators followed by per-head
    denominators.
    """
    arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
    q_seq = tl.load(arg_ptr + 1)
    sparse_count = tl.load(arg_ptr + 3)
    sparse_mode = tl.load(arg_ptr + 9)
    pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
    actual_kv_ptr = tl.load(pointers + 3).to(tl.pointer_type(tl.int32))
    actual_kv = tl.load(actual_kv_ptr + tileid // q_seq, mask=tileid < tilecnt, other=0)
    causal_count = actual_kv - q_seq + tileid % q_seq + 1
    effective_count = tl.maximum(
        0, tl.minimum(sparse_count, tl.where(sparse_mode == 3, causal_count, actual_kv))
    )
    if LIVE_KV_ONLY:
        sparse_ptr = tl.load(pointers + 1).to(tl.pointer_type(tl.int32))
        # Shared by V0 and both sides of the streaming handshake.
        effective_count = _live_sparse_prefix_count(
            sparse_ptr + tileid * sparse_count, effective_count
        )

    use_short_tile = False
    use_32_key_tile = False
    use_64_key_tile = False
    use_128_key_tile = False
    use_h8_128_key_tile = False
    if SHORT_CUBE_KV:
        tl.static_assert(DIRECT_L1_KV)
        use_short_tile = effective_count <= 16
        use_32_key_tile = effective_count <= 32
        use_64_key_tile = effective_count <= 64
        heads = tl.load(arg_ptr + 6)
        use_128_key_tile = (heads <= 16) & (effective_count <= 128)
        if KV_IS_PA and QUERY_DTYPE == tl.bfloat16 and KV_DTYPE == tl.float8e4nv:
            use_h8_128_key_tile = use_128_key_tile & (heads == 8)
    if use_short_tile:
        _run_streaming_sparse_attention(
            ios, args, arg_ptr, tileid, tilecnt, effective_count,
            BLOCK_D, BLOCK_ROPE, QUERY_DTYPE, KV_DTYPE, 64, 16,
            BLOCK_K, SOFTMAX_SCALE, 32, LATENT_DIM, 16,
            KV_IS_HIFLOAT8, KV_IS_PA, LIVE_KV_ONLY, DIRECT_L1_KV,
        )
    elif use_32_key_tile:
        _run_streaming_sparse_attention(
            ios, args, arg_ptr, tileid, tilecnt, effective_count,
            BLOCK_D, BLOCK_ROPE, QUERY_DTYPE, KV_DTYPE, 64, 32,
            BLOCK_K, SOFTMAX_SCALE, 32, LATENT_DIM, 32,
            KV_IS_HIFLOAT8, KV_IS_PA, LIVE_KV_ONLY, DIRECT_L1_KV,
        )
    elif use_64_key_tile:
        _run_streaming_sparse_attention(
            ios, args, arg_ptr, tileid, tilecnt, effective_count,
            BLOCK_D, BLOCK_ROPE, QUERY_DTYPE, KV_DTYPE, 64, 64,
            BLOCK_K, SOFTMAX_SCALE, 32, 256, 64,
            KV_IS_HIFLOAT8, KV_IS_PA, LIVE_KV_ONLY, DIRECT_L1_KV,
        )
    elif use_h8_128_key_tile:
        _run_streaming_sparse_attention(
            ios, args, arg_ptr, tileid, tilecnt, effective_count,
            BLOCK_D, BLOCK_ROPE, QUERY_DTYPE, KV_DTYPE, 8, 128,
            BLOCK_K, SOFTMAX_SCALE, 4, 128, 128,
            KV_IS_HIFLOAT8, KV_IS_PA, LIVE_KV_ONLY, DIRECT_L1_KV,
            COMPACT_128=True,
        )
    elif use_128_key_tile:
        # A single live key block can normalize the PV panels directly in UB.
        _run_streaming_sparse_attention(
            ios, args, arg_ptr, tileid, tilecnt, effective_count,
            BLOCK_D, BLOCK_ROPE, QUERY_DTYPE, KV_DTYPE, 32, 128,
            BLOCK_K, SOFTMAX_SCALE, 16, 128, 128,
            KV_IS_HIFLOAT8, KV_IS_PA, LIVE_KV_ONLY, DIRECT_L1_KV,
            COMPACT_128=True,
        )
    else:
        _run_streaming_sparse_attention(
            ios, args, arg_ptr, tileid, tilecnt, effective_count,
            BLOCK_D, BLOCK_ROPE, QUERY_DTYPE, KV_DTYPE, BLOCK_M, BLOCK_N,
            BLOCK_K, SOFTMAX_SCALE, PV_BLOCK_M, PV_BLOCK_N, PV_BLOCK_K,
            KV_IS_HIFLOAT8, KV_IS_PA, LIVE_KV_ONLY, DIRECT_L1_KV,
        )


@triton.jit
def _normalize_streaming_pv(
    ios, arg_ptr, tileid, tilecnt, QUERY_DTYPE: tl.constexpr,
    PV_WORKSPACE_INDEX: tl.constexpr, OUTPUT_INDEX: tl.constexpr,
):
    pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
    accumulator_ptr = tl.load(pointers + PV_WORKSPACE_INDEX).to(
        tl.pointer_type(tl.float32)
    )
    heads = tl.load(arg_ptr + 6)
    query_count = tl.load(arg_ptr).to(tl.int64) * tl.load(arg_ptr + 1)
    denominator_ptr = accumulator_ptr + query_count * heads * LATENT_DIM
    output_ptr = tl.load(pointers + OUTPUT_INDEX).to(tl.pointer_type(QUERY_DTYPE))
    for head in tl.range(al.sub_vec_id(), heads, 2):
        head_row = tileid * heads + head
        denominator = tl.load(denominator_ptr + head_row, mask=tileid < tilecnt, other=0.0)
        safe_sum = tl.where(denominator > 0.0, denominator, 1.0)
        for output_start in tl.static_range(0, LATENT_DIM, 128):
            offsets = head_row * LATENT_DIM + output_start + tl.arange(0, 128)
            values = tl.load(accumulator_ptr + offsets, mask=tileid < tilecnt, other=0.0)
            tl.store(
                output_ptr + offsets, _cast_pv_dtype(values / safe_sum, QUERY_DTYPE),
                mask=tileid < tilecnt,
            )


@triton.jit
def _streaming_online_paged_attention(
    ios, args, tileid, tilecnt, effective_count,
    SOFTMAX_SCALE: tl.constexpr, QUERY_DTYPE: tl.constexpr,
):
    """Match native 128-key online updates, including BF16 P before PV.

    Scaling each rounded P block to a final maximum before Cube PV changes
    rounding. Native instead rescales the previous FP32 PV and denominator
    when the running maximum changes, then adds the current block.
    """
    BM: tl.constexpr = 32
    HM: tl.constexpr = 16
    BN: tl.constexpr = 128
    score_ub = bl.alloc(tl.float32, [HM, BN], al.ascend_address_space.UB)
    pv_ub = bl.alloc(tl.float32, [HM, BN], al.ascend_address_space.UB)
    probability_l1 = bl.alloc(QUERY_DTYPE, [BM, BN], al.ascend_address_space.L1)
    ap = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
    heads = tl.load(ap + 6)
    sparse_count = tl.load(ap + 3)
    pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
    query_ptr = tl.load(pointers + 2).to(tl.pointer_type(QUERY_DTYPE))
    key_ptr = tl.load(pointers + 5).to(tl.pointer_type(QUERY_DTYPE))
    value_ptr = tl.load(pointers + 6).to(tl.pointer_type(QUERY_DTYPE))
    output_ptr = tl.load(pointers + 10).to(tl.pointer_type(QUERY_DTYPE))
    with al.scope(core_mode="vector"):
        al.sync_block_set("vector", "cube", 4, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX)
        for head_block in tl.range(0, tl.cdiv(heads, BM)):
            head = head_block * BM + al.sub_vec_id() * HM + tl.arange(0, HM)
            for panel in tl.range(0, 4):
                running_max = tl.full((HM, 1), -float("inf"), tl.float32)
                running_sum = tl.full((HM, 1), 0.0, tl.float32)
                accumulated = tl.full((HM, BN), 0.0, tl.float32)
                for start in tl.range(0, tl.maximum(effective_count, 1), BN):
                    al.sync_block_wait("cube", "vector", 5, al.PIPE.PIPE_FIX, al.PIPE.PIPE_V)
                    valid = (head[:, None] < heads) & (start + tl.arange(0, BN)[None, :] < effective_count)
                    scores = bl.to_tensor(score_ub, writable=False) * SOFTMAX_SCALE
                    scores = tl.where(valid, scores, -float("inf"))
                    maximum = tl.maximum(running_max, tl.max(scores, 1, keep_dims=True))
                    maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
                    weights = tl.exp(scores - maximum)
                    even, odd = tl.split(weights.reshape(HM, 64, 2))
                    chunk_sum = tl.sum(even + odd, 1, keep_dims=True)
                    correction = tl.exp(running_max - maximum)
                    running_sum = running_sum * correction + chunk_sum
                    running_max = maximum
                    rounded = _cast_pv_dtype(weights, QUERY_DTYPE)
                    packed = rounded.reshape(1, 16, 8, 16).trans(2, 0, 1, 3).reshape(HM, BN)
                    al.sync_block_wait("cube", "vector", 6, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3)
                    packed_ub = bl.to_buffer(packed, al.ascend_address_space.UB)
                    for row in tl.static_range(2):
                        source = bl.subview(packed_ub, [tl.full((), row, tl.int32), 0], [8, BN], [2, 1])
                        target = bl.subview(probability_l1, [al.sub_vec_id() * 2 + row, 0], [8, BN], [4, 1])
                        al.copy(source, target)
                    al.sync_block_set("vector", "cube", 7, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1)
                    al.sync_block_set("vector", "cube", 4, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX)
                    al.sync_block_wait("cube", "vector", 5, al.PIPE.PIPE_FIX, al.PIPE.PIPE_V)
                    accumulated = accumulated * correction + bl.to_tensor(pv_ub, writable=False)
                    al.sync_block_set("vector", "cube", 4, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX)
                safe_sum = tl.where(running_sum > 0.0, running_sum, 1.0)
                cols = panel * BN + tl.arange(0, BN)
                tl.store(output_ptr + (tileid * heads + head[:, None]) * LATENT_DIM + cols[None, :],
                         _cast_pv_dtype(accumulated / safe_sum, QUERY_DTYPE),
                         mask=(tileid < tilecnt) & (head[:, None] < heads))
        al.sync_block_wait("cube", "vector", 6, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3)
    with al.scope(core_mode="cube"):
        al.sync_block_set("cube", "vector", 6, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3)
        for head_block in tl.range(0, tl.cdiv(heads, BM)):
            head = head_block * BM + tl.arange(0, BM)
            for panel in tl.range(0, 4):
                for start in tl.range(0, tl.maximum(effective_count, 1), BN):
                    lanes = start + tl.arange(0, BN)
                    mask = lanes < effective_count
                    al.sync_block_wait("vector", "cube", 4, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX)
                    _streaming_qk_tile(query_ptr, key_ptr, tileid, heads, head, head < heads,
                                       sparse_count, lanes, mask, probability_l1, probability_l1,
                                       score_ub, BM, BN, 64, False)
                    al.sync_block_set("cube", "vector", 5, al.PIPE.PIPE_FIX, al.PIPE.PIPE_V)
                    al.sync_block_wait("vector", "cube", 7, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1)
                    cols = panel * BN + tl.arange(0, BN)
                    values = tl.load(value_ptr + (tileid * sparse_count + lanes[:, None]) * LATENT_DIM + cols[None, :],
                                     mask=mask[:, None], other=0.0)
                    product = tl.dot(bl.to_tensor(probability_l1, writable=False), values)
                    al.sync_block_set("cube", "vector", 6, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3)
                    al.sync_block_wait("vector", "cube", 4, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX)
                    al.fixpipe(product, pv_ub, dual_dst_mode=al.FixpipeDualDstMode.ROW_SPLIT)
                    al.sync_block_set("cube", "vector", 5, al.PIPE.PIPE_FIX, al.PIPE.PIPE_V)
        al.sync_block_wait("vector", "cube", 4, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX)


@triton.jit
def _run_streaming_sparse_attention(
    ios,
    args,
    arg_ptr,
    tileid,
    tilecnt,
    effective_count,
    BLOCK_D: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
    QUERY_DTYPE: tl.constexpr,
    KV_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    PV_BLOCK_M: tl.constexpr,
    PV_BLOCK_N: tl.constexpr,
    PV_BLOCK_K: tl.constexpr,
    KV_IS_HIFLOAT8: tl.constexpr,
    KV_IS_PA: tl.constexpr,
    LIVE_KV_ONLY: tl.constexpr,
    DIRECT_L1_KV: tl.constexpr,
    COMPACT_128: tl.constexpr = False,
):
    latent_l1 = None
    rope_l1 = None
    use_l1 = False
    if DIRECT_L1_KV:
        tl.static_assert(LIVE_KV_ONLY)
        tl.static_assert(BLOCK_D == LATENT_DIM and BLOCK_ROPE == ROPE_DIM)
        tl.static_assert(BLOCK_K % 16 == 0 and ROPE_DIM % BLOCK_K == 0)
        if BLOCK_N < 128 or COMPACT_128:
            use_l1 = True
        else:
            use_l1 = effective_count <= BLOCK_N
        latent_l1 = bl.alloc(
            QUERY_DTYPE, [BLOCK_N, BLOCK_D], al.ascend_address_space.L1
        )
        rope_l1 = bl.alloc(
            QUERY_DTYPE, [BLOCK_N, BLOCK_ROPE], al.ascend_address_space.L1
        )

    with al.scope(core_mode="vector"):
        if use_l1:
            _prepare_sparse_kv_l1(
                ios, arg_ptr, tileid, effective_count, latent_l1, rope_l1,
                BLOCK_N, BLOCK_D, BLOCK_ROPE, QUERY_DTYPE, KV_DTYPE, KV_IS_HIFLOAT8, KV_IS_PA,
                BALANCE_LIVE_KEYS=COMPACT_128,
            )
            al.sync_block_set("vector", "cube", 8, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1)
        else:
            record_blocks = tl.load(arg_ptr + 5)
            prepare_count = tilecnt * record_blocks
            active_record_blocks = record_blocks
            if LIVE_KV_ONLY:
                tile_records = tl.load(arg_ptr + 4)
                active_record_blocks = tl.cdiv(effective_count, tile_records)
            # Partition active record blocks using the physical tile-ID stride.
            for record_block in tl.range(al.sub_vec_id(), active_record_blocks, 2):
                kv_quant_sparse_prepare_compute(
                    ios, args, tileid * record_blocks + record_block, prepare_count,
                    BLOCK_D=BLOCK_D, BLOCK_ROPE=BLOCK_ROPE,
                    QUERY_DTYPE=QUERY_DTYPE, KV_DTYPE=KV_DTYPE,
                    KV_IS_HIFLOAT8=KV_IS_HIFLOAT8, KV_IS_PA=KV_IS_PA,
                    IO_INDICES=(0, 1, 5, 6), BLOCK_TABLE_INDEX=4,
                    PA_ARG_INDICES=(13, 14), live_count=effective_count,
                    LIVE_KV_ONLY=LIVE_KV_ONLY,
                )
            al.sync_block_set("vector", "cube", 0)
    with al.scope(core_mode="cube"):
        if use_l1:
            al.sync_block_wait("vector", "cube", 8, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1)
        else:
            al.sync_block_wait("vector", "cube", 0)
    PV_WORKSPACE_INDEX: tl.constexpr = 9
    OUTPUT_INDEX: tl.constexpr = 10
    if not use_l1 and LIVE_KV_ONLY:
        _streaming_online_paged_attention(ios, args, tileid, tilecnt, effective_count,
                                          SOFTMAX_SCALE, QUERY_DTYPE)
    else:
        kv_quant_sparse_streaming_attention_compute(
            ios, args, tileid, tilecnt, effective_count, latent_l1, rope_l1, use_l1,
            SOFTMAX_SCALE=SOFTMAX_SCALE,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            PV_BLOCK_M=PV_BLOCK_M, PV_BLOCK_N=PV_BLOCK_N,
            PV_BLOCK_K=PV_BLOCK_K,
            QUERY_DTYPE=QUERY_DTYPE,
            QUERY_INDEX=2, SELECTED_K_INDEX=5, SELECTED_V_INDEX=6,
            PV_WORKSPACE_INDEX=PV_WORKSPACE_INDEX, OUTPUT_INDEX=OUTPUT_INDEX,
            ARG_INDICES=(3, 6, 11),
            COMPACT_128=COMPACT_128,
        )
    if (BLOCK_N == 128 and not COMPACT_128) and (use_l1 or not LIVE_KV_ONLY):
        with al.scope(core_mode="cube"):
            al.sync_block_set("cube", "vector", 3)
        with al.scope(core_mode="vector"):
            al.sync_block_wait("cube", "vector", 3)
            _normalize_streaming_pv(
                ios, arg_ptr, tileid, tilecnt, QUERY_DTYPE,
                PV_WORKSPACE_INDEX, OUTPUT_INDEX,
            )
