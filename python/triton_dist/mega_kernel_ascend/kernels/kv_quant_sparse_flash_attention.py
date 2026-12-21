# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Staged and streaming KV-quant sparse FlashAttention Blade computes.

The staged path gathers packed KV and uses GM workspaces for QK scores,
softmax weights, and the FP32 PV accumulator. The streaming path keeps
scores and probabilities on chip and can gather short KV rows directly to L1.
"""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton.language.extra.tla as tla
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


@tla.jit
def kv_quant_sparse_flash_attention_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GR: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    QUERY_DTYPE_STR: tl.constexpr,
    KV_DTYPE_STR: tl.constexpr,
    KV_IS_PA: tl.constexpr,
    DOUBLE_BUF_SP: tl.constexpr,
    Q_PARTIAL: tl.constexpr = False,
    PA_BLOCK_SHIFT: tl.constexpr = -1,
    BT_IN_UB: tl.constexpr = False,
):
    """Mixed Cube+Vector zero-GM-scratch online FlashAttention via TLA (manual sync)."""
    tl.static_assert(BM == 16 or BM == 32 or BM == 64)
    tl.static_assert(BN == 128)
    tl.static_assert(GR == 8 or GR == 16)
    Q_DTYPE: tl.constexpr = (
        tl.bfloat16 if QUERY_DTYPE_STR == "bf16" else tl.float16
    )
    Q_BITCAST_STR: tl.constexpr = (
        "bf16" if QUERY_DTYPE_STR == "bf16" else "f16"
    )
    VM: tl.constexpr = BM // 2
    HALF_BN: tl.constexpr = BN // 2
    NUM_CHUNKS: tl.constexpr = HALF_BN // GR
    NUM_CHUNK_PAIRS: tl.constexpr = NUM_CHUNKS // 2
    GRP: tl.constexpr = GR + 1
    P_SLOTS: tl.constexpr = 2 if DOUBLE_BUF_SP else 1
    PA_BS: tl.constexpr = 1 << PA_BLOCK_SHIFT if PA_BLOCK_SHIFT >= 0 else 1
    PA_MASK: tl.constexpr = PA_BS - 1
    P_ROUND_MODE: tl.constexpr = (
        tla.simd.ROUND.A if QUERY_DTYPE_STR == "bf16" else tla.simd.ROUND.R
    )
    L2_KEEP: tl.constexpr = tla.LoadGM2UBParams(
        l2_cache_ctrl=tla.LoadL2CachePolicy.NORMAL_LV
    )

    FLAG_KV_READY: tl.constexpr = 1
    FLAG_SCORE_TILE: tl.constexpr = 2
    FLAG_SCORE_FREE: tl.constexpr = 3
    FLAG_P_TILE: tl.constexpr = 4
    FLAG_PV_TILE: tl.constexpr = 5
    FLAG_PV_FREE: tl.constexpr = 6

    if tileid < tilecnt:
        io_ptr = ios.to(tl.pointer_type(tl.uint64))
        key_base_u64 = tla.load_scalar(tla.view(io_ptr, (1,)), bypass_dcache=False)
        sparse_ptr = tla.load_scalar(
            tla.view(io_ptr + 1, (1,)), bypass_dcache=False
        ).to(tl.pointer_type(tl.int32))
        q_ptr = tla.load_scalar(
            tla.view(io_ptr + 2, (1,)), bypass_dcache=False
        ).to(tl.pointer_type(Q_DTYPE))
        actual_kv_ptr = tla.load_scalar(
            tla.view(io_ptr + 3, (1,)), bypass_dcache=False
        ).to(tl.pointer_type(tl.int32))
        if KV_IS_PA:
            block_table_ptr = tla.load_scalar(
                tla.view(io_ptr + 4, (1,)), bypass_dcache=False
            ).to(tl.pointer_type(tl.int32))
        out_ptr = tla.load_scalar(
            tla.view(io_ptr + 5, (1,)), bypass_dcache=False
        ).to(tl.pointer_type(Q_DTYPE))

        ap = args.to(tl.pointer_type(tl.int32))
        s1 = tla.load_scalar(tla.view(ap + 1, (1,)), bypass_dcache=False)
        kv_capacity = tla.load_scalar(tla.view(ap + 2, (1,)), bypass_dcache=False)
        sparse_count = tla.load_scalar(tla.view(ap + 3, (1,)), bypass_dcache=False)
        n1 = tla.load_scalar(tla.view(ap + 4, (1,)), bypass_dcache=False)
        head_groups = tla.load_scalar(tla.view(ap + 5, (1,)), bypass_dcache=False)
        sparse_mode = tla.load_scalar(tla.view(ap + 6, (1,)), bypass_dcache=False)
        block_size = tla.load_scalar(tla.view(ap + 7, (1,)), bypass_dcache=False)
        max_blocks = tla.load_scalar(tla.view(ap + 8, (1,)), bypass_dcache=False)

        head_group = tileid % head_groups
        query_linear = tileid // head_groups
        batch_idx = query_linear // s1
        q_idx = query_linear % s1
        h_start = head_group * BM

        actual_kv = tla.load_scalar(
            tla.view(actual_kv_ptr + batch_idx, (1,)), bypass_dcache=False
        )
        causal_limit = tla.select(
            sparse_mode == 3, actual_kv - s1 + q_idx + 1, actual_kv
        )
        valid_count = tla.maximum(0, tla.minimum(sparse_count, causal_limit))
        sparse_row_ptr = sparse_ptr + query_linear.to(tl.int64) * sparse_count
        if valid_count > 0:
            last_tok = tla.load_scalar(
                tla.view(sparse_row_ptr + valid_count - 1, (1,)),
                bypass_dcache=False,
            )
            if last_tok < 0:
                lo = 0
                hi = valid_count
                for _ in tl.static_range(12):
                    if lo < hi:
                        mid = lo + ((hi - lo) >> 1)
                        mid_tok = tla.load_scalar(
                            tla.view(sparse_row_ptr + mid, (1,)),
                            bypass_dcache=False,
                        )
                        if mid_tok >= 0:
                            lo = mid + 1
                        else:
                            hi = mid
                valid_count = lo
        num_tiles = (valid_count + BN - 1) // BN
        if GR == 16:
            is_tiny = (valid_count > 0) & (valid_count <= 16)
            is_med = (valid_count > 16) & (valid_count <= 64)
        else:
            is_tiny = False
            is_med = False

        # Unified L1 layout: single Q buffer and 3-slot merged KV buffer whose dead
        # rope region (+32..35) is reused for P across BM in {16, 32, 64}.
        q_l1 = tla.alloc((36, BM // 16, 16, 16), Q_DTYPE, space="l1")
        kv_l1 = tla.alloc((3 * 36, BN // 16, 16, 16), Q_DTYPE, space="l1")
        kv_l1_flat = tla.reshape(kv_l1, (3 * 36, BN * 16))
        kv_l1_1d = tla.reshape(kv_l1, (3 * 36 * (BN // 16) * 256,))

        qk_l0c = tla.alloc(
            (BN // 16, BM // 16, 16, 16), tl.float32, space="l0c"
        )
        pv_l0c = tla.alloc(
            (512 // 16, BM // 16, 16, 16), tl.float32, space="l0c"
        )

        # All on-chip UB buffers allocated once at top level.
        score_ub = tla.alloc((P_SLOTS * VM, BN), tl.float32, space="ub")
        score_ub_1d = tla.reshape(score_ub, (P_SLOTS * VM * BN,))
        pv_ub = tla.alloc((VM, 512), tl.float32, space="ub")
        acc_ub = tla.alloc((VM, 512), tl.float32, space="ub")
        output_ub = tla.alloc((8, 512), Q_DTYPE, space="ub")
        prob_ub = tla.alloc((BN // 16, (VM + 1) * 16), Q_DTYPE, space="ub")
        ids_ub = tla.alloc((2 * BN,), tl.int32, space="ub")
        maximum = tla.alloc((64,), tl.float32, space="ub")
        denominator = tla.alloc((64,), tl.float32, space="ub")
        corrections = tla.alloc((128,), tl.float32, space="ub")
        chunk_sum_ub = tla.alloc((64,), tl.float32, space="ub")
        new_max_ub = tla.alloc((64,), tl.float32, space="ub")
        pf_flag_ub = tla.alloc((16,), tl.int32, space="ub")

        raw0 = tla.alloc((GR, 672), tl.int8, space="ub")
        raw1 = tla.alloc((GR, 672), tl.int8, space="ub")
        raw0_1d = tla.reshape(raw0, (GR * 672,))
        raw1_1d = tla.reshape(raw1, (GR * 672,))
        packed0 = tla.alloc((36, GRP * 16), Q_DTYPE, space="ub")
        packed1 = tla.alloc((36, GRP * 16), Q_DTYPE, space="ub")

        if num_tiles == 0:
            with tla.scope.vector():
                sub = tla.sub_block_id()
                sub_h_start = h_start + sub * VM
                valid_rows = tla.maximum(0, tla.minimum(VM, n1 - sub_h_start))
                if valid_rows > 0:
                    tla.sync.set_flag(tla.sync.PIPE.MTE3, tla.sync.PIPE.V, 3)
                    for f in tl.static_range(VM // 8):
                        f_valid = tla.maximum(0, tla.minimum(8, valid_rows - f * 8))
                        if f_valid > 0:
                            tla.sync.wait_flag(tla.sync.PIPE.MTE3, tla.sync.PIPE.V, 3)
                            with tla.scope.simd():
                                zero_q = tla.simd.vdup(0.0, Q_DTYPE)
                                for r in tla.range(f_valid):
                                    for col in tl.static_range(4):
                                        tla.simd.vsts(
                                            output_ub[r, col * 128],
                                            zero_q,
                                            dist="NORM_B32",
                                        )
                            tla.sync.set_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 3)
                            tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 3)
                            out_row_base = (
                                query_linear.to(tl.int64) * n1 + sub_h_start + f * 8
                            ) * 512
                            if f_valid == 8:
                                tla.store_ub_to_gm(
                                    output_ub,
                                    tla.view(
                                        out_ptr + out_row_base,
                                        (8, 512),
                                        strides=(512, 1),
                                    ),
                                )
                            else:
                                for r in tla.range(f_valid):
                                    tla.store_ub_to_gm(
                                        tla.subview(output_ub, offsets=(r, 0), sizes=(1, 512)),
                                        tla.view(
                                            out_ptr + out_row_base + r * 512,
                                            (1, 512),
                                            strides=(512, 1),
                                        ),
                                    )
                            tla.sync.set_flag(tla.sync.PIPE.MTE3, tla.sync.PIPE.V, 3)
                    tla.sync.wait_flag(tla.sync.PIPE.MTE3, tla.sync.PIPE.V, 3)
                    tla.sync.barrier(tla.sync.PIPE.MTE3)
        else:
            # Prologue: Cube loads Q directly via ND2NZ for ANY q_rows <= BM (zero Vector Q overhead!).
            with tla.scope.cube():
                tla.sync.set_flag(tla.sync.PIPE.M, tla.sync.PIPE.MTE1, 0)
                tla.sync.set_flag(tla.sync.PIPE.M, tla.sync.PIPE.MTE1, 1)
                tla.sync.set_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, 0)
                tla.sync.set_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, 1)
                q_base = (query_linear.to(tl.int64) * n1 + h_start) * 576
                q_rows = tla.minimum(BM, n1 - h_start)
                tla.load_gm_to_l1(
                    tla.view(q_ptr + q_base, (q_rows, 576), strides=(576, 1)),
                    q_l1,
                )
                tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE1, 0)
                tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE1, 0)

            if KV_IS_PA:
                bt_row_ptr = block_table_ptr + batch_idx.to(tl.int64) * max_blocks
                key_batch_base = key_base_u64
            else:
                bt_row_ptr = sparse_row_ptr
                key_batch_base = (
                    key_base_u64
                    + batch_idx.to(tl.uint64) * kv_capacity.to(tl.uint64) * 656
                )

            with tla.scope.vector():
                sub = tla.sub_block_id()
                sub_h_start = h_start + sub * VM
                valid_rows = tla.maximum(0, tla.minimum(VM, n1 - sub_h_start))
                for ev in tl.static_range(4):
                    tla.sync.set_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE2, ev)
                    tla.sync.set_flag(tla.sync.PIPE.MTE3, tla.sync.PIPE.V, ev)

                if GR == 16:
                    half_bn_pf0 = tla.select(is_tiny, 16, tla.select(is_med, 32, HALF_BN))
                    do_pf0 = (not is_tiny) | (sub == 0)
                else:
                    half_bn_pf0 = HALF_BN
                    do_pf0 = True

                # Immediately launch (tile 0, chunk 0) KV gather on cycle 1!
                if do_pf0:
                    pf0_valid_in_tile = tla.minimum(BN, valid_count)
                    pf0_g_base = sub * half_bn_pf0
                    tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE2, 0)
                    cur_any_invalid = 0
                    g_abs_base = 0 + pf0_g_base
                    if pf0_g_base + GR <= pf0_valid_in_tile:
                        tok0 = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base, (1,)), bypass_dcache=False)
                        tok_end = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + GR - 1, (1,)), bypass_dcache=False)
                        is_contig = (tok0 >= 0) & (tok_end < kv_capacity) & ((tok_end - tok0) == (GR - 1))
                        if KV_IS_PA:
                            if PA_BLOCK_SHIFT >= 0:
                                is_contig = is_contig & (((tok0 & PA_MASK) + GR) <= PA_BS)
                            else:
                                is_contig = is_contig & (((tok0 % block_size) + GR) <= block_size)
                        if is_contig:
                            for r_chk in tla.range(1, GR - 1):
                                tk = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + r_chk, (1,)), bypass_dcache=False)
                                is_contig = is_contig & (tk == (tok0 + r_chk))
                        if is_contig:
                            if KV_IS_PA:
                                if PA_BLOCK_SHIFT >= 0:
                                    blk = tok0 >> PA_BLOCK_SHIFT
                                    off = tok0 & PA_MASK
                                else:
                                    blk = tok0 // block_size
                                    off = tok0 % block_size
                                pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                if PA_BLOCK_SHIFT >= 0:
                                    ptok0 = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                else:
                                    ptok0 = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                            else:
                                ptok0 = tok0.to(tl.int64)
                            tla.load_gm_to_ub(
                                tla.view(
                                    (key_batch_base + ptok0.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)),
                                    (GR, 656),
                                    strides=(656, 1),
                                ),
                                tla.subview(raw0, offsets=(0, 0), sizes=(GR, 656)),
                                params=L2_KEEP,
                            )
                        else:
                            for pair in tla.range(GR // 2):
                                r0 = pair * 2
                                r1 = pair * 2 + 1
                                tk0 = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + r0, (1,)), bypass_dcache=False)
                                tk1 = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + r1, (1,)), bypass_dcache=False)
                                ok0 = (tk0 >= 0) & (tk0 < kv_capacity)
                                ok1 = (tk1 >= 0) & (tk1 < kv_capacity)
                                if ok0 & ok1:
                                    if KV_IS_PA:
                                        if PA_BLOCK_SHIFT >= 0:
                                            blk = tk0 >> PA_BLOCK_SHIFT
                                            off = tk0 & PA_MASK
                                        else:
                                            blk = tk0 // block_size
                                            off = tk0 % block_size
                                        pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                        if PA_BLOCK_SHIFT >= 0:
                                            pt0 = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                        else:
                                            pt0 = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                    else:
                                        pt0 = tk0.to(tl.int64)
                                    if KV_IS_PA:
                                        if PA_BLOCK_SHIFT >= 0:
                                            blk = tk1 >> PA_BLOCK_SHIFT
                                            off = tk1 & PA_MASK
                                        else:
                                            blk = tk1 // block_size
                                            off = tk1 % block_size
                                        pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                        if PA_BLOCK_SHIFT >= 0:
                                            pt1 = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                        else:
                                            pt1 = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                    else:
                                        pt1 = tk1.to(tl.int64)
                                    diff_p = pt1 - pt0
                                    abs_d = tla.select(diff_p >= 0, diff_p, -diff_p)
                                    if (abs_d > 0) & (abs_d <= 3270000):
                                        base_p = tla.select(diff_p >= 0, pt0, pt1)
                                        tla.load_gm_to_ub(
                                            tla.view(
                                                (key_batch_base + base_p.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)),
                                                (2, 656),
                                                strides=(abs_d * 656, 1),
                                            ),
                                            tla.subview(raw0, offsets=(r0, 0), sizes=(2, 656)),
                                            params=L2_KEEP,
                                        )
                                    else:
                                        tla.load_gm_to_ub(
                                            tla.view((key_batch_base + pt0.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)), (656,)),
                                            tla.subview(raw0_1d, offsets=(r0 * 672,), sizes=(656,)),
                                            params=L2_KEEP,
                                        )
                                        tla.load_gm_to_ub(
                                            tla.view((key_batch_base + pt1.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)), (656,)),
                                            tla.subview(raw0_1d, offsets=(r1 * 672,), sizes=(656,)),
                                            params=L2_KEEP,
                                        )
                                else:
                                    cur_any_invalid = 1
                                    if ok0:
                                        if KV_IS_PA:
                                            if PA_BLOCK_SHIFT >= 0:
                                                blk = tk0 >> PA_BLOCK_SHIFT
                                                off = tk0 & PA_MASK
                                            else:
                                                blk = tk0 // block_size
                                                off = tk0 % block_size
                                            pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                            if PA_BLOCK_SHIFT >= 0:
                                                pt0 = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                            else:
                                                pt0 = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                        else:
                                            pt0 = tk0.to(tl.int64)
                                        tla.load_gm_to_ub(
                                            tla.view((key_batch_base + pt0.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)), (656,)),
                                            tla.subview(raw0_1d, offsets=(r0 * 672,), sizes=(656,)),
                                            params=L2_KEEP,
                                        )
                                    if ok1:
                                        if KV_IS_PA:
                                            if PA_BLOCK_SHIFT >= 0:
                                                blk = tk1 >> PA_BLOCK_SHIFT
                                                off = tk1 & PA_MASK
                                            else:
                                                blk = tk1 // block_size
                                                off = tk1 % block_size
                                            pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                            if PA_BLOCK_SHIFT >= 0:
                                                pt1 = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                            else:
                                                pt1 = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                        else:
                                            pt1 = tk1.to(tl.int64)
                                        tla.load_gm_to_ub(
                                            tla.view((key_batch_base + pt1.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)), (656,)),
                                            tla.subview(raw0_1d, offsets=(r1 * 672,), sizes=(656,)),
                                            params=L2_KEEP,
                                        )
                    else:
                        cur_any_invalid = 1
                        live_r = tla.maximum(0, pf0_valid_in_tile - pf0_g_base)
                        if live_r > 0:
                            tok0 = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base, (1,)), bypass_dcache=False)
                            tok_end = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + live_r - 1, (1,)), bypass_dcache=False)
                            is_contig = (tok0 >= 0) & (tok_end < kv_capacity) & ((tok_end - tok0) == (live_r - 1))
                            if KV_IS_PA:
                                if PA_BLOCK_SHIFT >= 0:
                                    is_contig = is_contig & (((tok0 & PA_MASK) + live_r) <= PA_BS)
                                else:
                                    is_contig = is_contig & (((tok0 % block_size) + live_r) <= block_size)
                            if is_contig:
                                for r_chk in tla.range(1, live_r - 1):
                                    tk = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + r_chk, (1,)), bypass_dcache=False)
                                    is_contig = is_contig & (tk == (tok0 + r_chk))
                            if is_contig:
                                if KV_IS_PA:
                                    if PA_BLOCK_SHIFT >= 0:
                                        blk = tok0 >> PA_BLOCK_SHIFT
                                        off = tok0 & PA_MASK
                                    else:
                                        blk = tok0 // block_size
                                        off = tok0 % block_size
                                    pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                    if PA_BLOCK_SHIFT >= 0:
                                        ptok0 = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                    else:
                                        ptok0 = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                else:
                                    ptok0 = tok0.to(tl.int64)
                                tla.load_gm_to_ub(
                                    tla.view(
                                        (key_batch_base + ptok0.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)),
                                        (live_r, 656),
                                        strides=(656, 1),
                                    ),
                                    tla.subview(raw0, offsets=(0, 0), sizes=(live_r, 656)),
                                    params=L2_KEEP,
                                )
                            else:
                                for r in tla.range(live_r):
                                    tok = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + r, (1,)), bypass_dcache=False)
                                    if (tok >= 0) & (tok < kv_capacity):
                                        if KV_IS_PA:
                                            if PA_BLOCK_SHIFT >= 0:
                                                blk = tok >> PA_BLOCK_SHIFT
                                                off = tok & PA_MASK
                                            else:
                                                blk = tok // block_size
                                                off = tok % block_size
                                            pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                            if PA_BLOCK_SHIFT >= 0:
                                                ptok = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                            else:
                                                ptok = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                        else:
                                            ptok = tok.to(tl.int64)
                                        tla.load_gm_to_ub(
                                            tla.view((key_batch_base + ptok.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)), (656,)),
                                            tla.subview(raw0_1d, offsets=(r * 672,), sizes=(656,)),
                                            params=L2_KEEP,
                                        )
                    tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.V, 0)
                    tla.store_scalar(
                        tla.subview(pf_flag_ub, offsets=(0,), sizes=(1,)),
                        cur_any_invalid,
                    )

                # Hide multi-tile state init behind pf0_gather MTE2 latency!
                if (num_tiles >= 2) & (valid_rows > 0):
                    with tla.scope.simd():
                        tla.simd.vsts(
                            maximum[0],
                            tla.simd.vdup(-3.4028234663852886e38, tl.float32),
                        )
                        zero_init_f = tla.simd.vdup(0.0, tl.float32)
                        tla.simd.vsts(denominator[0], zero_init_f)
                        tla.simd.vsts(chunk_sum_ub[0], zero_init_f)
                        tla.simd.vsts(new_max_ub[0], zero_init_f)
                        tla.simd.membar("VST_VLD")

            # Pipelined main loop:
            for iter_t in tla.range(0, num_tiles + 1):
                if iter_t >= 1:
                    t = iter_t - 1
                    with tla.scope.cube():
                        tla.sync.block_wait_flag(
                            tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE1, FLAG_KV_READY
                        )
                        tla.sync.wait_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, 0)
                        if (GR == 16) and is_tiny:
                            kv_16 = tla.reshape(
                                tla.subview(kv_l1_1d, (0,), (36 * 256,)),
                                (36, 1, 16, 16),
                            )
                            qk_16 = tla.subview(
                                qk_l0c, (0, 0, 0, 0), (1, BM // 16, 16, 16)
                            )
                            tla.cube.mmad(
                                q_l1, kv_16, qk_16, transpose_b=True, clear_accum=True
                            )
                            tla.sync.set_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 0)
                            tla.sync.wait_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 0)
                            score_16 = tla.reshape(
                                tla.subview(score_ub_1d, (0,), (VM * 16,)), (VM, 16)
                            )
                            tla.copy_l0c_to_ub(
                                qk_16,
                                score_16,
                                tla.FixpipeL0C2UBParams(
                                    dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                    dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                    sub_block_idx=None,
                                ),
                            )
                        elif (GR == 16) and is_med:
                            kv_64 = tla.reshape(
                                tla.subview(kv_l1_1d, (0,), (36 * 4 * 256,)),
                                (36, 4, 16, 16),
                            )
                            qk_64 = tla.subview(
                                qk_l0c, (0, 0, 0, 0), (4, BM // 16, 16, 16)
                            )
                            tla.cube.mmad(
                                q_l1, kv_64, qk_64, transpose_b=True, clear_accum=True
                            )
                            tla.sync.set_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 0)
                            tla.sync.wait_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 0)
                            score_64 = tla.reshape(
                                tla.subview(score_ub_1d, (0,), (VM * 64,)), (VM, 64)
                            )
                            tla.copy_l0c_to_ub(
                                qk_64,
                                score_64,
                                tla.FixpipeL0C2UBParams(
                                    dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                    dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                    sub_block_idx=None,
                                ),
                            )
                        else:
                            kv_cur = tla.subview(
                                kv_l1,
                                offsets=((t % 3) * 36, 0, 0, 0),
                                sizes=(36, BN // 16, 16, 16),
                            )
                            tla.cube.mmad(
                                q_l1,
                                kv_cur,
                                qk_l0c,
                                transpose_b=True,
                                clear_accum=True,
                            )
                            tla.sync.set_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 0)
                            tla.sync.wait_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 0)
                            if DOUBLE_BUF_SP:
                                if t >= 2:
                                    tla.sync.block_wait_flag(
                                        tla.sync.MODE.BLOCK, tla.sync.PIPE.F, FLAG_SCORE_FREE
                                    )
                                score_slot = (t % 2) * VM
                            else:
                                if t >= 1:
                                    tla.sync.block_wait_flag(
                                        tla.sync.MODE.BLOCK, tla.sync.PIPE.F, FLAG_SCORE_FREE
                                    )
                                score_slot = 0
                            score_cur = tla.subview(
                                score_ub, offsets=(score_slot, 0), sizes=(VM, BN)
                            )
                            tla.copy_l0c_to_ub(
                                qk_l0c,
                                score_cur,
                                tla.FixpipeL0C2UBParams(
                                    dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                    dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                    sub_block_idx=None,
                                ),
                            )
                        tla.sync.set_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, 0)
                        tla.sync.block_set_flag(
                            tla.sync.MODE.BLOCK, tla.sync.PIPE.F, FLAG_SCORE_TILE
                        )

                        if t >= 1:
                            p_prev = tla.reshape(
                                tla.subview(
                                    kv_l1,
                                    offsets=(((t - 1) % 3) * 36 + 32, 0, 0, 0),
                                    sizes=(BM // 16, BN // 16, 16, 16),
                                ),
                                (BN // 16, BM // 16, 16, 16),
                            )
                            lat_prev = tla.subview(
                                kv_l1,
                                offsets=(((t - 1) % 3) * 36, 0, 0, 0),
                                sizes=(32, BN // 16, 16, 16),
                            )
                            tla.sync.block_wait_flag(
                                tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE1, FLAG_P_TILE
                            )
                            tla.sync.wait_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, 1)
                            tla.cube.mmad(p_prev, lat_prev, pv_l0c, clear_accum=True)
                            tla.sync.set_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 1)
                            tla.sync.wait_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 1)
                            if t >= 2:
                                tla.sync.block_wait_flag(
                                    tla.sync.MODE.BLOCK, tla.sync.PIPE.F, FLAG_PV_FREE
                                )
                            tla.copy_l0c_to_ub(
                                pv_l0c,
                                pv_ub,
                                tla.FixpipeL0C2UBParams(
                                    dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                    dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                    sub_block_idx=None,
                                ),
                            )
                            tla.sync.set_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, 1)
                            tla.sync.block_set_flag(
                                tla.sync.MODE.BLOCK, tla.sync.PIPE.F, FLAG_PV_TILE
                            )

                with tla.scope.vector():
                    sub = tla.sub_block_id()
                    sub_h_start = h_start + sub * VM
                    valid_rows = tla.maximum(0, tla.minimum(VM, n1 - sub_h_start))
                    if iter_t < num_tiles:
                        g_tile_base = iter_t * BN
                        g_valid_in_tile = tla.minimum(BN, valid_count - g_tile_base)
                        if GR == 16:
                            half_bn_eff = tla.select(
                                is_tiny, 16, tla.select(is_med, 32, HALF_BN)
                            )
                            n_pairs_eff = tla.select(
                                is_tiny,
                                tla.select(sub == 0, 1, 0),
                                tla.select(is_med, 1, NUM_CHUNK_PAIRS),
                            )
                        else:
                            half_bn_eff = HALF_BN
                            n_pairs_eff = NUM_CHUNK_PAIRS

                        for p_pair in tla.range(n_pairs_eff):
                            for p_sub in tl.static_range(2):
                                p_step = p_pair * 2 + p_sub
                                cur_slot = p_sub
                                nxt_slot = 1 - p_sub
                                if p_sub == 0:
                                    p_raw = raw0
                                    p_packed = packed0
                                    in_raw = raw1
                                    in_raw_1d = raw1_1d
                                    run_sub = True
                                    do_next_g = (not is_tiny) if GR == 16 else True
                                else:
                                    p_raw = raw1
                                    p_packed = packed1
                                    in_raw = raw0
                                    in_raw_1d = raw0_1d
                                    run_sub = (not is_tiny) if GR == 16 else True
                                    do_next_g = p_pair + 1 < n_pairs_eff

                                if run_sub:
                                    prev_any_invalid = tla.load_scalar(
                                        tla.subview(pf_flag_ub, offsets=(0,), sizes=(1,))
                                    )

                                    if do_next_g:
                                        g_step = p_step + 1
                                        cur_g_base = sub * half_bn_eff + g_step * GR
                                        tla.sync.wait_flag(
                                            tla.sync.PIPE.V, tla.sync.PIPE.MTE2, nxt_slot
                                        )
                                        next_any_invalid = 0
                                        g_abs_base = g_tile_base + cur_g_base
                                        if cur_g_base + GR <= g_valid_in_tile:
                                            tok0 = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base, (1,)), bypass_dcache=False)
                                            tok_end = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + GR - 1, (1,)), bypass_dcache=False)
                                            is_contig = (tok0 >= 0) & (tok_end < kv_capacity) & ((tok_end - tok0) == (GR - 1))
                                            if KV_IS_PA:
                                                if PA_BLOCK_SHIFT >= 0:
                                                    is_contig = is_contig & (((tok0 & PA_MASK) + GR) <= PA_BS)
                                                else:
                                                    is_contig = is_contig & (((tok0 % block_size) + GR) <= block_size)
                                            if is_contig:
                                                for r_chk in tla.range(1, GR - 1):
                                                    tk = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + r_chk, (1,)), bypass_dcache=False)
                                                    is_contig = is_contig & (tk == (tok0 + r_chk))
                                            if is_contig:
                                                if KV_IS_PA:
                                                    if PA_BLOCK_SHIFT >= 0:
                                                        blk = tok0 >> PA_BLOCK_SHIFT
                                                        off = tok0 & PA_MASK
                                                    else:
                                                        blk = tok0 // block_size
                                                        off = tok0 % block_size
                                                    pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                                    if PA_BLOCK_SHIFT >= 0:
                                                        ptok0 = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                                    else:
                                                        ptok0 = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                                else:
                                                    ptok0 = tok0.to(tl.int64)
                                                tla.load_gm_to_ub(
                                                    tla.view(
                                                        (key_batch_base + ptok0.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)),
                                                        (GR, 656),
                                                        strides=(656, 1),
                                                    ),
                                                    tla.subview(in_raw, offsets=(0, 0), sizes=(GR, 656)),
                                                    params=L2_KEEP,
                                                )
                                            else:
                                                for pair in tla.range(GR // 2):
                                                    r0 = pair * 2
                                                    r1 = pair * 2 + 1
                                                    tk0 = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + r0, (1,)), bypass_dcache=False)
                                                    tk1 = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + r1, (1,)), bypass_dcache=False)
                                                    ok0 = (tk0 >= 0) & (tk0 < kv_capacity)
                                                    ok1 = (tk1 >= 0) & (tk1 < kv_capacity)
                                                    if ok0 & ok1:
                                                        if KV_IS_PA:
                                                            if PA_BLOCK_SHIFT >= 0:
                                                                blk = tk0 >> PA_BLOCK_SHIFT
                                                                off = tk0 & PA_MASK
                                                            else:
                                                                blk = tk0 // block_size
                                                                off = tk0 % block_size
                                                            pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                                            if PA_BLOCK_SHIFT >= 0:
                                                                pt0 = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                                            else:
                                                                pt0 = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                                        else:
                                                            pt0 = tk0.to(tl.int64)
                                                        if KV_IS_PA:
                                                            if PA_BLOCK_SHIFT >= 0:
                                                                blk = tk1 >> PA_BLOCK_SHIFT
                                                                off = tk1 & PA_MASK
                                                            else:
                                                                blk = tk1 // block_size
                                                                off = tk1 % block_size
                                                            pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                                            if PA_BLOCK_SHIFT >= 0:
                                                                pt1 = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                                            else:
                                                                pt1 = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                                        else:
                                                            pt1 = tk1.to(tl.int64)
                                                        diff_p = pt1 - pt0
                                                        abs_d = tla.select(diff_p >= 0, diff_p, -diff_p)
                                                        if (abs_d > 0) & (abs_d <= 3270000):
                                                            base_p = tla.select(diff_p >= 0, pt0, pt1)
                                                            tla.load_gm_to_ub(
                                                                tla.view(
                                                                    (key_batch_base + base_p.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)),
                                                                    (2, 656),
                                                                    strides=(abs_d * 656, 1),
                                                                ),
                                                                tla.subview(in_raw, offsets=(r0, 0), sizes=(2, 656)),
                                                                params=L2_KEEP,
                                                            )
                                                        else:
                                                            tla.load_gm_to_ub(
                                                                tla.view((key_batch_base + pt0.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)), (656,)),
                                                                tla.subview(in_raw_1d, offsets=(r0 * 672,), sizes=(656,)),
                                                                params=L2_KEEP,
                                                            )
                                                            tla.load_gm_to_ub(
                                                                tla.view((key_batch_base + pt1.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)), (656,)),
                                                                tla.subview(in_raw_1d, offsets=(r1 * 672,), sizes=(656,)),
                                                                params=L2_KEEP,
                                                            )
                                                    else:
                                                        next_any_invalid = 1
                                                        if ok0:
                                                            if KV_IS_PA:
                                                                if PA_BLOCK_SHIFT >= 0:
                                                                    blk = tk0 >> PA_BLOCK_SHIFT
                                                                    off = tk0 & PA_MASK
                                                                else:
                                                                    blk = tk0 // block_size
                                                                    off = tk0 % block_size
                                                                pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                                                if PA_BLOCK_SHIFT >= 0:
                                                                    pt0 = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                                                else:
                                                                    pt0 = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                                            else:
                                                                pt0 = tk0.to(tl.int64)
                                                            tla.load_gm_to_ub(
                                                                tla.view((key_batch_base + pt0.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)), (656,)),
                                                                tla.subview(in_raw_1d, offsets=(r0 * 672,), sizes=(656,)),
                                                                params=L2_KEEP,
                                                            )
                                                        if ok1:
                                                            if KV_IS_PA:
                                                                if PA_BLOCK_SHIFT >= 0:
                                                                    blk = tk1 >> PA_BLOCK_SHIFT
                                                                    off = tk1 & PA_MASK
                                                                else:
                                                                    blk = tk1 // block_size
                                                                    off = tk1 % block_size
                                                                pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                                                if PA_BLOCK_SHIFT >= 0:
                                                                    pt1 = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                                                else:
                                                                    pt1 = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                                            else:
                                                                pt1 = tk1.to(tl.int64)
                                                            tla.load_gm_to_ub(
                                                                tla.view((key_batch_base + pt1.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)), (656,)),
                                                                tla.subview(in_raw_1d, offsets=(r1 * 672,), sizes=(656,)),
                                                                params=L2_KEEP,
                                                            )
                                        else:
                                            next_any_invalid = 1
                                            live_r = tla.maximum(0, g_valid_in_tile - cur_g_base)
                                            if live_r > 0:
                                                tok0 = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base, (1,)), bypass_dcache=False)
                                                tok_end = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + live_r - 1, (1,)), bypass_dcache=False)
                                                is_contig = (tok0 >= 0) & (tok_end < kv_capacity) & ((tok_end - tok0) == (live_r - 1))
                                                if KV_IS_PA:
                                                    if PA_BLOCK_SHIFT >= 0:
                                                        is_contig = is_contig & (((tok0 & PA_MASK) + live_r) <= PA_BS)
                                                    else:
                                                        is_contig = is_contig & (((tok0 % block_size) + live_r) <= block_size)
                                                if is_contig:
                                                    for r_chk in tla.range(1, live_r - 1):
                                                        tk = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + r_chk, (1,)), bypass_dcache=False)
                                                        is_contig = is_contig & (tk == (tok0 + r_chk))
                                                if is_contig:
                                                    if KV_IS_PA:
                                                        if PA_BLOCK_SHIFT >= 0:
                                                            blk = tok0 >> PA_BLOCK_SHIFT
                                                            off = tok0 & PA_MASK
                                                        else:
                                                            blk = tok0 // block_size
                                                            off = tok0 % block_size
                                                        pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                                        if PA_BLOCK_SHIFT >= 0:
                                                            ptok0 = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                                        else:
                                                            ptok0 = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                                    else:
                                                        ptok0 = tok0.to(tl.int64)
                                                    tla.load_gm_to_ub(
                                                        tla.view(
                                                            (key_batch_base + ptok0.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)),
                                                            (live_r, 656),
                                                            strides=(656, 1),
                                                        ),
                                                        tla.subview(in_raw, offsets=(0, 0), sizes=(live_r, 656)),
                                                        params=L2_KEEP,
                                                    )
                                                else:
                                                    for r in tla.range(live_r):
                                                        tok = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + r, (1,)), bypass_dcache=False)
                                                        if (tok >= 0) & (tok < kv_capacity):
                                                            if KV_IS_PA:
                                                                if PA_BLOCK_SHIFT >= 0:
                                                                    blk = tok >> PA_BLOCK_SHIFT
                                                                    off = tok & PA_MASK
                                                                else:
                                                                    blk = tok // block_size
                                                                    off = tok % block_size
                                                                pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                                                if PA_BLOCK_SHIFT >= 0:
                                                                    ptok = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                                                else:
                                                                    ptok = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                                            else:
                                                                ptok = tok.to(tl.int64)
                                                            tla.load_gm_to_ub(
                                                                tla.view((key_batch_base + ptok.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)), (656,)),
                                                                tla.subview(in_raw_1d, offsets=(r * 672,), sizes=(656,)),
                                                                params=L2_KEEP,
                                                            )
                                        tla.sync.set_flag(
                                            tla.sync.PIPE.MTE2, tla.sync.PIPE.V, nxt_slot
                                        )
                                        tla.store_scalar(
                                            tla.subview(pf_flag_ub, offsets=(0,), sizes=(1,)),
                                            next_any_invalid,
                                        )

                                    tla.sync.wait_flag(
                                        tla.sync.PIPE.MTE2, tla.sync.PIPE.V, cur_slot
                                    )
                                    if prev_any_invalid != 0:
                                        p_base = sub * half_bn_eff + p_step * GR
                                        for local_row in tla.range(GR):
                                            pos = p_base + local_row
                                            if pos < g_valid_in_tile:
                                                tok = tla.load_scalar(
                                                    tla.view(
                                                        sparse_row_ptr + g_tile_base + pos,
                                                        (1,),
                                                    ),
                                                    bypass_dcache=False,
                                                )
                                                row_ok = (tok >= 0) & (tok < kv_capacity)
                                            else:
                                                row_ok = False
                                            if not row_ok:
                                                with tla.scope.simd():
                                                    z8 = tla.simd.vdup(0, tl.int8)
                                                    tla.simd.vsts(
                                                        p_raw[local_row, 0],
                                                        z8,
                                                        dist="NORM_B8",
                                                    )
                                                    tla.simd.vsts(
                                                        p_raw[local_row, 256],
                                                        z8,
                                                        dist="NORM_B8",
                                                    )
                                                    tla.simd.vsts(
                                                        p_raw[local_row, 416],
                                                        z8,
                                                        dist="NORM_B8",
                                                    )
                                        with tla.scope.simd():
                                            tla.simd.membar("VST_VLD")

                                    tla.sync.wait_flag(
                                        tla.sync.PIPE.MTE3, tla.sync.PIPE.V, cur_slot
                                    )
                                    with tla.scope.simd():
                                        half_mask = tla.simd.pset(16, tla.simd.PAT.VL64)
                                        idx_s0 = tla.simd.vdup(32, tl.uint32)
                                        idx_s1 = tla.simd.vdup(33, tl.uint32)
                                        idx_s2 = tla.simd.vdup(34, tl.uint32)
                                        idx_s3 = tla.simd.vdup(35, tl.uint32)
                                        zero_f = tla.simd.vdup(0.0, tl.float32)
                                        if KV_DTYPE_STR == "hifloat8":
                                            one_f = tla.simd.vdup(1.0, tl.float32)
                                            neg_one_f = tla.simd.vdup(-1.0, tl.float32)
                                            c_08 = tla.simd.vdup(0x08, tl.uint32)
                                            c_88 = tla.simd.vdup(0x88, tl.uint32)
                                            c_ff = tla.simd.vdup(0xFF, tl.uint32)
                                        if KV_DTYPE_STR == "fp8":
                                            for local_row in tla.range(0, GR, 2):
                                                r0 = local_row
                                                r1 = local_row + 1
                                                tail_a = tla.simd.vlds(
                                                    p_raw[r0, 512], dist="NORM"
                                                )
                                                tail_b = tla.simd.vlds(
                                                    p_raw[r1, 512], dist="NORM"
                                                )
                                                tla.simd.vsstb(
                                                    tla.simd.vbitcast(tail_a, Q_BITCAST_STR),
                                                    p_packed[32, r0 * 16],
                                                    GRP * 16,
                                                    mask=half_mask,
                                                )
                                                tla.simd.vsstb(
                                                    tla.simd.vbitcast(tail_b, Q_BITCAST_STR),
                                                    p_packed[32, r1 * 16],
                                                    GRP * 16,
                                                    mask=half_mask,
                                                )
                                                tail_f32_a = tla.simd.vbitcast(tail_a, "f32")
                                                tail_f32_b = tla.simd.vbitcast(tail_b, "f32")
                                                for g in tl.static_range(4):
                                                    idx_sg = (
                                                        idx_s0
                                                        if g == 0
                                                        else (
                                                            idx_s1
                                                            if g == 1
                                                            else (
                                                                idx_s2
                                                                if g == 2
                                                                else idx_s3
                                                            )
                                                        )
                                                    )
                                                    sc_a = tla.simd.vselr(tail_f32_a, idx_sg)
                                                    sc_b = tla.simd.vselr(tail_f32_b, idx_sg)
                                                    v0_a = tla.simd.vlds(
                                                        p_raw[r0, g * 128],
                                                        dist="UNPK4_B8",
                                                    )
                                                    v1_a = tla.simd.vlds(
                                                        p_raw[r0, g * 128 + 64],
                                                        dist="UNPK4_B8",
                                                    )
                                                    v0_b = tla.simd.vlds(
                                                        p_raw[r1, g * 128],
                                                        dist="UNPK4_B8",
                                                    )
                                                    v1_b = tla.simd.vlds(
                                                        p_raw[r1, g * 128 + 64],
                                                        dist="UNPK4_B8",
                                                    )
                                                    f0_a = tla.simd.vextf(
                                                        tla.simd.vbitcast(
                                                            v0_a, "fp8e4nv"
                                                        ),
                                                        tl.float32,
                                                    )
                                                    f1_a = tla.simd.vextf(
                                                        tla.simd.vbitcast(
                                                            v1_a, "fp8e4nv"
                                                        ),
                                                        tl.float32,
                                                    )
                                                    f0_b = tla.simd.vextf(
                                                        tla.simd.vbitcast(
                                                            v0_b, "fp8e4nv"
                                                        ),
                                                        tl.float32,
                                                    )
                                                    f1_b = tla.simd.vextf(
                                                        tla.simd.vbitcast(
                                                            v1_b, "fp8e4nv"
                                                        ),
                                                        tl.float32,
                                                    )
                                                    m0_a = tla.simd.vmul(f0_a, sc_a)
                                                    m1_a = tla.simd.vmul(f1_a, sc_a)
                                                    m0_b = tla.simd.vmul(f0_b, sc_b)
                                                    m1_b = tla.simd.vmul(f1_b, sc_b)
                                                    q0_a = tla.simd.vcvt(
                                                        m0_a,
                                                        Q_DTYPE,
                                                        round=tla.simd.ROUND.R,
                                                    )
                                                    q1_a = tla.simd.vcvt(
                                                        m1_a,
                                                        Q_DTYPE,
                                                        round=tla.simd.ROUND.R,
                                                    )
                                                    q0_b = tla.simd.vcvt(
                                                        m0_b,
                                                        Q_DTYPE,
                                                        round=tla.simd.ROUND.R,
                                                    )
                                                    q1_b = tla.simd.vcvt(
                                                        m1_b,
                                                        Q_DTYPE,
                                                        round=tla.simd.ROUND.R,
                                                    )
                                                    pv_a, _ = tla.simd.vdintlv(q0_a, q1_a)
                                                    pv_b, _ = tla.simd.vdintlv(q0_b, q1_b)
                                                    tla.simd.vsstb(
                                                        pv_a,
                                                        p_packed[g * 8, r0 * 16],
                                                        GRP * 16,
                                                    )
                                                    tla.simd.vsstb(
                                                        pv_b,
                                                        p_packed[g * 8, r1 * 16],
                                                        GRP * 16,
                                                    )
                                        else:
                                            for local_row in tla.range(GR):
                                                tail_i8 = tla.simd.vlds(
                                                    p_raw[local_row, 512], dist="NORM"
                                                )
                                                tla.simd.vsstb(
                                                    tla.simd.vbitcast(tail_i8, Q_BITCAST_STR),
                                                    p_packed[32, local_row * 16],
                                                    GRP * 16,
                                                    mask=half_mask,
                                                )
                                                tail_f32 = tla.simd.vbitcast(tail_i8, "f32")
                                                for g in tl.static_range(4):
                                                    idx_sg = (
                                                        idx_s0
                                                        if g == 0
                                                        else (
                                                            idx_s1
                                                            if g == 1
                                                            else (
                                                                idx_s2
                                                                if g == 2
                                                                else idx_s3
                                                            )
                                                        )
                                                    )
                                                    sc = tla.simd.vselr(tail_f32, idx_sg)
                                                    v0_i8 = tla.simd.vlds(
                                                        p_raw[local_row, g * 128],
                                                        dist="UNPK4_B8",
                                                    )
                                                    v1_i8 = tla.simd.vlds(
                                                        p_raw[local_row, g * 128 + 64],
                                                        dist="UNPK4_B8",
                                                    )
                                                    if KV_DTYPE_STR == "int8":
                                                        h0 = tla.simd.vcvt(
                                                            v0_i8,
                                                            tl.float16,
                                                            part=tla.simd.PART.EVEN,
                                                        )
                                                        h1 = tla.simd.vcvt(
                                                            v1_i8,
                                                            tl.float16,
                                                            part=tla.simd.PART.EVEN,
                                                        )
                                                        f0 = tla.simd.vextf(
                                                            h0, tl.float32, part=tla.simd.PART.EVEN
                                                        )
                                                        f1 = tla.simd.vextf(
                                                            h1, tl.float32, part=tla.simd.PART.EVEN
                                                        )
                                                    else:
                                                        u0 = tla.simd.vand(
                                                            tla.simd.vbitcast(v0_i8, "u32"),
                                                            c_ff,
                                                        )
                                                        u1 = tla.simd.vand(
                                                            tla.simd.vbitcast(v1_i8, "u32"),
                                                            c_ff,
                                                        )
                                                        f0 = tla.simd.vsel(
                                                            tla.simd.vcmp(
                                                                u0, c_08, op=tla.simd.CMP.EQ
                                                            ),
                                                            one_f,
                                                            tla.simd.vsel(
                                                                tla.simd.vcmp(
                                                                    u0, c_88, op=tla.simd.CMP.EQ
                                                                ),
                                                                neg_one_f,
                                                                zero_f,
                                                            ),
                                                        )
                                                        f1 = tla.simd.vsel(
                                                            tla.simd.vcmp(
                                                                u1, c_08, op=tla.simd.CMP.EQ
                                                            ),
                                                            one_f,
                                                            tla.simd.vsel(
                                                                tla.simd.vcmp(
                                                                    u1, c_88, op=tla.simd.CMP.EQ
                                                                ),
                                                                neg_one_f,
                                                                zero_f,
                                                            ),
                                                        )
                                                    m0 = tla.simd.vmul(f0, sc)
                                                    m1 = tla.simd.vmul(f1, sc)
                                                    q0 = tla.simd.vcvt(
                                                        m0,
                                                        Q_DTYPE,
                                                        round=tla.simd.ROUND.R,
                                                    )
                                                    q1 = tla.simd.vcvt(
                                                        m1,
                                                        Q_DTYPE,
                                                        round=tla.simd.ROUND.R,
                                                    )
                                                    pv_nz, _ = tla.simd.vdintlv(q0, q1)
                                                    tla.simd.vsstb(
                                                        pv_nz,
                                                        p_packed[g * 8, local_row * 16],
                                                        GRP * 16,
                                                    )
                                    tla.sync.set_flag(
                                        tla.sync.PIPE.V, tla.sync.PIPE.MTE2, cur_slot
                                    )
                                    tla.sync.set_flag(
                                        tla.sync.PIPE.V, tla.sync.PIPE.MTE3, cur_slot
                                    )
                                    tla.sync.wait_flag(
                                        tla.sync.PIPE.V, tla.sync.PIPE.MTE3, cur_slot
                                    )
                                    pos_l1 = sub * half_bn_eff + p_step * GR
                                    src_packed = tla.subview(
                                        p_packed,
                                        offsets=(0, 0),
                                        sizes=(36, GR * 16),
                                    )
                                    if (GR == 16) and is_tiny:
                                        kv_16_flat = tla.reshape(
                                            tla.subview(kv_l1_1d, (0,), (36 * 256,)),
                                            (36, 16 * 16),
                                        )
                                        tla.copy_ub_to_l1(src_packed, kv_16_flat)
                                    elif (GR == 16) and is_med:
                                        kv_64_flat = tla.reshape(
                                            tla.subview(kv_l1_1d, (0,), (36 * 4 * 256,)),
                                            (36, 64 * 16),
                                        )
                                        tla.copy_ub_to_l1(
                                            src_packed,
                                            tla.subview(
                                                kv_64_flat,
                                                offsets=(0, pos_l1 * 16),
                                                sizes=(36, 16 * 16),
                                            ),
                                        )
                                    else:
                                        tla.copy_ub_to_l1(
                                            src_packed,
                                            tla.subview(
                                                kv_l1_flat,
                                                offsets=((iter_t % 3) * 36, pos_l1 * 16),
                                                sizes=(36, GR * 16),
                                            ),
                                        )
                                    tla.sync.set_flag(
                                        tla.sync.PIPE.MTE3, tla.sync.PIPE.V, cur_slot
                                    )

                        tla.sync.block_set_flag(
                            tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE3, FLAG_KV_READY
                        )

                        # Load ids_ub[iter_t % 2] only if this sub-block owns active heads!
                        if valid_rows > 0:
                            ids_slot = iter_t % 2
                            ids_ev = 2 + ids_slot
                            ids_base = ids_slot * BN
                            n_load_ids = tla.minimum(BN, sparse_count - g_tile_base)
                            tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE2, ids_ev)
                            if n_load_ids == BN:
                                tla.load_gm_to_ub(
                                    tla.view(sparse_row_ptr + g_tile_base, (BN,)),
                                    tla.subview(ids_ub, offsets=(ids_base,), sizes=(BN,)),
                                    params=L2_KEEP,
                                )
                            else:
                                tla.sync.set_flag(tla.sync.PIPE.V, tla.sync.PIPE.S, 0)
                                tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.S, 0)
                                for k in tla.range(n_load_ids):
                                    tok_val = tla.load_scalar(
                                        tla.view(sparse_row_ptr + g_tile_base + k, (1,)),
                                        bypass_dcache=False,
                                    )
                                    tla.store_scalar(
                                        tla.subview(
                                            ids_ub,
                                            offsets=(ids_base + k,),
                                            sizes=(1,),
                                        ),
                                        tok_val,
                                    )
                                for k in tla.range(n_load_ids, BN):
                                    tla.store_scalar(
                                        tla.subview(
                                            ids_ub,
                                            offsets=(ids_base + k,),
                                            sizes=(1,),
                                        ),
                                        -1,
                                    )
                                tla.sync.set_flag(tla.sync.PIPE.S, tla.sync.PIPE.V, 0)
                                tla.sync.wait_flag(tla.sync.PIPE.S, tla.sync.PIPE.V, 0)
                            tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.V, ids_ev)

                        # Prefetch (iter_t + 1, chunk 0) into raw0 after signaling FLAG_KV_READY
                        if iter_t + 1 < num_tiles:
                            pf_valid_in_tile = tla.minimum(
                                BN, valid_count - (iter_t + 1) * BN
                            )
                            pf_g_base = sub * HALF_BN
                            tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE2, 0)
                            pf_any_invalid = 0
                            g_abs_base = (iter_t + 1) * BN + pf_g_base
                            if pf_g_base + GR <= pf_valid_in_tile:
                                tok0 = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base, (1,)), bypass_dcache=False)
                                tok_end = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + GR - 1, (1,)), bypass_dcache=False)
                                is_contig = (tok0 >= 0) & (tok_end < kv_capacity) & ((tok_end - tok0) == (GR - 1))
                                if KV_IS_PA:
                                    if PA_BLOCK_SHIFT >= 0:
                                        is_contig = is_contig & (((tok0 & PA_MASK) + GR) <= PA_BS)
                                    else:
                                        is_contig = is_contig & (((tok0 % block_size) + GR) <= block_size)
                                if is_contig:
                                    for r_chk in tla.range(1, GR - 1):
                                        tk = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + r_chk, (1,)), bypass_dcache=False)
                                        is_contig = is_contig & (tk == (tok0 + r_chk))
                                if is_contig:
                                    if KV_IS_PA:
                                        if PA_BLOCK_SHIFT >= 0:
                                            blk = tok0 >> PA_BLOCK_SHIFT
                                            off = tok0 & PA_MASK
                                        else:
                                            blk = tok0 // block_size
                                            off = tok0 % block_size
                                        pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                        if PA_BLOCK_SHIFT >= 0:
                                            ptok0 = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                        else:
                                            ptok0 = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                    else:
                                        ptok0 = tok0.to(tl.int64)
                                    tla.load_gm_to_ub(
                                        tla.view(
                                            (key_batch_base + ptok0.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)),
                                            (GR, 656),
                                            strides=(656, 1),
                                        ),
                                        tla.subview(raw0, offsets=(0, 0), sizes=(GR, 656)),
                                        params=L2_KEEP,
                                    )
                                else:
                                    for pair in tla.range(GR // 2):
                                        r0 = pair * 2
                                        r1 = pair * 2 + 1
                                        tk0 = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + r0, (1,)), bypass_dcache=False)
                                        tk1 = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + r1, (1,)), bypass_dcache=False)
                                        ok0 = (tk0 >= 0) & (tk0 < kv_capacity)
                                        ok1 = (tk1 >= 0) & (tk1 < kv_capacity)
                                        if ok0 & ok1:
                                            if KV_IS_PA:
                                                if PA_BLOCK_SHIFT >= 0:
                                                    blk = tk0 >> PA_BLOCK_SHIFT
                                                    off = tk0 & PA_MASK
                                                else:
                                                    blk = tk0 // block_size
                                                    off = tk0 % block_size
                                                pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                                if PA_BLOCK_SHIFT >= 0:
                                                    pt0 = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                                else:
                                                    pt0 = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                            else:
                                                pt0 = tk0.to(tl.int64)
                                            if KV_IS_PA:
                                                if PA_BLOCK_SHIFT >= 0:
                                                    blk = tk1 >> PA_BLOCK_SHIFT
                                                    off = tk1 & PA_MASK
                                                else:
                                                    blk = tk1 // block_size
                                                    off = tk1 % block_size
                                                pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                                if PA_BLOCK_SHIFT >= 0:
                                                    pt1 = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                                else:
                                                    pt1 = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                            else:
                                                pt1 = tk1.to(tl.int64)
                                            diff_p = pt1 - pt0
                                            abs_d = tla.select(diff_p >= 0, diff_p, -diff_p)
                                            if (abs_d > 0) & (abs_d <= 3270000):
                                                base_p = tla.select(diff_p >= 0, pt0, pt1)
                                                tla.load_gm_to_ub(
                                                    tla.view(
                                                        (key_batch_base + base_p.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)),
                                                        (2, 656),
                                                        strides=(abs_d * 656, 1),
                                                    ),
                                                    tla.subview(raw0, offsets=(r0, 0), sizes=(2, 656)),
                                                    params=L2_KEEP,
                                                )
                                            else:
                                                tla.load_gm_to_ub(
                                                    tla.view((key_batch_base + pt0.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)), (656,)),
                                                    tla.subview(raw0_1d, offsets=(r0 * 672,), sizes=(656,)),
                                                    params=L2_KEEP,
                                                )
                                                tla.load_gm_to_ub(
                                                    tla.view((key_batch_base + pt1.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)), (656,)),
                                                    tla.subview(raw0_1d, offsets=(r1 * 672,), sizes=(656,)),
                                                    params=L2_KEEP,
                                                )
                                        else:
                                            pf_any_invalid = 1
                                            if ok0:
                                                if KV_IS_PA:
                                                    if PA_BLOCK_SHIFT >= 0:
                                                        blk = tk0 >> PA_BLOCK_SHIFT
                                                        off = tk0 & PA_MASK
                                                    else:
                                                        blk = tk0 // block_size
                                                        off = tk0 % block_size
                                                    pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                                    if PA_BLOCK_SHIFT >= 0:
                                                        pt0 = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                                    else:
                                                        pt0 = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                                else:
                                                    pt0 = tk0.to(tl.int64)
                                                tla.load_gm_to_ub(
                                                    tla.view((key_batch_base + pt0.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)), (656,)),
                                                    tla.subview(raw0_1d, offsets=(r0 * 672,), sizes=(656,)),
                                                    params=L2_KEEP,
                                                )
                                            if ok1:
                                                if KV_IS_PA:
                                                    if PA_BLOCK_SHIFT >= 0:
                                                        blk = tk1 >> PA_BLOCK_SHIFT
                                                        off = tk1 & PA_MASK
                                                    else:
                                                        blk = tk1 // block_size
                                                        off = tk1 % block_size
                                                    pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                                    if PA_BLOCK_SHIFT >= 0:
                                                        pt1 = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                                    else:
                                                        pt1 = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                                else:
                                                    pt1 = tk1.to(tl.int64)
                                                tla.load_gm_to_ub(
                                                    tla.view((key_batch_base + pt1.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)), (656,)),
                                                    tla.subview(raw0_1d, offsets=(r1 * 672,), sizes=(656,)),
                                                    params=L2_KEEP,
                                                )
                            else:
                                pf_any_invalid = 1
                                live_r = tla.maximum(0, pf_valid_in_tile - pf_g_base)
                                if live_r > 0:
                                    tok0 = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base, (1,)), bypass_dcache=False)
                                    tok_end = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + live_r - 1, (1,)), bypass_dcache=False)
                                    is_contig = (tok0 >= 0) & (tok_end < kv_capacity) & ((tok_end - tok0) == (live_r - 1))
                                    if KV_IS_PA:
                                        if PA_BLOCK_SHIFT >= 0:
                                            is_contig = is_contig & (((tok0 & PA_MASK) + live_r) <= PA_BS)
                                        else:
                                            is_contig = is_contig & (((tok0 % block_size) + live_r) <= block_size)
                                    if is_contig:
                                        for r_chk in tla.range(1, live_r - 1):
                                            tk = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + r_chk, (1,)), bypass_dcache=False)
                                            is_contig = is_contig & (tk == (tok0 + r_chk))
                                    if is_contig:
                                        if KV_IS_PA:
                                            if PA_BLOCK_SHIFT >= 0:
                                                blk = tok0 >> PA_BLOCK_SHIFT
                                                off = tok0 & PA_MASK
                                            else:
                                                blk = tok0 // block_size
                                                off = tok0 % block_size
                                            pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                            if PA_BLOCK_SHIFT >= 0:
                                                ptok0 = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                            else:
                                                ptok0 = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                        else:
                                            ptok0 = tok0.to(tl.int64)
                                        tla.load_gm_to_ub(
                                            tla.view(
                                                (key_batch_base + ptok0.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)),
                                                (live_r, 656),
                                                strides=(656, 1),
                                            ),
                                            tla.subview(raw0, offsets=(0, 0), sizes=(live_r, 656)),
                                            params=L2_KEEP,
                                        )
                                    else:
                                        for r in tla.range(live_r):
                                            tok = tla.load_scalar(tla.view(sparse_row_ptr + g_abs_base + r, (1,)), bypass_dcache=False)
                                            if (tok >= 0) & (tok < kv_capacity):
                                                if KV_IS_PA:
                                                    if PA_BLOCK_SHIFT >= 0:
                                                        blk = tok >> PA_BLOCK_SHIFT
                                                        off = tok & PA_MASK
                                                    else:
                                                        blk = tok // block_size
                                                        off = tok % block_size
                                                    pblk = tla.load_scalar(tla.view(bt_row_ptr + blk, (1,)), bypass_dcache=False)
                                                    if PA_BLOCK_SHIFT >= 0:
                                                        ptok = (pblk.to(tl.int64) << PA_BLOCK_SHIFT) + off.to(tl.int64)
                                                    else:
                                                        ptok = pblk.to(tl.int64) * block_size.to(tl.int64) + off.to(tl.int64)
                                                else:
                                                    ptok = tok.to(tl.int64)
                                                tla.load_gm_to_ub(
                                                    tla.view((key_batch_base + ptok.to(tl.uint64) * 656).to(tl.pointer_type(tl.int8)), (656,)),
                                                    tla.subview(raw0_1d, offsets=(r * 672,), sizes=(656,)),
                                                    params=L2_KEEP,
                                                )
                            tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.V, 0)
                            tla.store_scalar(
                                tla.subview(pf_flag_ub, offsets=(0,), sizes=(1,)),
                                pf_any_invalid,
                            )

                    if iter_t >= 1:
                        t = iter_t - 1
                        tla.sync.block_wait_flag(
                            tla.sync.MODE.BLOCK, tla.sync.PIPE.V, FLAG_SCORE_TILE
                        )
                        if valid_rows > 0:
                            s_tile_base = t * BN
                            s_ids_slot = t % 2
                            s_ids_ev = 2 + s_ids_slot
                            s_ids_base = s_ids_slot * BN
                            s_valid_in_tile = tla.minimum(BN, valid_count - s_tile_base)
                            if DOUBLE_BUF_SP:
                                score_slot = (t % 2) * VM
                            else:
                                score_slot = 0
                            score_cur = tla.subview(
                                score_ub, offsets=(score_slot, 0), sizes=(VM, BN)
                            )
                            corr_base = (t % 2) * 64

                            tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.V, s_ids_ev)
                            tla.sync.wait_flag(tla.sync.PIPE.MTE3, tla.sync.PIPE.V, 2)
                            if (GR == 16) and (is_tiny | is_med):
                                s_row_stride = tla.select(is_tiny, 16, 64)
                                with tla.scope.simd():
                                    cap_v = tla.simd.vdup(kv_capacity, tl.int32)
                                    len_v = tla.simd.vdup(valid_count, tl.int32)
                                    id0 = tla.simd.vlds(ids_ub[0])
                                    valid0 = tla.simd.pand(
                                        tla.simd.vcmp(id0, cap_v, op=tla.simd.CMP.ULT),
                                        tla.simd.vcmp(tla.simd.vci(0), len_v, op=tla.simd.CMP.LT),
                                    )
                                    scale_v = tla.simd.vdup(SOFTMAX_SCALE, tl.float32)
                                    neg_large = tla.simd.vdup(
                                        -3.4028234663852886e38, tl.float32
                                    )
                                    zero_f = tla.simd.vdup(0.0, tl.float32)
                                    p64_mask = tla.simd.pset(16, tla.simd.PAT.VL64)
                                    for row in tla.range(0, VM, 2):
                                        r0 = row
                                        r1 = row + 1
                                        s0_a = tla.simd.vsel(
                                            valid0,
                                            tla.simd.vmul(
                                                tla.simd.vlds(score_ub_1d[r0 * s_row_stride]),
                                                scale_v,
                                            ),
                                            neg_large,
                                        )
                                        s0_b = tla.simd.vsel(
                                            valid0,
                                            tla.simd.vmul(
                                                tla.simd.vlds(score_ub_1d[r1 * s_row_stride]),
                                                scale_v,
                                            ),
                                            neg_large,
                                        )
                                        rmax_a = tla.simd.vdupv(tla.simd.vcmax(s0_a))
                                        rmax_b = tla.simd.vdupv(tla.simd.vcmax(s0_b))
                                        e0_a = tla.simd.vsel(
                                            valid0, tla.simd.vexpdif(s0_a, rmax_a), zero_f
                                        )
                                        e0_b = tla.simd.vsel(
                                            valid0, tla.simd.vexpdif(s0_b, rmax_b), zero_f
                                        )
                                        tla.simd.vsts(
                                            denominator[r0],
                                            tla.simd.vcadd(e0_a),
                                            dist="ONEPT_B32",
                                        )
                                        tla.simd.vsts(
                                            denominator[r1],
                                            tla.simd.vcadd(e0_b),
                                            dist="ONEPT_B32",
                                        )
                                        c0_a = tla.simd.vcvt(
                                            e0_a, Q_DTYPE, round=P_ROUND_MODE
                                        )
                                        c0_b = tla.simd.vcvt(
                                            e0_b, Q_DTYPE, round=P_ROUND_MODE
                                        )
                                        pa, _ = tla.simd.vdintlv(c0_a, c0_a)
                                        pb, _ = tla.simd.vdintlv(c0_b, c0_b)
                                        tla.simd.vsstb(
                                            pa,
                                            prob_ub[0, r0 * 16],
                                            (VM + 1) * 16,
                                            mask=p64_mask,
                                        )
                                        tla.simd.vsstb(
                                            pb,
                                            prob_ub[0, r1 * 16],
                                            (VM + 1) * 16,
                                            mask=p64_mask,
                                        )
                                    tla.simd.membar("VST_VLD")
                                tla.sync.set_flag(
                                    tla.sync.PIPE.V, tla.sync.PIPE.MTE2, s_ids_ev
                                )
                                tla.sync.set_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 2)
                                tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 2)
                                if is_tiny:
                                    p_16_dst = tla.reshape(
                                        tla.subview(
                                            kv_l1_1d,
                                            (36 * 4 * 256,),
                                            (1 * (BM // 16) * 256,),
                                        ),
                                        (1, BM * 16),
                                    )
                                    tla.copy_ub_to_l1(
                                        tla.subview(
                                            prob_ub,
                                            offsets=(0, 0),
                                            sizes=(1, VM * 16),
                                        ),
                                        tla.subview(
                                            p_16_dst,
                                            offsets=(0, sub * VM * 16),
                                            sizes=(1, VM * 16),
                                        ),
                                    )
                                else:
                                    p_64_dst = tla.reshape(
                                        tla.subview(
                                            kv_l1_1d,
                                            (36 * 4 * 256,),
                                            (4 * (BM // 16) * 256,),
                                        ),
                                        (4, BM * 16),
                                    )
                                    tla.copy_ub_to_l1(
                                        tla.subview(
                                            prob_ub,
                                            offsets=(0, 0),
                                            sizes=(4, VM * 16),
                                        ),
                                        tla.subview(
                                            p_64_dst,
                                            offsets=(0, sub * VM * 16),
                                            sizes=(4, VM * 16),
                                        ),
                                    )
                                tla.sync.set_flag(tla.sync.PIPE.MTE3, tla.sync.PIPE.V, 2)
                                tla.sync.block_set_flag(
                                    tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE3, FLAG_P_TILE
                                )
                            else:
                                if t == 0:
                                    with tla.scope.simd():
                                        cap_v = tla.simd.vdup(kv_capacity, tl.int32)
                                        len_v = tla.simd.vdup(s_valid_in_tile, tl.int32)
                                        id0 = tla.simd.vlds(ids_ub[s_ids_base])
                                        id1 = tla.simd.vlds(ids_ub[s_ids_base + 64])
                                        valid0 = tla.simd.pand(
                                            tla.simd.vcmp(id0, cap_v, op=tla.simd.CMP.ULT),
                                            tla.simd.vcmp(tla.simd.vci(0), len_v, op=tla.simd.CMP.LT),
                                        )
                                        valid1 = tla.simd.pand(
                                            tla.simd.vcmp(id1, cap_v, op=tla.simd.CMP.ULT),
                                            tla.simd.vcmp(tla.simd.vci(64), len_v, op=tla.simd.CMP.LT),
                                        )
                                        scale_v = tla.simd.vdup(SOFTMAX_SCALE, tl.float32)
                                        neg_large = tla.simd.vdup(
                                            -3.4028234663852886e38, tl.float32
                                        )
                                        zero_f = tla.simd.vdup(0.0, tl.float32)
                                        for row in tla.range(0, VM, 2):
                                            r0 = row
                                            r1 = row + 1
                                            raw_s0_a = tla.simd.vlds(score_cur[r0, 0])
                                            raw_s1_a = tla.simd.vlds(score_cur[r0, 64])
                                            raw_s0_b = tla.simd.vlds(score_cur[r1, 0])
                                            raw_s1_b = tla.simd.vlds(score_cur[r1, 64])
                                            m0_a = tla.simd.vmul(raw_s0_a, scale_v)
                                            m1_a = tla.simd.vmul(raw_s1_a, scale_v)
                                            m0_b = tla.simd.vmul(raw_s0_b, scale_v)
                                            m1_b = tla.simd.vmul(raw_s1_b, scale_v)
                                            s0_a = tla.simd.vsel(valid0, m0_a, neg_large)
                                            s1_a = tla.simd.vsel(valid1, m1_a, neg_large)
                                            s0_b = tla.simd.vsel(valid0, m0_b, neg_large)
                                            s1_b = tla.simd.vsel(valid1, m1_b, neg_large)
                                            rmax_a = tla.simd.vdupv(
                                                tla.simd.vcmax(tla.simd.vmax(s0_a, s1_a))
                                            )
                                            rmax_b = tla.simd.vdupv(
                                                tla.simd.vcmax(tla.simd.vmax(s0_b, s1_b))
                                            )
                                            tla.simd.vsts(
                                                maximum[r0], rmax_a, dist="ONEPT_B32"
                                            )
                                            tla.simd.vsts(
                                                maximum[r1], rmax_b, dist="ONEPT_B32"
                                            )
                                            ed0_a = tla.simd.vexpdif(s0_a, rmax_a)
                                            ed1_a = tla.simd.vexpdif(s1_a, rmax_a)
                                            ed0_b = tla.simd.vexpdif(s0_b, rmax_b)
                                            ed1_b = tla.simd.vexpdif(s1_b, rmax_b)
                                            e0_a = tla.simd.vsel(valid0, ed0_a, zero_f)
                                            e1_a = tla.simd.vsel(valid1, ed1_a, zero_f)
                                            e0_b = tla.simd.vsel(valid0, ed0_b, zero_f)
                                            e1_b = tla.simd.vsel(valid1, ed1_b, zero_f)
                                            # AscendC sums adjacent even/odd pairs before reduction.
                                            even_a, odd_a = tla.simd.vdintlv(e0_a, e1_a)
                                            csum_a = tla.simd.vcadd(tla.simd.vadd(even_a, odd_a))
                                            even_b, odd_b = tla.simd.vdintlv(e0_b, e1_b)
                                            csum_b = tla.simd.vcadd(tla.simd.vadd(even_b, odd_b))
                                            tla.simd.vsts(
                                                denominator[r0], csum_a, dist="ONEPT_B32"
                                            )
                                            tla.simd.vsts(
                                                denominator[r1], csum_b, dist="ONEPT_B32"
                                            )
                                            c0_a = tla.simd.vcvt(
                                                e0_a, Q_DTYPE, round=P_ROUND_MODE
                                            )
                                            c1_a = tla.simd.vcvt(
                                                e1_a, Q_DTYPE, round=P_ROUND_MODE
                                            )
                                            c0_b = tla.simd.vcvt(
                                                e0_b, Q_DTYPE, round=P_ROUND_MODE
                                            )
                                            c1_b = tla.simd.vcvt(
                                                e1_b, Q_DTYPE, round=P_ROUND_MODE
                                            )
                                            pa, _ = tla.simd.vdintlv(c0_a, c1_a)
                                            pb, _ = tla.simd.vdintlv(c0_b, c1_b)
                                            tla.simd.vsstb(
                                                pa,
                                                prob_ub[0, r0 * 16],
                                                (VM + 1) * 16,
                                            )
                                            tla.simd.vsstb(
                                                pb,
                                                prob_ub[0, r1 * 16],
                                                (VM + 1) * 16,
                                            )
                                        tla.simd.membar("VST_VLD")
                                else:
                                    with tla.scope.simd():
                                        cap_v = tla.simd.vdup(kv_capacity, tl.int32)
                                        len_v = tla.simd.vdup(s_valid_in_tile, tl.int32)
                                        id0 = tla.simd.vlds(ids_ub[s_ids_base])
                                        id1 = tla.simd.vlds(ids_ub[s_ids_base + 64])
                                        valid0 = tla.simd.pand(
                                            tla.simd.vcmp(id0, cap_v, op=tla.simd.CMP.ULT),
                                            tla.simd.vcmp(tla.simd.vci(0), len_v, op=tla.simd.CMP.LT),
                                        )
                                        valid1 = tla.simd.pand(
                                            tla.simd.vcmp(id1, cap_v, op=tla.simd.CMP.ULT),
                                            tla.simd.vcmp(tla.simd.vci(64), len_v, op=tla.simd.CMP.LT),
                                        )
                                        scale_v = tla.simd.vdup(SOFTMAX_SCALE, tl.float32)
                                        neg_large = tla.simd.vdup(
                                            -3.4028234663852886e38, tl.float32
                                        )
                                        zero_f = tla.simd.vdup(0.0, tl.float32)
                                        for row in tla.range(0, VM, 2):
                                            r0 = row
                                            r1 = row + 1
                                            raw_s0_a = tla.simd.vlds(score_cur[r0, 0])
                                            raw_s1_a = tla.simd.vlds(score_cur[r0, 64])
                                            raw_s0_b = tla.simd.vlds(score_cur[r1, 0])
                                            raw_s1_b = tla.simd.vlds(score_cur[r1, 64])
                                            omax_a = tla.simd.vlds(
                                                maximum[r0], dist="BRC_B32"
                                            )
                                            omax_b = tla.simd.vlds(
                                                maximum[r1], dist="BRC_B32"
                                            )
                                            m0_a = tla.simd.vmul(raw_s0_a, scale_v)
                                            m1_a = tla.simd.vmul(raw_s1_a, scale_v)
                                            m0_b = tla.simd.vmul(raw_s0_b, scale_v)
                                            m1_b = tla.simd.vmul(raw_s1_b, scale_v)
                                            s0_a = tla.simd.vsel(valid0, m0_a, neg_large)
                                            s1_a = tla.simd.vsel(valid1, m1_a, neg_large)
                                            s0_b = tla.simd.vsel(valid0, m0_b, neg_large)
                                            s1_b = tla.simd.vsel(valid1, m1_b, neg_large)
                                            rmax_a = tla.simd.vdupv(
                                                tla.simd.vcmax(tla.simd.vmax(s0_a, s1_a))
                                            )
                                            rmax_b = tla.simd.vdupv(
                                                tla.simd.vcmax(tla.simd.vmax(s0_b, s1_b))
                                            )
                                            nmax_a = tla.simd.vmax(omax_a, rmax_a)
                                            nmax_b = tla.simd.vmax(omax_b, rmax_b)
                                            tla.simd.vsts(
                                                new_max_ub[r0], nmax_a, dist="ONEPT_B32"
                                            )
                                            tla.simd.vsts(
                                                new_max_ub[r1], nmax_b, dist="ONEPT_B32"
                                            )
                                            ed0_a = tla.simd.vexpdif(s0_a, nmax_a)
                                            ed1_a = tla.simd.vexpdif(s1_a, nmax_a)
                                            ed0_b = tla.simd.vexpdif(s0_b, nmax_b)
                                            ed1_b = tla.simd.vexpdif(s1_b, nmax_b)
                                            e0_a = tla.simd.vsel(valid0, ed0_a, zero_f)
                                            e1_a = tla.simd.vsel(valid1, ed1_a, zero_f)
                                            e0_b = tla.simd.vsel(valid0, ed0_b, zero_f)
                                            e1_b = tla.simd.vsel(valid1, ed1_b, zero_f)
                                            even_a, odd_a = tla.simd.vdintlv(e0_a, e1_a)
                                            csum_a = tla.simd.vcadd(tla.simd.vadd(even_a, odd_a))
                                            even_b, odd_b = tla.simd.vdintlv(e0_b, e1_b)
                                            csum_b = tla.simd.vcadd(tla.simd.vadd(even_b, odd_b))
                                            tla.simd.vsts(
                                                chunk_sum_ub[r0], csum_a, dist="ONEPT_B32"
                                            )
                                            tla.simd.vsts(
                                                chunk_sum_ub[r1], csum_b, dist="ONEPT_B32"
                                            )
                                            c0_a = tla.simd.vcvt(
                                                e0_a, Q_DTYPE, round=P_ROUND_MODE
                                            )
                                            c1_a = tla.simd.vcvt(
                                                e1_a, Q_DTYPE, round=P_ROUND_MODE
                                            )
                                            c0_b = tla.simd.vcvt(
                                                e0_b, Q_DTYPE, round=P_ROUND_MODE
                                            )
                                            c1_b = tla.simd.vcvt(
                                                e1_b, Q_DTYPE, round=P_ROUND_MODE
                                            )
                                            pa, _ = tla.simd.vdintlv(c0_a, c1_a)
                                            pb, _ = tla.simd.vdintlv(c0_b, c1_b)
                                            tla.simd.vsstb(
                                                pa,
                                                prob_ub[0, r0 * 16],
                                                (VM + 1) * 16,
                                            )
                                            tla.simd.vsstb(
                                                pb,
                                                prob_ub[0, r1 * 16],
                                                (VM + 1) * 16,
                                            )
                                        tla.simd.membar("VST_VLD")
                                tla.sync.set_flag(
                                    tla.sync.PIPE.V, tla.sync.PIPE.MTE2, s_ids_ev
                                )
                                tla.sync.set_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 2)

                                if DOUBLE_BUF_SP:
                                    if t < num_tiles - 2:
                                        tla.sync.block_set_flag(
                                            tla.sync.MODE.BLOCK, tla.sync.PIPE.V, FLAG_SCORE_FREE
                                        )
                                else:
                                    if t < num_tiles - 1:
                                        tla.sync.block_set_flag(
                                            tla.sync.MODE.BLOCK, tla.sync.PIPE.V, FLAG_SCORE_FREE
                                        )

                                p_dst = tla.reshape(
                                    tla.subview(
                                        kv_l1,
                                        offsets=((t % 3) * 36 + 32, 0, 0, 0),
                                        sizes=(BM // 16, BN // 16, 16, 16),
                                    ),
                                    (BN // 16, BM * 16),
                                )
                                tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 2)
                                tla.copy_ub_to_l1(
                                    tla.subview(
                                        prob_ub, offsets=(0, 0), sizes=(BN // 16, VM * 16)
                                    ),
                                    tla.subview(
                                        p_dst,
                                        offsets=(0, sub * VM * 16),
                                        sizes=(BN // 16, VM * 16),
                                    ),
                                )
                                tla.sync.set_flag(tla.sync.PIPE.MTE3, tla.sync.PIPE.V, 2)
                                tla.sync.block_set_flag(
                                    tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE3, FLAG_P_TILE
                                )

                                if t >= 1:
                                    with tla.scope.simd():
                                        old_max_vec = tla.simd.vlds(maximum[0])
                                        new_max_vec = tla.simd.vlds(new_max_ub[0])
                                        alpha_vec = tla.simd.vexpdif(old_max_vec, new_max_vec)
                                        tla.simd.vsts(maximum[0], new_max_vec)
                                        prev_sum_vec = tla.simd.vlds(denominator[0])
                                        chunk_sum_vec = tla.simd.vlds(chunk_sum_ub[0])
                                        total_sum_vec = tla.simd.vadd(
                                            tla.simd.vmul(prev_sum_vec, alpha_vec), chunk_sum_vec
                                        )
                                        tla.simd.vsts(denominator[0], total_sum_vec)
                                        tla.simd.vsts(corrections[corr_base], alpha_vec)
                                        tla.simd.membar("VST_VLD")

                                    tla.sync.block_wait_flag(
                                        tla.sync.MODE.BLOCK, tla.sync.PIPE.V, FLAG_PV_TILE
                                    )
                                    prev_corr_base = ((t - 1) % 2) * 64
                                    if t == 1:
                                        with tla.scope.simd():
                                            for row in tla.range(0, VM, 2):
                                                r0 = row
                                                r1 = row + 1
                                                for col in tl.static_range(0, 8, 2):
                                                    c0 = col * 64
                                                    c1 = c0 + 64
                                                    v00 = tla.simd.vlds(pv_ub[r0, c0])
                                                    v01 = tla.simd.vlds(pv_ub[r0, c1])
                                                    v10 = tla.simd.vlds(pv_ub[r1, c0])
                                                    v11 = tla.simd.vlds(pv_ub[r1, c1])
                                                    tla.simd.vsts(acc_ub[r0, c0], v00)
                                                    tla.simd.vsts(acc_ub[r0, c1], v01)
                                                    tla.simd.vsts(acc_ub[r1, c0], v10)
                                                    tla.simd.vsts(acc_ub[r1, c1], v11)
                                            tla.simd.membar("VST_VLD")
                                    else:
                                        with tla.scope.simd():
                                            for row in tla.range(0, VM, 2):
                                                r0 = row
                                                r1 = row + 1
                                                alp0 = tla.simd.vlds(
                                                    corrections[prev_corr_base + r0],
                                                    dist="BRC_B32",
                                                )
                                                alp1 = tla.simd.vlds(
                                                    corrections[prev_corr_base + r1],
                                                    dist="BRC_B32",
                                                )
                                                for col in tl.static_range(0, 8, 2):
                                                    c0 = col * 64
                                                    c1 = c0 + 64
                                                    p00 = tla.simd.vlds(pv_ub[r0, c0])
                                                    a00 = tla.simd.vlds(acc_ub[r0, c0])
                                                    p10 = tla.simd.vlds(pv_ub[r1, c0])
                                                    a10 = tla.simd.vlds(acc_ub[r1, c0])
                                                    p01 = tla.simd.vlds(pv_ub[r0, c1])
                                                    a01 = tla.simd.vlds(acc_ub[r0, c1])
                                                    p11 = tla.simd.vlds(pv_ub[r1, c1])
                                                    a11 = tla.simd.vlds(acc_ub[r1, c1])
                                                    o00 = tla.simd.vadd(tla.simd.vmul(a00, alp0), p00)
                                                    o10 = tla.simd.vadd(tla.simd.vmul(a10, alp1), p10)
                                                    o01 = tla.simd.vadd(tla.simd.vmul(a01, alp0), p01)
                                                    o11 = tla.simd.vadd(tla.simd.vmul(a11, alp1), p11)
                                                    tla.simd.vsts(acc_ub[r0, c0], o00)
                                                    tla.simd.vsts(acc_ub[r1, c0], o10)
                                                    tla.simd.vsts(acc_ub[r0, c1], o01)
                                                    tla.simd.vsts(acc_ub[r1, c1], o11)
                                            tla.simd.membar("VST_VLD")
                                    tla.sync.block_set_flag(
                                        tla.sync.MODE.BLOCK, tla.sync.PIPE.V, FLAG_PV_FREE
                                    )
                        else:
                            # Idle head-group sub-block (e.g. AIV1 for H <= 8): skip Softmax/P/Acc!
                            if not ((GR == 16) and (is_tiny | is_med)):
                                if DOUBLE_BUF_SP:
                                    if t < num_tiles - 2:
                                        tla.sync.block_set_flag(
                                            tla.sync.MODE.BLOCK, tla.sync.PIPE.V, FLAG_SCORE_FREE
                                        )
                                else:
                                    if t < num_tiles - 1:
                                        tla.sync.block_set_flag(
                                            tla.sync.MODE.BLOCK, tla.sync.PIPE.V, FLAG_SCORE_FREE
                                        )
                            tla.sync.block_set_flag(
                                tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE3, FLAG_P_TILE
                            )
                            if t >= 1:
                                tla.sync.block_wait_flag(
                                    tla.sync.MODE.BLOCK, tla.sync.PIPE.V, FLAG_PV_TILE
                                )
                                tla.sync.block_set_flag(
                                    tla.sync.MODE.BLOCK, tla.sync.PIPE.V, FLAG_PV_FREE
                                )

            # Match AscendC by dividing the PV accumulator before casting the result.
            # Drain: BMM2(num_tiles - 1), final accumulator merge, division, and store.
            with tla.scope.cube():
                tla.sync.block_wait_flag(
                    tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE1, FLAG_P_TILE
                )
                tla.sync.wait_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, 1)
                if (GR == 16) and is_tiny:
                    p_last_16 = tla.reshape(
                        tla.subview(
                            kv_l1_1d, (36 * 4 * 256,), (1 * (BM // 16) * 256,)
                        ),
                        (1, BM // 16, 16, 16),
                    )
                    lat_last_16 = tla.reshape(
                        tla.subview(kv_l1_1d, (0,), (32 * 256,)), (32, 1, 16, 16)
                    )
                    tla.cube.mmad(p_last_16, lat_last_16, pv_l0c, clear_accum=True)
                elif (GR == 16) and is_med:
                    p_last_64 = tla.reshape(
                        tla.subview(
                            kv_l1_1d, (36 * 4 * 256,), (4 * (BM // 16) * 256,)
                        ),
                        (4, BM // 16, 16, 16),
                    )
                    lat_last_64 = tla.reshape(
                        tla.subview(kv_l1_1d, (0,), (32 * 4 * 256,)), (32, 4, 16, 16)
                    )
                    tla.cube.mmad(p_last_64, lat_last_64, pv_l0c, clear_accum=True)
                else:
                    p_last = tla.reshape(
                        tla.subview(
                            kv_l1,
                            offsets=(((num_tiles - 1) % 3) * 36 + 32, 0, 0, 0),
                            sizes=(BM // 16, BN // 16, 16, 16),
                        ),
                        (BN // 16, BM // 16, 16, 16),
                    )
                    lat_last = tla.subview(
                        kv_l1,
                        offsets=(((num_tiles - 1) % 3) * 36, 0, 0, 0),
                        sizes=(32, BN // 16, 16, 16),
                    )
                    tla.cube.mmad(p_last, lat_last, pv_l0c, clear_accum=True)
                tla.sync.set_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 1)
                tla.sync.wait_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 1)
                if num_tiles >= 2:
                    tla.sync.block_wait_flag(
                        tla.sync.MODE.BLOCK, tla.sync.PIPE.F, FLAG_PV_FREE
                    )
                tla.copy_l0c_to_ub(
                    pv_l0c,
                    pv_ub,
                    tla.FixpipeL0C2UBParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                        dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                        sub_block_idx=None,
                    ),
                )
                tla.sync.set_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, 1)
                tla.sync.block_set_flag(
                    tla.sync.MODE.BLOCK, tla.sync.PIPE.F, FLAG_PV_TILE
                )
                tla.sync.wait_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, 0)
                tla.sync.wait_flag(tla.sync.PIPE.F, tla.sync.PIPE.M, 1)
                tla.sync.wait_flag(tla.sync.PIPE.M, tla.sync.PIPE.MTE1, 0)
                tla.sync.wait_flag(tla.sync.PIPE.M, tla.sync.PIPE.MTE1, 1)

            with tla.scope.vector():
                sub = tla.sub_block_id()
                sub_h_start = h_start + sub * VM
                valid_rows = tla.maximum(0, tla.minimum(VM, n1 - sub_h_start))
                tla.sync.block_wait_flag(
                    tla.sync.MODE.BLOCK, tla.sync.PIPE.V, FLAG_PV_TILE
                )
                if valid_rows > 0:
                    last_corr_base = ((num_tiles - 1) % 2) * 64
                    for f in tl.static_range(VM // 8):
                        f_valid = tla.maximum(0, tla.minimum(8, valid_rows - f * 8))
                        if f_valid > 0:
                            tla.sync.wait_flag(tla.sync.PIPE.MTE3, tla.sync.PIPE.V, 3)
                            if num_tiles == 1:
                                with tla.scope.simd():
                                    for lr in tla.range(0, 8, 2):
                                        lr0 = lr
                                        lr1 = lr + 1
                                        row0 = f * 8 + lr0
                                        row1 = row0 + 1
                                        den0 = tla.simd.vlds(
                                            denominator[row0], dist="BRC_B32"
                                        )
                                        positive0 = tla.simd.vcmp(
                                            den0, tla.simd.vdup(0.0, tl.float32), op=tla.simd.CMP.GT
                                        )
                                        den1 = tla.simd.vlds(
                                            denominator[row1], dist="BRC_B32"
                                        )
                                        positive1 = tla.simd.vcmp(
                                            den1, tla.simd.vdup(0.0, tl.float32), op=tla.simd.CMP.GT
                                        )
                                        for col in tl.static_range(4):
                                            c0 = col * 128
                                            c1 = c0 + 64
                                            v0_a = tla.simd.vlds(pv_ub[row0, c0])
                                            v1_a = tla.simd.vlds(pv_ub[row0, c1])
                                            v0_b = tla.simd.vlds(pv_ub[row1, c0])
                                            v1_b = tla.simd.vlds(pv_ub[row1, c1])
                                            n0_a = tla.simd.vdiv(v0_a, den0, mask=positive0)
                                            n1_a = tla.simd.vdiv(v1_a, den0, mask=positive0)
                                            n0_b = tla.simd.vdiv(v0_b, den1, mask=positive1)
                                            n1_b = tla.simd.vdiv(v1_b, den1, mask=positive1)
                                            out_pair_a, _ = tla.simd.vdintlv(
                                                tla.simd.vcvt(n0_a, Q_DTYPE, round=P_ROUND_MODE),
                                                tla.simd.vcvt(n1_a, Q_DTYPE, round=P_ROUND_MODE),
                                            )
                                            out_pair_b, _ = tla.simd.vdintlv(
                                                tla.simd.vcvt(n0_b, Q_DTYPE, round=P_ROUND_MODE),
                                                tla.simd.vcvt(n1_b, Q_DTYPE, round=P_ROUND_MODE),
                                            )
                                            tla.simd.vsts(output_ub[lr0, c0], out_pair_a)
                                            tla.simd.vsts(output_ub[lr1, c0], out_pair_b)
                            else:
                                with tla.scope.simd():
                                    for lr in tla.range(0, 8, 2):
                                        lr0 = lr
                                        lr1 = lr + 1
                                        row0 = f * 8 + lr0
                                        row1 = row0 + 1
                                        alp0 = tla.simd.vlds(
                                            corrections[last_corr_base + row0], dist="BRC_B32"
                                        )
                                        alp1 = tla.simd.vlds(
                                            corrections[last_corr_base + row1], dist="BRC_B32"
                                        )
                                        den0 = tla.simd.vlds(
                                            denominator[row0], dist="BRC_B32"
                                        )
                                        positive0 = tla.simd.vcmp(
                                            den0, tla.simd.vdup(0.0, tl.float32), op=tla.simd.CMP.GT
                                        )
                                        den1 = tla.simd.vlds(
                                            denominator[row1], dist="BRC_B32"
                                        )
                                        positive1 = tla.simd.vcmp(
                                            den1, tla.simd.vdup(0.0, tl.float32), op=tla.simd.CMP.GT
                                        )
                                        for col in tl.static_range(4):
                                            c0 = col * 128
                                            c1 = c0 + 64
                                            pv0_a = tla.simd.vlds(pv_ub[row0, c0])
                                            ac0_a = tla.simd.vlds(acc_ub[row0, c0])
                                            pv1_a = tla.simd.vlds(pv_ub[row0, c1])
                                            ac1_a = tla.simd.vlds(acc_ub[row0, c1])
                                            pv0_b = tla.simd.vlds(pv_ub[row1, c0])
                                            ac0_b = tla.simd.vlds(acc_ub[row1, c0])
                                            pv1_b = tla.simd.vlds(pv_ub[row1, c1])
                                            ac1_b = tla.simd.vlds(acc_ub[row1, c1])
                                            v0_a = tla.simd.vadd(tla.simd.vmul(ac0_a, alp0), pv0_a)
                                            v1_a = tla.simd.vadd(tla.simd.vmul(ac1_a, alp0), pv1_a)
                                            v0_b = tla.simd.vadd(tla.simd.vmul(ac0_b, alp1), pv0_b)
                                            v1_b = tla.simd.vadd(tla.simd.vmul(ac1_b, alp1), pv1_b)
                                            n0_a = tla.simd.vdiv(v0_a, den0, mask=positive0)
                                            n1_a = tla.simd.vdiv(v1_a, den0, mask=positive0)
                                            n0_b = tla.simd.vdiv(v0_b, den1, mask=positive1)
                                            n1_b = tla.simd.vdiv(v1_b, den1, mask=positive1)
                                            out_pair_a, _ = tla.simd.vdintlv(
                                                tla.simd.vcvt(n0_a, Q_DTYPE, round=P_ROUND_MODE),
                                                tla.simd.vcvt(n1_a, Q_DTYPE, round=P_ROUND_MODE),
                                            )
                                            out_pair_b, _ = tla.simd.vdintlv(
                                                tla.simd.vcvt(n0_b, Q_DTYPE, round=P_ROUND_MODE),
                                                tla.simd.vcvt(n1_b, Q_DTYPE, round=P_ROUND_MODE),
                                            )
                                            tla.simd.vsts(output_ub[lr0, c0], out_pair_a)
                                            tla.simd.vsts(output_ub[lr1, c0], out_pair_b)
                            tla.sync.set_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 3)
                            tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 3)

                            out_row_base = (
                                query_linear.to(tl.int64) * n1 + sub_h_start + f * 8
                            ) * 512
                            if f_valid == 8:
                                tla.store_ub_to_gm(
                                    output_ub,
                                    tla.view(
                                        out_ptr + out_row_base,
                                        (8, 512),
                                        strides=(512, 1),
                                    ),
                                )
                            else:
                                for r in tla.range(f_valid):
                                    tla.store_ub_to_gm(
                                        tla.subview(output_ub, offsets=(r, 0), sizes=(1, 512)),
                                        tla.view(
                                            out_ptr + out_row_base + r * 512,
                                            (1, 512),
                                            strides=(512, 1),
                                        ),
                                    )
                            tla.sync.set_flag(tla.sync.PIPE.MTE3, tla.sync.PIPE.V, 3)

                for ev in tl.static_range(4):
                    tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE2, ev)
                    tla.sync.wait_flag(tla.sync.PIPE.MTE3, tla.sync.PIPE.V, ev)
                tla.sync.barrier(tla.sync.PIPE.MTE3)


kv_quant_sparse_flash_attention_streaming_compute = (
    kv_quant_sparse_flash_attention_compute
)
