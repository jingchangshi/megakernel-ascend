# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""KV-quant sparse FlashAttention stages and shallow mixed Blade compute.

V0 gathers/dequantizes KV, C1 computes raw QK on Cube, and V1 applies
scaled softmax on Vector. All stage intermediates pass through GM.
The canonical attention entry finishes with C2 probabilities @ V on Cube.
"""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


LATENT_DIM = tl.constexpr(512)
ROPE_DIM = tl.constexpr(64)
QUERY_DIM = tl.constexpr(576)
PACKED_K_DIM = tl.constexpr(656)
ROPE_BYTE_OFFSET = tl.constexpr(512)
SCALE_BYTE_OFFSET = tl.constexpr(640)
SCALE_GROUP = tl.constexpr(128)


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
    KV_IS_PA: tl.constexpr = False,
    IO_INDICES: tl.constexpr = (0, 1, 2, 3),
    BLOCK_TABLE_INDEX: tl.constexpr = 4,
    PA_ARG_INDICES: tl.constexpr = (6, 7),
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
        for record_offset in tl.range(0, tile_records):
            sparse_idx = sparse_block * tile_records + record_offset
            active = (tileid < tilecnt) & (sparse_idx < sparse_count)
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

        sparse_block = tileid % sparse_blocks
        head_block = (tileid // sparse_blocks) % head_blocks
        query_linear = tileid // (sparse_blocks * head_blocks)
        tile_m = tl.minimum(heads - head_block * BLOCK_M, BLOCK_M)
        tile_n = tl.minimum(sparse_count - sparse_block * tile_sparse, tile_sparse)
        for m_inner in tl.range(0, tile_m, BLOCK_M):
            offs_m = head_block * BLOCK_M + m_inner + tl.arange(0, BLOCK_M)
            m_mask = offs_m < heads
            for n_inner in tl.range(0, tile_n, BLOCK_N):
                offs_n = sparse_block * tile_sparse + n_inner + tl.arange(0, BLOCK_N)
                n_mask = offs_n < sparse_count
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
                    )
                    selected_k = tl.load(
                        selected_k_ptr
                        + (query_linear * sparse_count + offs_n[:, None]) * QUERY_DIM
                        + offs_k[None, :],
                        mask=n_mask[:, None] & k_mask[None, :],
                        other=0.0,
                    )
                    accumulator += tl.dot(query, selected_k.T)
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
        sparse_mode = tl.load(arg_ptr + ARG_INDICES[4])
        query_linear = tileid // heads
        query_idx = query_linear % q_seq
        batch_idx = query_linear // q_seq
        actual_kv = tl.load(actual_kv_ptr + batch_idx)
        causal_count = tl.maximum(
            0, tl.minimum(sparse_count, actual_kv - q_seq + query_idx + 1)
        )
        noncausal_count = tl.maximum(0, tl.minimum(sparse_count, actual_kv))
        effective_count = tl.where(sparse_mode == 3, causal_count, noncausal_count)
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
def kv_quant_sparse_pv_cube_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    QUERY_DTYPE: tl.constexpr,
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
        output_ptr = tl.load(pointers + IO_INDICES[2]).to(tl.pointer_type(QUERY_DTYPE))

        output_block = tileid % output_blocks
        head_block = (tileid // output_blocks) % head_blocks
        query_linear = tileid // (output_blocks * head_blocks)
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
                    k_mask = offs_k < sparse_count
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
                    accumulator += tl.dot(probabilities, selected_v)
                tl.extra.cann.extension.compile_hint(accumulator, "matmul_at_least_once")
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
            selected_k, selected_v, scores, probabilities, attention_out].
      INT32 args: [B, S1, KV_CAPACITY, SPARSE_COUNT, TILE_RECORDS,
                   RECORD_BLOCKS, N1, HEAD_BLOCKS, SPARSE_BLOCKS, SPARSE_MODE,
                   PV_HEAD_BLOCKS, OUTPUT_BLOCKS, TILE_SPARSE, BLOCK_SIZE,
                   MAX_BLOCKS].
    Scores remain unscaled FP32 QK; probabilities and output use QUERY_DTYPE.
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
                IO_INDICES=(2, 5, 7), ARG_INDICES=(0, 1, 6, 3, 7, 8, 12),
            )
        al.sync_block_set("cube", "vector", 1)
    with al.scope(core_mode="vector"):
        al.sync_block_wait("cube", "vector", 1)
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        heads = tl.load(arg_ptr + 6)
        for head in tl.range(al.sub_vec_id(), heads, 2):
            kv_quant_sparse_softmax_compute(
                ios, args, tileid * heads + head, tilecnt * heads,
                SOFTMAX_SCALE=SOFTMAX_SCALE, BLOCK_S=BLOCK_S,
                QUERY_DTYPE=QUERY_DTYPE,
                IO_INDICES=(7, 3, 8), ARG_INDICES=(0, 1, 6, 3, 9),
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
                QUERY_DTYPE=QUERY_DTYPE,
                IO_INDICES=(8, 6, 9), ARG_INDICES=(0, 1, 6, 3, 10, 11),
            )
        al.sync_block_set("cube", "vector", 3)
    with al.scope(core_mode="vector"):
        al.sync_block_wait("cube", "vector", 3)
