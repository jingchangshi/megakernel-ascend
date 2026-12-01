# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named fused RMSNorm + dynamic MXFP8 compute for the Blade megakernel.
# Runtime shape/geometry values are loaded from ``args``; inner block sizes
# and epsilon are compile-time parameters supplied by the matching task.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from .dynamic_mx_quant import (
    BF16_2POW_M127_BITS,
    BF16_EXP_ALL_ONES,
    BF16_EXP_BIAS,
    BF16_MANT_BITS,
    BF16_NAN_BITS,
    BF16_ONE_BITS,
    FP8_E4M3FN_MAX,
    MX_BLOCK_SIZE,
    MX_EMAX,
    MX_EXP_MAX,
    MX_EXP_MIN,
    MX_SCALE_BYTE_BIAS,
    MX_SCALE_BYTE_NAN,
)


@triton.jit
def rms_norm_dynamic_mxfp8_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EPSILON: tl.constexpr,
    CACHE_N: tl.constexpr = 0,
):
    """RMS-normalize FP32 rows and quantize them to OCP MXFP8.

    Semantics mirror the AscendC fused operator:
      1. round X through a BF16 boundary before the RMS reduction;
      2. compute RMSNorm in FP32 with a BF16 gamma;
      3. round the normalized result to BF16;
      4. quantize every 32-element block to FP8 E4M3 and one E8M0 byte.

    ``ios`` is ``[X, Gamma, Y, YScale]`` where X is FP32, Gamma is BF16,
    Y is FP8 E4M3, and YScale is physically stored as uint8 with shape
    ``[M, ceil(N / 32)]``. ``args`` is int32 ``[M, N, TILE_ROWS]``.
    """
    if CACHE_N > 0:
        tl.static_assert(CACHE_N == 2048 and BLOCK_M == 1
                         and (BLOCK_N == 256 or BLOCK_N == 512
                              or BLOCK_N == 1024 or BLOCK_N == 2048),
                         "cached X currently supports the GLM5.2 single-row block")
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        TILE_ROWS = tl.load(arg_ptr + 2)

        pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        x_ptr = tl.load(pointers + 0).to(tl.pointer_type(tl.float32))
        gamma_ptr = tl.load(pointers + 1).to(tl.pointer_type(tl.bfloat16))
        y_ptr = tl.load(pointers + 2).to(tl.pointer_type(tl.float8e4nv))
        scale_ptr = tl.load(pointers + 3).to(tl.pointer_type(tl.uint8))

        row_start = tileid.to(tl.int64) * TILE_ROWS
        row_end = tl.minimum(row_start + TILE_ROWS, M)
        scale_cols = tl.cdiv(N, MX_BLOCK_SIZE)
        avg_factor = 1.0 / N
        groups: tl.constexpr = BLOCK_N // MX_BLOCK_SIZE
        REDUCE_LANES: tl.constexpr = 64

        for row_base in tl.range(row_start, row_end, BLOCK_M):
            rows = row_base + tl.arange(0, BLOCK_M)
            row_mask = (tileid < tilecnt) & (rows < row_end)
            row_offsets = rows[:, None] * N
            if CACHE_N > 0:
                # One GM read and one BF16 input-boundary conversion. Keep
                # the row resident as a tensor reused by both passes; slicing
                # below selects local values rather than reloading x_ptr.
                cache_cols = tl.arange(0, CACHE_N)
                cache_x = tl.load(
                    x_ptr + row_offsets + cache_cols[None, :],
                    mask=row_mask[:, None] & (cache_cols < N)[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
            # Match AscendC RmsNormVFImpl: sequentially accumulate 64 FP32
            # lanes across the row, then reduce the lane accumulators once.
            # Reducing each BLOCK_N chunk first changes FP32 rounding and can
            # move normalized values across BF16/FP8 thresholds.
            # Seed from the first load, avoiding a hoisted zero UB tensor.
            reduce_cols = tl.arange(0, REDUCE_LANES)
            if CACHE_N > 0:
                reduce_boundary = al.extract_slice(
                    cache_x, [0, 0], [BLOCK_M, REDUCE_LANES], [1, 1],
                ).to(tl.float32)
            else:
                reduce_mask = row_mask[:, None] & (reduce_cols < N)[None, :]
                reduce_x = tl.load(x_ptr + row_offsets + reduce_cols[None, :],
                                   mask=reduce_mask, other=0.0)
                reduce_boundary = reduce_x.to(tl.bfloat16).to(tl.float32)
            lane_sum = reduce_boundary * reduce_boundary

            for reduce_col in tl.range(REDUCE_LANES, N, REDUCE_LANES):
                reduce_cols = reduce_col + tl.arange(0, REDUCE_LANES)
                if CACHE_N > 0:
                    reduce_boundary = al.extract_slice(
                        cache_x, [0, reduce_col], [BLOCK_M, REDUCE_LANES], [1, 1],
                    ).to(tl.float32)
                else:
                    reduce_mask = row_mask[:, None] & (reduce_cols < N)[None, :]
                    reduce_x = tl.load(
                        x_ptr + row_offsets + reduce_cols[None, :],
                        mask=reduce_mask,
                        other=0.0,
                    )
                    reduce_boundary = reduce_x.to(tl.bfloat16).to(tl.float32)
                lane_sum += reduce_boundary * reduce_boundary

            sum_sq = tl.sum(lane_sum, axis=1)
            denominator = tl.sqrt(sum_sq * avg_factor + EPSILON)

            # Pass 2: normalize, apply gamma, round to BF16, and perform the
            # same exponent-based OCP MX quantization as dynamic_mx_quant.
            for col in tl.range(0, N, BLOCK_N):
                cols = col + tl.arange(0, BLOCK_N)
                col_mask = cols < N
                mask = row_mask[:, None] & col_mask[None, :]
                if CACHE_N > 0:
                    x_boundary = al.extract_slice(
                        cache_x, [0, col], [BLOCK_M, BLOCK_N], [1, 1],
                    ).to(tl.float32)
                else:
                    x = tl.load(
                        x_ptr + row_offsets + cols[None, :],
                        mask=mask,
                        other=0.0,
                    )
                    x_boundary = x.to(tl.bfloat16).to(tl.float32)
                gamma = tl.load(
                    gamma_ptr + cols,
                    mask=col_mask,
                    other=0.0,
                ).to(tl.float32)
                normalized = (x_boundary / denominator[:, None]) * gamma[None, :]
                # AscendC uses CAST_ROUND here (nearest, ties away from
                # zero), unlike the CAST_RINT input boundary above. Move
                # finite exact midpoints one FP32 ULP away from zero, then
                # use the normal BF16 cast. Keep the selection in integer
                # FP32 storage rather than constructing/selecting BF16 bits.
                normalized_bits = normalized.to(tl.uint32, bitcast=True)
                midpoint = (normalized_bits & 0xFFFF) == 0x8000
                finite = (normalized_bits & 0x7FFFFFFF) < 0x7F800000
                adjusted_bits = tl.where(
                    midpoint & finite, normalized_bits + 1, normalized_bits
                )
                normalized_bf16 = adjusted_bits.to(tl.float32, bitcast=True).to(tl.bfloat16)

                # Match AscendC ComputeMaxExpVF by reducing exponent fields.
                # A floating max may ignore NaNs mixed with finite lanes.
                block_values = tl.reshape(
                    normalized_bf16,
                    [BLOCK_M * groups, MX_BLOCK_SIZE],
                )
                bits = block_values.to(
                    tl.uint16, bitcast=True
                ).to(tl.int32)
                lane_exp = (bits >> BF16_MANT_BITS) & BF16_EXP_ALL_ONES
                exp_field = tl.max(lane_exp, axis=1)
                exp_field = tl.reshape(exp_field, [BLOCK_M, groups])
                is_nan_block = exp_field == BF16_EXP_ALL_ONES
                shared_exp = tl.minimum(
                    tl.maximum(
                        exp_field - (BF16_EXP_BIAS + MX_EMAX),
                        MX_EXP_MIN,
                    ),
                    MX_EXP_MAX,
                )
                scale_byte = tl.where(
                    is_nan_block,
                    MX_SCALE_BYTE_NAN,
                    shared_exp + MX_SCALE_BYTE_BIAS,
                )

                group_cols = col // MX_BLOCK_SIZE + tl.arange(0, groups)
                scale_mask = row_mask[:, None] & (
                    group_cols < scale_cols
                )[None, :]
                tl.store(
                    scale_ptr + rows[:, None] * scale_cols + group_cols[None, :],
                    scale_byte.to(tl.uint8),
                    mask=scale_mask,
                )

                shared_exp_u16 = (
                    shared_exp + MX_SCALE_BYTE_BIAS
                ) << BF16_MANT_BITS
                recip_bits = BF16_ONE_BITS - shared_exp_u16
                recip_bits = tl.where(
                    shared_exp_u16 == BF16_ONE_BITS,
                    BF16_2POW_M127_BITS,
                    recip_bits,
                )
                recip_bits = tl.where(
                    is_nan_block,
                    BF16_NAN_BITS,
                    recip_bits,
                )
                recip = recip_bits.to(tl.uint16).to(
                    tl.bfloat16, bitcast=True
                ).to(tl.float32)
                # Broadcast against the loaded values rather than adding a
                # constant zero tensor that could be hoisted across tasks
                # sharing UB with native operators.
                quant_blocks = block_values.to(tl.float32) * tl.reshape(
                    recip, [BLOCK_M * groups, 1]
                )
                quant_input = tl.reshape(quant_blocks, [BLOCK_M, BLOCK_N])
                quant_input = tl.where(
                    quant_input > FP8_E4M3FN_MAX,
                    FP8_E4M3FN_MAX,
                    quant_input,
                )
                quant_input = tl.where(
                    quant_input < -FP8_E4M3FN_MAX,
                    -FP8_E4M3FN_MAX,
                    quant_input,
                )
                y = quant_input.to(tl.float8e4nv)
                tl.store(
                    y_ptr + row_offsets + cols[None, :],
                    y,
                    mask=mask,
                )
