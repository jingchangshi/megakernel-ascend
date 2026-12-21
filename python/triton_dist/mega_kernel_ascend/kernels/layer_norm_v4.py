# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""LayerNormV4 with FP32 statistics."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def _refined_rstd(variance):
    # Match the two-pass A5 LayerNorm's reciprocal-sqrt refinement. A single
    # FP32 ULP here can move an Indexer Key across a BF16 rounding boundary.
    reciprocal = tl.div_rn(1.0, variance)
    root = tl.sqrt(reciprocal)
    estimate = root * tl.fma((-0.5 * variance) * root, root, 1.5)
    reciprocal_residual = tl.fma(-variance, reciprocal, 1.0)
    squared_residual = tl.fma(-estimate, estimate, reciprocal)
    residual = tl.fma(variance, squared_residual, reciprocal_residual)
    refined = tl.fma(0.5, residual * estimate, estimate)
    finite = (tl.abs(reciprocal) < float("inf")) & (variance < float("inf"))
    return tl.where(finite, refined, tl.rsqrt(variance))


@triton.jit
def _normalize_row_batch(
    x_ptr, y_ptr, mean_ptr, rstd_ptr, gamma, beta, first, valid_rows,
    BLOCK_M: tl.constexpr, ROW_WIDTH: tl.constexpr, EPSILON: tl.constexpr, DTYPE: tl.constexpr,
):
    """Keep complete rows in UB through both reductions and the affine transform."""
    padded_rows: tl.constexpr = triton.next_power_of_2(BLOCK_M)
    rows = tl.arange(0, padded_rows)
    active = rows < valid_rows
    shape = (valid_rows, ROW_WIDTH)
    strides = (ROW_WIDTH, 1)
    x_tile = tl.make_block_ptr(
        x_ptr + first * ROW_WIDTH, shape, strides, (0, 0), (padded_rows, ROW_WIDTH), (1, 0),
    )
    y_tile = tl.make_block_ptr(
        y_ptr + first * ROW_WIDTH, shape, strides, (0, 0), (padded_rows, ROW_WIDTH), (1, 0),
    )
    x = tl.load(x_tile, boundary_check=(0,), padding_option="zero").to(tl.float32)
    mean = tl.sum(x * (1.0 / ROW_WIDTH), axis=1)
    tl.store(mean_ptr + first + rows, mean, mask=active)
    centered = x - mean[:, None]
    variance = tl.sum(centered * centered, axis=1) * (1.0 / ROW_WIDTH)
    rstd = _refined_rstd(variance + EPSILON)
    tl.store(rstd_ptr + first + rows, rstd, mask=active)
    y = centered * rstd[:, None] * gamma[None, :] + beta[None, :]
    tl.store(y_tile, y.to(DTYPE), boundary_check=(0,))


@triton.jit
def layer_norm_v4_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EPSILON: tl.constexpr,
    DTYPE: tl.constexpr,
    AFFINE_DTYPE: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
):
    """Normalize complete rows owned by one scheduler task.

    ios: [x, normalized_shape, gamma, beta, y, mean, rstd].
    args: int32 [M, N, TILE_ROWS], from layer_norm_v4.rows.
    DTYPE is the activation dtype; AFFINE_DTYPE is the weight/bias dtype.
    Statistics and arithmetic are FP32. The host validates normalized_shape.
    """
    with al.scope(core_mode="vector"):
        params = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(params + 0)
        N = tl.load(params + 1)
        tile_rows = tl.load(params + 2)

        pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        x_ptr = tl.load(pointers + 0).to(tl.pointer_type(DTYPE))
        gamma_ptr = tl.load(pointers + 2).to(tl.pointer_type(AFFINE_DTYPE))
        beta_ptr = tl.load(pointers + 3).to(tl.pointer_type(AFFINE_DTYPE))
        y_ptr = tl.load(pointers + 4).to(tl.pointer_type(DTYPE))
        mean_ptr = tl.load(pointers + 5).to(tl.pointer_type(tl.float32))
        rstd_ptr = tl.load(pointers + 6).to(tl.pointer_type(tl.float32))

        row_start = tileid.to(tl.int64) * tile_rows
        row_end = tl.minimum(row_start + tile_rows, M)
        if BLOCK_N == 128:
            tl.static_assert(ROW_WIDTH == BLOCK_N)
            cols = tl.arange(0, BLOCK_N)
            gamma = tl.load(gamma_ptr + cols).to(tl.float32)
            beta = tl.load(beta_ptr + cols).to(tl.float32)
            if row_end - row_start == BLOCK_M:
                _normalize_row_batch(
                    x_ptr, y_ptr, mean_ptr, rstd_ptr, gamma, beta, row_start, BLOCK_M,
                    BLOCK_M, ROW_WIDTH, EPSILON, DTYPE,
                )
            else:
                for first in range(row_start, row_end, BLOCK_M):
                    valid = tl.minimum(row_end - first, BLOCK_M).to(tl.int32)
                    _normalize_row_batch(
                        x_ptr, y_ptr, mean_ptr, rstd_ptr, gamma, beta, first, valid,
                        BLOCK_M, ROW_WIDTH, EPSILON, DTYPE,
                    )
        else:
            lanes = tl.arange(0, BLOCK_N)
            coefficient = tl.full((), 1.0 / ROW_WIDTH, tl.float32)

            tl.static_assert(BLOCK_M == 1)
            for row in range(row_start, row_end):
                row_offset = row * N
                mean = tl.full((), 0.0, tl.float32)
                for start in tl.range(0, N, BLOCK_N):
                    cols = start + lanes
                    x = tl.load(
                        x_ptr + row_offset + cols, mask=cols < N, other=0.0
                    ).to(tl.float32)
                    mean += tl.sum(x * coefficient, axis=0)

                squares = tl.full((), 0.0, tl.float32)
                for start in tl.range(0, N, BLOCK_N):
                    cols = start + lanes
                    mask = cols < N
                    x = tl.load(
                        x_ptr + row_offset + cols, mask=mask, other=0.0
                    ).to(tl.float32)
                    centered = tl.where(mask, x - mean, 0.0)
                    squares += tl.sum(centered * centered, axis=0)
                variance = squares * coefficient
                rstd = 1.0 / tl.sqrt(variance + EPSILON)

                tl.store(mean_ptr + row, mean)
                tl.store(rstd_ptr + row, rstd)

                for start in tl.range(0, N, BLOCK_N):
                    cols = start + lanes
                    mask = cols < N
                    x = tl.load(x_ptr + row_offset + cols, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    gamma = tl.load(gamma_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    beta = tl.load(beta_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    y = (x - mean) * rstd * gamma + beta
                    tl.store(y_ptr + row_offset + cols, y.to(DTYPE), mask=mask)
