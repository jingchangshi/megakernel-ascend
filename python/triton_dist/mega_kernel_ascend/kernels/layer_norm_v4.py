# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Three-pass LayerNormV4."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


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
        lanes = tl.arange(0, BLOCK_N)

        for row_base in tl.range(row_start, row_end, BLOCK_M):
            rows = row_base + tl.arange(0, BLOCK_M)
            row_mask = rows < row_end
            row_offsets = rows[:, None] * N
            # First pass: accumulate the mean over all columns of each row.
            sums = tl.zeros((BLOCK_M,), tl.float32)
            for start in tl.range(0, N, BLOCK_N):
                cols = start + lanes
                mask = row_mask[:, None] & (cols[None, :] < N)
                x = tl.load(
                    x_ptr + row_offsets + cols[None, :],
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                sums += tl.sum(x, axis=1)
            mean = sums / N

            # Second pass: variance (avoids E[x*x] - E[x]**2 for)
            squares = tl.zeros((BLOCK_M,), tl.float32)
            for start in tl.range(0, N, BLOCK_N):
                cols = start + lanes
                mask = row_mask[:, None] & (cols[None, :] < N)
                x = tl.load(
                    x_ptr + row_offsets + cols[None, :],
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                centered = tl.where(mask, x - mean[:, None], 0.0)
                squares += tl.sum(centered * centered, axis=1)
            variance = squares / N
            rstd = 1.0 / tl.sqrt(variance + EPSILON)

            tl.store(mean_ptr + rows, mean, mask=row_mask)
            tl.store(rstd_ptr + rows, rstd, mask=row_mask)

            for start in tl.range(0, N, BLOCK_N):
                cols = start + lanes
                col_mask = cols < N
                mask = row_mask[:, None] & col_mask[None, :]
                x = tl.load(
                    x_ptr + row_offsets + cols[None, :],
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                gamma = tl.load(
                    gamma_ptr + cols,
                    mask=col_mask,
                    other=0.0,
                ).to(tl.float32)
                beta = tl.load(
                    beta_ptr + cols,
                    mask=col_mask,
                    other=0.0,
                ).to(tl.float32)
                centered = x - mean[:, None]
                y = centered * rstd[:, None] * gamma[None, :] + beta[None, :]
                tl.store(y_ptr + row_offsets + cols[None, :], y.to(DTYPE), mask=mask)
