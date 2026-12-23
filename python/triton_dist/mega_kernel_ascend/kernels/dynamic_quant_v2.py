# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Shared FP8 row math and the Blade execution entry for DynamicQuantV2."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton.language.extra.tla as tla


FP8_MAX = tl.constexpr(448.0)  # E4M3FN maximum finite value.
FP8_MIN = tl.constexpr(-448.0)  # E4M3FN minimum finite value.
SYMMETRIC_SCALE_DIVISOR = tl.constexpr(448.0)  # Maximum magnitude.
ASYMMETRIC_SCALE_DIVISOR = tl.constexpr(896.0)  # FP8_MAX - FP8_MIN.


@triton.jit
def _dynamic_quant_v2_divide(numerator, denominator):
    """Refine Ascend's FP32 division for the finite row-quantization path.

    The installed backend lowers tl.div_rn to ordinary arith.divf. A one-ULP
    quotient error can cross an FP8 midpoint after the asymmetric offset is
    added. Explicit FMA retains the residual lost by separate mul/sub ops.
    This is a row-kernel correction, not a general IEEE division replacement.
    """
    quotient = tl.div_rn(numerator, denominator)
    # Measure what the initial division missed, then add a small correction.
    residual = tl.fma(-quotient, denominator, numerator)
    correction = tl.div_rn(residual, denominator)
    refined = quotient + correction
    # Preserve signed zero and do not turn an exceptional quotient into NaN
    # solely through the residual calculation.
    refined = tl.where(numerator == 0.0, quotient, refined)
    return tl.where(tl.abs(quotient) < float("inf"), refined, quotient)


@triton.jit
def _dynamic_quant_v2_fp8_row(
    x_ptr, y_ptr, scale_ptr, offset_ptr, row, N,
    BLOCK_N: tl.constexpr, IS_SYMMETRICAL: tl.constexpr,
):
    """Quantize one BF16 row into FP8, with one FP32 scale and offset per row.

    x/y use contiguous [M, N] storage; scale/offset use [M] storage. The first
    pass calculates the row statistics; the second converts and stores values.
    """
    cols = tl.arange(0, BLOCK_N)
    # Use 64-bit addressing so row * N does not overflow a 32-bit index.
    base = row.to(tl.int64) * N
    row_max = tl.full((), -float("inf"), tl.float32)
    row_min = tl.full((), float("inf"), tl.float32)
    absmax = tl.full((), 0.0, tl.float32)
    # First pass: scan this row in column chunks to calculate its largest
    # absolute value (symmetric mode) or minimum and maximum (asymmetric mode).
    for start in tl.range(0, N, BLOCK_N):
        col = start + cols
        values = tl.load(x_ptr + base + col, col < N, other=0).to(tl.float32)
        if IS_SYMMETRICAL:
            absmax = tl.maximum(absmax, tl.max(tl.abs(values), 0))
        else:
            # Ignore columns beyond N: zero padding could otherwise change
            # the minimum of a positive row or the maximum of a negative row.
            row_max = tl.maximum(row_max, tl.max(tl.where(col < N, values, -float("inf")), 0))
            row_min = tl.minimum(row_min, tl.min(tl.where(col < N, values, float("inf")), 0))
    if IS_SYMMETRICAL:
        # Keep zero centered and fit the largest magnitude within +/-448.
        # Report the mathematical scale, including zero for all-zero rows.
        # Only the internal divisor uses a fallback to avoid 0/0.
        scale = absmax * (1.0 / SYMMETRIC_SCALE_DIVISOR)
        quant_scale = tl.where(absmax == 0, 1.0, scale)
        offset = tl.full((), 0.0, tl.float32)
    else:
        # Map the row's endpoints to -448 and +448, a span of 896.
        # A constant row has no range, so it uses scale=1.
        constant = row_max == row_min
        scale = tl.where(constant, 1.0, (row_max - row_min) * (1.0 / ASYMMETRIC_SCALE_DIVISOR))
        offset = FP8_MAX - _dynamic_quant_v2_divide(row_max, scale)
        quant_scale = scale
    tl.store(scale_ptr + row, scale)
    tl.store(offset_ptr + row, offset)
    # Second pass: revisit the same column chunks, apply the row's scale and
    # offset, and store FP8 values. Re-reading avoids keeping a whole row live.
    for start in tl.range(0, N, BLOCK_N):
        col = start + cols
        values = tl.load(x_ptr + base + col, col < N, other=0).to(tl.float32)
        quantized = _dynamic_quant_v2_divide(values, quant_scale)
        if not IS_SYMMETRICAL:
            # Set constant rows to 448 explicitly: division plus offset can
            # lose this result through cancellation for large input values.
            quantized = tl.where(constant, FP8_MAX, quantized + offset)
        quantized = tl.minimum(tl.maximum(quantized, FP8_MIN), FP8_MAX)
        # Round directly to FP8 (ties to even), without integer rounding.
        # The mask prevents the final partial chunk from writing past the row.
        tl.store(y_ptr + base + col, quantized.to(tl.float8e4nv, fp_downcast_rounding="rtne"), col < N)


@tla.jit
def dynamic_quant_v2_indexer_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BASE_ROWS: tl.constexpr,
    EXTRA_ROWS: tl.constexpr,
):
    """Quantize complete asymmetric 128-wide rows in one GM pass."""
    # Keep both halves of each 128-wide row in registers through quantization.
    capacity: tl.constexpr = min(160, BASE_ROWS + (1 if EXTRA_ROWS else 0))
    with tla.scope.vector():
        table = ios.to(tl.pointer_type(tl.int64))
        x = tla.load_scalar(tla.view(table, (1,)), bypass_dcache=False).to(tl.pointer_type(tl.bfloat16))
        y = tla.load_scalar(tla.view(table + 1, (1,)), bypass_dcache=False).to(tl.pointer_type(tl.float8e4nv))
        scales = tla.load_scalar(tla.view(table + 2, (1,)), bypass_dcache=False).to(tl.pointer_type(tl.float32))
        offsets = tla.load_scalar(tla.view(table + 3, (1,)), bypass_dcache=False).to(tl.pointer_type(tl.float32))
        tile = tileid.to(tl.int32)
        start = tile * BASE_ROWS + tl.minimum(tile, EXTRA_ROWS)
        count = BASE_ROWS + (tile < EXTRA_ROWS).to(tl.int32) if EXTRA_ROWS else BASE_ROWS
        source = tla.alloc((capacity * 128,), tl.bfloat16)
        result = tla.alloc((capacity * 128,), tl.float8e4nv)
        scale_buf = tla.alloc((capacity,), tl.float32)
        offset_buf = tla.alloc((capacity,), tl.float32)
        for chunk in range(0, count, capacity):
            row = start + chunk
            live = tl.minimum(count - chunk, capacity)
            pos = row.to(tl.int64) * 128
            tla.load_gm_to_ub(tla.view(x + pos, (live * 128,)),
                              tla.subview(source, (0,), (live * 128,)))
            with tla.scope.simd():
                first = tla.simd.pset(32, tla.simd.PAT.VL1)
                one = tla.simd.vdup(1.0, tl.float32)
                limit = tla.simd.vdup(448.0, tl.float32)
                for i in tla.range(live):
                    col = i * 128
                    a = tla.simd.vcvt(tla.simd.vlds(source[col], dist="UNPK_B16"), tl.float32)
                    b = tla.simd.vcvt(tla.simd.vlds(source[col + 64], dist="UNPK_B16"), tl.float32)
                    hi = tla.simd.vcmax(tla.simd.vmax(a, b))
                    lo = tla.simd.vcmin(tla.simd.vmin(a, b))
                    span = tla.simd.vsub(hi, lo)
                    constant = tla.simd.vcmps(span, 0.0, op=tla.simd.CMP.EQ)
                    scale = tla.simd.vsel(constant, one, tla.simd.vmuls(span, 1.0 / 896.0))
                    # Offset cancellation can move values across FP8 midpoints.
                    ratio = tla.simd.vdiv(hi, scale, mask=first, precision=tla.simd.PRECISION.EXACT)
                    offset = tla.simd.vsub(limit, ratio)
                    index = tla.simd.vbitcast(tla.simd.vdup(i, tl.int32), "uint32")
                    tla.simd.vscatter(scale, scale_buf, index, mask=first)
                    tla.simd.vscatter(offset, offset_buf, index, mask=first)
                    s = tla.simd.vdupv(scale)
                    z = tla.simd.vdupv(offset)
                    flat = tla.simd.vcmps(tla.simd.vdupv(span), 0.0, op=tla.simd.CMP.EQ)
                    qa = tla.simd.vadd(tla.simd.vdiv(a, s, precision=tla.simd.PRECISION.EXACT), z)
                    qb = tla.simd.vadd(tla.simd.vdiv(b, s, precision=tla.simd.PRECISION.EXACT), z)
                    fa = tla.simd.vcvt(tla.simd.vsel(flat, limit, qa), tl.float8e4nv,
                                       round=tla.simd.ROUND.R, sat=True)
                    fb = tla.simd.vcvt(tla.simd.vsel(flat, limit, qb), tl.float8e4nv,
                                       round=tla.simd.ROUND.R, sat=True)
                    tla.simd.vsts(result[col], fa, dist="PK4_B32")
                    tla.simd.vsts(result[col + 64], fb, dist="PK4_B32")
            tla.store_ub_to_gm(tla.subview(result, (0,), (live * 128,)), tla.view(y + pos, (live * 128,)))
            tla.store_ub_to_gm(tla.subview(scale_buf, (0,), (live,)), tla.view(scales + row, (live,)))
            tla.store_ub_to_gm(tla.subview(offset_buf, (0,), (live,)), tla.view(offsets + row, (live,)))


@triton.jit
def dynamic_quant_v2_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_SYMMETRICAL: tl.constexpr,
):
    """Quantize the rows assigned to one Blade tile into FP8.

    ``ios`` is fixed as ``[x, y, scale, offset]`` and ``args`` contains
    ``[M, N, TILE_ROWS]``. The standalone and Blade paths share the same FP8
    row helper, while Blade supplies the scheduler's row window.
    """
    with al.scope(core_mode="vector"):
        params = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        m = tl.load(params + 0)
        n = tl.load(params + 1)
        tile_rows = tl.load(params + 2)

        pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        x_ptr = tl.load(pointers + 0).to(tl.pointer_type(tl.bfloat16))
        y_ptr = tl.load(pointers + 1).to(tl.pointer_type(tl.float8e4nv))
        scale_ptr = tl.load(pointers + 2).to(tl.pointer_type(tl.float32))
        offset_ptr = tl.load(pointers + 3).to(tl.pointer_type(tl.float32))

        row_start = tileid.to(tl.int64) * tile_rows
        row_end = tl.minimum(row_start + tile_rows, m)
        # Process each BLOCK_M-sized row group assigned to this tile.
        for row in tl.range(row_start, row_end, BLOCK_M):
            _dynamic_quant_v2_fp8_row(
                x_ptr, y_ptr, scale_ptr, offset_ptr,
                row, n, BLOCK_N, IS_SYMMETRICAL,
            )
