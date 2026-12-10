# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Dense SwiGLU; the supplied AscendC path does not consume group_list."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def _swiglu_ptr(ios, slot: tl.constexpr, dtype: tl.constexpr):
    return tl.load((ios.to(tl.uint64) + slot * 8).to(tl.pointer_type(tl.int64))).to(
        tl.pointer_type(dtype)
    )


@triton.jit
def _swiglu_vector(x, y, width: tl.constexpr, length: tl.constexpr, block: tl.constexpr):
    lanes = tl.arange(0, block)
    if block == length:
        gate = tl.load(x + lanes).to(tl.float32)
        up = tl.load(x + width + lanes).to(tl.float32)
    else:
        gate = tl.load(x + lanes, lanes < length, other=0.0).to(tl.float32)
        up = tl.load(x + width + lanes, lanes < length, other=0.0).to(tl.float32)
    result = (gate / (1.0 + tl.exp(-gate))) * up
    if block == length:
        tl.store(y + lanes, result)
    else:
        tl.store(y + lanes, result, lanes < length)


@triton.jit
def _swiglu_native_span(x, y, width: tl.constexpr, length: tl.constexpr, vector: tl.constexpr):
    for chunk in tl.static_range(length // vector):
        offset = chunk * vector
        _swiglu_vector(x + offset, y + offset, width, vector, vector)
    tail: tl.constexpr = length % vector
    if tail:
        _swiglu_vector(x + (length - tail), y + (length - tail), width,
                       tail, triton.next_power_of_2(tail))


@triton.jit
def _swiglu_native_row(x, y, row, width: tl.constexpr, span: tl.constexpr, vector: tl.constexpr):
    x = x + row * (2 * width)
    y = y + row * width
    for chunk in tl.range(0, width // span):
        offset = chunk * span
        _swiglu_native_span(x + offset, y + offset, width, span, vector)
    tail: tl.constexpr = width % span
    if tail:
        # The native wide-row kernel moves its last tile back to the row end.
        # SwiGLU is pointwise: its overlap is already correct in y.
        offset = width - tail
        _swiglu_native_span(x + offset, y + offset, width, tail, vector)


@triton.jit
def swiglu_compute(
    ios, args, tileid, tilecnt, DTYPE: tl.constexpr, HAS_GROUPS: tl.constexpr,
    WIDTH: tl.constexpr, SPAN: tl.constexpr, VECTOR: tl.constexpr, SINGLE_ROW: tl.constexpr,
):
    """Compute the contiguous row window owned by the vendor's 2D tiler."""
    with al.scope(core_mode="vector"):
        x = _swiglu_ptr(ios, 0, DTYPE)
        y = _swiglu_ptr(ios, 1 + HAS_GROUPS, DTYPE)
        if SINGLE_ROW:
            _swiglu_native_row(x, y, tileid.to(tl.int64), WIDTH, SPAN, VECTOR)
        else:
            # SwiGluForwardTilingData starts with rowLen, colLen, rowLenPerTile.
            p = args.to(tl.uint64).to(tl.pointer_type(tl.uint32))
            rows = tl.load(p + 2).to(tl.int64)
            begin = tileid.to(tl.int64) * rows
            stop = tl.minimum(begin + rows, tl.load(p).to(tl.int64))
            for row in tl.range(begin, stop):
                _swiglu_native_row(x, y, row, WIDTH, SPAN, VECTOR)
