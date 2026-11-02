# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def index_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DTYPE: tl.constexpr,
    INDEX_DTYPE: tl.constexpr,
    ADD_ONE: tl.constexpr,
    SUPPORT_NEGATIVE: tl.constexpr,
):
    """
    ios = [x, indices, y(, y_before)]; args = int32 [M, N, TILE_ROWS, D].

    y[m, :] = x[indices[m], :] for x[D, N]. On an integer dual-output path (ADD_ONE),
    y_before receives that row and y receives it plus one, as in the Ascend C
    kernel. A negative index wraps by D when SUPPORT_NEGATIVE is set; an index
    still outside [0, D) leaves its output rows unwritten.
    """
    # Each iteration loads one scalar index and copies exactly one row.
    # TILE_ROWS may span multiple rows, but the compiled row step must be 1.
    tl.static_assert(BLOCK_M == 1, "index_compute only supports BLOCK_M=1")
    with al.scope(core_mode="vector"):
        params = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(params + 0)
        N = tl.load(params + 1)
        tile_rows = tl.load(params + 2)
        D = tl.load(params + 3)

        pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        x_ptr = tl.load(pointers + 0).to(tl.pointer_type(DTYPE))
        index_ptr = tl.load(pointers + 1).to(tl.pointer_type(INDEX_DTYPE))
        y_ptr = tl.load(pointers + 2).to(tl.pointer_type(DTYPE))
        if ADD_ONE:
            before_ptr = tl.load(pointers + 3).to(tl.pointer_type(DTYPE))

        row_start = tileid.to(tl.int64) * tile_rows
        row_end = tl.minimum(row_start + tile_rows, M)
        lanes = tl.arange(0, BLOCK_N)
        for row in tl.range(row_start, row_end, BLOCK_M):
            index = tl.load(index_ptr + row).to(tl.int64)
            if SUPPORT_NEGATIVE:
                index = tl.where(index < 0, index + D, index)
            # The C++ kernel skips an out-of-range row instead of raising.
            in_range = (index >= 0) & (index < D)
            for start in tl.range(0, N, BLOCK_N):
                cols = start + lanes
                mask = (cols < N) & in_range
                values = tl.load(x_ptr + index * N + cols, mask=mask)
                if ADD_ONE:
                    tl.store(before_ptr + row * N + cols, values, mask=mask)
                    tl.store(y_ptr + row * N + cols, values + 1, mask=mask)
                else:
                    tl.store(y_ptr + row * N + cols, values, mask=mask)
