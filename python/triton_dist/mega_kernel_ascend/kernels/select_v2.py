# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def select_v2_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    COPY_DTYPE: tl.constexpr,
):
    """Row select: ios = [cond, true_val, false_val, y].

    args = int32 [M, N, TILE_ROWS]. Nonzero cond[row] selects true_val.
    Copy integer storage words to preserve BF16 bits and INT32 values.
    """
    with al.scope(core_mode="vector"):
        params = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(params + 0)
        N = tl.load(params + 1)
        tile_rows = tl.load(params + 2)

        pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        cond_ptr = tl.load(pointers + 0).to(tl.pointer_type(tl.uint8))
        true_addr = tl.load(pointers + 1)
        false_addr = tl.load(pointers + 2)
        y_ptr = tl.load(pointers + 3).to(tl.pointer_type(COPY_DTYPE))

        row_start = tileid.to(tl.int64) * tile_rows
        row_end = tl.minimum(row_start + tile_rows, M)
        lanes = tl.arange(0, BLOCK_N)
        for row in tl.range(row_start, row_end, BLOCK_M):
            cond = tl.load(cond_ptr + row)
            source_ptr = tl.where(cond != 0, true_addr, false_addr).to(
                tl.pointer_type(COPY_DTYPE)
            )
            for start in tl.range(0, N, BLOCK_N):
                cols = start + lanes
                offsets = row * N + cols
                values = tl.load(source_ptr + offsets, mask=cols < N)
                tl.store(y_ptr + offsets, values, mask=cols < N)
