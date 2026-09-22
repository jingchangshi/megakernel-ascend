# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def gather_v2_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    COPY_DTYPE: tl.constexpr,
    INDEX_DTYPE: tl.constexpr,
):
    """
    ios = [weight, indices, y]; args = int32 [M, N, TILE_ROWS].

    A very standard gather op.
    """
    with al.scope(core_mode="vector"):
        params = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(params + 0)
        N = tl.load(params + 1)
        tile_rows = tl.load(params + 2)

        pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        weight_ptr = tl.load(pointers + 0).to(tl.pointer_type(COPY_DTYPE))
        index_ptr = tl.load(pointers + 1).to(tl.pointer_type(INDEX_DTYPE))
        y_ptr = tl.load(pointers + 2).to(tl.pointer_type(COPY_DTYPE))

        row_start = tileid.to(tl.int64) * tile_rows
        row_end = tl.minimum(row_start + tile_rows, M)
        lanes = tl.arange(0, BLOCK_N)
        for row in tl.range(row_start, row_end, BLOCK_M):
            index = tl.load(index_ptr + row).to(tl.int64)
            for start in tl.range(0, N, BLOCK_N):
                cols = start + lanes
                values = tl.load(
                    weight_ptr + index * N + cols,
                    mask=cols < N,
                )
                tl.store(
                    y_ptr + row * N + cols,
                    values,
                    mask=cols < N,
                )
