# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Row scatter compute for the Blade megakernel."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def scatter_update_compute(
    ios, args, tileid, tilecnt,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    DATA_DTYPE: tl.constexpr, INDEX_DTYPE: tl.constexpr,
):
    """Write complete update rows to the unique target rows in ``data``."""
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        K = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        TILE_ROWS = tl.load(arg_ptr + 2)

        # IO order: [data, indices, updates, data (in-place output)].
        data_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(DATA_DTYPE))
        indices_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(INDEX_DTYPE))
        updates_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(DATA_DTYPE))
        update_zero = tl.full((), 0, DATA_DTYPE)

        row_start = tileid * TILE_ROWS
        row_end = tl.minimum(row_start + TILE_ROWS, K)
        if BLOCK_M == 1:
            for row in tl.range(row_start, row_end):
                target = tl.load(indices_ptr + row)
                if N == 1:
                    value = tl.load(updates_ptr + row)
                    tl.store(data_ptr + target, value)
                else:
                    for col in tl.range(0, N, BLOCK_N):
                        cols = col + tl.arange(0, BLOCK_N)
                        values = tl.load(updates_ptr + row * N + cols,
                                         mask=cols < N, other=update_zero)
                        tl.store(data_ptr + target * N + cols, values, mask=cols < N)
        else:
            for row_base in tl.range(row_start, row_end, BLOCK_M):
                rows = row_base + tl.arange(0, BLOCK_M)
                row_mask = rows < row_end
                target_rows = tl.load(indices_ptr + rows, mask=row_mask, other=0)
                for col in tl.range(0, N, BLOCK_N):
                    cols = col + tl.arange(0, BLOCK_N)
                    mask = row_mask[:, None] & (cols[None, :] < N)
                    values = tl.load(updates_ptr + rows[:, None] * N + cols[None, :],
                                     mask=mask, other=update_zero)
                    tl.store(data_ptr + target_rows[:, None] * N + cols[None, :],
                             values, mask=mask)
