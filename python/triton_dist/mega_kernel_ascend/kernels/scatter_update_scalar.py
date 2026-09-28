# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Runtime args are packed by the matching Blade tiling spec as
# args[0]=index, args[1]=M, args[2]=N, args[3]=TILE_ROWS. BLOCK_M, BLOCK_N,
# and DTYPE are compile-time values emitted by the task codegen.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def scatter_update_scalar_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """Copy ``data`` to ``y`` and replace one complete row from ``updates``."""
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        index = tl.load(arg_ptr + 0)
        m = tl.load(arg_ptr + 1)
        n = tl.load(arg_ptr + 2)
        tile_rows = tl.load(arg_ptr + 3)

        # Match the source operator's Python-style negative row indexing.
        index = tl.where(index < 0, index + m, index)

        io_ptr = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        data_ptr = tl.load(io_ptr + 0).to(tl.pointer_type(DTYPE))
        updates_ptr = tl.load(io_ptr + 1).to(tl.pointer_type(DTYPE))
        output_ptr = tl.load(io_ptr + 2).to(tl.pointer_type(DTYPE))

        row_start = tileid * tile_rows
        for row_offset in tl.range(0, tile_rows, BLOCK_M):
            rows = row_start + row_offset + tl.arange(0, BLOCK_M)
            row_mask = (
                (tileid < tilecnt)
                & (rows < m)
                & (rows < row_start + tile_rows)
            )
            update_in_block = (
                (index >= row_start + row_offset)
                & (index < row_start + row_offset + BLOCK_M)
                & (index < m)
            )

            for col_offset in tl.range(0, n, BLOCK_N):
                cols = col_offset + tl.arange(0, BLOCK_N)
                col_mask = cols < n
                mask = row_mask[:, None] & col_mask[None, :]
                offsets = rows[:, None] * n + cols[None, :]
                data = tl.load(data_ptr + offsets, mask=mask, other=0)

                # Only the block containing the selected row needs updates.
                update_mask = (
                    (tileid < tilecnt) & update_in_block & col_mask
                )
                updates = tl.load(
                    updates_ptr + cols, mask=update_mask, other=0
                )
                values = tl.where(
                    rows[:, None] == index, updates[None, :], data
                )
                tl.store(output_ptr + offsets, values, mask=mask)

