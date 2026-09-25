# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Shared residual/expert add: output = x + shared. Same arithmetic as add;
# ``shared`` is the Persistent operand (whole-tensor tile footprint).

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def shared_for_add_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Row-window BF16 add: ios = [x, shared, y], args = int32 [M, N, TILE_ROWS]."""
    with al.scope(core_mode="vector"):
        x_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.bfloat16)
        )
        shared_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.bfloat16)
        )
        out_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.bfloat16)
        )

        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        TILE_ROWS = tl.load(arg_ptr + 2)

        row_start = tileid * TILE_ROWS
        for row in tl.range(0, TILE_ROWS, BLOCK_M):
            rows = row_start + row + tl.arange(0, BLOCK_M)
            row_mask = (rows < M) & (rows < row_start + TILE_ROWS)
            for col in tl.range(0, N, BLOCK_N):
                cols = col + tl.arange(0, BLOCK_N)
                mask = row_mask[:, None] & (cols[None, :] < N)
                offsets = rows[:, None] * N + cols[None, :]
                x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
                shared = tl.load(shared_ptr + offsets, mask=mask, other=0.0)
                tl.store(out_ptr + offsets, x + shared, mask=mask)
