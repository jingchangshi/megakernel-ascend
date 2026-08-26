# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named elementwise compute kernels for Blade megakernel (no scheduling).

import triton
import triton.language as tl


@triton.jit
def add_compute(ios, args, tileid, tilecnt, M: tl.constexpr, N: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    x1_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
    x2_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
    out_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))

    row_start = tileid * BLOCK_ROWS
    for i in range(0, BLOCK_ROWS, BLOCK_M):
        row_offs = row_start + i + tl.arange(0, BLOCK_M)
        row_mask = row_offs < M
        for col in range(0, N, BLOCK_N):
            col_offs = col + tl.arange(0, BLOCK_N)
            mask = row_mask[:, None] & (col_offs[None, :] < N)
            offs = row_offs[:, None] * N + col_offs[None, :]
            x1 = tl.load(x1_ptr + offs, mask=mask)
            x2 = tl.load(x2_ptr + offs, mask=mask)
            tl.store(out_ptr + offs, x1 + x2, mask=mask)



@triton.jit
def silu_mul_up_compute(ios, args, tileid, tilecnt):
    """Blade silu*up tile compute. Body placeholder until tiling is wired."""
    _ = tileid + tilecnt


@triton.jit
def add_rms_norm_compute(ios, args, tileid, tilecnt):
    """Blade fused add+rms_norm tile compute. Body placeholder until tiling is wired."""
    _ = tileid + tilecnt
