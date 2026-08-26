# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named elementwise compute kernels for Blade megakernel (no scheduling).
# Constexpr params are filled in by the matching ``codegen_<op>`` in
# ``models_blade/tasks``; keep the two in sync.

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
        # Bound by this tile's own row window as well as by M: BLOCK_M lanes are
        # emitted regardless of BLOCK_ROWS, so without the second term a tile
        # would also rewrite rows owned by the tiles after it.
        row_mask = (row_offs < M) & (row_offs < row_start + BLOCK_ROWS)
        for col in range(0, N, BLOCK_N):
            col_offs = col + tl.arange(0, BLOCK_N)
            mask = row_mask[:, None] & (col_offs[None, :] < N)
            offs = row_offs[:, None] * N + col_offs[None, :]
            x1 = tl.load(x1_ptr + offs, mask=mask)
            x2 = tl.load(x2_ptr + offs, mask=mask)
            tl.store(out_ptr + offs, x1 + x2, mask=mask)



@triton.jit
def silu_mul_up_compute(ios, args, tileid, tilecnt, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr):
    """Blade silu*up tile compute. Body placeholder until tiling is wired."""
    _ = tileid + tilecnt


@triton.jit
def add_rms_norm_compute(ios, args, tileid, tilecnt, RMS_EPS: tl.constexpr, BLOCK_SIZE_N: tl.constexpr):
    """Blade fused add+rms_norm tile compute. Body placeholder until tiling is wired."""
    _ = tileid + tilecnt
