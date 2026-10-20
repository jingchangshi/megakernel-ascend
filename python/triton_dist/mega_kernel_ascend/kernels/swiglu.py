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
def swiglu_compute(
    ios,
    args,
    tileid,
    tilecnt,
    DTYPE: tl.constexpr,
    HAS_GROUPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    with al.scope(core_mode="vector"):
        p = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M, N = tl.load(p), tl.load(p + 1)
        x, y = _swiglu_ptr(ios, 0, DTYPE), _swiglu_ptr(ios, 1 + HAS_GROUPS, DTYPE)
        chunks = tl.cdiv(N, BLOCK_N)
        for tile in range(tileid.to(tl.int64), M.to(tl.int64) * chunks, tilecnt):
            row = tile // chunks
            cols = (tile % chunks) * BLOCK_N + tl.arange(0, BLOCK_N)
            mask = cols < N
            gate = tl.load(x + row * 2 * N + cols, mask, other=0.0).to(tl.float32)
            up = tl.load(x + row * 2 * N + N + cols, mask, other=0.0).to(tl.float32)
            value = gate * tl.sigmoid(gate) * up
            tl.store(y + row * N + cols, value.to(DTYPE), mask)
