# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named scalar-equality compute kernel for Blade megakernel (no scheduling).
# Runtime values are loaded from ``args`` packed by the ``equal.1d`` tiling
# spec: args[0]=scalar (int32), args[1]=numElement, args[2]=blockSize. Only
# BLOCK_N stays compile-time, filled in by ``codegen_equal_scalar_1d`` in
# ``models_blade/tasks``; keep the two in sync.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def equal_scalar_1d_compute(ios, args, tileid, tilecnt,
                            BLOCK_N: tl.constexpr):
    """Scalar equality (aclnnGeScalar "==" branch) over one contiguous
    BLOCK_SIZE-element block: tile i owns
    [i*BLOCK_SIZE, min((i+1)*BLOCK_SIZE, N))."""
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        SCALAR = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        BLOCK_SIZE = tl.load(arg_ptr + 2)
        x_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.int32))
        # Output is an INT8 0/1 mask tensor: one byte per element.
        y_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.int8))

        start = tileid * BLOCK_SIZE
        for col in tl.range(0, BLOCK_SIZE, BLOCK_N):
            cols = start + col + tl.arange(0, BLOCK_N)
            # The final BLOCK_N vector of a non-multiple BLOCK_SIZE must not
            # spill into the neighbouring tile: bound it by the tile end too.
            mask = (tileid < tilecnt) & (cols < N) & (cols < start + BLOCK_SIZE)
            x = tl.load(x_ptr + cols, mask=mask, other=0)
            # int1 -> int8 direct cast lowers to an unsupported op on the AIV
            # backend (device error 507899 at the next op); route through an
            # int32 tl.where first, then truncate to the int8 0/1 byte.
            flag = tl.where(x == SCALAR, 1, 0).to(tl.int8)
            tl.store(y_ptr + cols, flag, mask=mask)
