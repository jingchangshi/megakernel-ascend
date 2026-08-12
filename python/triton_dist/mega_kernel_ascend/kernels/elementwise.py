# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named elementwise compute kernels for Blade megakernel (no scheduling).

import triton
import triton.language as tl


@triton.jit
def add_compute(ios, args, tileid, tilecnt):
    """Clean add compute. No wait_deps, no notify, no set_cond.

    Call site is generated from this function's own signature (any subset of
    megakernel locals such as ios/args/tileid/tilecnt/op_id/...).
    ios: pointer to IO tensor pointer array (x1, x2, out)
    args: pointer to tiling data (n_elements)
    """
    BLOCK = 256
    x1_ptr = tl.load(ios.to(tl.pointer_type(tl.int64)) + 0).to(tl.pointer_type(tl.bfloat16))
    x2_ptr = tl.load(ios.to(tl.pointer_type(tl.int64)) + 1).to(tl.pointer_type(tl.bfloat16))
    out_ptr = tl.load(ios.to(tl.pointer_type(tl.int64)) + 2).to(tl.pointer_type(tl.bfloat16))
    n_elements = tl.load(args.to(tl.pointer_type(tl.int32)))
    offs = tileid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    tl.store(out_ptr + offs, tl.load(x1_ptr + offs, mask=mask) + tl.load(x2_ptr + offs, mask=mask), mask=mask)
