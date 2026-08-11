# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Clean compute functions. No scheduling logic.
# 对标 GPU kernels/elementwise.py 的 xxx_task_compute.

import triton
import triton.language as tl


@triton.jit
def add_compute(ios, args, tileid, tilecnt):
    """Clean add compute. No wait_deps, no notify, no set_cond.

    Called by the megakernel with architect's convention:
        f(ios, args, tileid, tilecnt)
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
