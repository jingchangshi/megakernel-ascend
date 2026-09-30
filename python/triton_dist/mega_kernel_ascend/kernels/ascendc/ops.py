# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# @triton.jit task wrappers: bind the blade megakernel task locals
# (ios, args, tileid, tilecnt) to the AscendC device entries via the
# ``ascendc`` namespace. ios holds the tensor GM addresses (x1/x2/y at
# offsets 0/8/16 -- the layout add_impl reads); args holds the packed
# tiling struct (AddOpTilingData) produced by the ascendc_add.rows plugin.
#
# The flat names are load-bearing: the task codegen emits them verbatim and
# the registry's name check requires the codegen to call them by __name__.
# They deliberately keep the ascendc_ prefix -- a bare add_compute would
# collide with the triton-route add_compute in kernels/elementwise.py.
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from .device import add, add_rms_norm


@triton.jit
def ascendc_add_compute(ios, args, tileid, tilecnt):
    """Dispatch one row window to the AscendC add_impl entry (bitcode)."""
    with al.scope(core_mode="vector"):
        add(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_add_rms_norm_compute(ios, args, tileid, tilecnt):
    """Dispatch one row window to the AscendC add_rms_norm_impl entry.
    """
    with al.scope(core_mode="vector"):
        add_rms_norm(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)
