# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
import triton
import triton.language as tl
from .ascendc.device import fusion_wait as _fusion_wait, fusion_notify as _fusion_notify


@triton.jit
def fusion_wait(sync, inner):
    _fusion_wait(sync.to(tl.uint64), inner.to(tl.int32))


@triton.jit
def fusion_notify(sync, inner):
    _fusion_notify(sync.to(tl.uint64), inner.to(tl.int32))


@triton.jit
def fusion_fence():
    # Inline phases use the same compiler-visible drain as ordinary TD tasks.
    tl.debug_barrier()
