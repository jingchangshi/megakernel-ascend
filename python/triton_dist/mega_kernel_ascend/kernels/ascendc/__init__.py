# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# The ``ascendc`` namespace: bindings for AscendC device functions linked
# into the megakernel bitcode (megakernel_op.*.bc).
#
#   ascendc.call(symbol, args)      generic extern entry (any bitcode symbol)
#   ascendc.add / ascendc.add_rms_norm    per-op sugar
#   ascendc_add_compute / ...       @triton.jit task wrappers for codegen
#
# Exposed into megakernel source via ``from ...kernels import *``
# (kernels/__init__.py lists "ascendc" in __all__).
from .device import add, add_rms_norm, call
from .ops import ascendc_add_compute, ascendc_add_rms_norm_compute

__all__ = [
    "add",
    "add_rms_norm",
    "call",
    "ascendc_add_compute",
    "ascendc_add_rms_norm_compute",
]
