# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade compute kernels re-exported for megakernel template
# ``from triton_dist.mega_kernel_ascend.kernels import *``.

from .elementwise import add_compute, silu_mul_up_compute
from .matmul import linear_compute, matmul_compute, matmul_lmhead_compute
from .norm import add_rms_norm_compute

__all__ = [
    "add_compute",
    "add_rms_norm_compute",
    "linear_compute",
    "matmul_compute",
    "matmul_lmhead_compute",
    "silu_mul_up_compute",
]
