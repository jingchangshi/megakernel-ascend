# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade compute kernels re-exported for megakernel template
# ``from triton_dist.mega_kernel_ascend.kernels import *``.

from .elementwise import add_compute, silu_mul_up_compute
from .equal import equal_scalar_1D_compute
from .select_v2 import select_v2_compute
from .matmul import linear_compute, matmul_compute, matmul_lmhead_compute
from .norm import add_rms_norm_compute
from .layer_norm_v4 import layer_norm_v4_compute
from .swiglu_group_quant import swiglu_group_quant_compute

__all__ = [
    "add_compute",
    "select_v2_compute",
    "add_rms_norm_compute",
    "layer_norm_v4_compute",
    "equal_scalar_1D_compute",
    "linear_compute",
    "matmul_compute",
    "matmul_lmhead_compute",
    "silu_mul_up_compute",
    "swiglu_group_quant_compute",
]
