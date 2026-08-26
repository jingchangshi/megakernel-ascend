# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Per-op blade codegen. Importing this package registers every op, exactly like
# ``mega_triton_kernel/__init__.py`` does with ``from . import tasks``.
from .linear import (codegen_linear, codegen_matmul, codegen_matmul_lmhead, codegen_mlp_fc1, codegen_mlp_fc2,
                     codegen_o_proj, codegen_qkv_proj)
from .activation import codegen_silu_mul_up_fc1
from .norm import codegen_add_rms_norm
from .elementwise import codegen_add

__all__ = [
    "codegen_linear",
    "codegen_matmul",
    "codegen_matmul_lmhead",
    "codegen_mlp_fc1",
    "codegen_mlp_fc2",
    "codegen_o_proj",
    "codegen_qkv_proj",
    "codegen_silu_mul_up_fc1",
    "codegen_add_rms_norm",
    "codegen_add",
]
