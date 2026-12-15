# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Registration and codegen for the BF16-input/FP32-output router matmul."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.matmul_f32_bf16 import F32_COMPILER_OPTIONS, matmul_f32_bf16_compute


def codegen_matmul_f32_bf16(task: OpTask) -> str:
    """Specialize the K panels for the NK weight layout."""
    k = int(task.io_tensors[0][0].shape[1])
    return f"""
{matmul_f32_bf16_compute.__name__}(ios, args, tileid, tilecnt,
                        BLOCK_SIZE_M={task.inner_block["BLOCK_SIZE_M"]},
                        BLOCK_SIZE_N={task.inner_block["BLOCK_SIZE_N"]},
                        BLOCK_SIZE_K={task.inner_block["BLOCK_SIZE_K"]}, K={k})
"""


registry.register_op(
    op_type="matmul_f32_bf16",
    compute=matmul_f32_bf16_compute,
    compiler_options=F32_COMPILER_OPTIONS,
    codegen_func=codegen_matmul_f32_bf16,
    wire_op_name="matmul_f32_bf16",
    device_core="aic",
    tiling_spec_key="matmul.f32_bf16.kn",
    io_policy=OpIOPolicy(
        external=True,
        weight_input_indices=frozenset({1}),
    ),
)
