# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Registration and codegen for the BF16-input/FP32-output router matmul."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.matmul_f32_bf16 import matmul_f32_bf16_compute


def codegen_matmul_f32_bf16(task: OpTask) -> str:
    """Emit the Cube compute call with only InnerBlock values constexpr."""
    return f"""
matmul_f32_bf16_compute(ios, args, tileid, tilecnt,
                        BLOCK_SIZE_M={task.inner_block["BLOCK_SIZE_M"]},
                        BLOCK_SIZE_N={task.inner_block["BLOCK_SIZE_N"]},
                        BLOCK_SIZE_K={task.inner_block["BLOCK_SIZE_K"]})
"""


registry.register_op(
    op_type="matmul_f32_bf16",
    compute=matmul_f32_bf16_compute,
    codegen_func=codegen_matmul_f32_bf16,
    wire_op_name="matmul_f32_bf16",
    device_core="aic",
    tiling_spec_key="matmul.f32_bf16.kn",
    io_policy=OpIOPolicy(
        external=True,
        weight_input_indices=frozenset({1}),
    ),
)
