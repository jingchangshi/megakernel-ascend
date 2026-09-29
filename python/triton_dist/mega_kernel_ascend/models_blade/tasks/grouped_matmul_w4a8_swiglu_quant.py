# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for fused MX W4A8 grouped matmul and SwiGLU quant."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.grouped_matmul_w4a8_swiglu_quant import (
    grouped_matmul_w4a8_swiglu_quant_compute,
)


def codegen_grouped_matmul_w4a8_swiglu_quant(task: OpTask) -> str:
    """Compile inner blocks while keeping grouped geometry in runtime args."""
    return (
        "\ngrouped_matmul_w4a8_swiglu_quant_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_SIZE_M={task.inner_block['BLOCK_SIZE_M']}, "
        f"BLOCK_SIZE_N={task.inner_block['BLOCK_SIZE_N']}, "
        f"BLOCK_SIZE_K={task.inner_block['BLOCK_SIZE_K']})\n"
    )


registry.register_op(
    op_type="grouped_matmul_w4a8_swiglu_quant",
    compute=grouped_matmul_w4a8_swiglu_quant_compute,
    codegen_func=codegen_grouped_matmul_w4a8_swiglu_quant,
    wire_op_name="tiled_grouped_matmul_w4a8_swiglu_quant",
    tiling_spec_key="grouped_matmul_w4a8_swiglu_quant.workers",
    io_policy=OpIOPolicy(external=True, weight_input_indices=frozenset({1, 4})),
)
