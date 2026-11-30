# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for FP8 x packed FP4 grouped matmul."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.grouped_matmul_w4a8 import grouped_matmul_w4a8_compute


def codegen_grouped_matmul_w4a8(task: OpTask) -> str:
    full_scale_pairs = task.io_tensors[0][0].shape[-1] % 64 == 0
    return (
        "\ngrouped_matmul_w4a8_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_SIZE_M={task.inner_block['BLOCK_SIZE_M']}, "
        f"BLOCK_SIZE_N={task.inner_block['BLOCK_SIZE_N']}, "
        f"BLOCK_SIZE_K={task.inner_block['BLOCK_SIZE_K']}, FULL_SCALE_PAIRS={full_scale_pairs})\n"
    )


registry.register_op(
    op_type="grouped_matmul_w4a8",
    compute=grouped_matmul_w4a8_compute,
    codegen_func=codegen_grouped_matmul_w4a8,
    wire_op_name="tiled_grouped_matmul_down_w4a8",
    device_core="mix",
    tiling_spec_key="grouped_matmul_w4a8.workers",
    io_policy=OpIOPolicy(external=True, weight_input_indices=frozenset({1, 4})),
)
