# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for FP8 x packed FP4 grouped matmul."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.grouped_matmul_w4a8 import grouped_matmul_w4a8_compute


def codegen_grouped_matmul_w4a8(task: OpTask) -> str:
    inputs, outputs = task.io_tensors
    tile = task.inner_block
    n, k = outputs[0].shape[-1], inputs[0].shape[-1]
    # Layout strides and MX MMAD tail extents are compile-time quantities.
    return (
        "\ngrouped_matmul_w4a8_compute(ios, args, tileid, tilecnt, "
        f"BM={tile['BLOCK_SIZE_M']}, BN={tile['BLOCK_SIZE_N']}, BK={tile['BLOCK_SIZE_K']}, "
        f"L0_K={tile['L0_K']}, N={n}, K={k})\n"
    )


registry.register_op(
    op_type="grouped_matmul_w4a8",
    compute=grouped_matmul_w4a8_compute,
    codegen_func=codegen_grouped_matmul_w4a8,
    wire_op_name="tiled_grouped_matmul_down_w4a8",
    device_core="mix",
    compiler_options={"disable_hivm_auto_inject_sync": True},
    tiling_spec_key="grouped_matmul_w4a8.workers",
    io_policy=OpIOPolicy(external=True, weight_input_indices=frozenset({1, 4})),
)
