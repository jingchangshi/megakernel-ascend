# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for A8W4 MX batchmatmul."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.batchmatmul import batchmatmul_compute


def codegen_batchmatmul(task: OpTask) -> str:
    return f"""
batchmatmul_compute(
    ios, args, tileid, tilecnt,
    BLOCK_SIZE_M={task.inner_block["BLOCK_SIZE_M"]},
    BLOCK_SIZE_N={task.inner_block["BLOCK_SIZE_N"]},
    BLOCK_SIZE_K={task.inner_block["BLOCK_SIZE_K"]})
"""


registry.register_op(
    op_type="batchmatmul",
    compute=batchmatmul_compute,
    codegen_func=codegen_batchmatmul,
    wire_op_name="batchmatmul",
    device_core="mix",
    tiling_spec_key="batchmatmul.a8w4_mx",
    io_policy=OpIOPolicy(external=True),
)
