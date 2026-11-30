# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for shared residual/expert add."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.shared_for_add import shared_for_add_compute


def codegen_shared_for_add(task: OpTask) -> str:
    return (
        "\nshared_for_add_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']})\n"
    )


registry.register_op(
    op_type="shared_for_add",
    compute=shared_for_add_compute,
    codegen_func=codegen_shared_for_add,
    wire_op_name="shared_for_add",
    device_core="aiv",
    tiling_spec_key="shared_for_add.rows",
    io_policy=OpIOPolicy(external=True, weight_input_indices=frozenset({1})),
)
