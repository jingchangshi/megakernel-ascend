# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for row-wise SelectV2."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.select_v2 import select_v2_compute


def codegen_select_v2(task: OpTask) -> str:
    true_val = task.io_tensors[0][1]
    copy_dtype = "tl.uint16" if true_val.element_size() == 2 else "tl.uint32"
    return (
        "\nselect_v2_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']}, "
        f"COPY_DTYPE={copy_dtype})\n"
    )


registry.register_op(
    op_type="select_v2",
    compute=select_v2_compute,
    codegen_func=codegen_select_v2,
    wire_op_name="select_v2",
    device_core="aiv",
    tiling_spec_key="select_v2.rows",
    io_policy=OpIOPolicy(external=True),
)
