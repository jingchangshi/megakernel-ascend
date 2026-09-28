# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade scatter_update codegen and registration."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.scatter_update import scatter_update_compute


def codegen_scatter_update(task: OpTask) -> str:
    return (
        f"\nscatter_update_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']})\n"
    )


registry.register_op(op_type="scatter_update", compute=scatter_update_compute,
                     codegen_func=codegen_scatter_update,
                     wire_op_name="scatter_update",
                     tiling_spec_key="scatter_update.rows",
                     io_policy=OpIOPolicy(external=True))
