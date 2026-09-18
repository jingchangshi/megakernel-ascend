# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade elementwise codegen, laid out like ``mega_triton_kernel.tasks.elementwise``.
# Only the call site differs: blade passes the megakernel locals
# ``(ios, args, tileid, tilecnt)`` where TD passes ``(task_base_info, scoreboard)``.
from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.elementwise import add_compute, add_compute_1D


def codegen_add(task: OpTask) -> str:
    return f"""
add_compute(ios, args, tileid, tilecnt, BLOCK_M={task.inner_block["BLOCK_M"]}, BLOCK_N={task.inner_block["BLOCK_N"]})
"""


def codegen_add_1d(task: OpTask) -> str:
    return f"""
add_compute_1D(ios, args, tileid, tilecnt, BLOCK_N={task.inner_block["BLOCK_N"]})
"""


registry.register_op(op_type="add", compute=add_compute,
                     codegen_func=codegen_add, wire_op_name="Add",
                     tiling_spec_key="add.rows",
                     io_policy=OpIOPolicy(external=True))

registry.register_op(op_type="add_1d", compute=add_compute_1D,
                     codegen_func=codegen_add_1d, wire_op_name="Add",
                     tiling_spec_key="add.1d",
                     io_policy=OpIOPolicy(external=True))
