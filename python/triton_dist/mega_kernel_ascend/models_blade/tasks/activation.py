# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade activation codegen, laid out like ``mega_triton_kernel.tasks.activation``.
from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.elementwise import silu_mul_up_compute


def codegen_silu_mul_up_fc1(task: OpTask) -> str:
    # TILE_ROWS is the tiling pipeline's decision and arrives through args;
    # BLOCK_M/BLOCK_N are the op's own compiled in-tile vectorisation. N is the output
    # width -- the fc1 input is [M, 2N], gate and up being the two column halves
    # of the same row.
    code = f"""
silu_mul_up_compute(ios, args, tileid, tilecnt, BLOCK_M={task.inner_block["BLOCK_M"]}, BLOCK_N={task.inner_block["BLOCK_N"]})
"""
    return code


registry.register_op(op_type="silu_mul_up", compute=silu_mul_up_compute,
                     codegen_func=codegen_silu_mul_up_fc1,
                     wire_op_name="SiluMulUp",
                     device_core="aiv",
                     tiling_spec_key="silu_mul_up.rows",
                     io_policy=OpIOPolicy(external=True))
