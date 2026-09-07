# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# AllReduce codegen, laid out like the other models_blade/tasks modules.
# The compute is pull-and-add over symmetric memory (see
# kernels/allreduce.py for why it is not the GPU multimem one-shot).
from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.allreduce import allreduce_compute


def codegen_allreduce(task: OpTask) -> str:
    world_size = task.extra_params.get("world_size", 1)
    return f"""
allreduce_compute(ios, args, tileid, tilecnt, BLOCK_N={task.inner_block["BLOCK_N"]}, WORLD_SIZE={world_size})
"""


registry.register_op(op_type="allreduce", compute=allreduce_compute,
                     codegen_func=codegen_allreduce,
                     tiling_spec_key="allreduce.1d",
                     io_policy=OpIOPolicy(external=True))
