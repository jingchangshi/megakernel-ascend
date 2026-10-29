# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# AllReduce codegen, laid out like the other models_blade/tasks modules.
# A non-waiting publish task precedes the tiled reductions.
from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.allreduce import allreduce_compute, allreduce_publish_compute


def codegen_allreduce_publish(task: OpTask) -> str:
    world_size = task.extra_params.get("world_size", 1)
    return f"\nallreduce_publish_compute(ios, args, tileid, tilecnt, WORLD_SIZE={world_size})\n"


def codegen_allreduce(task: OpTask) -> str:
    world_size = task.extra_params.get("world_size", 1)
    return f"""
allreduce_compute(ios, args, tileid, tilecnt, BLOCK_N={task.inner_block["BLOCK_N"]}, WORLD_SIZE={world_size})
"""


registry.register_op(op_type="allreduce", compute=allreduce_compute,
                     codegen_func=codegen_allreduce,
                     tiling_spec_key="allreduce.1d",
                     io_policy=OpIOPolicy(external=True))

registry.register_op(op_type="allreduce_publish", compute=allreduce_publish_compute,
                     codegen_func=codegen_allreduce_publish,
                     tiling_spec_key="allreduce_publish.1d",
                     io_policy=OpIOPolicy(external=True))
