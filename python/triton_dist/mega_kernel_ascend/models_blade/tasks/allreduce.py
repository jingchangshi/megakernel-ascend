# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Fused one-shot AllReduce codegen, laid out like the other
# models_blade/tasks modules. Each tile pushes, waits, and reduces one window.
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
                     device_core="aiv",
                     compiler_options={'disable_hivm_auto_inject_sync': True},
                     tiling_spec_key="allreduce.1d",
                     is_collective=True,
                     io_policy=OpIOPolicy(external=True, workspace_input_indices={1, 2},
                                          borrowed_workspace_inputs={1, 2}))
