# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade elementwise codegen, laid out like ``mega_triton_kernel.tasks.elementwise``.
# Only the call site differs: blade passes the megakernel locals
# ``(ios, args, tileid, tilecnt)`` where TD passes ``(task_base_info, scoreboard)``.
import dataclasses
from dataclasses import dataclass

from triton import cdiv

from ...core.config import ConfigBase
from ...core.registry import registry
from ...core.task_base import OpTask
from ...kernels.elementwise import add_compute



@dataclass
class ElementwiseConfig(ConfigBase):
    BLOCK_M: int = 32
    BLOCK_N: int = 256


def elementwise_config_factory(**kwargs) -> ElementwiseConfig:
    return dataclasses.replace(ElementwiseConfig(), **kwargs)


def codegen_add(task: OpTask) -> str:
    config: ElementwiseConfig = task.config
    lhs = task.io_tensors[0][0]
    M, N = lhs.shape
    BLOCK_ROWS = task.extra_params.get("tile_count")

    code = f"""
add_compute(ios, args, tileid, tilecnt, M={M}, N={N}, BLOCK_ROWS={BLOCK_ROWS}, BLOCK_M={config.BLOCK_M}, BLOCK_N={config.BLOCK_N})
"""
    return code


registry.register_op(op_type="add", compute=add_compute, config_factory=elementwise_config_factory,
                     codegen_func=codegen_add, wire_op_name="Add")
