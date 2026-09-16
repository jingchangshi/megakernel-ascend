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
    BLOCK_SIZE: int = 1024


def elementwise_config_factory(**kwargs) -> ElementwiseConfig:
    return dataclasses.replace(ElementwiseConfig(), **kwargs)


def elementwise_tile_count(n_elements: int, config: ElementwiseConfig) -> int:
    """Tiles emitted for one elementwise op: one tile per BLOCK_SIZE elements."""
    return cdiv(n_elements, config.BLOCK_SIZE)


def codegen_add(task: OpTask) -> str:
    config: ElementwiseConfig = task.config
    lhs = task.io_tensors[0][0]
    n_elements = lhs.numel()

    code = f"""
add_compute(ios, args, tileid, tilecnt, n_elements={n_elements}, BLOCK_SIZE={config.BLOCK_SIZE})
"""
    return code


registry.register_op(op_type="add", compute=add_compute, config_factory=elementwise_config_factory,
                     codegen_func=codegen_add, wire_op_name="Add")
