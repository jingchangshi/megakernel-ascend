# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade activation codegen, laid out like ``mega_triton_kernel.tasks.activation``.
from dataclasses import dataclass

from ...core.config import ConfigBase
from ...core.registry import registry
from ...core.task_base import OpTask
from ...kernels.elementwise import silu_mul_up_compute


@dataclass
class SiLUMulUpConfig(ConfigBase):
    BLOCK_SIZE_M: int = 8
    BLOCK_SIZE_N: int = 128


def silu_mul_up_config_factory(**kwargs) -> SiLUMulUpConfig:
    default = {
        'BLOCK_SIZE_M': 8,
        'BLOCK_SIZE_N': 128,
    }
    default.update(kwargs)
    return SiLUMulUpConfig(**default)


def codegen_silu_mul_up_fc1(task: OpTask) -> str:
    config: SiLUMulUpConfig = task.config
    code = f"""
silu_mul_up_compute(ios, args, tileid, tilecnt, BLOCK_SIZE_M={config.BLOCK_SIZE_M}, BLOCK_SIZE_N={config.BLOCK_SIZE_N})
"""
    return code


registry.register_op(op_type="silu_mul_up", compute=silu_mul_up_compute,
                     config_factory=silu_mul_up_config_factory, codegen_func=codegen_silu_mul_up_fc1,
                     wire_op_name="SiluMulUp")
