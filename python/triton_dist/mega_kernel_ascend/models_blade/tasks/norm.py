# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade norm codegen, laid out like ``mega_triton_kernel.tasks.norm``.
# Blade's norm is the fused add + rms_norm that Ascend ``ops::add_rms_norm``
# docks with; rms_eps stays a codegen constexpr, as it is on the TD side.
import dataclasses
from dataclasses import dataclass

from ...core.config import ConfigBase
from ...core.registry import registry
from ...core.task_base import OpTask
from ...kernels.elementwise import add_rms_norm_compute


@dataclass
class AddRMSNormConfig(ConfigBase):
    BLOCK_SIZE_N: int = 2048


def add_rms_norm_config_factory(**kwargs) -> AddRMSNormConfig:
    return dataclasses.replace(AddRMSNormConfig(), **kwargs)


def codegen_add_rms_norm(task: OpTask) -> str:
    config: AddRMSNormConfig = task.config
    code = f"""
add_rms_norm_compute(ios, args, tileid, tilecnt, RMS_EPS={task.extra_params["rms_eps"]}, BLOCK_SIZE_N = {config.BLOCK_SIZE_N})
"""
    return code


registry.register_op(op_type="add_rms_norm", compute=add_rms_norm_compute,
                     config_factory=add_rms_norm_config_factory, codegen_func=codegen_add_rms_norm,
                     wire_op_name="add_rms_norm")
