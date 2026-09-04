# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade norm codegen, laid out like ``mega_triton_kernel.tasks.norm``.
# Blade's norm is the fused add + rms_norm that Ascend ``ops::add_rms_norm``
# docks with; rms_eps stays a codegen constexpr, as it is on the TD side.
import dataclasses
from dataclasses import dataclass

from triton import cdiv

from ...core.config import ConfigBase
from ...core.registry import registry
from ...core.task_base import OpTask
from ...kernels.norm import add_rms_norm_compute




@dataclass
class AddRMSNormConfig(ConfigBase):
    BLOCK_M: int = 32
    BLOCK_N: int = 256


def add_rms_norm_config_factory(**kwargs) -> AddRMSNormConfig:
    return dataclasses.replace(AddRMSNormConfig(), **kwargs)


def codegen_add_rms_norm(task: OpTask) -> str:
    config: AddRMSNormConfig = task.config
    x1 = task.io_tensors[0][0]
    M, N = x1.shape
    BLOCK_ROWS = task.extra_params.get("tile_count")
    rms_eps = task.extra_params.get("rms_eps", 1e-6)

    code = f"""
add_rms_norm_compute(ios, args, tileid, tilecnt, M={M}, N={N}, BLOCK_ROWS={BLOCK_ROWS}, BLOCK_M={config.BLOCK_M}, BLOCK_N={config.BLOCK_N}, EPSILON={rms_eps})
"""
    return code


registry.register_op(op_type="add_rms_norm", compute=add_rms_norm_compute,
                     config_factory=add_rms_norm_config_factory, codegen_func=codegen_add_rms_norm,
                     wire_op_name="add_rms_norm")
