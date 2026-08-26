# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade matmul-family codegen, laid out like ``mega_triton_kernel.tasks.linear``:
# one codegen per op even where several share a compute, and the same
# config / factory names. ``Matmul`` / ``matmulA5`` / ``matmul_lmhead`` have no
# TD counterpart -- they are the Ascend docking ops -- and live here because
# they are the same kernel family.
import dataclasses
from dataclasses import dataclass

from ...core.config import ConfigBase
from ...core.registry import registry
from ...core.task_base import OpTask
from ...kernels.matmul import matmul_compute, matmul_lmhead_compute


@dataclass
class LinearConfig(ConfigBase):
    BLOCK_SIZE_M: int = 16
    BLOCK_SIZE_N: int = 128
    BLOCK_SIZE_K: int = 128
    NUM_STAGES: int = 4


@dataclass
class MLPFC1Config(LinearConfig):
    pass


@dataclass
class MLPFC2Config(LinearConfig):
    pass


def linear_config_factory(**kwargs) -> LinearConfig:
    return dataclasses.replace(LinearConfig(), **kwargs)


def mlp_fc1_config_factory(**kwargs) -> MLPFC1Config:
    default = {
        'BLOCK_SIZE_M': 16,
        'BLOCK_SIZE_N': 64,
        'BLOCK_SIZE_K': 128,
        'NUM_STAGES': 6,
    }
    default.update(kwargs)
    return MLPFC1Config(**default)


def mlp_fc2_config_factory(**kwargs) -> MLPFC2Config:
    default = {
        'BLOCK_SIZE_M': 16,
        'BLOCK_SIZE_N': 64,
        'BLOCK_SIZE_K': 256,
        'NUM_STAGES': 6,
    }
    default.update(kwargs)
    return MLPFC2Config(**default)


def codegen_linear(task: OpTask) -> str:
    config: LinearConfig = task.config
    code = f"""
matmul_compute(ios, args, tileid, tilecnt, BLOCK_SIZE_M={config.BLOCK_SIZE_M}, BLOCK_SIZE_N={config.BLOCK_SIZE_N},
                BLOCK_SIZE_K={config.BLOCK_SIZE_K})
"""
    return code


def codegen_matmul(task: OpTask) -> str:
    # Ascend "Matmul" / "matmulA5" emit exactly what linear does.
    return codegen_linear(task)


def codegen_mlp_fc1(task: OpTask) -> str:
    config: MLPFC1Config = task.config
    code = f"""
matmul_compute(ios, args, tileid, tilecnt, BLOCK_SIZE_M={config.BLOCK_SIZE_M}, BLOCK_SIZE_N={config.BLOCK_SIZE_N},
                BLOCK_SIZE_K={config.BLOCK_SIZE_K})
"""
    return code


def codegen_mlp_fc2(task: OpTask) -> str:
    config: MLPFC2Config = task.config
    code = f"""
matmul_compute(ios, args, tileid, tilecnt, BLOCK_SIZE_M={config.BLOCK_SIZE_M}, BLOCK_SIZE_N={config.BLOCK_SIZE_N},
                BLOCK_SIZE_K={config.BLOCK_SIZE_K})
"""
    return code


def codegen_qkv_proj(task: OpTask) -> str:
    config: LinearConfig = task.config
    code = f"""
matmul_compute(ios, args, tileid, tilecnt, BLOCK_SIZE_M={config.BLOCK_SIZE_M}, BLOCK_SIZE_N={config.BLOCK_SIZE_N},
                BLOCK_SIZE_K={config.BLOCK_SIZE_K})
"""
    return code


def codegen_o_proj(task: OpTask) -> str:
    config: LinearConfig = task.config
    code = f"""
matmul_compute(ios, args, tileid, tilecnt, BLOCK_SIZE_M={config.BLOCK_SIZE_M}, BLOCK_SIZE_N={config.BLOCK_SIZE_N},
                BLOCK_SIZE_K={config.BLOCK_SIZE_K})
"""
    return code


def codegen_matmul_lmhead(task: OpTask) -> str:
    config: LinearConfig = task.config
    code = f"""
matmul_lmhead_compute(ios, args, tileid, tilecnt, BLOCK_SIZE_M={config.BLOCK_SIZE_M},
                      BLOCK_SIZE_N={config.BLOCK_SIZE_N}, BLOCK_SIZE_K={config.BLOCK_SIZE_K})
"""
    return code


registry.register_op(op_type="linear", compute=matmul_compute, config_factory=linear_config_factory,
                     codegen_func=codegen_linear, wire_op_name="Matmul")

registry.register_op(op_type="mlp_fc1", compute=matmul_compute, config_factory=mlp_fc1_config_factory,
                     codegen_func=codegen_mlp_fc1, wire_op_name="Matmul")

registry.register_op(op_type="mlp_fc2", compute=matmul_compute, config_factory=mlp_fc2_config_factory,
                     codegen_func=codegen_mlp_fc2, wire_op_name="Matmul")

registry.register_op(op_type="qkv_proj", compute=matmul_compute, config_factory=linear_config_factory,
                     codegen_func=codegen_qkv_proj, wire_op_name="Matmul")

registry.register_op(op_type="o_proj", compute=matmul_compute, config_factory=linear_config_factory,
                     codegen_func=codegen_o_proj, wire_op_name="Matmul")

# Ascend docking ops: same kernel family, wire names fixed by the ops:: side.
registry.register_op(op_type="Matmul", compute=matmul_compute, config_factory=linear_config_factory,
                     codegen_func=codegen_matmul, wire_op_name="Matmul")

registry.register_op(op_type="matmulA5", compute=matmul_compute, config_factory=linear_config_factory,
                     codegen_func=codegen_matmul, wire_op_name="matmulA5")

registry.register_op(op_type="matmul_lmhead", compute=matmul_lmhead_compute, config_factory=linear_config_factory,
                     codegen_func=codegen_matmul_lmhead, wire_op_name="matmul_lmhead")
