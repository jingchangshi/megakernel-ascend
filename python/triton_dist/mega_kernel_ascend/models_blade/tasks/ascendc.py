# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# AscendC-route task codegen: the branch body calls the wrapper kernel that
# routes to the bitcode implementation. Runtime geometry (AddOpTilingData)
# is packed by the ascendc_add.rows tiling plugin; ios marshalling is the
# standard external-tensor layout the driver already provides.
from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.ascendc import ascendc_add_compute, ascendc_add_rms_norm_compute


def codegen_ascendc_add(task: OpTask) -> str:
    del task  # geometry is runtime-only; the device reads it from args
    return f"""
ascendc_add_compute(ios, args, tileid, tilecnt)
"""


def codegen_ascendc_add_rms_norm(task: OpTask) -> str:
    del task  # geometry is runtime-only; the device reads it from args
    return f"""
ascendc_add_rms_norm_compute(ios, args, tileid, tilecnt)
"""


registry.register_op(op_type="ascendc_add", compute=ascendc_add_compute,
                     codegen_func=codegen_ascendc_add, wire_op_name="Add",
                     tiling_spec_key="ascendc_add.rows",
                     io_policy=OpIOPolicy(external=True))

registry.register_op(op_type="ascendc_add_rms_norm",
                     compute=ascendc_add_rms_norm_compute,
                     codegen_func=codegen_ascendc_add_rms_norm,
                     wire_op_name="add_rms_norm",
                     tiling_spec_key="ascendc_add_rms_norm.rows",
                     io_policy=OpIOPolicy(external=True))
