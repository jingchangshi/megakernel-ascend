# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade scalar-equality codegen. The ``equal.1d`` tiling spec packs the
# runtime args (scalar and geometry); only BLOCK_N stays compile-time here.

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.equal import equal_scalar_1D_compute


def codegen_equal_scalar_1d(task: OpTask) -> str:
    # The scalar rides the runtime args data path (slot 0, packed by the
    # equal.1d spec from extra_params); only BLOCK_N is inlined.
    return f"""
equal_scalar_1D_compute(ios, args, tileid, tilecnt, BLOCK_N={task.inner_block["BLOCK_N"]})
"""


registry.register_op(op_type="equal_scalar_1d", compute=equal_scalar_1D_compute,
                     codegen_func=codegen_equal_scalar_1d, wire_op_name="EqualScalar",
                     tiling_spec_key="equal.1d",
                     io_policy=OpIOPolicy(external=True))
