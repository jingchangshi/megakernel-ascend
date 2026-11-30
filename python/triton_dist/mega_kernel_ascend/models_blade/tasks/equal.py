# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade scalar-equality codegen. The ``equal.1d`` tiling spec packs the
# runtime args (scalar and geometry); BLOCK_N and input dtype are compile-time.

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.equal import equal_scalar_1d_compute


def codegen_equal_scalar_1d(task: OpTask) -> str:
    # The scalar rides the runtime args data path (slot 0, packed by the
    # equal.1d spec from extra_params); BLOCK_N and dtype are inlined.
    dtype = "tl.int64" if task.io_tensors[0][0].element_size() == 8 else "tl.int32"
    return f"""
equal_scalar_1d_compute(ios, args, tileid, tilecnt, BLOCK_N={task.inner_block["BLOCK_N"]}, DTYPE={dtype})
"""


registry.register_op(op_type="equal_scalar_1d", compute=equal_scalar_1d_compute,
                     codegen_func=codegen_equal_scalar_1d, wire_op_name="EqualScalar",
                     device_core="aiv",
                     tiling_spec_key="equal.1d",
                     io_policy=OpIOPolicy(external=True))
