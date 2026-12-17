# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
from ...core.registry import OpIOPolicy, registry
from ...kernels.grouped_matmul_finalize_ub_w4a8 import grouped_matmul_finalize_ub_w4a8_compute


def codegen_grouped_matmul_finalize_ub_w4a8(task):
    return "grouped_matmul_finalize_ub_w4a8_compute(ios, args, tileid, tilecnt)"


registry.register_op(
    op_type="grouped_matmul_finalize_ub_w4a8",
    compute=grouped_matmul_finalize_ub_w4a8_compute,
    codegen_func=codegen_grouped_matmul_finalize_ub_w4a8,
    wire_op_name="tiled_grouped_matmul_finalize_ub_w4a8",
    device_core="mix",
    compiler_options={"disable_hivm_auto_inject_sync": True},
    tiling_spec_key="grouped_matmul_finalize_ub_w4a8.workers",
    io_policy=OpIOPolicy(external=True, weight_input_indices=frozenset({1, 4})),
)
