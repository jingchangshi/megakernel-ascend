# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""A separate UB-local gate/up operator; no expert-striped fallback."""
from ...core.registry import OpIOPolicy, registry
from ...kernels.grouped_matmul_gateup_swiglu_ub_w4a8 import grouped_matmul_gateup_swiglu_ub_w4a8_compute


def codegen_grouped_matmul_gateup_swiglu_ub_w4a8(task):
    from ..tiling.ops.grouped_matmul_gateup_swiglu_ub_w4a8 import use_ub_scales
    inputs, outputs = task.io_tensors
    n, k = int(outputs[0].shape[1]), int(inputs[0].shape[1])
    ub_scales = use_ub_scales(int(inputs[0].shape[0]), n, k, task.inner_block)
    bn = task.inner_block["BLOCK_SIZE_N"]
    return ("grouped_matmul_gateup_swiglu_ub_w4a8_compute(ios, args, tileid, tilecnt, "
            f"N={n}, K={k}, BM={task.inner_block['BLOCK_SIZE_M']}, BN={bn}, BK={task.inner_block['BLOCK_SIZE_K']}, "
            f"UB_SCALES={ub_scales})")


registry.register_op(
    op_type="grouped_matmul_gateup_swiglu_ub_w4a8",
    compute=grouped_matmul_gateup_swiglu_ub_w4a8_compute,
    codegen_func=codegen_grouped_matmul_gateup_swiglu_ub_w4a8,
    wire_op_name="tiled_grouped_matmul_gateup_swiglu_ub_w4a8",
    device_core="mix", compiler_options={"disable_hivm_auto_inject_sync": True},
    tiling_spec_key="grouped_matmul_gateup_swiglu_ub_w4a8.workers",
    io_policy=OpIOPolicy(external=True, weight_input_indices=frozenset({1, 4})),
)
