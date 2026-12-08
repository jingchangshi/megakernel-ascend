# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for fused MX W4A8 grouped matmul and SwiGLU quant."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.grouped_matmul_w4a8_swiglu_quant import (
    grouped_matmul_w4a8_swiglu_quant_compute,
)


def codegen_grouped_matmul_w4a8_swiglu_quant(task: OpTask) -> str:
    """Use resolved tiles; derive scale loading from input metadata."""
    allowed = {"weight_layout", "expert_tile_count", "opgraph_op_name",
               "opgraph_omit_attrs", "opgraph_omit_deps", "opgraph_input_shapes",
               "dispatch_type"}
    unsupported = set(task.extra_params) - allowed
    if unsupported:
        raise ValueError(f"Unsupported W4A8 SwiGLU attributes: {sorted(unsupported)}")
    inputs, _ = task.io_tensors
    layout = task.extra_params.get("weight_layout", "k32")
    if layout not in ("k32", "k64"):
        raise ValueError("W4A8 SwiGLU weight_layout must be 'k32' or 'k64'")
    cube_scales = layout == "k32" and inputs[0].shape[-1] % 64 == 0
    block = task.inner_block
    if (set(block) != {"BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K"}
            or block["BLOCK_SIZE_M"] != 16 or block["BLOCK_SIZE_K"] != 128
            or block["BLOCK_SIZE_N"] not in ((128,) if layout == "k64" else (64, 256))):
        raise ValueError("Unsupported W4A8 SwiGLU tile; retile the graph")
    return (
        "\ngrouped_matmul_w4a8_swiglu_quant_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_SIZE_M=16, BLOCK_SIZE_N={block['BLOCK_SIZE_N']}, BLOCK_SIZE_K=128, "
        f"weight_layout={layout!r}, CUBE_SCALE_LOADS={cube_scales})\n"
    )



registry.register_op(
    op_type="grouped_matmul_w4a8_swiglu_quant",
    compute=grouped_matmul_w4a8_swiglu_quant_compute,
    codegen_func=codegen_grouped_matmul_w4a8_swiglu_quant,
    wire_op_name="tiled_grouped_matmul_w4a8_swiglu_quant",
    device_core="mix",
    tiling_spec_key="grouped_matmul_w4a8_swiglu_quant.workers",
    io_policy=OpIOPolicy(external=True, weight_input_indices=frozenset({1, 4})),
)
