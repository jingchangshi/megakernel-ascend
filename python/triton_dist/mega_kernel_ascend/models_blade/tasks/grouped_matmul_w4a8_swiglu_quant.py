# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for fused MX W4A8 grouped matmul and SwiGLU quant."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.grouped_matmul_w4a8_swiglu_quant import (
    grouped_matmul_w4a8_swiglu_quant_compute,
)


def codegen_grouped_matmul_w4a8_swiglu_quant(task: OpTask) -> str:
    """Bind the TLA entry directly with validated layout and tile constants."""
    allowed = {
        "weight_layout", "expert_tile_count", "opgraph_op_name",
        "opgraph_omit_attrs", "opgraph_omit_deps", "opgraph_input_shapes",
        "dispatch_type",
    }
    unsupported = set(task.extra_params) - allowed
    if unsupported:
        raise ValueError(f"Unsupported TLA W4A8 SwiGLU attributes: {sorted(unsupported)}")
    inputs, outputs = task.io_tensors
    n, k = outputs[0].shape[-1], inputs[0].shape[-1]
    layout = task.extra_params.get("weight_layout", "k32")
    if layout not in ("k32", "k64") or k % 32 or n % 32 or (layout == "k64" and k % 64):
        raise ValueError("TLA SwiGLU requires K32/K64 packing, K/N divisible by 32 and K64 K divisible by 64")
    block = task.inner_block
    optimized = layout == "k32" and k % 128 == 0 and n % 128 == 0
    expected_k = (256 if k % 256 == 0 else 128) if optimized else 128
    allowed_n = (64, 256) if optimized else (64,)
    if (set(block) != {"BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "L0_K"}
            or block["BLOCK_SIZE_M"] != 16 or block["BLOCK_SIZE_N"] not in allowed_n
            or block["BLOCK_SIZE_K"] != expected_k or block["L0_K"] != 128):
        raise ValueError("Unsupported TLA W4A8 SwiGLU L1/L0 tiling")
    return ("\ngrouped_matmul_w4a8_swiglu_quant_compute(ios, args, tileid, tilecnt, "
            f"BLOCK_SIZE_M=16, BLOCK_SIZE_N={block['BLOCK_SIZE_N']}, BLOCK_SIZE_K={block['BLOCK_SIZE_K']}, "
            f"N={n}, K={k}, L0_K={block['L0_K']}, weight_layout={layout!r})\n")



registry.register_op(
    op_type="grouped_matmul_w4a8_swiglu_quant",
    compute=grouped_matmul_w4a8_swiglu_quant_compute,
    compiler_options={"disable_hivm_auto_inject_sync": True},
    codegen_func=codegen_grouped_matmul_w4a8_swiglu_quant,
    wire_op_name="tiled_grouped_matmul_w4a8_swiglu_quant",
    device_core="mix",
    tiling_spec_key="grouped_matmul_w4a8_swiglu_quant.workers",
    io_policy=OpIOPolicy(external=True, weight_input_indices=frozenset({1, 4})),
)
