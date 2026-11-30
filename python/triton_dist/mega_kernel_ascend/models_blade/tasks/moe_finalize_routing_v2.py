# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration and dtype-specialized MoE finalize-routing calls."""
from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.moe_finalize_routing_v2 import moe_finalize_routing_v2_compute


def codegen_moe_finalize_routing_v2(task: OpTask) -> str:
    """Keep runtime shape/geometry in args and specialize dtype/mode constants."""
    inputs = task.io_tensors[0]
    x = inputs[0]
    # The spec accepts only BF16 (2 bytes) and FP32 (4 bytes) activations.
    # element_size() also works with the registry's probe tensor.
    dtype = "tl.bfloat16" if x.element_size() == 2 else "tl.float32"
    scale_dtype = "tl.float32"
    if len(inputs) > 5 and not int(task.extra_params.get("scales_null", 0)):
        scale_dtype = (
            "tl.bfloat16" if inputs[5].element_size() == 2 else "tl.float32"
        )
    return (
        "\nmoe_finalize_routing_v2_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_H={task.inner_block['BLOCK_H']}, "
        f"DTYPE={dtype}, SCALE_DTYPE={scale_dtype}, "
        f"SKIP1_NULL={int(task.extra_params.get('skip1_null', 0))}, "
        f"SKIP2_NULL={int(task.extra_params.get('skip2_null', 0))}, "
        f"BIAS_NULL={int(task.extra_params.get('bias_null', 0))}, "
        f"SCALES_NULL={int(task.extra_params.get('scales_null', 0))}, "
        f"ROUND_ROUTED={int(task.extra_params.get('round_routed_before_skip', 0))}, "
        f"DROP_PAD_MODE={int(task.extra_params.get('drop_pad_mode', 0))}, "
        f"MOE_SCALE={float(task.extra_params.get('moe_scale', 2.5))})\n"
    )


registry.register_op(
    op_type="moe_finalize_routing_v2",
    compute=moe_finalize_routing_v2_compute,
    codegen_func=codegen_moe_finalize_routing_v2,
    wire_op_name="moe_finalize_routing_v2",
    device_core="aiv",
    tiling_spec_key="moe_finalize_routing_v2.rows",
    io_policy=OpIOPolicy(
        external=True,
        # bias is the only persistent weight input; skips/scales/expert are
        # per-step activations and stay pool-managed.
        weight_input_indices=frozenset({4}),
    ),
)
