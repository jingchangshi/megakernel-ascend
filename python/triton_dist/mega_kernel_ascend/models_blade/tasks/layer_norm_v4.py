# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration and dtype-specialized LayerNormV4 calls."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.layer_norm_v4 import layer_norm_v4_compute


def codegen_layer_norm_v4(task: OpTask) -> str:
    """Keep runtime shape/geometry in args and specialize affine precision."""
    epsilon = float(task.extra_params.get("epsilon", 1e-5))
    x, _, gamma, _ = task.io_tensors[0]
    # The spec accepts only BF16 (2 bytes) and FP32 (4 bytes).
    # element_size() also works with the registry's probe tensor.
    dtype = "tl.bfloat16" if x.element_size() == 2 else "tl.float32"
    affine_dtype = "tl.bfloat16" if gamma.element_size() == 2 else "tl.float32"
    return (
        "\nlayer_norm_v4_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']}, "
        f"EPSILON={epsilon!r}, DTYPE={dtype}, "
        f"AFFINE_DTYPE={affine_dtype}, ROW_WIDTH={int(x.shape[1])})\n"
    )


registry.register_op(
    op_type="layer_norm_v4",
    compute=layer_norm_v4_compute,
    codegen_func=codegen_layer_norm_v4,
    wire_op_name="layer_norm_v4",
    device_core="aiv",
    tiling_spec_key="layer_norm_v4.rows",
    io_policy=OpIOPolicy(
        external=True,
        weight_input_indices=frozenset({1, 2, 3}),
    ),
)
