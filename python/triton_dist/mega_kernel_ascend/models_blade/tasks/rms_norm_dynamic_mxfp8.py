# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for fused RMSNorm plus dynamic MXFP8 quantization."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.rms_norm_dynamic_mxfp8 import rms_norm_dynamic_mxfp8_compute


def codegen_rms_norm_dynamic_mxfp8(task: OpTask) -> str:
    """Emit the fused row-reduction call with compiled inner geometry."""
    epsilon = float(task.extra_params.get("epsilon", 1e-5))
    # Decide from the final selection, including configs/set_configs/plan
    # overrides, rather than a cache flag recorded before selection.
    width = int(task.io_tensors[0][0].shape[-1])
    cache_n = width if width == 2048 and task.inner_block["BLOCK_M"] == 1 else 0
    return (
        "\nrms_norm_dynamic_mxfp8_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']}, "
        f"EPSILON={epsilon!r}, CACHE_N={cache_n})\n"
    )


registry.register_op(
    op_type="rms_norm_dynamic_mxfp8",
    compute=rms_norm_dynamic_mxfp8_compute,
    codegen_func=codegen_rms_norm_dynamic_mxfp8,
    wire_op_name="rms_norm_dynamic_mxfp8",
    device_core="aiv",
    tiling_spec_key="rms_norm_dynamic_mxfp8.rows",
    io_policy=OpIOPolicy(
        external=True,
        weight_input_indices=frozenset({1}),
    ),
    compiler_options={"disable_hivm_auto_inject_sync": True},
)
