# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for dynamic MX quantization (2D and 3D)."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.dynamic_mx_quant import dynamic_mx_quant_rows_compute


def codegen_dynamic_mx_quant(task: OpTask) -> str:
    """Specialize the row width while retaining runtime row windows."""
    return (
        "\ndynamic_mx_quant_rows_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']}, COLS={int(task.io_tensors[0][0].shape[-1])})\n"
    )


def codegen_dynamic_mx_quant_3d(task: OpTask) -> str:
    """3D [E, M, K] shares the 2D kernel: tiling flattens to E*M rows and
    packs args (rows_total, K, TILE_EXPERTS*M), so one coarse tile covers
    TILE_EXPERTS experts (mirrors the AscendC single-kernel design)."""
    return codegen_dynamic_mx_quant(task)


registry.register_op(
    op_type="dynamic_mx_quant",
    compute=dynamic_mx_quant_rows_compute,
    codegen_func=codegen_dynamic_mx_quant,
    wire_op_name="dynamic_mx_quant",
    # Dedicated row spec: quantization is row independent and the UB model
    # (bf16 in / fp8 out + per-32-block scale scratch) differs from affine ops.
    device_core="aiv",
    tiling_spec_key="dynamic_mx_quant.rows",
    io_policy=OpIOPolicy(external=True),
    static_fusion=True,
)

registry.register_op(
    op_type="dynamic_mx_quant_3d",
    compute=dynamic_mx_quant_rows_compute,
    codegen_func=codegen_dynamic_mx_quant_3d,
    wire_op_name="dynamic_mx_quant_3d",
    device_core="aiv",
    tiling_spec_key="dynamic_mx_quant_3d.experts",
    io_policy=OpIOPolicy(external=True),
)
