# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for dynamic MX quantization (2D and 3D)."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...dynamic_mx_quant_config import MAX_UB_GROUPS
from ...kernels.dynamic_mx_quant import dynamic_mx_quant_rows_compute
from ..tiling.ops.dynamic_mx_quant import DYNAMIC_MX_QUANT


def codegen_dynamic_mx_quant(task: OpTask) -> str:
    """Specialize the row width while retaining runtime row windows."""
    shape = task.io_tensors[0][0].shape
    cols = int(shape[-1])
    capacity = int(task.inner_block["BLOCK_M"]) * int(task.inner_block["BLOCK_N"])
    # A hint for the default row distribution only. Geometry pins and auto
    # tiling may choose another window, so the kernel checks the actual ABI.
    window_rows = 0
    if len(shape) == 2 and cols > 0 and cols % 64 == 0:
        rows = int(shape[0])
        workers = min(rows, DYNAMIC_MX_QUANT.default_cores)
        if workers and rows % workers == 0:
            span = (rows // workers) * cols
            # A complete tile or multiple full-row windows can share the
            # aligned path. A row wider than UB still needs column streaming.
            limit = min(MAX_UB_GROUPS * 32, capacity)
            # Bound static expansion on very long row tiles.
            fits = cols <= limit and cols % 256 == 0 and rows // workers <= 8 * (limit // cols)
            if (span <= limit and span % 256 == 0) or fits:
                window_rows = rows // workers
    return (
        "\ndynamic_mx_quant_rows_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']}, COLS={cols}, WINDOW_ROWS={window_rows})\n"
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
