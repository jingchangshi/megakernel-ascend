# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for moe_gating_topk."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.moe_gating_topk import moe_gating_topk_compute


def codegen_moe_gating_topk(task: OpTask) -> str:
    rows = task.inner_block["NATIVE_ROWS"]
    batch = min(16, 1 << (rows - 1).bit_length())
    return (f"moe_gating_topk_compute(ios, args, tileid, tilecnt, NATIVE_ROWS={rows}, "
            f"NATIVE_TAIL={task.inner_block['NATIVE_TAIL']}, ROW_BATCH={batch})")


registry.register_op(
    op_type="moe_gating_topk",
    compute=moe_gating_topk_compute,
    codegen_func=codegen_moe_gating_topk,
    wire_op_name="moe_gating_topk",
    device_core="aiv",
    tiling_spec_key="moe_gating_topk.rows",
    io_policy=OpIOPolicy(external=True, workspace_output_start=lambda attrs: 2 + bool(attrs["out_mode"])),
    opgraph_omit_attrs=False,
    opgraph_omit_deps=False,
)
