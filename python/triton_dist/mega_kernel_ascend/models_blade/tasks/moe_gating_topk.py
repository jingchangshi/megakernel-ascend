# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for moe_gating_topk."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.moe_gating_topk import moe_gating_topk_compute


def codegen_moe_gating_topk(task: OpTask) -> str:
    inputs, outputs = task.io_tensors
    params = task.extra_params
    return (
        "moe_gating_topk_compute(ios, args, tileid, tilecnt, "
        f"BIAS_DTYPE=tl.{str((inputs[1] if params['has_bias'] else inputs[0]).dtype).removeprefix('torch.')}, "
        f"BLOCK_E={task.inner_block['BLOCK_E']!r}, "
        f"BLOCK_G={task.inner_block['BLOCK_G']!r}, "
        f"BLOCK_K={task.inner_block['BLOCK_K']!r}, "
        f"EPS={params['eps']!r}, "
        f"GROUP_COUNT={params['group_count']!r}, "
        f"GROUP_SELECT_MODE={params['group_select_mode']!r}, "
        f"GROUP_STRIDE={params['group_stride']!r}, "
        f"HAS_BIAS={params['has_bias']!r}, "
        f"INPUT_DTYPE=tl.{str(inputs[0].dtype).removeprefix('torch.')}, "
        f"K_GROUP={params['k_group']!r}, "
        f"NORM_TYPE={params['norm_type']!r}, "
        f"OUTPUT_DTYPE=tl.{str(outputs[0].dtype).removeprefix('torch.')}, "
        f"OUT_MODE={params['out_mode']!r}, "
        f"RENORM={params['renorm']!r}, "
        f"SCALE={params['routed_scaling_factor']!r}, "
        f"ROUND_BF16_IO={params.get('round_bf16_io', False)!r}, "
        f"EXPERTS={int(inputs[0].shape[1])}, "
        f"TOP_K={params['k']!r})"
    )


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
