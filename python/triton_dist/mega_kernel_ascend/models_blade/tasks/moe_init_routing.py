# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for single-compute MoE routing."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.moe_init_routing import moe_init_routing_compute


def codegen_moe_init_routing(task: OpTask) -> str:
    inputs, outputs = task.io_tensors
    return (
        "moe_init_routing_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_R={task.inner_block['BLOCK_R']!r}, "
        f"BLOCK_H={task.inner_block['BLOCK_H']!r}, "
        f"NUM_EXPERTS={task.extra_params['num_experts']!r}, "
        f"DTYPE=tl.{str(inputs[0].dtype).removeprefix('torch.')})"
    )


registry.register_op(
    op_type="moe_init_routing",
    compute=moe_init_routing_compute,
    codegen_func=codegen_moe_init_routing,
    wire_op_name="moe_init_routing",
    device_core="aiv",
    tiling_spec_key="moe_init_routing.rows",
    io_policy=OpIOPolicy(external=True, workspace_output_indices={3}),
    opgraph_omit_attrs=False,
    opgraph_omit_deps=False,
)
