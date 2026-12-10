# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Register the TD CutH implementation of MoE finalize routing."""
from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.moe_finalize_routing_v2 import moe_finalize_routing_v2_compute


def codegen_moe_finalize_routing_v2(task: OpTask) -> str:
    # Every nonempty plan has eight routes; the empty plan executes zero iterations.
    return (
        "moe_finalize_routing_v2_compute(ios, args, tileid, tilecnt, "
        f"WIDTH={task.inner_block['BLOCK_H']}, TOP_K=8, SKIP1_NULL={bool(task.extra_params.get('skip1_null', 0))})"
    )


registry.register_op(
    op_type="moe_finalize_routing_v2",
    compute=moe_finalize_routing_v2_compute,
    codegen_func=codegen_moe_finalize_routing_v2,
    wire_op_name="moe_finalize_routing_v2",
    device_core="aiv",
    tiling_spec_key="moe_finalize_routing_v2.rows",
    io_policy=OpIOPolicy(external=True),
)
