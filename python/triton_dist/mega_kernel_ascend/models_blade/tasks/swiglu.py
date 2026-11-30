# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for swiglu."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.swiglu import swiglu_compute


def codegen_swiglu(task: OpTask) -> str:
    inputs, outputs = task.io_tensors
    return (
        "swiglu_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_N={task.inner_block['BLOCK_N']!r}, "
        f"DTYPE=tl.{str(inputs[0].dtype).removeprefix('torch.')}, "
        f"HAS_GROUPS={task.extra_params['has_groups']!r})"
    )


registry.register_op(
    op_type="swiglu",
    compute=swiglu_compute,
    codegen_func=codegen_swiglu,
    wire_op_name="swiglu",
    device_core="aiv",
    tiling_spec_key="swiglu.rows",
    io_policy=OpIOPolicy(external=True),
    opgraph_omit_attrs=False,
    opgraph_omit_deps=False,
)
