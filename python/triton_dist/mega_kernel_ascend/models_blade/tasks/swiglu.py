# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for native-row TD SwiGLU."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.swiglu import swiglu_compute


def codegen_swiglu(task: OpTask) -> str:
    params = task.extra_params
    dtype = str(task.io_tensors[0][0].dtype).removeprefix("torch.")
    span = task.inner_block["COLUMN_SPAN"]
    # Keep the FP32 temporaries bounded when a native UB tile spans a wide row.
    vector = min(4096, 1 << (span - 1).bit_length())
    return (
        "swiglu_compute(ios, args, tileid, tilecnt, "
        f"DTYPE=tl.{dtype}, HAS_GROUPS={params['has_groups']!r}, "
        f"WIDTH={task.io_tensors[0][0].shape[-1] // 2}, SPAN={span}, VECTOR={vector}, "
        f"SINGLE_ROW={(task.inner_block['ROWS_PER_TASK'] == 1)!r})"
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
