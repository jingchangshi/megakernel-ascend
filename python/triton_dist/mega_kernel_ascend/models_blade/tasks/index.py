# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for the axis-0 index lookup."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.index import index_compute


def codegen_index(task: OpTask) -> str:
    x, indices = task.io_tensors[0][:2]
    # The validated IO contract determines both dtype and output semantics.
    add_one = len(task.io_tensors[1]) == 2
    dtype = {2: "tl.bfloat16", 4: "tl.int32", 8: "tl.int64"}[x.element_size()]
    index_dtype = "tl.int64" if indices.element_size() == 8 else "tl.int32"
    support_negative = 1 if task.extra_params["support_negative"] else 0
    return (
        "\nindex_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']}, "
        f"DTYPE={dtype}, INDEX_DTYPE={index_dtype}, "
        f"ADD_ONE={int(add_one)}, SUPPORT_NEGATIVE={support_negative})\n"
    )


registry.register_op(
    op_type="index",
    compute=index_compute,
    codegen_func=codegen_index,
    wire_op_name="index",
    device_core="aiv",
    tiling_spec_key="index.rows",
    io_policy=OpIOPolicy(external=True),
)
