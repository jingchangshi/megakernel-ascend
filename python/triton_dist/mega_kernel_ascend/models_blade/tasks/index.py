# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for the axis-0 index lookup."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.index import index_compute


def codegen_index(task: OpTask) -> str:
    x, indices = task.io_tensors[0][:2]
    # x is INT32 or BF16, so the width alone picks the path; element_size()
    # also works with the registry's probe tensor, which has no dtype.
    add_one = x.element_size() == 4
    dtype = "tl.int32" if add_one else "tl.bfloat16"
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
    tiling_spec_key="index.rows",
    io_policy=OpIOPolicy(external=True),
)
