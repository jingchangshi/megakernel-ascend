# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for the embedding lookup."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.gather_v2 import gather_v2_compute


def codegen_gather_v2(task: OpTask) -> str:
    weight, indices = task.io_tensors[0][:2]
    copy_dtype = "tl.uint16" if weight.element_size() == 2 else "tl.uint32"
    index_dtype = "tl.int64" if indices.element_size() == 8 else "tl.int32"
    return (
        "\ngather_v2_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']}, "
        f"COPY_DTYPE={copy_dtype}, INDEX_DTYPE={index_dtype})\n"
    )


registry.register_op(
    op_type="gather_v2",
    compute=gather_v2_compute,
    codegen_func=codegen_gather_v2,
    wire_op_name="gather_v2",
    device_core="aiv",
    tiling_spec_key="gather_v2.rows",
    io_policy=OpIOPolicy(external=True, weight_input_indices=frozenset({0})),
)
