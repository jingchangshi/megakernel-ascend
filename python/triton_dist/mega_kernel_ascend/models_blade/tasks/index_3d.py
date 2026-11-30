# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for the 3-D table lookup."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.index_3d import index_3d_compute


def codegen_index_3d(task: OpTask) -> str:
    x, idx0 = task.io_tensors[0][:2]
    copy_dtype = "tl.uint16" if x.element_size() == 2 else "tl.uint32"
    index_dtype = "tl.int64" if idx0.element_size() == 8 else "tl.int32"
    return (
        "\nindex_3d_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']}, "
        f"COPY_DTYPE={copy_dtype}, INDEX_DTYPE={index_dtype}, "
        f"D1={int(x.shape[1])})\n"
    )


registry.register_op(
    op_type="index_3d",
    compute=index_3d_compute,
    codegen_func=codegen_index_3d,
    wire_op_name="index_3d",
    device_core="aiv",
    tiling_spec_key="index_3d.rows",
    io_policy=OpIOPolicy(external=True, weight_input_indices=frozenset({0})),
)
