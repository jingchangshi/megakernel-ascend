# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for multi-rank UDMA all_gather."""

import torch

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.all_gather import all_gather_compute


def _data_dtype(tensor: torch.Tensor) -> str:
    if tensor.dtype == torch.float32:
        return "tl.float32"
    if tensor.dtype == torch.float16:
        return "tl.float16"
    return "tl.bfloat16"


def codegen_all_gather(task: OpTask) -> str:
    local = task.io_tensors[0][0]
    extra = task.extra_params or {}
    return (
        "\nall_gather_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']}, "
        f"RANK={int(extra['rank'])}, WORLD_SIZE={int(extra['world_size'])}, "
        f"DATA_DTYPE={_data_dtype(local)}, "
        f"ELEM_BYTES={local.element_size()})\n"
    )


registry.register_op(
    op_type="all_gather",
    compute=all_gather_compute,
    codegen_func=codegen_all_gather,
    wire_op_name="all_gather",
    tiling_spec_key="all_gather.rows",
    io_policy=OpIOPolicy(external=True, weight_input_indices=frozenset({1})),
)
