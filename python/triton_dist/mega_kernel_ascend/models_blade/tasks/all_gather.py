# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for column-concat all_gather (push + counting flags)."""

import torch

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.all_gather import all_gather_compute, planned_all_gather_compute


def _data_dtype(tensor: torch.Tensor) -> str:
    if tensor.dtype == torch.float32:
        return "tl.float32"
    if tensor.dtype == torch.float16:
        return "tl.float16"
    return "tl.bfloat16"


def codegen_all_gather(task: OpTask) -> str:
    local = task.io_tensors[0][0]
    extra = task.extra_params if task.extra_params is not None else {}
    if task.op_type == "planned_all_gather":
        return ("planned_all_gather_compute(ios, args, tileid, tilecnt, "
                f"RANK={extra['rank']}, RANKS={extra['world_size']}, ELEM_BYTES={local.element_size()})")
    return (
        "\nall_gather_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']}, "
        f"WORLD_SIZE={int(extra.get('world_size', 1))}, "
        f"DATA_DTYPE={_data_dtype(local)}, "
        f"ELEM_BYTES={int(local.element_size())})\n"
    )


registry.register_op(
    op_type="all_gather",
    compute=all_gather_compute,
    codegen_func=codegen_all_gather,
    wire_op_name="all_gather",
    device_core="aiv",
    tiling_spec_key="all_gather.rows",
    io_policy=OpIOPolicy(external=True),
)

registry.register_op(
    op_type="planned_all_gather", device_core="aiv", compute=planned_all_gather_compute, codegen_func=codegen_all_gather,
    wire_op_name="planned_all_gather", tiling_spec_key="planned_all_gather.rows",
    io_policy=OpIOPolicy(external=True, workspace_output_indices={1, 2}, borrowed_workspace_outputs={1, 2}),
)
