# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade scatter_update codegen and registration."""

import torch

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.scatter_update import scatter_update_compute


def codegen_scatter_update(task: OpTask) -> str:
    data_dtype = {
        torch.bfloat16: "tl.bfloat16", torch.float16: "tl.float16",
        torch.float32: "tl.float32", torch.float8_e4m3fn: "tl.float8e4nv",
        torch.uint8: "tl.uint8", torch.int8: "tl.int8",
    }[task.io_tensors[0][0].dtype]
    index_dtype = {torch.int32: "tl.int32", torch.int64: "tl.int64"}[task.io_tensors[0][1].dtype]
    return (
        f"\nscatter_update_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']}, DATA_DTYPE={data_dtype}, "
        f"INDEX_DTYPE={index_dtype})\n"
    )


registry.register_op(op_type="scatter_update", compute=scatter_update_compute,
                     codegen_func=codegen_scatter_update,
                     wire_op_name="scatter_update",
                     device_core="aiv",
                     tiling_spec_key="scatter_update.rows",
                     io_policy=OpIOPolicy(external=True, alias_input_indices=frozenset({0})))
