# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade codegen registration for scalar row scatter-update."""

import torch

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.scatter_update_scalar import scatter_update_scalar_compute


def _triton_dtype(dtype) -> str:
    """Return the pointer dtype used for a bit-preserving copy."""
    dtype_map = {
        torch.float16: "tl.float16",
        torch.bfloat16: "tl.bfloat16",
        torch.float32: "tl.float32",
        torch.int8: "tl.int8",
        torch.uint8: "tl.uint8",
        torch.int32: "tl.int32",
        torch.int64: "tl.int64",
    }
    if dtype in dtype_map:
        return dtype_map[dtype]

    # FP8 values are copied without arithmetic, so preserving their raw byte
    # representation avoids coupling this op to a particular FP8 format.
    dtype_name = str(dtype)
    if "float8_e4m3" in dtype_name or "float8_e8m0" in dtype_name:
        return "tl.uint8"
    raise ValueError(f"scatter_update_scalar does not support dtype {dtype}")


def codegen_scatter_update_scalar(task: OpTask) -> str:
    """Emit the row-tiled call specialized for the input storage dtype."""
    data = task.io_tensors[0][0]
    return (
        "\nscatter_update_scalar_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']}, "
        f"DTYPE={_triton_dtype(data.dtype)})\n"
    )


registry.register_op(
    op_type="scatter_update_scalar",
    compute=scatter_update_scalar_compute,
    codegen_func=codegen_scatter_update_scalar,
    wire_op_name="scatter_update_scalar",
    device_core="aiv",
    tiling_spec_key="scatter_update_scalar.rows",
    io_policy=OpIOPolicy(external=True, alias_input_indices=frozenset({0})),
)
