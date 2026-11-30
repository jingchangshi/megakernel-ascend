# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade reduction codegen registrations."""

import torch

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.reduction import arg_max_v2_compute, cumsum_compute


def codegen_cumsum(task: OpTask) -> str:
    """Emit last-dimension inclusive cumsum for INT32 or INT64."""
    dtype_map = {torch.int32: "tl.int32", torch.int64: "tl.int64"}
    input_tensor = task.io_tensors[0][0]
    return f"""
cumsum_compute(ios, args, tileid, tilecnt, BLOCK_M={task.inner_block["BLOCK_M"]}, BLOCK_N={task.inner_block["BLOCK_N"]}, DTYPE={dtype_map[input_tensor.dtype]})
"""


def codegen_arg_max_v2(task: OpTask) -> str:
    """Emit row-wise ArgMaxV2 for the logits dtype and vocabulary size."""
    dtype_map = {
        torch.float16: "tl.float16",
        torch.bfloat16: "tl.bfloat16",
        torch.float32: "tl.float32",
    }
    logits = task.io_tensors[0][0]
    return f"""
arg_max_v2_compute(ios, args, tileid, tilecnt, BLOCK_M={task.inner_block["BLOCK_M"]}, BLOCK_N={task.inner_block["BLOCK_N"]}, DTYPE={dtype_map[logits.dtype]})
"""


registry.register_op(op_type="arg_max_v2", compute=arg_max_v2_compute,
                     codegen_func=codegen_arg_max_v2, wire_op_name="ArgMaxV2",
                     device_core="aiv",
                     tiling_spec_key="arg_max_v2.rows",
                     io_policy=OpIOPolicy(external=True, workspace_input_indices=frozenset({1})))

registry.register_op(op_type="cumsum", compute=cumsum_compute,
                     codegen_func=codegen_cumsum, wire_op_name="Cumsum",
                     device_core="aiv",
                     tiling_spec_key="cumsum.rows",
                     io_policy=OpIOPolicy(external=True))
