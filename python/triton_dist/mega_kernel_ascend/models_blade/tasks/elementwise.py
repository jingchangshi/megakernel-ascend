# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade elementwise codegen, laid out like ``mega_triton_kernel.tasks.elementwise``.
# Only the call site differs: blade passes the megakernel locals
# ``(ios, args, tileid, tilecnt)`` where TD passes ``(task_base_info, scoreboard)``.
import torch

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.elementwise import (
    abs_compute, add_compute, add_1d_compute, concat_d_compute, zeros_like_compute)


def codegen_add(task: OpTask) -> str:
    return f"""
add_compute(ios, args, tileid, tilecnt, BLOCK_M={task.inner_block["BLOCK_M"]}, BLOCK_N={task.inner_block["BLOCK_N"]})
"""


def codegen_add_1d(task: OpTask) -> str:
    return f"""
add_1d_compute(ios, args, tileid, tilecnt, BLOCK_N={task.inner_block["BLOCK_N"]})
"""


def codegen_abs(task: OpTask) -> str:
    """Emit row-tiled abs using the dtype selected by the input tensor."""
    dtype_map = {torch.int32: "tl.int32", torch.float32: "tl.float32"}
    input_tensor = task.io_tensors[0][0]
    rows, cols = input_tensor.shape
    # A short, contiguous power-of-two row fits in a single vector tile.
    vector_n = cols if rows == 1 and 0 < cols <= 2048 and (cols & (cols - 1)) == 0 else 0
    return f"""
abs_compute(ios, args, tileid, tilecnt, BLOCK_M={task.inner_block["BLOCK_M"]}, BLOCK_N={task.inner_block["BLOCK_N"]}, DTYPE={dtype_map[input_tensor.dtype]}, VECTOR_N={vector_n})
"""


def codegen_concat_d(task: OpTask) -> str:
    """Emit row-tiled BF16 column concatenation."""
    return f"""
concat_d_compute(ios, args, tileid, tilecnt, BLOCK_M={task.inner_block["BLOCK_M"]}, BLOCK_N={task.inner_block["BLOCK_N"]})
"""


def codegen_zeros_like(task: OpTask) -> str:
    dtype_map = {torch.int32: "tl.int32", torch.bfloat16: "tl.bfloat16"}
    dtype = dtype_map[task.io_tensors[0][0].dtype]
    return f"""
zeros_like_compute(ios, args, tileid, tilecnt, BLOCK_M={task.inner_block["BLOCK_M"]}, BLOCK_N={task.inner_block["BLOCK_N"]}, DTYPE={dtype})
"""


registry.register_op(op_type="add", compute=add_compute,
                     codegen_func=codegen_add, wire_op_name="Add",
                     device_core="aiv",
                     tiling_spec_key="add.rows",
                     io_policy=OpIOPolicy(external=True, requires_bf16_io=True),
                     static_fusion=True,
                     compiler_options={"num_stages": 1})

registry.register_op(op_type="add_1d", compute=add_1d_compute,
                     codegen_func=codegen_add_1d, wire_op_name="Add",
                     device_core="aiv",
                     tiling_spec_key="add.1d",
                     io_policy=OpIOPolicy(external=True, requires_bf16_io=True))

registry.register_op(op_type="abs", compute=abs_compute,
                     codegen_func=codegen_abs, wire_op_name="Abs",
                     device_core="aiv",
                     tiling_spec_key="add.rows",
                     io_policy=OpIOPolicy(external=True))

registry.register_op(op_type="concat_d", compute=concat_d_compute,
                     codegen_func=codegen_concat_d, wire_op_name="ConcatD",
                     device_core="aiv",
                     tiling_spec_key="concat_d.rows",
                     io_policy=OpIOPolicy(external=True, requires_bf16_io=True))

registry.register_op(op_type="zeros_like", compute=zeros_like_compute,
                     codegen_func=codegen_zeros_like, wire_op_name="zeros_like",
                     device_core="aiv",
                     tiling_spec_key="zeros_like.rows",
                     io_policy=OpIOPolicy(external=True))
