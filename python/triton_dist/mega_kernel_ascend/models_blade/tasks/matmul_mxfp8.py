# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Codegen and registration for contiguous MXFP8 matmul layouts."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.matmul_mxfp8 import matmul_mxfp8_compute


def _codegen_matmul_mxfp8(task: OpTask, *, weight_nk: bool) -> str:
    """Emit one MXFP8 call with its compiled block and weight orientation."""
    return f"""
matmul_mxfp8_compute(ios, args, tileid, tilecnt,
                     BLOCK_SIZE_M={task.inner_block["BLOCK_SIZE_M"]},
                     BLOCK_SIZE_N={task.inner_block["BLOCK_SIZE_N"]},
                     BLOCK_SIZE_K={task.inner_block["BLOCK_SIZE_K"]},
                     WEIGHT_NK={weight_nk},
                     WEIGHT_NZ={len(task.io_tensors[0][1].shape) == 4},
                     OUTPUT_BF16={weight_nk})
"""


def codegen_matmul_mxfp8(task: OpTask) -> str:
    """Emit the contiguous logical weight ``[K, N]`` variant."""
    return _codegen_matmul_mxfp8(task, weight_nk=False)


def codegen_matmul_mxfp8_colmajor(task: OpTask) -> str:
    """Emit the contiguous model weight ``[N, K]`` variant."""
    return _codegen_matmul_mxfp8(task, weight_nk=True)


registry.register_op(
    op_type="matmul_mxfp8",
    compute=matmul_mxfp8_compute,
    codegen_func=codegen_matmul_mxfp8,
    wire_op_name="matmul_mxfp8",
    tiling_spec_key="matmul_mxfp8.mn.kn",
    io_policy=OpIOPolicy(
        external=True, weight_input_indices=frozenset({1, 3})),
)

registry.register_op(
    op_type="matmul_mxfp8_colmajor",
    compute=matmul_mxfp8_compute,
    codegen_func=codegen_matmul_mxfp8_colmajor,
    wire_op_name="matmul_mxfp8_colmajor",
    tiling_spec_key="matmul_mxfp8.mn.nk.colmajor",
    io_policy=OpIOPolicy(
        external=True, weight_input_indices=frozenset({1, 3})),
)
