# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Codegen and registration for MXFP8 matrix layouts."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.matmul_mxfp8 import matmul_mxfp8_compute, matmul_mxfp8_colmajor_compute


def codegen_matmul_mxfp8(task: OpTask) -> str:
    """Emit the FP32 variant for physical Cube-NZ weight storage."""
    use_two_level_k = (
        task.inner_block["L1_BLOCK_SIZE_K"]
        > task.inner_block["BLOCK_SIZE_K"]
    )
    return f"""
matmul_mxfp8_compute(ios, args, tileid, tilecnt,
                     BLOCK_SIZE_M={task.inner_block["BLOCK_SIZE_M"]},
                     BLOCK_SIZE_N={task.inner_block["BLOCK_SIZE_N"]},
                     BLOCK_SIZE_K={task.inner_block["BLOCK_SIZE_K"]},
                     L1_BLOCK_SIZE_K={task.inner_block["L1_BLOCK_SIZE_K"]},
                     USE_TWO_LEVEL_K={use_two_level_k},
                     WEIGHT_NK=False,
                     WEIGHT_NZ=True,
                     OUTPUT_BF16=False,
                     K_TAIL={int(task.io_tensors[0][0].shape[1]) % task.inner_block["L1_BLOCK_SIZE_K"]},
                     M_SIZE={int(task.io_tensors[0][0].shape[0])},
                     N_SIZE={int(task.io_tensors[1][0].shape[1])},
                     K_SIZE={int(task.io_tensors[0][0].shape[1])})
"""


def codegen_matmul_mxfp8_colmajor(task: OpTask) -> str:
    """Emit the BF16 variant for contiguous model weight ``[N,K]``."""
    use_two_level_k = (
        task.inner_block["L1_BLOCK_SIZE_K"]
        > task.inner_block["BLOCK_SIZE_K"]
    )
    return f"""
matmul_mxfp8_colmajor_compute(ios, args, tileid, tilecnt,
                     BLOCK_SIZE_M={task.inner_block["BLOCK_SIZE_M"]},
                     BLOCK_SIZE_N={task.inner_block["BLOCK_SIZE_N"]},
                     BLOCK_SIZE_K={task.inner_block["BLOCK_SIZE_K"]},
                     L1_BLOCK_SIZE_K={task.inner_block["L1_BLOCK_SIZE_K"]},
                     USE_TWO_LEVEL_K={use_two_level_k},
                     OUTPUT_BF16=True)
"""


registry.register_op(
    op_type="matmul_mxfp8",
    compute=matmul_mxfp8_compute,
    codegen_func=codegen_matmul_mxfp8,
    wire_op_name="matmul_mxfp8",
    device_core="aic",
    tiling_spec_key="matmul_mxfp8.mn.nz",
    io_policy=OpIOPolicy(
        external=True, weight_input_indices=frozenset({1, 3})),
)

registry.register_op(
    op_type="matmul_mxfp8_colmajor",
    compute=matmul_mxfp8_colmajor_compute,
    codegen_func=codegen_matmul_mxfp8_colmajor,
    wire_op_name="matmul_mxfp8_colmajor",
    device_core="aic",
    tiling_spec_key="matmul_mxfp8.mn.nk.colmajor",
    io_policy=OpIOPolicy(
        external=True, weight_input_indices=frozenset({1, 3})),
)
