# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade task registration for the Ascend-C-compatible matmul_rope op."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.matmul_rope import matmul_rope_compute


def codegen_matmul_rope(task: OpTask) -> str:
    """Emit only compiled InnerBlock values; geometry remains runtime data."""
    block = task.inner_block
    return f"""
matmul_rope_compute(
    ios, args, tileid, tilecnt,
    BLOCK_SIZE_M={block["BLOCK_SIZE_M"]},
    BLOCK_SIZE_N={block["BLOCK_SIZE_N"]},
    BLOCK_SIZE_K={block["BLOCK_SIZE_K"]},
    BLOCK_ROPE={block["BLOCK_ROPE"]})
"""


registry.register_op(
    op_type="matmul_rope",
    compute=matmul_rope_compute,
    codegen_func=codegen_matmul_rope,
    wire_op_name="matmul_rope",
    device_core="mix",
    tiling_spec_key="matmul_rope.token_heads",
    io_policy=OpIOPolicy(
        external=True,
        weight_input_indices=frozenset({1}),
    ),
)
