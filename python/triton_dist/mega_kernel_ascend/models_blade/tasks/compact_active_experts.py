# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade expert-compaction codegen and registration."""

import torch

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.compact_active_experts import compact_active_experts_compute


def codegen_compact_active_experts(task: OpTask) -> str:
    """Specialize the count dtype and compiled scan width only."""
    dtype_map = {torch.int32: "tl.int32", torch.int64: "tl.int64"}
    counts = task.io_tensors[0][0]
    return f"""
compact_active_experts_compute(ios, args, tileid, tilecnt, BLOCK_N={task.inner_block["BLOCK_N"]}, DTYPE={dtype_map[counts.dtype]})
"""


registry.register_op(
    op_type="compact_active_experts",
    compute=compact_active_experts_compute,
    codegen_func=codegen_compact_active_experts,
    wire_op_name="CompactActiveExperts",
    device_core="aiv",
    tiling_spec_key="compact_active_experts.single",
    io_policy=OpIOPolicy(external=True),
)
