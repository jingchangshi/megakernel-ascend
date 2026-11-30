# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for MoE routing sort + token-count metadata.

The op is a whole-array sort plus full-expert histogram metadata:
exactly one tile, runtime tiling state packed in args (N, TOP_K,
EXPERT_START, EXPERT_END -- the AscendC ``n`` / ``k`` / ``expertStart``
/ ``expertEnd`` tiling fields -- plus the reserved single-core VBS
work split), and compiled widths (BLOCK_SORT /
BLOCK_E) derived by the tiling spec and delivered through
``task.inner_block``. One compiled kernel serves any TOP_K and any
expert shard.
"""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.moe_sort_expertidx_and_token_count import (
    moe_sort_expertidx_and_token_count_compute,
)


def codegen_moe_sort_expertidx_and_token_count(task: OpTask) -> str:
    """Inline the spec-derived compiled widths from ``task.inner_block``.

    Runtime tiling state (N, TOP_K and the expert shard) stays in packed
    args of the moe_sort_expertidx.1d contract; no TOP_K or shard-width
    recompilation exists.

    """
    inner = task.inner_block
    return (
        "\nmoe_sort_expertidx_and_token_count_compute(ios, args, tileid, "
        f"tilecnt, BLOCK_SORT={inner['BLOCK_SORT']}, "
        f"BLOCK_E={inner['BLOCK_E']})\n"
    )


registry.register_op(
    op_type="moe_sort_expertidx_and_token_count",
    compute=moe_sort_expertidx_and_token_count_compute,
    codegen_func=codegen_moe_sort_expertidx_and_token_count,
    wire_op_name="moe_sort_expertidx_and_token_count",
    device_core="aiv",
    tiling_spec_key="moe_sort_expertidx.1d",
    io_policy=OpIOPolicy(external=True),
)
