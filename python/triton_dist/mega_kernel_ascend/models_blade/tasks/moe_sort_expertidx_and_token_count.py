# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for MoE routing sort + token-count metadata.

The op is a whole-array sort plus full-expert histogram metadata:
exactly one tile, runtime tiling state packed in args (N, TOP_K,
EXPERT_START, EXPERT_END -- the AscendC ``n`` / ``k`` / ``expertStart``
/ ``expertEnd`` tiling fields -- plus the reserved single-core VBS
work split), and compiled widths (BLOCK_SORT /
BLOCK_E) derived by the tiling spec and delivered through
``task.inner_block``. The generic kernel serves any TOP_K and expert
shard; the short top-8 specialization uses the input tensor shape when
it is available.
"""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.moe_sort_expertidx_and_token_count import (
    moe_sort_expertidx_and_token_count_compute,
)


def codegen_moe_sort_expertidx_and_token_count(task: OpTask) -> str:
    """Inline the spec-derived compiled widths from ``task.inner_block``.

    Packed args are shared by both implementations. Only top-8 inputs
    with at most 32 routes and an available 2-D input shape can use the
    Ascend 950 specialization; tasks without shape metadata use the
    generic path. SHORT_N and LOG_N are always emitted (0 for the generic
    path) so the registry contract sees every constexpr parameter.
    """
    inner = task.inner_block
    short_n = 0
    log_n = 0
    inputs = task.io_tensors[0] if task.io_tensors else ()
    shape = inputs[0].shape if inputs else ()
    if shape is not None and len(shape) == 2:
        tokens, top_k = shape
        routes = tokens * top_k
        if top_k == 8 and 0 < routes <= 32:
            short_n = routes
            log_n = (routes - 1).bit_length()
    return (
        "\nmoe_sort_expertidx_and_token_count_compute(ios, args, tileid, "
        f"tilecnt, BLOCK_SORT={inner['BLOCK_SORT']}, "
        f"BLOCK_E={inner['BLOCK_E']}, "
        f"SHORT_N={short_n}, LOG_N={log_n})\n"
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
