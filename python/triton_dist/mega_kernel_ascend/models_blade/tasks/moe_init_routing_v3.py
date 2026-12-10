# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for pre-sorted MXFP8 routing."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.moe_init_routing_v3 import moe_init_routing_v3_compute
from ..tiling.ops.moe_init_routing_v3 import routing_column_window


def codegen_moe_init_routing_v3(task: OpTask) -> str:
    width = task.inner_block["BLOCK_H"]
    x, ids = task.io_tensors[0][:2]
    block = task.inner_block
    batch, last_batch = block["INDEX_BATCH"], block["LAST_INDEX_BATCH"]
    cols, last = block["COLUMN_SPAN"], block["LAST_COLUMN_SPAN"]
    window = routing_column_window(cols, last)
    return (
        "moe_init_routing_v3_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_H={width}, "
        f"T={x.shape[0]}, H={x.shape[1]}, K={ids.shape[1]}, CORES={block['CORE_COUNT']}, "
        f"BATCH={batch}, LAST_BATCH={last_batch}, INDEX_BLOCK={1 << (max(batch, last_batch) - 1).bit_length()}, "
        f"COLUMN_WINDOW={window})"
    )


registry.register_op(
    op_type="moe_init_routing_v3",
    compute=moe_init_routing_v3_compute,
    codegen_func=codegen_moe_init_routing_v3,
    wire_op_name="moe_init_routing_v3",
    device_core="aiv",
    tiling_spec_key="moe_init_routing_v3.rows",
    io_policy=OpIOPolicy(external=True),
    opgraph_omit_attrs=False,
    opgraph_omit_deps=False,
)
