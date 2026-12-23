# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for BF16-to-FP8 DynamicQuantV2."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.dynamic_quant_v2 import dynamic_quant_v2_compute, dynamic_quant_v2_indexer_compute
from ..tiling.ops.dynamic_quant_v2 import DYNAMIC_QUANT_V2


def codegen_dynamic_quant_v2(task: OpTask) -> str:
    """Generate the fixed-IO FP8 Blade call with a compile-time mode."""
    mode = task.extra_params.get("is_symmetrical", False)
    if type(mode) not in (bool, int) or mode not in (0, 1):
        raise ValueError("is_symmetrical must be bool or integer 0/1")
    return (
        "\ndynamic_quant_v2_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']}, "
        f"IS_SYMMETRICAL={bool(mode)})\n"
    )


# Connect the builder's operator name to its compute entry, code generator,
# and row-tiling specification.
registry.register_op(
    op_type="dynamic_quant_v2",
    compute=dynamic_quant_v2_compute,
    codegen_func=codegen_dynamic_quant_v2,
    wire_op_name="dynamic_quant_v2",
    device_core="aiv",
    tiling_spec_key="dynamic_quant_v2.rows",
    io_policy=OpIOPolicy(external=True),
)


def codegen_dynamic_quant_v2_indexer(task: OpTask) -> str:
    m = int(task.io_tensors[0][0].shape[0])
    rows, extra = divmod(m, min(m, DYNAMIC_QUANT_V2.default_cores))
    return (
        "\ndynamic_quant_v2_indexer_compute(ios, args, tileid, tilecnt, "
        f"BASE_ROWS={rows}, EXTRA_ROWS={extra})\n"
    )


registry.register_op(
    op_type="dynamic_quant_v2_indexer",
    compute=dynamic_quant_v2_indexer_compute,
    codegen_func=codegen_dynamic_quant_v2_indexer,
    wire_op_name="dynamic_quant_v2",
    device_core="aiv",
    tiling_spec_key="dynamic_quant_v2.rows",
    io_policy=OpIOPolicy(external=True),
)
