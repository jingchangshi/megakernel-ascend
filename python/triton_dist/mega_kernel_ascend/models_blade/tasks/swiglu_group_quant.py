# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade SwiGLU group-quant codegen, matching the Ascend ``ops::swiglu_group_quant``
# microscaling path (quant_mode=1): per-32-element E8M0 scale + E4M3 quant.
# ``weight`` is the optional per-row topk weight; ``clamp_limit > 0`` enables
# the gate/up clamp exactly like the C++ kernel's hasClampLimit branch.
from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.swiglu_group_quant import (
    column_pass,
    swiglu_group_quant_compute,
)


def _output_cols(task: OpTask) -> int:
    """Bake the output width in so the kernel's column loop stays static."""
    return int(task.io_tensors[1][0].shape[-1])


def _column_args(task: OpTask) -> str:
    """Bake the vendor's single column pass: uniform blocks plus the tail."""
    cols = _output_cols(task)
    block_n = int(task.inner_block["BLOCK_N"])
    full, tail = column_pass(cols, block_n)
    return f"BLOCK_N={block_n}, N_FULL={full}, BLOCK_N_TAIL={tail}"


def codegen_swiglu_group_quant(task: OpTask) -> str:
    clamp_limit = float(task.extra_params.get("clamp_limit", 0.0))
    has_clamp = 1 if clamp_limit > 0.0 else 0
    has_weight = 1 if len(task.io_tensors[0]) > 1 else 0
    write_origin = 1 if task.extra_params.get("write_origin", True) else 0
    code = (
        f"\nswiglu_group_quant_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"{_column_args(task)}, "
        f"CLAMP_LIMIT={clamp_limit!r}, "
        f"HAS_CLAMP={has_clamp}, HAS_WEIGHT={has_weight}, "
        f"WRITE_ORIGIN={write_origin}, HAS_GROUPS=0, "
        f"N_COLS={_output_cols(task)})\n"
    )
    return code


def codegen_swiglu_group_quant_grouped(task: OpTask) -> str:
    """Grouped (expert-lane) entry: same compute, group_list lane window
    plus the per-expert ready flag output; no per-row weight."""
    clamp_limit = float(task.extra_params.get("clamp_limit", 0.0))
    has_clamp = 1 if clamp_limit > 0.0 else 0
    write_origin = 1 if task.extra_params.get("write_origin", True) else 0
    code = (
        f"\nswiglu_group_quant_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"{_column_args(task)}, "
        f"CLAMP_LIMIT={clamp_limit!r}, "
        f"HAS_CLAMP={has_clamp}, HAS_WEIGHT=0, "
        f"WRITE_ORIGIN={write_origin}, HAS_GROUPS=1, "
        f"N_COLS={_output_cols(task)})\n"
    )
    return code


registry.register_op(
    op_type="swiglu_group_quant",
    compute=swiglu_group_quant_compute,
    codegen_func=codegen_swiglu_group_quant,
    wire_op_name="swiglu_group_quant",
    device_core="aiv",
    tiling_spec_key="swiglu_group_quant.rows",
    # external=True binds every io to its real caller address, so
    # weight_input_indices is never consulted (no Persistent pool here).
    io_policy=OpIOPolicy(external=True))

# Grouped (expert-lane) entry for the MoE layer: ios gains the int64
# group_list + int32 expert_depend inputs and the int32 expert ready
# output; the vendor's expertTileCount tiles stripe the lanes between them
# (tilecnt = min(32, experts)). Same Ascend op name, so the wire stays
# swiglu_group_quant.
registry.register_op(
    op_type="swiglu_group_quant_grouped",
    compute=swiglu_group_quant_compute,
    codegen_func=codegen_swiglu_group_quant_grouped,
    wire_op_name="swiglu_group_quant",
    device_core="aiv",
    tiling_spec_key="swiglu_group_quant.grouped",
    io_policy=OpIOPolicy(external=True))
