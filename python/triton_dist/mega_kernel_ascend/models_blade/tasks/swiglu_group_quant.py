# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade SwiGLU group-quant codegen, matching the Ascend ``ops::swiglu_group_quant``
# microscaling path (quant_mode=1): per-32-element E8M0 scale + E4M3 quant.
# ``weight`` is the optional per-row topk weight; ``clamp_limit > 0`` enables
# the gate/up clamp exactly like the C++ kernel's hasClampLimit branch.
from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.swiglu_group_quant import swiglu_group_quant_compute


def codegen_swiglu_group_quant(task: OpTask) -> str:
    clamp_limit = float(task.extra_params.get("clamp_limit", 0.0))
    has_clamp = 1 if clamp_limit > 0.0 else 0
    has_weight = 1 if len(task.io_tensors[0]) > 1 else 0
    write_origin = 1 if task.extra_params.get("write_origin", True) else 0
    code = (
        f"\nswiglu_group_quant_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']}, "
        f"CLAMP_LIMIT={clamp_limit!r}, "
        f"HAS_CLAMP={has_clamp}, HAS_WEIGHT={has_weight}, "
        f"WRITE_ORIGIN={write_origin})\n"
    )
    return code


registry.register_op(
    op_type="swiglu_group_quant",
    compute=swiglu_group_quant_compute,
    codegen_func=codegen_swiglu_group_quant,
    wire_op_name="swiglu_group_quant",
    tiling_spec_key="swiglu_group_quant.rows",
    # external=True binds every io to its real caller address, so
    # weight_input_indices is never consulted (no Persistent pool here).
    io_policy=OpIOPolicy(external=True))
