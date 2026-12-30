# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L1-A deterministic operator capability catalog and device artifact emission.

Depends ONLY on L0 target types and L1-A domain modules. Never imports ir,
planning, scheduling, runtime, serving, models, core.*, or os.environ.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping, Union

from ..target.spec import DType
from .contracts import (
    DeviceArtifact,
    RegionProblem,
    UnsupportedRegion,
    VariantRef,
    VariantSolution,
)
from .elementwise import resolve_add, resolve_row_elementwise
from .matmul import (
    resolve_dense_matmul,
    resolve_matmul_rope,
    resolve_matmul_transpose,
    resolve_mxfp8_matmul,
    resolve_w4a8_matmul,
)
from .moe_attn_comm import (
    resolve_all_gather,
    resolve_all_reduce,
    resolve_ascendc_collective,
    resolve_moe_or_attention,
)
from .norm_quant_act import resolve_norm_quant_act

_ELEMENTWISE_ROW_SPECS: Mapping[str, tuple[tuple[DType, ...], frozenset[int]]] = {
    "abs": ((DType.BF16, DType.INT32, DType.FP32), frozenset()),
    "zeros_like": ((DType.BF16, DType.INT32, DType.INT64), frozenset()),
    "equal_scalar_1d": ((DType.INT8, DType.UINT8, DType.INT32), frozenset()),
    "select_v2": ((DType.BF16, DType.INT32), frozenset()),
    "concat_d": ((DType.BF16, DType.INT32), frozenset()),
    "arg_max_v2": ((DType.INT32, DType.INT64), frozenset()),
    "gather_v2": ((DType.BF16, DType.FP32, DType.INT32), frozenset({0})),
    "index_rows": ((DType.BF16, DType.INT32, DType.INT64), frozenset({0})),
    "index_3d": ((DType.BF16, DType.INT32), frozenset({0})),
    "scatter_update": ((DType.BF16, DType.FP32, DType.FP8_E4M3, DType.UINT8), frozenset()),
    "scatter_update_scalar": ((DType.INT32, DType.INT64, DType.BF16), frozenset()),
}

_NORM_QUANT_ACT_OPS = frozenset({
    "rms_norm",
    "add_rms_norm",
    "layer_norm_v4",
    "dynamic_mx_quant",
    "dynamic_quant_v2",
    "rms_norm_dynamic_mxfp8",
    "rms_norm_rope_scatter",
    "indexer_rope",
    "silu_mul_up",
    "swiglu",
    "swiglu_group_quant",
})

_W4A8_OPS = frozenset({
    "matmul_w4a8",
    "grouped_matmul_w4a8",
    "grouped_matmul_w4a8_swiglu_quant",
    "grouped_matmul_gateup_swiglu_ub",
    "grouped_matmul_finalize_ub",
})

_MOE_ATTN_OPS = frozenset({
    "moe_gating_topk",
    "moe_sort_expertidx_and_token_count",
    "moe_init_routing_v3",
    "moe_finalize_routing_v2",
    "compact_active_experts",
    "quant_lightning_indexer",
    "kv_quant_sparse_flash_attention",
})

_EP_COLLECTIVE_OPS = frozenset({
    "moe_metadata_exchange",
    "moe_dispatch",
    "moe_combine",
})

SUPPORTED_OPS: frozenset[str] = (
    frozenset({
        "matmul",
        "matmul_colmajor",
        "matmul_lmhead",
        "matmul_f32_bf16",
        "matmul_mxfp8",
        "matmul_mxfp8_colmajor",
        "matmul_rope",
        "matmul_transpose",
        "add",
        "all_reduce",
        "all_gather",
    })
    | frozenset(_ELEMENTWISE_ROW_SPECS)
    | _NORM_QUANT_ACT_OPS
    | _W4A8_OPS
    | _MOE_ATTN_OPS
    | _EP_COLLECTIVE_OPS
)


_ASCENDC_SPEC_KEYS: Mapping[str, str] = {
    "matmul": "ascendc_matmulA5.rows",
    "matmul_colmajor": "ascendc_matmulA5.rows",
    "matmul_lmhead": "ascendc_matmul_lmheadA5.rows",
    "matmul_f32_bf16": "ascendc_matmulA5_f32_bf16.rows",
    "matmul_mxfp8": "ascendc_matmul_mxfp8.rows",
    "matmul_mxfp8_colmajor": "ascendc_matmulA5_fp8_transB.rows",
    "matmul_rope": "ascendc_matmul_rope.rows",
    "matmul_transpose": "ascendc_matmul_transpose.rows",
    "grouped_matmul_w4a8": "ascendc_grouped_matmul_w4a8.rows",
    "grouped_matmul_gateup_swiglu_ub": "ascendc_grouped_matmul_gateup_swiglu_w4a8.rows",
    "add": "ascendc_add.rows",
    "abs": "ascendc_abs.rows",
    "zeros_like": "ascendc_zeros_like.rows",
    "equal_scalar_1d": "ascendc_equal.rows",
    "select_v2": "ascendc_select_v2.rows",
    "concat_d": "ascendc_concat_d.rows",
    "arg_max_v2": "ascendc_arg_max_v2.rows",
    "gather_v2": "ascendc_gather_v2.rows",
    "index_rows": "ascendc_index.rows",
    "index_3d": "ascendc_index_3d.rows",
    "scatter_update": "ascendc_scatter_update.rows",
    "scatter_update_scalar": "ascendc_scatter_update_scalar.rows",
    "rms_norm": "ascendc_rms_norm.rows",
    "add_rms_norm": "ascendc_add_rms_norm.rows",
    "layer_norm_v4": "ascendc_layer_norm_v4_a5.rows",
    "dynamic_mx_quant": "ascendc_dynamic_mx_quant.rows",
    "dynamic_quant_v2": "ascendc_dynamic_quant_v2.rows",
    "rms_norm_dynamic_mxfp8": "ascendc_rms_norm_dynamic_mxfp8.rows",
    "rms_norm_rope_scatter": "ascendc_rms_norm_rope_scatter.rows",
    "indexer_rope": "ascendc_indexer_rope.rows",
    "swiglu": "ascendc_swiglu_forward_2d.rows",
    "swiglu_group_quant": "ascendc_swiglu_group_quant.rows",
    "moe_gating_topk": "ascendc_moe_gating_topk.rows",
    "moe_sort_expertidx_and_token_count": "ascendc_moe_sort_expertidx_and_token_count.rows",
    "moe_init_routing_v3": "ascendc_moe_init_routing_v3.rows",
    "moe_finalize_routing_v2": "ascendc_moe_finalize_routing_v2.rows",
    "quant_lightning_indexer": "ascendc_quant_lightning_indexer.rows",
    "kv_quant_sparse_flash_attention": "ascendc_kv_quant_sparse_flash_attention.rows",
    "all_reduce": "ascendc_all_reduce.rows",
    "all_gather": "ascendc_all_gather.rows",
    "moe_metadata_exchange": "ascendc_moe_metadata_exchange.rows",
    "moe_dispatch": "ascendc_moe_dispatch.rows",
    "moe_combine": "ascendc_moe_combine.rows",
}


def _resolve_ascendc(problem: RegionProblem) -> Union[VariantSolution, UnsupportedRegion]:
    """Probe the real AscendC host tiling plugin and native extension when present."""
    from .contracts import RegionTensor, WorkspaceSpec, task_cost_for_core_mode
    from .tiling_core import resolve_with_plugin
    from ..target import DType, MemoryPool

    if problem.op in ("all_reduce", "all_gather", "moe_metadata_exchange", "moe_dispatch", "moe_combine"):
        return resolve_ascendc_collective(problem)
    spec_key = _ASCENDC_SPEC_KEYS.get(problem.op)
    if spec_key is None:
        return UnsupportedRegion(
            problem.region_id,
            problem.op,
            f"operator {problem.op!r} has no AscendC tiling plugin",
            "ascendc_op_unsupported",
        )
    budget = problem.constraints.get("core_group_budget")
    intended_bd = int(budget) if budget is not None else problem.target.aic_count

    if problem.op == "matmul_rope":
        if len(problem.inputs) != 4 or len(problem.outputs) != 1:
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                "ascendc matmul_rope requires 4 inputs (x, w, sin, cos) and 1 output (y)",
                "arity",
            )
        x, w, sin_t, cos_t = problem.inputs
        y = problem.outputs[0]
        if len(x.shape) != 2 or len(w.shape) != 3 or len(sin_t.shape) != 2 or len(cos_t.shape) != 2 or len(y.shape) != 3:
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                "ascendc matmul_rope requires x[B,H*(K+R)], w[H,K,N], sin/cos[B,R], y[B,H,N+R]",
                "shape",
            )
        bs = int(x.shape[0])
        heads, matmul_k = int(w.shape[0]), int(w.shape[1])
        ws_desc = RegionTensor(name="matmul_rope_workspace", shape=(bs, heads * matmul_k), dtype=DType.BF16)
        res, err = resolve_with_plugin(
            problem,
            spec_key,
            op_type="ascendc_matmul_rope",
            inputs=problem.inputs,
            outputs=(y, ws_desc),
            semantic_attrs=dict(problem.attrs),
            intended_block_dim=intended_bd,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        # Native AscendC matmul_rope 6-port ABI: [x, w, sin, cos, y, workspace].
        workspaces = (
            WorkspaceSpec(
                name="matmul_rope_workspace",
                pool=MemoryPool.RECYCLABLE_GM,
                nbytes=max(64, bs * heads * matmul_k * 2),
                role="scratch",
                io_position="after_outputs",
            ),
        )
        ref = VariantRef(
            op=problem.op,
            provider="ascendc",
            variant_id="ascendc.matmul_rope.v1",
            core_mode="mix",
            inner_block=dict(resolved.selection.inner_block),
        )
        return VariantSolution(
            ref=ref,
            tile_count=int(resolved.runtime.tilecnt),
            tile_geometry=dict(resolved.selection.tile_geometry),
            packed_args=resolved.packed_args,
            access_windows=windows,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("mix", moe_affinity=bool(problem.constraints.get("moe_affinity", True))),
            workspaces=workspaces,
            is_collective=False,
            co_resident_group=None,
        )

    res, err = resolve_with_plugin(
        problem,
        spec_key,
        op_type=spec_key.split(".", 1)[0],
        semantic_attrs=dict(problem.attrs),
        intended_block_dim=intended_bd,
    )
    if err is not None:
        return err
    resolved, windows, res_fp = res
    core_mode = "mix" if problem.op in (
        "matmul_rope",
        "quant_lightning_indexer",
        "kv_quant_sparse_flash_attention",
        "grouped_matmul_w4a8",
        "grouped_matmul_gateup_swiglu_ub",
        "grouped_matmul_finalize_ub",
    ) else ("aic" if res_fp.engine == "aic" else "aiv")
    ref = VariantRef(
        op=problem.op,
        provider="ascendc",
        variant_id=f"ascendc.{problem.op}.v1",
        core_mode=core_mode,  # type: ignore[arg-type]
        inner_block=dict(resolved.selection.inner_block),
    )
    return VariantSolution(
        ref=ref,
        tile_count=int(resolved.runtime.tilecnt),
        tile_geometry=dict(resolved.selection.tile_geometry),
        packed_args=resolved.packed_args,
        access_windows=windows,
        resources=res_fp,
        task_cost=task_cost_for_core_mode(core_mode, moe_affinity=bool(problem.constraints.get("moe_affinity", True))),  # type: ignore[arg-type]
        is_collective=False,
        co_resident_group=None,
    )


def _resolve_td(problem: RegionProblem) -> Union[VariantSolution, UnsupportedRegion]:
    op = problem.op
    if op == "matmul":
        return resolve_dense_matmul(problem, colmajor_b=False)
    if op in ("matmul_colmajor", "matmul_lmhead"):
        return resolve_dense_matmul(problem, colmajor_b=True)
    if op == "matmul_f32_bf16":
        return resolve_dense_matmul(problem, colmajor_b=True, out_fp32=True)
    if op == "matmul_mxfp8":
        return resolve_mxfp8_matmul(problem, colmajor_b=False)
    if op == "matmul_mxfp8_colmajor":
        return resolve_mxfp8_matmul(problem, colmajor_b=True)
    if op == "matmul_rope":
        return resolve_matmul_rope(problem)
    if op == "matmul_transpose":
        return resolve_matmul_transpose(problem)
    if op in _W4A8_OPS:
        return resolve_w4a8_matmul(problem)
    if op == "add":
        return resolve_add(problem)
    if op in _ELEMENTWISE_ROW_SPECS:
        dtypes, bcast = _ELEMENTWISE_ROW_SPECS[op]
        return resolve_row_elementwise(problem, allowed_dtypes=dtypes, broadcast_inputs=bcast)
    if op in _NORM_QUANT_ACT_OPS:
        return resolve_norm_quant_act(problem)
    if op == "all_reduce":
        return resolve_all_reduce(problem)
    if op == "all_gather":
        return resolve_all_gather(problem)
    if op in _MOE_ATTN_OPS:
        return resolve_moe_or_attention(problem)
    return UnsupportedRegion(
        region_id=problem.region_id,
        op=op,
        reason=f"operator {op!r} is not implemented in L1-A catalog",
        failed_predicate="catalog_membership",
    )


def resolve_region(problem: RegionProblem) -> Union[VariantSolution, UnsupportedRegion]:
    """Resolve one RegionProblem to a concrete VariantSolution or explainable UnsupportedRegion."""
    provider = problem.constraints.get("provider")
    if provider == "ascendc":
        return _resolve_ascendc(problem)
    if provider == "td":
        if problem.op in _EP_COLLECTIVE_OPS:
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                f"operator {problem.op!r} is AscendC-only and has no TD implementation",
                "td_ep_unsupported",
            )
        return _resolve_td(problem)
    if provider is None:
        if problem.op in _EP_COLLECTIVE_OPS:
            return resolve_ascendc_collective(problem)
        return _resolve_td(problem)
    if provider == "auto":
        asc = _resolve_ascendc(problem)
        if not isinstance(asc, UnsupportedRegion):
            return asc
        if problem.op in _EP_COLLECTIVE_OPS:
            return asc
        return _resolve_td(problem)
    return UnsupportedRegion(problem.region_id, problem.op, f"unknown provider {provider!r}", "provider")


_TD_COMPILER_OPTIONS: Mapping[str, Mapping[str, object]] = {
    "matmul_colmajor": {"unit_flag": False, "disable_hivm_auto_inject_sync": True},
    "matmul_f32_bf16": {"unit_flag": False, "disable_hivm_auto_inject_sync": True},
    "matmul_mxfp8": {"disable_hivm_auto_inject_sync": True},
    "matmul_mxfp8_colmajor": {"disable_hivm_auto_inject_sync": True},
    "grouped_matmul_w4a8": {"disable_hivm_auto_inject_sync": True},
    "grouped_matmul_w4a8_swiglu_quant": {"disable_hivm_auto_inject_sync": True},
    "grouped_matmul_gateup_swiglu_ub": {"disable_hivm_auto_inject_sync": True},
    "grouped_matmul_finalize_ub": {"disable_hivm_auto_inject_sync": True},
    "add": {"num_stages": 1},
    "add_rms_norm": {"enable_fp_fusion": False},
    "rms_norm_dynamic_mxfp8": {"disable_hivm_auto_inject_sync": True},
    "all_reduce": {"disable_hivm_auto_inject_sync": True},
    "kv_quant_sparse_flash_attention": {
        "enable_auto_bind_sub_block": False,
        "enable_preload": False,
        "sanitize_overflow": False,
        "disable_hivm_auto_inject_sync": True,
    },
}

_KERNEL_SYMBOLS: Mapping[str, tuple[str, str, str]] = {
    "matmul": ("matmul_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.matmul:matmul_compute"),
    "matmul_colmajor": ("matmul_colmajor_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.matmul:matmul_colmajor_compute"),
    "matmul_lmhead": ("matmul_lmhead_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.matmul:matmul_lmhead_compute"),
    "matmul_f32_bf16": ("matmul_f32_bf16_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.matmul_f32_bf16:matmul_f32_bf16_compute"),
    "matmul_mxfp8": ("mxfp8_pipeline", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.matmul_mxfp8:mxfp8_pipeline"),
    "matmul_mxfp8_colmajor": ("mxfp8_pipeline", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.matmul_mxfp8:mxfp8_pipeline"),
    "matmul_rope": ("matmul_rope_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.matmul_rope:matmul_rope_compute"),
    "matmul_transpose": ("matmul_transpose_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.matmul:matmul_transpose_compute"),
    "matmul_w4a8": ("batchmatmul_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.batchmatmul:batchmatmul_compute"),
    "grouped_matmul_w4a8": ("grouped_matmul_w4a8_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.grouped_matmul_w4a8:grouped_matmul_w4a8_compute"),
    "grouped_matmul_w4a8_swiglu_quant": ("grouped_matmul_w4a8_swiglu_quant_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.grouped_matmul_w4a8_swiglu_quant:grouped_matmul_w4a8_swiglu_quant_compute"),
    "grouped_matmul_gateup_swiglu_ub": ("grouped_matmul_gateup_swiglu_ub_w4a8_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.grouped_matmul_gateup_swiglu_ub_w4a8:grouped_matmul_gateup_swiglu_ub_w4a8_compute"),
    "grouped_matmul_finalize_ub": ("grouped_matmul_finalize_ub_w4a8_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.grouped_matmul_finalize_ub_w4a8:grouped_matmul_finalize_ub_w4a8_compute"),
    "add": ("add_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.elementwise:add_compute"),
    "abs": ("abs_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.elementwise:abs_compute"),
    "zeros_like": ("zeros_like_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.elementwise:zeros_like_compute"),
    "equal_scalar_1d": ("equal_scalar_1d_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.equal:equal_scalar_1d_compute"),
    "select_v2": ("select_v2_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.select_v2:select_v2_compute"),
    "concat_d": ("concat_d_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.elementwise:concat_d_compute"),
    "arg_max_v2": ("arg_max_v2_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.reduction:arg_max_v2_compute"),
    "gather_v2": ("gather_v2_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.gather_v2:gather_v2_compute"),
    "index_rows": ("index_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.index:index_compute"),
    "index_3d": ("index_3d_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.index_3d:index_3d_compute"),
    "scatter_update": ("scatter_update_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.scatter_update:scatter_update_compute"),
    "scatter_update_scalar": ("scatter_update_scalar_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.scatter_update_scalar:scatter_update_scalar_compute"),
    "rms_norm": ("rms_norm_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.norm:rms_norm_compute"),
    "add_rms_norm": ("add_rms_norm_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.norm:add_rms_norm_compute"),
    "layer_norm_v4": ("layer_norm_v4_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.layer_norm_v4:layer_norm_v4_compute"),
    "dynamic_mx_quant": ("dynamic_mx_quant_rows_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.dynamic_mx_quant:dynamic_mx_quant_rows_compute"),
    "dynamic_quant_v2": ("dynamic_quant_v2_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.dynamic_quant_v2:dynamic_quant_v2_compute"),
    "rms_norm_dynamic_mxfp8": ("rms_norm_dynamic_mxfp8_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.rms_norm_dynamic_mxfp8:rms_norm_dynamic_mxfp8_compute"),
    "rms_norm_rope_scatter": ("rms_norm_rope_scatter_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.norm:rms_norm_rope_scatter_compute"),
    "indexer_rope": ("indexer_rope_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.norm:indexer_rope_compute"),
    "silu_mul_up": ("silu_mul_up_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.elementwise:silu_mul_up_compute"),
    "swiglu": ("swiglu_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.swiglu:swiglu_compute"),
    "swiglu_group_quant": ("swiglu_group_quant_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.swiglu_group_quant:swiglu_group_quant_compute"),
    "moe_gating_topk": ("moe_gating_topk_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.moe_gating_topk:moe_gating_topk_compute"),
    "moe_sort_expertidx_and_token_count": ("moe_sort_expertidx_and_token_count_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.moe_sort_expertidx_and_token_count:moe_sort_expertidx_and_token_count_compute"),
    "moe_init_routing_v3": ("moe_init_routing_v3_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.moe_init_routing_v3:moe_init_routing_v3_compute"),
    "moe_finalize_routing_v2": ("moe_finalize_routing_v2_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.moe_finalize_routing_v2:moe_finalize_routing_v2_compute"),
    "compact_active_experts": ("compact_active_experts_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.compact_active_experts:compact_active_experts_compute"),
    "quant_lightning_indexer": ("quant_lightning_indexer_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.quant_lightning_indexer:quant_lightning_indexer_compute"),
    "kv_quant_sparse_flash_attention": ("kv_quant_sparse_flash_attention_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.kv_quant_sparse_flash_attention:kv_quant_sparse_flash_attention_compute"),
    "all_reduce": ("allreduce_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.allreduce:allreduce_compute"),
    "all_gather": ("all_gather_compute", "inline_triton", "triton_dist.mega_kernel_ascend.kernels.all_gather:all_gather_compute"),
    "moe_metadata_exchange": ("dtile_ascendc_moe_metadata_exchange", "ascendc_extern", "triton_dist.mega_kernel_ascend.kernels.ascendc.device:call"),
    "moe_dispatch": ("dtile_ascendc_moe_dispatch", "ascendc_extern", "triton_dist.mega_kernel_ascend.kernels.ascendc.device:call"),
    "moe_combine": ("dtile_ascendc_moe_combine", "ascendc_extern", "triton_dist.mega_kernel_ascend.kernels.ascendc.device:call"),
}

# Exact AscendC device symbols registered in kernels/ascendc/device.py::CORE_TYPE.
_ASCENDC_DEVICE_SYMBOLS: Mapping[str, str] = {
    "abs": "dtile_ascendc_abs",
    "add": "dtile_ascendc_add",
    "add_rms_norm": "dtile_ascendc_add_rms_norm",
    "all_gather": "dtile_ascendc_all_gather",
    "all_reduce": "dtile_ascendc_all_reduce",
    "arg_max_v2": "dtile_ascendc_arg_max_v2",
    "concat_d": "dtile_ascendc_concat_D",
    "dynamic_mx_quant": "dtile_ascendc_dynamic_mx_quant",
    "dynamic_quant_v2": "dtile_ascendc_dynamic_quant_v2",
    "equal_scalar_1d": "dtile_ascendc_equal",
    "gather_v2": "dtile_ascendc_gather_v2",
    "grouped_matmul_w4a8": "dtile_ascendc_grouped_matmul_w4a8",
    "grouped_matmul_w4a8_swiglu_quant": "dtile_ascendc_grouped_matmul_w4a8_swiglu",
    "grouped_matmul_gateup_swiglu_ub": "dtile_ascendc_grouped_matmul_w4a8_swiglu_ub",
    "grouped_matmul_finalize_ub": "dtile_ascendc_grouped_matmul_w4a8_finalize_ub",
    "index_rows": "dtile_ascendc_index",
    "index_3d": "dtile_ascendc_index",
    "indexer_rope": "dtile_ascendc_indexer_rope",
    "kv_quant_sparse_flash_attention": "dtile_ascendc_kv_quant_sparse_flash_attention",
    "layer_norm_v4": "dtile_ascendc_layer_norm_v4_a5",
    "matmul": "dtile_ascendc_matmulA5",
    "matmul_colmajor": "dtile_ascendc_matmulA5",
    "matmul_f32_bf16": "dtile_ascendc_matmulA5_f32_bf16",
    "matmul_lmhead": "dtile_ascendc_matmul_lmheadA5",
    "matmul_mxfp8": "dtile_ascendc_matmul_mxfp8",
    "matmul_mxfp8_colmajor": "dtile_ascendc_matmulA5_fp8_transB",
    "matmul_rope": "dtile_ascendc_matmul_rope",
    "matmul_transpose": "dtile_ascendc_matmul_transpose",
    "moe_combine": "dtile_ascendc_moe_combine",
    "moe_dispatch": "dtile_ascendc_moe_dispatch",
    "moe_finalize_routing_v2": "dtile_ascendc_moe_finalize_routing_v2",
    "moe_gating_topk": "dtile_ascendc_moe_gating_topk",
    "moe_init_routing_v3": "dtile_ascendc_moe_init_routing_v3",
    "moe_metadata_exchange": "dtile_ascendc_moe_metadata_exchange",
    "moe_sort_expertidx_and_token_count": "dtile_ascendc_moe_sort_expertidx_and_token_count",
    "quant_lightning_indexer": "dtile_ascendc_quant_lightning_indexer",
    "rms_norm": "dtile_ascendc_rms_norm",
    "rms_norm_dynamic_mxfp8": "dtile_ascendc_rms_norm_dynamic_mxfp8",
    "rms_norm_rope_scatter": "dtile_ascendc_rms_norm_rope_scatter",
    "scatter_update": "dtile_ascendc_scatter_update",
    "scatter_update_scalar": "dtile_ascendc_scatter_update_scalar",
    "select_v2": "dtile_ascendc_select_v2",
    "swiglu": "dtile_ascendc_swiglu_forward_2d",
    "swiglu_group_quant": "dtile_ascendc_swiglu_group_quant",
    "zeros_like": "dtile_ascendc_zeros_like",
}


# Expert-lane ops participating in driver.cpp::prepareInactiveExperts (SkipInactiveCtx).
# Per inactive_experts.py:16-24, UB-tiled MoE ops own row/col blocks and do NOT participate
# in per-expert-lane skipping; unfused/non-UB expert-lane chains do.
_DYNAMIC_EXPERT_SKIP_OPS: frozenset[str] = frozenset({
    "grouped_matmul_w4a8",
    "grouped_matmul_w4a8_swiglu_quant",
    "swiglu_group_quant",
})


def emit_artifact(
    ref: VariantRef,
    *,
    target_name: str,
    exported_library: str | tuple[str, str] | None = None,
) -> DeviceArtifact:
    """Emit shareable DeviceArtifact descriptor with explicit symbol imports and real options."""
    is_dyn_skip = ref.op in _DYNAMIC_EXPERT_SKIP_OPS
    if exported_library is not None:
        if isinstance(exported_library, str):
            entry = _KERNEL_SYMBOLS.get(ref.op)
            exp_symbol = entry[0] if entry is not None else _ASCENDC_DEVICE_SYMBOLS.get(ref.op, f"{ref.op}_compute")
            lib_path = exported_library
        else:
            exp_symbol, lib_path = exported_library
        constexprs = dict(ref.inner_block)
        lp = Path(lib_path)
        lib_content_digest = (
            hashlib.sha256(lp.read_bytes()).hexdigest()[:16]
            if lp.is_file()
            else str(lib_path)
        )
        digest_payload = repr((ref.variant_id, exp_symbol, lib_path, lib_content_digest, ref.core_mode, target_name))
        build_identity = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()[:16]
        return DeviceArtifact(
            variant_ref=ref,
            symbol=exp_symbol,
            core_mode=ref.core_mode,
            build_identity=build_identity,
            source_kind="exported_symbol",
            required_symbols=(),
            constexprs=constexprs,
            compiler_options=dict(_TD_COMPILER_OPTIONS.get(ref.op, {})),
            library_path=str(lib_path),
            dynamic_expert_skip=is_dyn_skip,
        )
    if ref.provider == "ascendc":
        dev_sym = _ASCENDC_DEVICE_SYMBOLS.get(ref.op)
        if dev_sym is None:
            raise ValueError(f"no AscendC device artifact emitter for {ref.op!r}")
        spec_path = "triton_dist.mega_kernel_ascend.kernels.ascendc.device:call"
        constexprs = dict(ref.inner_block)
        digest_payload = repr((ref.variant_id, dev_sym, ref.core_mode, sorted(constexprs.items()), target_name))
        build_identity = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()[:16]
        return DeviceArtifact(
            variant_ref=ref,
            symbol=dev_sym,
            core_mode=ref.core_mode,
            build_identity=build_identity,
            source_kind="ascendc_extern",
            required_symbols=(spec_path,),
            constexprs=constexprs,
            compiler_options={},
            dynamic_expert_skip=is_dyn_skip,
        )
    if ref.op not in _KERNEL_SYMBOLS:
        raise ValueError(f"no device artifact emitter for {ref.op!r}")
    symbol, source_kind, spec_path = _KERNEL_SYMBOLS[ref.op]
    base_opts = dict(_TD_COMPILER_OPTIONS.get(ref.op, {}))
    constexprs = dict(ref.inner_block)
    digest_payload = repr(
        (ref.variant_id, symbol, ref.core_mode, sorted(constexprs.items()), target_name, sorted(base_opts.items()))
    )
    build_identity = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()[:16]
    return DeviceArtifact(
        variant_ref=ref,
        symbol=symbol,
        core_mode=ref.core_mode,
        build_identity=build_identity,
        source_kind=source_kind,  # type: ignore[arg-type]
        required_symbols=(spec_path,),
        constexprs=constexprs,
        compiler_options=base_opts,
        dynamic_expert_skip=is_dyn_skip,
    )
