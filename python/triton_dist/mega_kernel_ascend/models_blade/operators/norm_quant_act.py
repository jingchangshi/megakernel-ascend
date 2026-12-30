# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L1-A normalization, RoPE, quantization, and activation operator domain."""
from __future__ import annotations

import math
from typing import Any, Union

from ..target.spec import DType, MemoryPool
from .contracts import (
    RegionProblem,
    ResourceFootprint,
    UnsupportedRegion,
    VariantRef,
    VariantSolution,
    WorkspaceSpec,
    task_cost_for_core_mode,
)
from .tiling_core import (
    cdiv,
    check_constraint_keys,
    check_contiguous_io,
    full_tensor_windows,
    resolve_with_plugin,
    row_tile_windows,
)

_TL_DTYPE: dict[DType, str] = {
    DType.BF16: "tl.bfloat16",
    DType.FP16: "tl.float16",
    DType.FP32: "tl.float32",
    DType.INT32: "tl.int32",
    DType.INT64: "tl.int64",
    DType.UINT8: "tl.uint8",
    DType.INT8: "tl.int8",
    DType.FP8_E4M3: "tl.float8e4nv",
}


def resolve_norm_quant_act(problem: RegionProblem) -> Union[VariantSolution, UnsupportedRegion]:
    bad = check_constraint_keys(problem, ("TILE_ROWS", "expert_tile_count", "BLOCK_M", "BLOCK_N", "core_group_budget"))
    if bad is not None:
        return bad
    bad = check_contiguous_io(problem)
    if bad is not None:
        return bad
    if not problem.inputs or not problem.outputs:
        return UnsupportedRegion(problem.region_id, problem.op, f"{problem.op} requires inputs and outputs", "arity")
    budget = problem.constraints.get("core_group_budget")
    intended_dim = int(budget) if budget is not None else problem.target.aic_count
    x = problem.inputs[0]
    eps = float(problem.attrs.get("rms_eps", problem.attrs.get("epsilon", 1e-5)))

    if problem.op == "add_rms_norm":
        if len(problem.inputs) != 3 or len(problem.outputs) != 3:
            return UnsupportedRegion(
                problem.region_id, problem.op, "add_rms_norm requires 3 inputs (x1, x2, gamma) and 3 outputs (y, res, rstd)", "arity"
            )
        from ..tiling.ops.add_rms_norm import reduction_mode as _add_rms_reduction_mode

        res, err = resolve_with_plugin(
            problem,
            "add_rms_norm.rows",
            op_type="add_rms_norm",
            intended_block_dim=intended_dim,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        ib = dict(resolved.selection.inner_block)
        rows = int(x.shape[0])
        cols = int(x.shape[1])
        mode = _add_rms_reduction_mode(rows, cols)
        constexprs = {
            "BLOCK_M": int(ib["BLOCK_M"]),
            "BLOCK_N": int(ib["BLOCK_N"]),
            "EPSILON": eps,
            "REDUCTION_MODE": mode,
            "RESIDENT_GROUPS": cols // 64 if mode else 0,
        }
        ref = VariantRef(
            op="add_rms_norm",
            provider="td",
            variant_id=f"td.add_rms_norm.m{mode}.bn{ib['BLOCK_N']}.v1",
            core_mode="aiv",
            inner_block=constexprs,
        )
        return VariantSolution(
            ref=ref,
            tile_count=int(resolved.runtime.tilecnt),
            tile_geometry=dict(resolved.selection.tile_geometry),
            packed_args=resolved.packed_args,
            access_windows=windows,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
        )

    if problem.op == "layer_norm_v4":
        if len(problem.inputs) != 3 or len(problem.outputs) != 3:
            return UnsupportedRegion(
                problem.region_id, problem.op, "layer_norm_v4 requires 3 inputs (x, gamma, beta) and 3 outputs (y, mean, rstd)", "arity"
            )
        from dataclasses import replace as _dc_replace
        from .contracts import RegionTensor

        ns_spec = RegionTensor(name="normalized_shape", shape=(1,), dtype=DType.INT32, strides=(1,))
        plugin_problem = _dc_replace(
            problem,
            inputs=(problem.inputs[0], ns_spec, problem.inputs[1], problem.inputs[2]),
        )
        res, err = resolve_with_plugin(
            plugin_problem,
            "layer_norm_v4.rows",
            op_type="layer_norm_v4",
            intended_block_dim=intended_dim,
        )
        if err is not None:
            return err
        resolved, _, res_fp = res
        ib = dict(resolved.selection.inner_block)
        rows = int(x.shape[0])
        cols = int(x.shape[1])
        tr = int(resolved.selection.tile_geometry["TILE_ROWS"])
        windows = row_tile_windows(
            problem, int(resolved.runtime.tilecnt), tr, rows, cols, broadcast_input_indices=frozenset({1, 2})
        )
        constexprs = {
            "BLOCK_M": int(ib["BLOCK_M"]),
            "BLOCK_N": int(ib["BLOCK_N"]),
            "EPSILON": eps,
            "DTYPE": _TL_DTYPE[x.dtype],
            "AFFINE_DTYPE": _TL_DTYPE[problem.inputs[1].dtype],
            "ROW_WIDTH": cols,
        }
        ref = VariantRef(
            op="layer_norm_v4",
            provider="td",
            variant_id=f"td.layer_norm_v4.c{cols}.bn{ib['BLOCK_N']}.v1",
            core_mode="aiv",
            inner_block=constexprs,
        )
        workspaces = (
            WorkspaceSpec(
                name="normalized_shape",
                pool=MemoryPool.PERSISTENT_GM,
                nbytes=4,
                role="scratch",
                io_position="after_inputs",
                io_index=1,
            ),
        )
        return VariantSolution(
            ref=ref,
            tile_count=int(resolved.runtime.tilecnt),
            tile_geometry=dict(resolved.selection.tile_geometry),
            packed_args=resolved.packed_args,
            access_windows=windows,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
            workspaces=workspaces,
        )

    if problem.op == "dynamic_mx_quant":
        if x.dtype is not DType.BF16:
            return UnsupportedRegion(problem.region_id, problem.op, "dynamic_mx_quant TD requires BF16 input", "dtype_abi")
        res, err = resolve_with_plugin(
            problem,
            "dynamic_mx_quant.rows",
            op_type="dynamic_mx_quant",
            intended_block_dim=intended_dim,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        ib = dict(resolved.selection.inner_block)
        cols = int(x.shape[-1])
        tr = int(resolved.selection.tile_geometry["TILE_ROWS"])
        constexprs = {
            "BLOCK_M": int(ib["BLOCK_M"]),
            "BLOCK_N": int(ib["BLOCK_N"]),
            "COLS": cols,
            "WINDOW_ROWS": tr,
        }
        ref = VariantRef(
            op="dynamic_mx_quant",
            provider="td",
            variant_id=f"td.dynamic_mx_quant.c{cols}.v1",
            core_mode="aiv",
            inner_block=constexprs,
        )
        return VariantSolution(
            ref=ref,
            tile_count=int(resolved.runtime.tilecnt),
            tile_geometry=dict(resolved.selection.tile_geometry),
            packed_args=resolved.packed_args,
            access_windows=windows,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
        )

    if problem.op == "rms_norm_dynamic_mxfp8":
        if x.dtype not in (DType.BF16, DType.FP32):
            return UnsupportedRegion(problem.region_id, problem.op, "rms_norm_dynamic_mxfp8 requires BF16 or FP32", "dtype_abi")
        res, err = resolve_with_plugin(
            problem,
            "rms_norm_dynamic_mxfp8.rows",
            op_type="rms_norm_dynamic_mxfp8",
            intended_block_dim=intended_dim,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        ib = dict(resolved.selection.inner_block)
        cols = int(x.shape[-1])
        constexprs = {
            "BLOCK_M": int(ib["BLOCK_M"]),
            "BLOCK_N": int(ib["BLOCK_N"]),
            "EPSILON": eps,
            "CACHE_N": cols if (cols == 2048 and int(ib["BLOCK_M"]) == 1) else 0,
        }
        ref = VariantRef(
            op="rms_norm_dynamic_mxfp8",
            provider="td",
            variant_id=f"td.rms_norm_dynamic_mxfp8.c{cols}.v1",
            core_mode="aiv",
            inner_block=constexprs,
        )
        return VariantSolution(
            ref=ref,
            tile_count=int(resolved.runtime.tilecnt),
            tile_geometry=dict(resolved.selection.tile_geometry),
            packed_args=resolved.packed_args,
            access_windows=windows,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
        )

    if problem.op == "silu_mul_up":
        res, err = resolve_with_plugin(
            problem,
            "silu_mul_up.rows",
            op_type="silu_mul_up",
            intended_block_dim=intended_dim,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        ib = dict(resolved.selection.inner_block)
        ref = VariantRef(
            op="silu_mul_up",
            provider="td",
            variant_id="td.silu_mul_up.v1",
            core_mode="aiv",
            inner_block={"BLOCK_M": int(ib["BLOCK_M"]), "BLOCK_N": int(ib["BLOCK_N"])},
        )
        return VariantSolution(
            ref=ref,
            tile_count=int(resolved.runtime.tilecnt),
            tile_geometry=dict(resolved.selection.tile_geometry),
            packed_args=resolved.packed_args,
            access_windows=windows,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
        )

    if problem.op == "rms_norm_rope_scatter":
        if "rope_size" not in problem.attrs:
            return UnsupportedRegion(problem.region_id, problem.op, "rms_norm_rope_scatter requires 'rope_size' attr", "missing_attr")
        if len(problem.inputs) != 6 or len(problem.outputs) != 1:
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                "rms_norm_rope_scatter requires 6 inputs (x, gamma, sin, cos, kv_cache, slot_mapping) and 1 aliased cache output",
                "arity",
            )
        res, err = resolve_with_plugin(
            problem,
            "rms_norm_rope_scatter.rows",
            op_type="rms_norm_rope_scatter",
            alias_input_idx=4,
            intended_block_dim=intended_dim,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        ib = dict(resolved.selection.inner_block)
        kv_size = int(problem.inputs[1].shape[0])
        rope_size = int(problem.inputs[0].shape[-1]) - kv_size
        constexprs = {
            "BLOCK_N": int(ib["BLOCK_N"]),
            "BLOCK_R": int(ib["BLOCK_R"]),
            "BLOCK_T": int(ib["BLOCK_T"]),
            "EPSILON": float(problem.attrs.get("rms_eps", 1e-6)),
            "KV_SIZE": kv_size,
            "ROPE_SIZE": rope_size,
        }
        ref = VariantRef(
            op="rms_norm_rope_scatter",
            provider="td",
            variant_id=f"td.rms_norm_rope_scatter.kv{kv_size}.r{rope_size}.v1",
            core_mode="aiv",
            inner_block=constexprs,
        )
        return VariantSolution(
            ref=ref,
            tile_count=int(resolved.runtime.tilecnt),
            tile_geometry=dict(resolved.selection.tile_geometry),
            packed_args=resolved.packed_args,
            access_windows=windows,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
            alias_input_indices=frozenset({4}),
        )

    if problem.op == "indexer_rope":
        if len(problem.inputs) != 4 or len(problem.outputs) != 2:
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                "indexer_rope requires 4 inputs (pos, q, k, cos_sin) and 2 outputs (q_out, k_out)",
                "arity",
            )
        res, err = resolve_with_plugin(
            problem,
            "indexer_rope.rows",
            op_type="indexer_rope",
            intended_block_dim=intended_dim,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        ib = dict(resolved.selection.inner_block)
        ref = VariantRef(
            op="indexer_rope",
            provider="td",
            variant_id="td.indexer_rope.v1",
            core_mode="aiv",
            inner_block={"BLOCK_N": int(ib["BLOCK_N"])},
        )
        return VariantSolution(
            ref=ref,
            tile_count=int(resolved.runtime.tilecnt),
            tile_geometry=dict(resolved.selection.tile_geometry),
            packed_args=resolved.packed_args,
            access_windows=windows,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
        )

    if problem.op == "swiglu_group_quant":
        # Ungrouped: (gate_up) -> (q, scale, orig); Grouped: (gate_up, group_list, depend) -> (q, scale, orig, ready).
        valid_ungrouped = len(problem.inputs) == 1 and len(problem.outputs) == 3
        valid_grouped = len(problem.inputs) == 3 and len(problem.outputs) == 4
        if not (valid_ungrouped or valid_grouped):
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                f"swiglu_group_quant expects (1 in, 3 out) or grouped (3 in, 4 out), got ({len(problem.inputs)}, {len(problem.outputs)})",
                "arity",
            )
        if x.dtype is not DType.BF16:
            return UnsupportedRegion(problem.region_id, problem.op, "swiglu_group_quant TD requires BF16 input", "dtype_abi")
        cols = max(math.prod(x.shape[1:]), 1) if len(x.shape) > 1 else 1
        n_half = cols // 2
        if n_half <= 0 or n_half % 64 != 0:
            return UnsupportedRegion(
                problem.region_id, problem.op, f"swiglu_group_quant requires N={n_half} divisible by 64", "shape_abi"
            )
        from ...swiglu_group_quant_config import column_pass as _sgq_column_pass

        spec_key = "swiglu_group_quant.grouped" if valid_grouped else "swiglu_group_quant.rows"
        sem_attrs: dict[str, Any] = {}
        if "expert_tile_count" in problem.constraints:
            sem_attrs["expert_tile_count"] = int(problem.constraints["expert_tile_count"])
        res, err = resolve_with_plugin(
            problem,
            spec_key,
            op_type="swiglu_group_quant",
            semantic_attrs=sem_attrs,
            intended_block_dim=intended_dim,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        ib = dict(resolved.selection.inner_block)
        bn = int(ib["BLOCK_N"])
        n_full, bn_tail = _sgq_column_pass(n_half, bn)
        constexprs = {
            "BLOCK_M": int(ib["BLOCK_M"]),
            "BLOCK_N": bn,
            "N_FULL": n_full,
            "BLOCK_N_TAIL": bn_tail,
            "CLAMP_LIMIT": float(problem.attrs.get("clamp_limit", 0.0)),
            "HAS_CLAMP": "clamp_limit" in problem.attrs,
            "HAS_WEIGHT": False,
            "WRITE_ORIGIN": len(problem.outputs) >= 3,
            "HAS_GROUPS": valid_grouped,
            "N_COLS": n_half,
        }
        ref = VariantRef(
            op="swiglu_group_quant",
            provider="td",
            variant_id=f"td.swiglu_group_quant.{'grp' if valid_grouped else 'dense'}.n{n_half}.v1",
            core_mode="aiv",
            inner_block=constexprs,
        )
        return VariantSolution(
            ref=ref,
            tile_count=int(resolved.runtime.tilecnt),
            tile_geometry=dict(resolved.selection.tile_geometry),
            packed_args=resolved.packed_args,
            access_windows=windows,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
            expert_lane_parallel=valid_grouped,
        )

    if problem.op == "dynamic_quant_v2":
        if len(problem.inputs) != 1 or len(problem.outputs) != 2:
            return UnsupportedRegion(
                problem.region_id, problem.op, "dynamic_quant_v2 requires 1 input (x) and 2 semantic outputs (y, scale)", "arity"
            )
        if len(problem.inputs[0].shape) != 2:
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                f"dynamic_quant_v2 requires 2-D input [M, N], got rank-{len(problem.inputs[0].shape)} {problem.inputs[0].shape}",
                "rank_abi",
            )
        from .contracts import RegionTensor

        rows_dq, cols_dq = int(x.shape[0]), int(x.shape[1])
        is_sym = bool(problem.attrs.get("is_symmetrical", False))
        offset_desc = RegionTensor(name="offset", shape=(rows_dq,), dtype=DType.FP32, strides=(1,))
        res, err = resolve_with_plugin(
            problem,
            "dynamic_quant_v2.rows",
            op_type="dynamic_quant_v2",
            outputs=(*problem.outputs, offset_desc),
            semantic_attrs={"is_symmetrical": is_sym},
            intended_block_dim=intended_dim,
        )
        if err is not None:
            return err
        resolved, _, res_fp = res
        ib = dict(resolved.selection.inner_block)
        tr_dq = int(resolved.selection.tile_geometry["TILE_ROWS"])
        tile_cnt_dq = int(resolved.runtime.tilecnt)
        windows_dq = row_tile_windows(problem, tile_cnt_dq, tr_dq, rows_dq, cols_dq)
        constexprs_dq = {
            "BLOCK_M": int(ib["BLOCK_M"]),
            "BLOCK_N": int(ib["BLOCK_N"]),
            "IS_SYMMETRICAL": is_sym,
        }
        ref_dq = VariantRef(
            op="dynamic_quant_v2",
            provider="td",
            variant_id=f"td.dynamic_quant_v2.{x.dtype.name.lower()}.c{cols_dq}.v1",
            core_mode="aiv",
            inner_block=constexprs_dq,
        )
        # kernels/dynamic_quant_v2.py:79,174-188 unconditionally writes ios[3] (offset).
        workspaces_dq: tuple[WorkspaceSpec, ...] = (
            WorkspaceSpec(
                name="offset",
                pool=MemoryPool.RECYCLABLE_GM,
                nbytes=max(64, rows_dq * 4),
                role="scratch",
                io_position="after_outputs",
            ),
        )
        return VariantSolution(
            ref=ref_dq,
            tile_count=tile_cnt_dq,
            tile_geometry=dict(resolved.selection.tile_geometry),
            packed_args=resolved.packed_args,
            access_windows=windows_dq,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
            workspaces=workspaces_dq,
        )

    if problem.op == "rms_norm":
        if len(problem.inputs) != 2 or len(problem.outputs) not in (1, 2):
            return UnsupportedRegion(problem.region_id, problem.op, "rms_norm requires 2 inputs and 1-2 outputs", "arity")
        sem_attrs = {
            "epsilon": eps,
            "write_rstd": len(problem.outputs) == 2,
            "stride": problem.attrs.get("stride"),
            "offset": int(problem.attrs.get("offset", 0)),
            "head_dim": problem.attrs.get("head_dim"),
            "num_heads": problem.attrs.get("num_heads"),
        }
        res, err = resolve_with_plugin(
            problem,
            "rms_norm.rows",
            op_type="rms_norm",
            semantic_attrs=sem_attrs,
            intended_block_dim=problem.target.aiv_count,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        inner = dict(resolved.selection.inner_block)
        gamma_numel = math.prod(problem.inputs[1].shape)
        constexprs = {
            "BLOCK_N": int(inner["BLOCK_N"]),
            "N": int(gamma_numel),
            "HEADS": int(inner["HEADS"]),
            "DTYPE": _TL_DTYPE[x.dtype],
            "WRITE_RSTD": len(problem.outputs) == 2,
        }
        ref = VariantRef(
            op="rms_norm",
            provider="td",
            variant_id=f"td.rms_norm.{x.dtype.name.lower()}.c{gamma_numel}.bn{inner['BLOCK_N']}.v1",
            core_mode="aiv",
            inner_block=constexprs,
        )
        return VariantSolution(
            ref=ref,
            tile_count=int(resolved.runtime.tilecnt),
            tile_geometry=dict(resolved.selection.tile_geometry),
            packed_args=resolved.packed_args,
            access_windows=windows,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
            workspaces=(),
        )

    if problem.op == "swiglu":
        if len(problem.inputs) not in (1, 2) or len(problem.outputs) != 1:
            return UnsupportedRegion(problem.region_id, problem.op, "swiglu requires 1-2 inputs and 1 output", "arity")
        has_groups = len(problem.inputs) == 2
        res, err = resolve_with_plugin(
            problem,
            "swiglu.rows",
            op_type="swiglu",
            semantic_attrs={"has_groups": has_groups},
            intended_block_dim=problem.target.aiv_count,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        inner = dict(resolved.selection.inner_block)
        span = int(inner["COLUMN_SPAN"])
        vector = min(4096, 1 << (max(1, span) - 1).bit_length())
        width = int(x.shape[-1]) // 2
        constexprs = {
            "DTYPE": _TL_DTYPE[x.dtype],
            "HAS_GROUPS": has_groups,
            "WIDTH": width,
            "SPAN": span,
            "VECTOR": vector,
            "SINGLE_ROW": int(inner["ROWS_PER_TASK"]) == 1,
        }
        ref = VariantRef(
            op="swiglu",
            provider="td",
            variant_id=f"td.swiglu.{x.dtype.name.lower()}.w{width}.s{span}.v1",
            core_mode="aiv",
            inner_block=constexprs,
        )
        return VariantSolution(
            ref=ref,
            tile_count=int(resolved.runtime.tilecnt),
            tile_geometry=dict(resolved.selection.tile_geometry),
            packed_args=resolved.packed_args,
            access_windows=windows,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
            workspaces=(),
        )

    return UnsupportedRegion(problem.region_id, problem.op, f"unsupported norm/quant/act op: {problem.op!r}", "op_unknown")
