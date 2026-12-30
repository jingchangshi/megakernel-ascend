# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L1-A elementwise, index, gather, scatter, and reduction resolvers backed by L1-A tiling plugins."""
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
    check_dtypes,
    full_tensor_windows,
    pack_u32_args,
    resolve_with_plugin,
    row_tile_windows,
)

_TL_DTYPE: dict[DType, str] = {
    DType.BF16: "tl.bfloat16",
    DType.FP16: "tl.float16",
    DType.FP32: "tl.float32",
    DType.INT32: "tl.int32",
    DType.INT64: "tl.int64",
    DType.INT8: "tl.int8",
    DType.UINT8: "tl.uint8",
    DType.FP8_E4M3: "tl.float8e4nv",
}

_ROW_PLUGIN_KEYS: dict[str, str] = {
    "zeros_like": "zeros_like.rows",
    "equal_scalar_1d": "equal.1d",
    "select_v2": "select_v2.rows",
    "concat_d": "concat_d.rows",
    "arg_max_v2": "arg_max_v2.rows",
    "gather_v2": "gather_v2.rows",
    "index_rows": "index.rows",
    "index_3d": "index_3d.rows",
    "scatter_update": "scatter_update.rows",
    "scatter_update_scalar": "scatter_update_scalar.rows",
}


def resolve_add(problem: RegionProblem) -> Union[VariantSolution, UnsupportedRegion]:
    """Resolve BF16/FP16 row-wise `add` strictly via AddRowsSpec + selector candidate_score."""
    bad = check_constraint_keys(problem, ("TILE_ROWS", "BLOCK_M", "BLOCK_N"))
    if bad is not None:
        return bad
    if len(problem.inputs) != 2 or len(problem.outputs) != 1:
        return UnsupportedRegion(problem.region_id, problem.op, "add requires 2 inputs and 1 output", "arity")
    bad = check_contiguous_io(problem)
    if bad is not None:
        return bad
    bad = check_dtypes(
        problem,
        allowed_input_dtypes=((DType.BF16, DType.FP16), (DType.BF16, DType.FP16)),
        allowed_output_dtypes=((DType.BF16, DType.FP16),),
    )
    if bad is not None:
        return bad
    a, b = problem.inputs
    out = problem.outputs[0]
    if a.shape != b.shape or a.shape != out.shape or a.dtype is not b.dtype or a.dtype is not out.dtype:
        return UnsupportedRegion(
            problem.region_id,
            problem.op,
            f"add operands must have identical shape & dtype: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}",
            "shape_or_dtype_mismatch",
        )
    if len(a.shape) < 1:
        return UnsupportedRegion(problem.region_id, problem.op, "add requires >=1D tensors", "rank")

    budget = problem.constraints.get("core_group_budget")
    res, err = resolve_with_plugin(
        problem,
        "add.rows",
        op_type="add",
        intended_block_dim=int(budget) if budget is not None else problem.target.aic_count,
    )
    if err is not None:
        return err
    resolved, windows, res_fp = res
    inner = dict(resolved.selection.inner_block)
    ref = VariantRef(
        op="add",
        provider="td",
        variant_id=f"td.add.{a.dtype.name.lower()}.rows_v2",
        core_mode="aiv",
        inner_block=inner,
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


def _row_constexprs(problem: RegionProblem, inner_block: dict[str, int]) -> dict[str, Any]:
    op = problem.op
    in0 = problem.inputs[0]
    in1 = problem.inputs[1] if len(problem.inputs) > 1 else in0
    out0 = problem.outputs[0]
    bm = int(inner_block.get("BLOCK_M", 1))
    bn = int(inner_block.get("BLOCK_N", 256))
    if op == "abs":
        rows = max(in0.shape[0], 1) if in0.shape else 1
        cols = max(math.prod(in0.shape[1:]), 1) if len(in0.shape) > 1 else 1
        return {"BLOCK": bn, "DTYPE": _TL_DTYPE[in0.dtype], "ROWS": rows, "COLS": cols}
    if op == "zeros_like":
        return {"BLOCK_M": bm, "BLOCK_N": bn, "DTYPE": _TL_DTYPE[out0.dtype]}
    if op == "equal_scalar_1d":
        return {"BLOCK_N": bn, "DTYPE": _TL_DTYPE[in0.dtype]}
    if op == "select_v2":
        return {"BLOCK_M": bm, "BLOCK_N": bn, "COPY_DTYPE": _TL_DTYPE[out0.dtype]}
    if op == "concat_d":
        return {"BLOCK_M": bm, "BLOCK_N": bn}
    if op == "arg_max_v2":
        # kernels/reduction.py:62-70 requires BLOCK_N % 64 == 0 and INPUT_TYPE int code.
        in_code = 0 if in0.dtype is DType.FP16 else (1 if in0.dtype is DType.BF16 else 2)
        return {"BLOCK_M": bm, "BLOCK_N": bn, "INPUT_TYPE": in_code}
    if op == "gather_v2":
        return {
            "BLOCK_M": bm,
            "BLOCK_N": bn,
            "COPY_DTYPE": _TL_DTYPE[out0.dtype],
            "INDEX_DTYPE": _TL_DTYPE[in1.dtype],
        }
    if op == "index_rows":
        return {
            "BLOCK_M": bm,
            "BLOCK_N": bn,
            "DTYPE": _TL_DTYPE[in0.dtype],
            "INDEX_DTYPE": _TL_DTYPE[in1.dtype],
            "ADD_ONE": bool(problem.attrs.get("add_one", False)),
            "SUPPORT_NEGATIVE": bool(problem.attrs.get("support_negative", False)),
        }
    if op == "index_3d":
        d1 = int(in0.shape[1]) if len(in0.shape) >= 2 else 1
        return {
            "BLOCK_M": bm,
            "BLOCK_N": bn,
            "COPY_DTYPE": _TL_DTYPE[in0.dtype],
            "INDEX_DTYPE": _TL_DTYPE[in1.dtype],
            "D1": d1,
        }
    if op == "scatter_update":
        return {
            "BLOCK_M": bm,
            "BLOCK_N": bn,
            "DATA_DTYPE": _TL_DTYPE[in0.dtype],
            "INDEX_DTYPE": _TL_DTYPE[in1.dtype],
        }
    if op == "scatter_update_scalar":
        return {"BLOCK_M": bm, "BLOCK_N": bn, "DTYPE": _TL_DTYPE[in0.dtype]}
    raise ValueError(f"unsupported row elementwise op: {op!r}")


def resolve_row_elementwise(
    problem: RegionProblem,
    *,
    allowed_dtypes: tuple[DType, ...],
    broadcast_inputs: frozenset[int] = frozenset(),
) -> Union[VariantSolution, UnsupportedRegion]:
    bad = check_constraint_keys(problem, ("TILE_ROWS", "TILE_N", "BLOCK_M", "BLOCK_N"))
    if bad is not None:
        return bad
    bad = check_contiguous_io(problem)
    if bad is not None:
        return bad
    if problem.outputs and problem.outputs[0].dtype not in allowed_dtypes:
        return UnsupportedRegion(
            problem.region_id,
            problem.op,
            f"output dtype {problem.outputs[0].dtype.name} not supported by {problem.op}",
            "dtype_abi",
        )

    op = problem.op
    budget = problem.constraints.get("core_group_budget")
    intended = int(budget) if budget is not None else problem.target.aic_count

    if op in _ROW_PLUGIN_KEYS:
        spec_key = _ROW_PLUGIN_KEYS[op]
        sem_attrs: dict[str, Any] = {}
        if op == "scatter_update_scalar":
            if len(problem.inputs) != 2 or len(problem.outputs) != 1:
                return UnsupportedRegion(
                    problem.region_id,
                    op,
                    "scatter_update_scalar requires 2 inputs (data, updates) and 1 output",
                    "arity",
                )
            if "step" not in problem.attrs and "index" not in problem.attrs:
                return UnsupportedRegion(problem.region_id, op, "scatter_update_scalar requires explicit 'step' or 'index' attr", "missing_attr")
            sem_attrs = {"index": int(problem.attrs.get("index", problem.attrs.get("step")))}
        elif op == "equal_scalar_1d":
            sem_attrs = {"scalar_value": int(problem.attrs.get("scalar_value", problem.attrs.get("scalar", 0)))}
        elif op == "index_rows":
            sem_attrs = {k: v for k, v in problem.attrs.items() if k in ("add_one", "support_negative")}

        # scatter_update_scalar plugin takes (data, updates) -> out; scatter_update takes (data, idx, updates) -> out.
        res, err = resolve_with_plugin(
            problem,
            spec_key,
            op_type=op if op != "index_rows" else "index",
            semantic_attrs=sem_attrs,
            alias_input_idx=0 if op in ("scatter_update", "scatter_update_scalar") else None,
            intended_block_dim=intended,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        inner = dict(resolved.selection.inner_block)
        constexprs = _row_constexprs(problem, inner)
        packed = resolved.packed_args
        tile_count = int(resolved.runtime.tilecnt)
        tile_geom = dict(resolved.selection.tile_geometry)
    else:
        # abs: pure row-wise fallback using exact row window math
        ref_t = problem.outputs[0]
        rows = max(ref_t.shape[0], 1) if ref_t.shape else 1
        cols = max(math.prod(ref_t.shape[1:]), 1) if len(ref_t.shape) > 1 else 1
        tr = int(problem.constraints.get("TILE_ROWS", max(1, cdiv(rows, problem.target.aiv_count))))
        if tr <= 0:
            return UnsupportedRegion(problem.region_id, op, f"invalid TILE_ROWS={tr}", "tile_pin")
        tile_count = cdiv(rows, tr)
        tile_geom = {"TILE_ROWS": tr}
        res_fp = ResourceFootprint(engine="aiv", ub_bytes=64 * 1024)
        windows = row_tile_windows(problem, tile_count, tr, rows, cols, broadcast_input_indices=broadcast_inputs)
        constexprs = _row_constexprs(problem, {"BLOCK_M": min(tr, 8), "BLOCK_N": min(max(64, 1 << (cols - 1).bit_length()), 2048)})
        packed = pack_u32_args((rows, cols, tr))

    workspaces: tuple[WorkspaceSpec, ...] = (
        (
            WorkspaceSpec(
                name="argmax_workspace",
                pool=MemoryPool.RECYCLABLE_GM,
                nbytes=max(64, problem.inputs[0].shape[0] * 4),
                role="scratch",
                io_position="after_inputs",
            ),
        )
        if op == "arg_max_v2"
        else ()
    )
    alias_inputs = frozenset({0}) if op in ("scatter_update", "scatter_update_scalar") else frozenset()
    out_dt = problem.outputs[0].dtype if problem.outputs else problem.inputs[0].dtype
    ref = VariantRef(
        op=op,
        provider="td",
        variant_id=f"td.{op}.{out_dt.name.lower()}.v1",
        core_mode="aiv",
        inner_block=constexprs,
    )
    return VariantSolution(
        ref=ref,
        tile_count=tile_count,
        tile_geometry=tile_geom,
        packed_args=packed,
        access_windows=windows,
        resources=res_fp,
        task_cost=task_cost_for_core_mode("aiv"),
        workspaces=workspaces,
        alias_input_indices=alias_inputs,
    )
