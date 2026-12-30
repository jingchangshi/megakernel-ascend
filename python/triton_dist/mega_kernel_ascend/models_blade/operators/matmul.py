# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L1-A matmul and grouped-matmul operator domain."""
from __future__ import annotations

import math
import struct
from typing import Any, Union

from ..target.spec import DType, MemoryPool
from .contracts import (
    AccessWindow,
    RegionProblem,
    ResourceFootprint,
    UnsupportedRegion,
    VariantRef,
    VariantSolution,
    WorkspaceSpec,
    task_cost_for_core_mode,
)
from .tiling_core import (
    check_constraint_keys,
    check_contiguous_io,
    check_dtypes,
    resolve_with_plugin,
)


def resolve_dense_matmul(
    problem: RegionProblem, *, colmajor_b: bool, out_fp32: bool = False
) -> Union[VariantSolution, UnsupportedRegion]:
    bad = check_constraint_keys(
        problem,
        ("TILE_M", "TILE_N", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "core_group_budget"),
    )
    if bad is not None:
        return bad
    if len(problem.inputs) != 2 or len(problem.outputs) != 1:
        return UnsupportedRegion(problem.region_id, problem.op, "matmul requires 2 inputs and 1 output", "arity")
    bad = check_contiguous_io(problem)
    if bad is not None:
        return bad
    out_allowed = (DType.FP32,) if out_fp32 else (DType.BF16,)
    bad = check_dtypes(
        problem,
        allowed_input_dtypes=((DType.BF16,), (DType.BF16,)),
        allowed_output_dtypes=(out_allowed,),
    )
    if bad is not None:
        return bad

    a, b = problem.inputs
    out = problem.outputs[0]
    if len(a.shape) != 2 or len(b.shape) != 2 or len(out.shape) != 2:
        return UnsupportedRegion(problem.region_id, problem.op, "matmul requires 2D tensors", "rank")
    m, k = int(a.shape[0]), int(a.shape[1])
    n, kb = (int(b.shape[0]), int(b.shape[1])) if colmajor_b else (int(b.shape[1]), int(b.shape[0]))
    if kb != k or out.shape != (m, n):
        return UnsupportedRegion(
            problem.region_id, problem.op, f"shape mismatch a={a.shape}, b={b.shape}, out={out.shape}", "shape"
        )

    from ..tiling.ops.matmul import lmhead_panels

    spec_key = (
        "matmul.n.kn"
        if problem.op == "matmul_lmhead"
        else ("matmul.f32_bf16.kn" if out_fp32 else ("matmul.mn.nk" if colmajor_b else "matmul.mn.kn"))
    )
    budget = problem.constraints.get("core_group_budget")
    res, err = resolve_with_plugin(
        problem,
        spec_key,
        op_type=problem.op,
        intended_block_dim=int(budget) if budget is not None else problem.target.aic_count,
    )
    if err is not None:
        return err
    resolved, windows, res_fp = res
    inner = dict(resolved.selection.inner_block)

    # Exact call-site constexprs matching baseline tasks/linear.py & tasks/matmul_f32_bf16.py.
    constexprs: dict[str, Any] = dict(inner)
    if problem.op == "matmul_colmajor":
        stream_weight = bool(m <= int(inner["BLOCK_SIZE_M"]) and n * k * 2 >= 128 * 1024 * 1024)
        constexprs["K"] = k
        constexprs["STREAM_WEIGHT"] = stream_weight
    elif problem.op == "matmul_lmhead":
        pn, pk = lmhead_panels(m, n, k, inner)
        constexprs["K_SIZE"] = k
        constexprs["PANEL_N"] = pn
        constexprs["PANEL_K"] = pk
    elif problem.op == "matmul_f32_bf16":
        constexprs["K"] = k

    dt_tag = f"{a.dtype.name.lower()}_{out.dtype.name.lower()}"
    ref = VariantRef(
        op=problem.op,
        provider="td",
        variant_id=f"td.{problem.op}.{dt_tag}.k{k}.v1" if colmajor_b else f"td.{problem.op}.{dt_tag}.v1",
        core_mode="aic",
        inner_block=constexprs,
    )
    return VariantSolution(
        ref=ref,
        tile_count=int(resolved.runtime.tilecnt),
        tile_geometry=dict(resolved.selection.tile_geometry),
        packed_args=resolved.packed_args,
        access_windows=windows,
        resources=res_fp,
        task_cost=task_cost_for_core_mode("aic", moe_affinity=bool(problem.constraints.get("moe_affinity", True))),
    )


def resolve_mxfp8_matmul(
    problem: RegionProblem, *, colmajor_b: bool
) -> Union[VariantSolution, UnsupportedRegion]:
    bad = check_constraint_keys(problem, ("TILE_M", "TILE_N"))
    if bad is not None:
        return bad
    if len(problem.inputs) != 4 or len(problem.outputs) != 1:
        return UnsupportedRegion(problem.region_id, problem.op, "matmul_mxfp8 requires 4 inputs and 1 output", "arity")
    bad = check_contiguous_io(problem)
    if bad is not None:
        return bad
    a, b, _xs, _ws = problem.inputs
    out = problem.outputs[0]
    if a.dtype is not DType.FP8_E4M3 or b.dtype is not DType.FP8_E4M3:
        return UnsupportedRegion(problem.region_id, problem.op, "matmul_mxfp8 requires FP8_E4M3 activations/weights", "dtype_abi")
    if out.dtype not in (DType.BF16, DType.FP32):
        return UnsupportedRegion(problem.region_id, problem.op, "matmul_mxfp8 output must be BF16 or FP32", "dtype_abi")

    from .tiling_core import _make_meta_tensors, _target_to_hardware_profile, resolve_with_plugin
    from .contracts import RegionTensor
    from ..tiling.catalog import get_tiling_spec
    from ..tiling.ops.matmul_mxfp8 import use_cached_a
    from ..tiling.types import TilingProblem

    def _flatten_mx_scale(t: RegionTensor) -> RegionTensor:
        if len(t.shape) == 3 and t.shape[2] == 2:
            return RegionTensor(
                name=t.name,
                shape=(t.shape[0], t.shape[1] * 2),
                dtype=t.dtype,
                strides=(t.shape[1] * 2, 1),
                layout=t.layout,
            )
        return t

    from dataclasses import replace as _dc_replace

    norm_inputs = (a, b, _flatten_mx_scale(_xs), _flatten_mx_scale(_ws))
    plugin_problem = _dc_replace(problem, inputs=norm_inputs)

    spec_key = "matmul_mxfp8.mn.nk.colmajor" if colmajor_b else "matmul_mxfp8.mn.nz"
    budget = problem.constraints.get("core_group_budget")
    intended_dim = int(budget) if budget is not None else problem.target.aic_count
    res, err = resolve_with_plugin(
        plugin_problem,
        spec_key,
        op_type=problem.op,
        intended_block_dim=intended_dim,
    )
    if err is not None:
        return err
    resolved, windows, res_fp = res
    b_ib = dict(resolved.selection.inner_block)
    m, k = int(a.shape[0]), int(a.shape[1])
    n = int(out.shape[1])
    nz = not colmajor_b
    bm = int(b_ib["BLOCK_SIZE_M"])
    bn = int(b_ib["BLOCK_SIZE_N"])
    bk = int(b_ib["BLOCK_SIZE_K"])
    l1_k = int(b_ib["L1_BLOCK_SIZE_K"])
    constexprs: dict[str, Any] = {
        "BM": bm,
        "BN": bn,
        "BK": bk,
        "M": m,
        "N": n,
        "K": k,
        "NZ": nz,
        "MANUAL": True,
        "PREFETCH": nz or ((bn >= 192 or (k == 2048 and l1_k == 1536)) and k > l1_k),
        "MULTI_BUFFER": False,
        "CACHE_A": bool(use_cached_a(nz, m, n, k, b_ib)),
    }
    ref = VariantRef(
        op=problem.op,
        provider="td",
        variant_id=f"td.{problem.op}.{out.dtype.name.lower()}.{m}x{n}x{k}.v1",
        core_mode="aic",
        inner_block=constexprs,
    )
    return VariantSolution(
        ref=ref,
        tile_count=int(resolved.runtime.tilecnt),
        tile_geometry=dict(resolved.selection.tile_geometry),
        packed_args=resolved.packed_args,
        access_windows=windows,
        resources=res_fp,
        task_cost=task_cost_for_core_mode("aic", moe_affinity=bool(problem.constraints.get("moe_affinity", True))),
    )


def resolve_matmul_rope(problem: RegionProblem) -> Union[VariantSolution, UnsupportedRegion]:
    """Resolve `matmul_rope` strictly via MatmulRopeSpec (8-word ABI + 6 IO slots including ios[4] workspace)."""
    bad = check_constraint_keys(problem, ("TILE_M", "TILE_HEADS", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "BLOCK_ROPE"))
    if bad is not None:
        return bad
    if len(problem.inputs) != 4 or len(problem.outputs) != 1:
        return UnsupportedRegion(problem.region_id, problem.op, "matmul_rope requires 4 inputs and 1 output", "arity")
    bad = check_contiguous_io(problem)
    if bad is not None:
        return bad

    from .tiling_core import resolve_with_plugin

    budget = problem.constraints.get("core_group_budget")
    res, err = resolve_with_plugin(
        problem,
        "matmul_rope.token_heads",
        op_type="matmul_rope",
        intended_block_dim=int(budget) if budget is not None else problem.target.aic_count,
    )
    if err is not None:
        return err
    resolved, windows, res_fp = res
    x, w, sin_t, _cos_t = problem.inputs
    m = int(x.shape[0])
    heads, k_val, n_val = int(w.shape[0]), int(w.shape[1]), int(w.shape[2])
    r_val = int(sin_t.shape[1])
    inner = dict(resolved.selection.inner_block)
    constexprs: dict[str, Any] = {
        "BLOCK_SIZE_M": int(inner["BLOCK_SIZE_M"]),
        "BLOCK_SIZE_N": int(inner["BLOCK_SIZE_N"]),
        "BLOCK_SIZE_K": int(inner["BLOCK_SIZE_K"]),
        "BLOCK_ROPE": int(inner["BLOCK_ROPE"]),
        "K_VAL": k_val,
        "N_VAL": n_val,
        "R_VAL": r_val,
    }
    # kernels/matmul_rope.py:28-29,55 expects ios[0..5] = [X, W, Sin, Cos, workspace, Y].
    workspaces = (
        WorkspaceSpec(
            name="matmul_rope_workspace",
            pool=MemoryPool.RECYCLABLE_GM,
            nbytes=max(64, m * heads * k_val * 2),
            role="scratch",
            io_position="after_inputs",
            io_index=4,
        ),
    )
    ref = VariantRef(
        op="matmul_rope",
        provider="td",
        variant_id=f"td.matmul_rope.k{k_val}.n{n_val}.r{r_val}.v1",
        core_mode="mix",
        inner_block=constexprs,
    )
    return VariantSolution(
        ref=ref,
        tile_count=int(resolved.runtime.tilecnt),
        tile_geometry=dict(resolved.selection.tile_geometry),
        packed_args=resolved.packed_args,
        access_windows=windows,
        resources=ResourceFootprint(
            engine="mix",
            ub_bytes=res_fp.ub_bytes,
            l1_bytes=res_fp.l1_bytes,
            l0a_bytes=res_fp.l0a_bytes,
            l0b_bytes=res_fp.l0b_bytes,
            l0c_bytes=res_fp.l0c_bytes,
        ),
        task_cost=task_cost_for_core_mode("mix", moe_affinity=bool(problem.constraints.get("moe_affinity", True))),
        workspaces=workspaces,
    )


def resolve_matmul_transpose(problem: RegionProblem) -> Union[VariantSolution, UnsupportedRegion]:
    """Resolve `matmul_transpose` strictly via MatmulTransposeBatchedSpec (BLOCK_SIZE_N=256, 8-word ABI)."""
    bad = check_constraint_keys(problem, ("TILE_M", "TILE_N", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K"))
    if bad is not None:
        return bad
    if len(problem.inputs) != 2 or len(problem.outputs) != 1:
        return UnsupportedRegion(problem.region_id, problem.op, "matmul_transpose requires 2 inputs and 1 output", "arity")
    bad = check_contiguous_io(problem)
    if bad is not None:
        return bad

    from .tiling_core import resolve_with_plugin

    budget = problem.constraints.get("core_group_budget")
    sem_attrs = {"workers": int(problem.attrs["workers"])} if "workers" in problem.attrs else {}
    res, err = resolve_with_plugin(
        problem,
        "matmul_transpose.batched.mn",
        op_type="matmul_transpose",
        semantic_attrs=sem_attrs,
        intended_block_dim=int(budget) if budget is not None else problem.target.aic_count,
    )
    if err is not None:
        return err
    resolved, windows, res_fp = res
    x, w = problem.inputs
    m, batches, k = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    n = int(w.shape[2])
    inner = dict(resolved.selection.inner_block)
    constexprs: dict[str, Any] = {
        "BLOCK_SIZE_M": int(inner["BLOCK_SIZE_M"]),
        "BLOCK_SIZE_N": int(inner["BLOCK_SIZE_N"]),
        "BLOCK_SIZE_K": int(inner["BLOCK_SIZE_K"]),
        "M_SIZE": m,
        "N_SIZE": n,
        "K_SIZE": k,
        "BATCH_SIZE": batches,
        "WORKERS": int(problem.attrs.get("workers", 0)),
    }
    ref = VariantRef(
        op="matmul_transpose",
        provider="td",
        variant_id=f"td.matmul_transpose.{m}x{batches}x{k}x{n}.v1",
        core_mode="aic",
        inner_block=constexprs,
    )
    return VariantSolution(
        ref=ref,
        tile_count=int(resolved.runtime.tilecnt),
        tile_geometry=dict(resolved.selection.tile_geometry),
        packed_args=resolved.packed_args,
        access_windows=windows,
        resources=res_fp,
        task_cost=task_cost_for_core_mode("aic", moe_affinity=bool(problem.constraints.get("moe_affinity", True))),
    )


def resolve_w4a8_matmul(problem: RegionProblem) -> Union[VariantSolution, UnsupportedRegion]:
    """Resolve dense W4A8 and grouped MoE W4A8 ops strictly via authoritative L1-A tiling plugins."""
    bad = check_constraint_keys(problem, ("expert_tile_count", "fused_tile_n", "fused_tile_count", "pipeline_depth"))
    if bad is not None:
        return bad
    bad = check_contiguous_io(problem)
    if bad is not None:
        return bad

    from .tiling_core import resolve_with_plugin
    from ..tiling.ops.grouped_matmul_gateup_swiglu_ub_w4a8 import use_ub_scales

    budget = problem.constraints.get("core_group_budget")
    intended = int(budget) if budget is not None else problem.target.aic_count
    op = problem.op
    x, w = problem.inputs[0], problem.inputs[1]
    out0 = problem.outputs[0]
    k_dim = int(x.shape[-1])
    n_dim = int(out0.shape[-1])

    if op == "grouped_matmul_gateup_swiglu_ub":
        sem: dict[str, Any] = {}
        for key in ("fused_tile_n", "fused_tile_count", "pipeline_depth", "dump_intermediates"):
            if key in problem.attrs:
                sem[key] = problem.attrs[key]
            elif key in problem.constraints:
                sem[key] = problem.constraints[key]
        res, err = resolve_with_plugin(
            problem,
            "grouped_matmul_gateup_swiglu_ub_w4a8.workers",
            op_type="grouped_matmul_gateup_swiglu_ub_w4a8",
            semantic_attrs=sem,
            intended_block_dim=intended,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        ib = dict(resolved.selection.inner_block)
        ub_scales = use_ub_scales(int(x.shape[0]), n_dim, k_dim, ib)
        constexprs: dict[str, Any] = {
            "N": n_dim,
            "K": k_dim,
            "BM": int(ib["BLOCK_SIZE_M"]),
            "BN": int(ib["BLOCK_SIZE_N"]),
            "BK": int(ib["BLOCK_SIZE_K"]),
            "UB_SCALES": bool(ub_scales),
        }
        core_mode = "mix"
        tile_count = int(resolved.runtime.tilecnt)
        packed = resolved.packed_args
        tile_geom = {"EXPERT_TILES": tile_count}
        res_out = ResourceFootprint(
            engine="mix",
            ub_bytes=res_fp.ub_bytes,
            l1_bytes=res_fp.l1_bytes,
            l0a_bytes=res_fp.l0a_bytes,
            l0b_bytes=res_fp.l0b_bytes,
            l0c_bytes=res_fp.l0c_bytes,
        )
    elif op == "grouped_matmul_finalize_ub":
        if "routed_scale" not in problem.attrs and "routed_scaling_factor" not in problem.attrs:
            return UnsupportedRegion(
                problem.region_id,
                op,
                "grouped_matmul_finalize_ub requires explicit 'routed_scale' or 'routed_scaling_factor' attr",
                "missing_attr",
            )
        sem = {
            "routed_scale": float(problem.attrs.get("routed_scale", problem.attrs.get("routed_scaling_factor"))),
        }
        for key in ("num_experts", "pipeline_depth", "fused_tile_count", "fused_tile_n", "dump_intermediates"):
            if key in problem.attrs:
                sem[key] = problem.attrs[key]
            elif key in problem.constraints:
                sem[key] = problem.constraints[key]
        res, err = resolve_with_plugin(
            problem,
            "grouped_matmul_finalize_ub_w4a8.workers",
            op_type="grouped_matmul_finalize_ub_w4a8",
            semantic_attrs=sem,
            intended_block_dim=intended,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        constexprs = {}
        core_mode = "mix"
        tile_count = int(resolved.runtime.tilecnt)
        packed = resolved.packed_args
        tile_geom = {"EXPERT_TILES": tile_count}
        res_out = ResourceFootprint(
            engine="mix",
            ub_bytes=res_fp.ub_bytes,
            l1_bytes=res_fp.l1_bytes,
            l0a_bytes=res_fp.l0a_bytes,
            l0b_bytes=res_fp.l0b_bytes,
            l0c_bytes=res_fp.l0c_bytes,
        )
    elif op == "grouped_matmul_w4a8":
        if len(problem.inputs) != 7 or len(problem.outputs) != 2:
            return UnsupportedRegion(
                problem.region_id,
                op,
                "grouped_matmul_w4a8 requires 7 inputs (x, w, gl, xs, ws, active, depend) and 2 outputs (y, ready)",
                "arity",
            )
        res, err = resolve_with_plugin(
            problem,
            "grouped_matmul_w4a8.workers",
            op_type="grouped_matmul_w4a8",
            intended_block_dim=intended,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        ib = dict(resolved.selection.inner_block)
        constexprs = {
            "BM": int(ib["BLOCK_SIZE_M"]),
            "BN": int(ib["BLOCK_SIZE_N"]),
            "BK": int(ib["BLOCK_SIZE_K"]),
            "L0_K": int(ib["L0_K"]),
            "N": n_dim,
            "K": k_dim,
        }
        core_mode = "mix"
        tile_count = int(resolved.runtime.tilecnt)
        packed = resolved.packed_args
        tile_geom = {"EXPERT_TILES": tile_count}
        res_out = ResourceFootprint(
            engine="mix",
            ub_bytes=res_fp.ub_bytes,
            l1_bytes=res_fp.l1_bytes,
            l0a_bytes=res_fp.l0a_bytes,
            l0b_bytes=res_fp.l0b_bytes,
            l0c_bytes=res_fp.l0c_bytes,
        )
    elif op == "matmul_w4a8":
        res, err = resolve_with_plugin(
            problem,
            "batchmatmul.a8w4_mx",
            op_type="batchmatmul",
            intended_block_dim=intended,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        ib = dict(resolved.selection.inner_block)
        constexprs = {
            "BLOCK_SIZE_M": int(ib["BLOCK_SIZE_M"]),
            "BLOCK_SIZE_N": int(ib["BLOCK_SIZE_N"]),
            "BLOCK_SIZE_K": int(ib["BLOCK_SIZE_K"]),
        }
        core_mode = "mix"
        tile_count = int(resolved.runtime.tilecnt)
        packed = resolved.packed_args
        tile_geom = dict(resolved.selection.tile_geometry)
        res_out = ResourceFootprint(
            engine="mix",
            ub_bytes=res_fp.ub_bytes,
            l1_bytes=res_fp.l1_bytes,
            l0a_bytes=res_fp.l0a_bytes,
            l0b_bytes=res_fp.l0b_bytes,
            l0c_bytes=res_fp.l0c_bytes,
        )
    else:
        # grouped_matmul_w4a8_swiglu_quant
        sem_attrs = (
            {"weight_layout": problem.attrs["weight_layout"]}
            if "weight_layout" in problem.attrs
            else {}
        )
        res, err = resolve_with_plugin(
            problem,
            "grouped_matmul_w4a8_swiglu_quant.workers",
            op_type="grouped_matmul_w4a8_swiglu_quant",
            semantic_attrs=sem_attrs,
            intended_block_dim=intended,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        ib = dict(resolved.selection.inner_block)
        constexprs = {
            "BLOCK_SIZE_M": int(ib["BLOCK_SIZE_M"]),
            "BLOCK_SIZE_N": int(ib["BLOCK_SIZE_N"]),
            "BLOCK_SIZE_K": int(ib["BLOCK_SIZE_K"]),
            "L0_K": int(ib["L0_K"]),
            "N": n_dim,
            "K": k_dim,
            "weight_layout": sem_attrs.get("weight_layout", "k32"),
        }
        core_mode = "mix"
        tile_count = int(resolved.runtime.tilecnt)
        packed = resolved.packed_args
        tile_geom = dict(resolved.selection.tile_geometry) or {"EXPERT_TILES": tile_count}
        res_out = ResourceFootprint(
            engine="mix",
            ub_bytes=res_fp.ub_bytes,
            l1_bytes=res_fp.l1_bytes,
            l0a_bytes=res_fp.l0a_bytes,
            l0b_bytes=res_fp.l0b_bytes,
            l0c_bytes=res_fp.l0c_bytes,
        )

    ref = VariantRef(
        op=op,
        provider="td",
        variant_id=f"td.{op}.w4a8.n{n_dim}.k{k_dim}.v1",
        core_mode=core_mode,  # type: ignore[arg-type]
        inner_block=constexprs,
    )
    return VariantSolution(
        ref=ref,
        tile_count=tile_count,
        tile_geometry=tile_geom,
        packed_args=packed,
        access_windows=windows,
        resources=res_out,
        task_cost=task_cost_for_core_mode(core_mode, moe_affinity=bool(problem.constraints.get("moe_affinity", True))),  # type: ignore[arg-type]
        expert_lane_parallel=(op in ("grouped_matmul_w4a8", "grouped_matmul_w4a8_swiglu_quant")),
    )
