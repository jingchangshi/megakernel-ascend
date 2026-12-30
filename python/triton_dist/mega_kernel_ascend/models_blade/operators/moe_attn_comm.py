# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L1-A MoE routing, sparse attention, and SHMEM collective operator domain."""
from __future__ import annotations

import math
from typing import Any, Union

from ..target.spec import DType, MemoryPool
from .contracts import (
    RegionProblem,
    RegionTensor,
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
    resolve_with_plugin,
    tensor_nbytes,
)

ALLREDUCE_UB_BYTES = 248 * 1024
SYNC_FLAG_STRIDE = 16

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


def ep_comm_bytes(send_rows: int, hidden: int) -> int:
    """EP symmetric stage buffer size: 2 KiB header + 64B-aligned FP8 payload + max(scale, BF16 combine)."""
    aligned_x = ((send_rows * hidden + 63) // 64) * 64
    scale_bytes = send_rows * (hidden // 64) * 2
    combine_bytes = send_rows * hidden * 2
    return 2048 + aligned_x + max(scale_bytes, combine_bytes)


def resolve_ascendc_collective(problem: RegionProblem) -> Union[VariantSolution, UnsupportedRegion]:
    """Authoritative L1-A contract for AscendC collective and EP ops (matches native C++ glue ABI).

    Translates GraphIR ``world_size`` -> vendor ``rank_size``, validates shape/dtype/rank bounds,
    declares required SHMEM / rank-carrier workspaces in exact C++ glue port order, and probes
    the authoritative AscendC tiling plugin. Never bypasses ABI obligations.
    """
    op = problem.op
    rank = int(problem.attrs.get("rank", 0))
    rank_size = int(problem.attrs.get("rank_size", problem.attrs.get("world_size", problem.attrs.get("ep_size", 1))))
    if not (1 <= rank_size <= 8):
        return UnsupportedRegion(
            problem.region_id,
            op,
            f"ascendc {op} requires 1 <= rank_size <= 8 (vendor kMaxRank=8), got {rank_size}",
            "collective_protocol",
        )
    if not (0 <= rank < rank_size):
        return UnsupportedRegion(
            problem.region_id,
            op,
            f"ascendc {op} rank {rank} out of range [0, {rank_size})",
            "collective_protocol",
        )
    bad = check_contiguous_io(problem)
    if bad is not None:
        return bad
    budget = problem.constraints.get("core_group_budget")
    intended_bd = int(budget) if budget is not None else problem.target.aic_count

    if op == "all_reduce":
        if len(problem.inputs) != 1 or len(problem.outputs) != 1:
            return UnsupportedRegion(problem.region_id, op, "ascendc all_reduce requires 1 input and 1 output", "arity")
        x, y = problem.inputs[0], problem.outputs[0]
        if len(x.shape) != 2 or x.shape != y.shape:
            return UnsupportedRegion(problem.region_id, op, "ascendc all_reduce requires matching 2D x and y", "shape")
        if x.dtype is not DType.BF16 or y.dtype is not DType.BF16:
            return UnsupportedRegion(problem.region_id, op, "ascendc all_reduce supports BF16 only", "dtype")
        numel = int(x.shape[0]) * int(x.shape[1])
        if int(x.shape[0]) < rank_size and numel % rank_size != 0:
            return UnsupportedRegion(
                problem.region_id,
                op,
                f"ascendc all_reduce truncates tail when rows={x.shape[0]} < rank_size={rank_size} and numel%rank_size!=0",
                "collective_protocol",
            )
        sem_attrs: dict[str, Any] = {"rank": rank, "rank_size": rank_size}
        if "planned_collective" in problem.attrs:
            sem_attrs["planned_collective"] = bool(problem.attrs["planned_collective"])
        res, err = resolve_with_plugin(
            problem,
            "ascendc_all_reduce.rows",
            op_type="ascendc_all_reduce",
            inputs=(x,),
            outputs=(y,),
            semantic_attrs=sem_attrs,
            intended_block_dim=intended_bd,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        # Native td_all_reduce.cpp IO port order: [x, y, stage_shmem, sync_shmem].
        sync_words = max(256, (2 + rank_size) * SYNC_FLAG_STRIDE)
        workspaces = (
            WorkspaceSpec(
                name="stage_shmem",
                pool=MemoryPool.SHMEM_RECYCLABLE,
                nbytes=tensor_nbytes(x),
                role="comm_stage",
                io_position="after_outputs",
            ),
            WorkspaceSpec(
                name="sync_shmem",
                pool=MemoryPool.SHMEM_PERSISTENT,
                nbytes=sync_words * 4,
                role="comm_sync",
                io_position="after_outputs",
            ),
        )
        return VariantSolution(
            ref=VariantRef(op=op, provider="ascendc", variant_id="ascendc.all_reduce.v1", core_mode="aiv"),
            tile_count=int(resolved.runtime.tilecnt),
            tile_geometry=dict(resolved.selection.tile_geometry),
            packed_args=resolved.packed_args,
            access_windows=windows,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
            workspaces=workspaces,
            is_collective=True,
            co_resident_group=problem.region_id,
        )

    if op == "all_gather":
        if len(problem.inputs) != 1 or len(problem.outputs) != 1:
            return UnsupportedRegion(problem.region_id, op, "ascendc all_gather requires 1 input and 1 output", "arity")
        x, y = problem.inputs[0], problem.outputs[0]
        if len(x.shape) != 2 or len(y.shape) != 2 or y.shape != (x.shape[0], x.shape[1] * rank_size):
            return UnsupportedRegion(
                problem.region_id,
                op,
                f"ascendc all_gather requires x[M,N] and y[M,N*{rank_size}]",
                "shape",
            )
        if x.dtype != y.dtype:
            return UnsupportedRegion(problem.region_id, op, "ascendc all_gather requires matching x/y dtype", "dtype")
        if tensor_nbytes(x) > 99 * 1024 * 1024:
            return UnsupportedRegion(
                problem.region_id,
                op,
                f"ascendc all_gather x ({tensor_nbytes(x)}B) exceeds 99 MiB vendor AG_MB_SIZE stage limit",
                "collective_protocol",
            )
        rank_carrier = RegionTensor(name="allgather_ranks", shape=(rank_size,), dtype=DType.BF16)
        res, err = resolve_with_plugin(
            problem,
            "ascendc_all_gather.rows",
            op_type="ascendc_all_gather",
            inputs=(x, rank_carrier),
            outputs=(y,),
            semantic_attrs={"rank": rank, "rank_size": rank_size},
            intended_block_dim=intended_bd,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        # Native td_all_gather.cpp IO port order: [x, allgather_ranks, y, shmem_buf].
        workspaces = (
            WorkspaceSpec(
                name="allgather_ranks",
                pool=MemoryPool.RECYCLABLE_GM,
                nbytes=rank_size * 2,
                role="rank_carrier",
                io_position="after_inputs",
            ),
            WorkspaceSpec(
                name="shmem_buf",
                pool=MemoryPool.SHMEM_RECYCLABLE,
                nbytes=100 * 1024 * 1024,
                role="comm_stage",
                io_position="after_outputs",
            ),
        )
        return VariantSolution(
            ref=VariantRef(op=op, provider="ascendc", variant_id="ascendc.all_gather.v1", core_mode="aiv"),
            tile_count=int(resolved.runtime.tilecnt),
            tile_geometry=dict(resolved.selection.tile_geometry),
            packed_args=resolved.packed_args,
            access_windows=windows,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
            workspaces=workspaces,
            is_collective=True,
            co_resident_group=problem.region_id,
        )

    if op in ("moe_metadata_exchange", "moe_dispatch", "moe_combine"):
        from dataclasses import replace as _dc_replace

        if rank_size <= 1:
            return UnsupportedRegion(
                problem.region_id,
                op,
                f"ascendc {op} requires rank_size in [2, 8], got {rank_size}",
                "collective_protocol",
            )
        ep_inputs = list(problem.inputs)
        ep_outputs = list(problem.outputs)
        if op == "moe_metadata_exchange":
            if len(ep_inputs) != 1 or len(ep_outputs) != 1:
                return UnsupportedRegion(problem.region_id, op, "moe_metadata_exchange requires 1 input, 1 output", "arity")
            local_cs, matrix = ep_inputs[0], ep_outputs[0]
            global_e = int(problem.attrs.get("global_expert_num", problem.attrs.get("num_experts", local_cs.shape[0] if local_cs.shape else 0)))
            if global_e <= 0 or global_e % rank_size != 0 or tuple(matrix.shape) != (global_e, rank_size):
                return UnsupportedRegion(problem.region_id, op, f"invalid EP metadata shape {matrix.shape} for E={global_e}, R={rank_size}", "shape")
            send_rows = int(problem.attrs.get("send_rows", 1))
            hidden = int(problem.attrs.get("hidden", 64))
            comm_bytes = max(2048, ep_comm_bytes(send_rows, hidden), int(problem.attrs.get("comm_shmem_bytes", 0)))
        elif op == "moe_dispatch":
            if len(ep_inputs) != 3 or len(ep_outputs) != 4:
                return UnsupportedRegion(problem.region_id, op, "moe_dispatch requires 3 inputs and 4 outputs", "arity")
            exp_x, _exp_s, matrix = ep_inputs
            global_e = int(problem.attrs.get("global_expert_num", problem.attrs.get("num_experts", matrix.shape[0] if matrix.shape else 0)))
            if global_e <= 0 or global_e % rank_size != 0 or len(exp_x.shape) != 2:
                return UnsupportedRegion(problem.region_id, op, f"invalid moe_dispatch geometry E={global_e}, R={rank_size}", "shape")
            if ep_inputs[1].dtype is DType.UINT8:
                ep_inputs[1] = _dc_replace(ep_inputs[1], dtype=DType.FP8_E8M0)
            if ep_outputs[1].dtype is DType.UINT8:
                ep_outputs[1] = _dc_replace(ep_outputs[1], dtype=DType.FP8_E8M0)
            send_rows, hidden = int(exp_x.shape[0]), int(exp_x.shape[1])
            comm_bytes = max(2048, ep_comm_bytes(send_rows, hidden), int(problem.attrs.get("comm_shmem_bytes", 0)))
        else:
            if len(ep_inputs) != 2 or len(ep_outputs) != 1:
                return UnsupportedRegion(problem.region_id, op, "moe_combine requires 2 inputs and 1 output", "arity")
            local_out, matrix = ep_inputs
            ret_out = ep_outputs[0]
            global_e = int(problem.attrs.get("global_expert_num", problem.attrs.get("num_experts", matrix.shape[0] if matrix.shape else 0)))
            if global_e <= 0 or global_e % rank_size != 0 or len(local_out.shape) != 2 or len(ret_out.shape) != 2:
                return UnsupportedRegion(problem.region_id, op, f"invalid moe_combine geometry E={global_e}, R={rank_size}", "shape")
            send_rows, hidden = int(ret_out.shape[0]), int(ret_out.shape[1])
            if int(local_out.shape[0]) != send_rows * rank_size:
                return UnsupportedRegion(problem.region_id, op, "moe_combine local_expert_output rows != sendRows * rank_size", "shape")
            comm_bytes = max(2048, ep_comm_bytes(send_rows, hidden), int(problem.attrs.get("comm_shmem_bytes", 0)))

        comm_desc = RegionTensor(name="comm_shmem", shape=(comm_bytes,), dtype=DType.UINT8, strides=(1,))
        spec_key = f"ascendc_{op}.rows"
        res, err = resolve_with_plugin(
            problem,
            spec_key,
            op_type=f"ascendc_{op}",
            inputs=tuple(ep_inputs),
            outputs=(*ep_outputs, comm_desc),
            semantic_attrs={"rank": rank, "rank_size": rank_size, "global_expert_num": global_e},
            intended_block_dim=intended_bd,
        )
        if err is not None:
            return err
        resolved, _, res_fp = res
        ep_tiles = int(resolved.runtime.tilecnt)
        # All 3 AscendC EP glue ops append shared comm_shmem as the final output port.
        workspaces = (
            WorkspaceSpec(
                name="comm_shmem",
                pool=MemoryPool.SHMEM_RECYCLABLE,
                nbytes=comm_bytes,
                role="comm_stage",
                shared_group="moe_ep_comm",
                io_position="after_outputs",
            ),
        )
        return VariantSolution(
            ref=VariantRef(
                op=op,
                provider="ascendc",
                variant_id=f"ascendc.{op}.r{rank}.rs{rank_size}.e{global_e}.t{ep_tiles}.v1",
                core_mode="aiv",
                inner_block=dict(resolved.selection.inner_block),
            ),
            tile_count=ep_tiles,
            tile_geometry=dict(resolved.selection.tile_geometry),
            packed_args=resolved.packed_args,
            access_windows=full_tensor_windows(problem, ep_tiles),
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
            workspaces=workspaces,
            is_collective=True,
            co_resident_group=problem.region_id,
        )

    return UnsupportedRegion(problem.region_id, op, f"unsupported ascendc collective {op!r}", "collective_protocol")


def resolve_all_reduce(problem: RegionProblem) -> Union[VariantSolution, UnsupportedRegion]:
    """Aligned with baseline tiling/ops/allreduce.py (`allreduce.1d`) + SHMEM workspaces.

    Baseline ios order: ``[input, stage_shmem, sync_shmem, output]``.
    """
    bad = check_constraint_keys(problem, ("tile_count",))
    if bad is not None:
        return bad
    if len(problem.inputs) != 1 or len(problem.outputs) != 1:
        return UnsupportedRegion(problem.region_id, problem.op, "all_reduce requires 1 input and 1 output", "arity")
    bad = check_contiguous_io(problem)
    if bad is not None:
        return bad
    bad = check_dtypes(
        problem,
        allowed_input_dtypes=((DType.BF16,),),
        allowed_output_dtypes=((DType.BF16,),),
    )
    if bad is not None:
        return bad

    x, out = problem.inputs[0], problem.outputs[0]
    if x.shape != out.shape:
        return UnsupportedRegion(problem.region_id, problem.op, "all_reduce input/output shapes must match", "shape")
    if "world_size" not in problem.attrs:
        return UnsupportedRegion(problem.region_id, problem.op, "all_reduce requires explicit 'world_size' attr", "missing_attr")
    world_size = int(problem.attrs["world_size"])
    if world_size <= 1:
        return UnsupportedRegion(problem.region_id, problem.op, "all_reduce requires world_size > 1", "world_size")
    numel = math.prod(x.shape)
    if numel <= 0:
        return UnsupportedRegion(problem.region_id, problem.op, "all_reduce requires nonempty input", "shape")

    tile_count_pin = problem.constraints.get("tile_count")
    if tile_count_pin is not None and int(tile_count_pin) != world_size:
        return UnsupportedRegion(
            problem.region_id,
            problem.op,
            f"all_reduce protocol requires tile_count == world_size ({world_size}), got {int(tile_count_pin)}",
            "collective_protocol",
        )

    res, err = resolve_with_plugin(
        problem,
        "allreduce.1d",
        op_type="all_reduce",
        semantic_attrs={"world_size": world_size},
        intended_block_dim=max(world_size, problem.target.aic_count),
    )
    if err is not None:
        return err
    resolved, windows, res_fp = res
    tile_count = int(resolved.runtime.tilecnt)
    block_n = int(resolved.selection.inner_block["BLOCK_N"])
    in_nbytes = tensor_nbytes(x)
    sync_bytes = (world_size + tile_count) * SYNC_FLAG_STRIDE * 4
    workspaces = (
        WorkspaceSpec(
            name="stage",
            pool=MemoryPool.SHMEM_RECYCLABLE,
            nbytes=in_nbytes,
            role="comm_stage",
            io_position="after_inputs",
        ),
        WorkspaceSpec(
            name="sync",
            pool=MemoryPool.SHMEM_PERSISTENT,
            nbytes=sync_bytes,
            role="comm_sync",
            io_position="after_inputs",
        ),
    )
    ref = VariantRef(
        op="all_reduce",
        provider="td",
        variant_id=f"td.all_reduce.ws{world_size}.v1",
        core_mode="aiv",
        inner_block={"WORLD_SIZE": world_size, "BLOCK_N": block_n},
    )
    return VariantSolution(
        ref=ref,
        tile_count=tile_count,
        tile_geometry={"WORLD_SIZE": world_size, "TILE_COUNT": tile_count},
        packed_args=resolved.packed_args,
        access_windows=windows,
        resources=res_fp,
        task_cost=task_cost_for_core_mode("aiv"),
        workspaces=workspaces,
        is_collective=True,
        co_resident_group=problem.region_id,
    )


def resolve_all_gather(problem: RegionProblem) -> Union[VariantSolution, UnsupportedRegion]:
    """Aligned with baseline tiling/ops/all_gather.py (`all_gather.rows`) without env reads.

    Baseline ios order: ``[local, stage_shmem, sync_shmem, output]``.
    ``stage_shmem`` holds ``world_size * M * N`` elements (baseline collective.py:66-68).
    """
    bad = check_constraint_keys(problem, ("max_reps", "tile_count"))
    if bad is not None:
        return bad
    if len(problem.inputs) != 1 or len(problem.outputs) != 1:
        return UnsupportedRegion(problem.region_id, problem.op, "all_gather requires 1 input and 1 output", "arity")
    bad = check_contiguous_io(problem)
    if bad is not None:
        return bad
    x, out = problem.inputs[0], problem.outputs[0]
    if "world_size" not in problem.attrs:
        return UnsupportedRegion(problem.region_id, problem.op, "all_gather requires explicit 'world_size' attr", "missing_attr")
    world_size = int(problem.attrs["world_size"])
    if world_size <= 1:
        return UnsupportedRegion(problem.region_id, problem.op, "all_gather requires world_size > 1", "world_size")
    if len(x.shape) != 2 or len(out.shape) != 2 or out.shape != (x.shape[0], x.shape[1] * world_size):
        return UnsupportedRegion(
            problem.region_id,
            problem.op,
            f"all_gather requires 2D input [M, N] and output [M, N*{world_size}]",
            "shape",
        )
    from .contracts import RegionTensor

    m, n = int(x.shape[0]), int(x.shape[1])
    rank = int(problem.attrs.get("rank", 0))
    max_reps = problem.constraints.get("max_reps")
    if max_reps is not None and int(max_reps) < 1:
        return UnsupportedRegion(problem.region_id, problem.op, f"invalid max_reps={max_reps}", "tile_pin")
    budget = max(world_size, min(problem.target.aic_count, problem.target.aiv_count))
    stage_desc = RegionTensor(name="stage", shape=(world_size * m, n), dtype=x.dtype)
    # Upper-bound sync words for validation; exact sync workspace sized from resolved tilecnt below.
    sync_desc = RegionTensor(name="sync", shape=((world_size + budget) * SYNC_FLAG_STRIDE,), dtype=DType.INT32)
    sem_ag: dict[str, Any] = {"rank": rank, "world_size": world_size}
    if max_reps is not None:
        sem_ag["max_reps"] = int(max_reps)
    res, err = resolve_with_plugin(
        problem,
        "all_gather.rows",
        op_type="all_gather",
        inputs=(x, stage_desc, sync_desc),
        outputs=(out,),
        semantic_attrs=sem_ag,
        intended_block_dim=budget,
    )
    if err is not None:
        return err
    resolved, _, res_fp = res
    tile_count = int(problem.constraints.get("tile_count", resolved.runtime.tilecnt))
    if tile_count <= 0 or tile_count % world_size != 0:
        return UnsupportedRegion(
            problem.region_id,
            problem.op,
            f"all_gather protocol requires positive tile_count divisible by world_size ({world_size}), got {tile_count}",
            "collective_protocol",
        )
    reps = max(1, tile_count // world_size)
    ib = dict(resolved.selection.inner_block)
    block_m = int(ib["BLOCK_M"])
    block_n = int(ib["BLOCK_N"])
    stage_bytes = world_size * m * n * x.dtype.element_size
    sync_bytes = (world_size + tile_count) * SYNC_FLAG_STRIDE * 4
    workspaces = (
        WorkspaceSpec(
            name="stage",
            pool=MemoryPool.SHMEM_RECYCLABLE,
            nbytes=stage_bytes,
            role="comm_stage",
            io_position="after_inputs",
        ),
        WorkspaceSpec(
            name="sync",
            pool=MemoryPool.SHMEM_PERSISTENT,
            nbytes=sync_bytes,
            role="comm_sync",
            io_position="after_inputs",
        ),
    )
    constexprs: dict[str, Any] = {
        "BLOCK_M": block_m,
        "BLOCK_N": block_n,
        "WORLD_SIZE": world_size,
        "DATA_DTYPE": _TL_DTYPE[x.dtype],
        "ELEM_BYTES": x.dtype.element_size,
    }
    ref = VariantRef(
        op="all_gather",
        provider="td",
        variant_id=f"td.all_gather.ws{world_size}.r{reps}.{x.dtype.name.lower()}.v1",
        core_mode="aiv",
        inner_block=constexprs,
    )
    return VariantSolution(
        ref=ref,
        tile_count=tile_count,
        tile_geometry={"WORLD_SIZE": world_size, "REPS": reps, "TILE_COUNT": tile_count},
        packed_args=resolved.packed_args,
        access_windows=full_tensor_windows(problem, tile_count),
        resources=res_fp,
        task_cost=task_cost_for_core_mode("aiv"),
        workspaces=workspaces,
        is_collective=True,
        co_resident_group=problem.region_id,
    )


def resolve_moe_or_attention(problem: RegionProblem) -> Union[VariantSolution, UnsupportedRegion]:
    bad = check_constraint_keys(problem, ("TILE_ROWS", "tile_count"))
    if bad is not None:
        return bad
    bad = check_contiguous_io(problem)
    if bad is not None:
        return bad
    if not problem.inputs or not problem.outputs:
        return UnsupportedRegion(problem.region_id, problem.op, f"{problem.op} requires inputs and outputs", "arity")

    # Enforce exact kernel ios arity and mandatory numeric attrs (zero silent fallbacks).
    if problem.op == "kv_quant_sparse_flash_attention":
        if len(problem.inputs) != 5 or len(problem.outputs) != 1:
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                "kv_quant_sparse_flash_attention requires 5 inputs (key, sparse_indices, query, actual_kv, block_table) and 1 output",
                "arity",
            )
        # kernels/kv_quant_sparse_flash_attention.py:18-19,1302 hardwires D=576 (512+64) and KV record pitch=656.
        key_t, sparse_t, query_t = problem.inputs[0], problem.inputs[1], problem.inputs[2]
        out_t = problem.outputs[0]
        if len(query_t.shape) != 4 or len(sparse_t.shape) != 4 or len(out_t.shape) != 4:
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                f"kv_quant_sparse_flash_attention requires 4-D BSND query/sparse/out, "
                f"got query={query_t.shape}, sparse={sparse_t.shape}, out={out_t.shape}",
                "rank_abi",
            )
        if int(query_t.shape[-1]) != 576 or int(key_t.shape[-1]) != 656:
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                f"kv_quant_sparse_flash_attention kernel requires query_dim=576 and kv_record_bytes=656, "
                f"got query={query_t.shape}, key={key_t.shape}",
                "shape_abi",
            )
        for req_attr in ("softmax_scale", "sparse_mode"):
            if req_attr not in problem.attrs:
                return UnsupportedRegion(
                    problem.region_id, problem.op, f"kv_quant_sparse_flash_attention requires '{req_attr}' attr", "missing_attr"
                )
    elif problem.op == "quant_lightning_indexer":
        if len(problem.inputs) != 8 or len(problem.outputs) != 1:
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                "quant_lightning_indexer requires 8 inputs and 1 output (+ 3 internal workspaces)",
                "arity",
            )
        for req_attr in ("topk", "sparse_mode"):
            if req_attr not in problem.attrs:
                return UnsupportedRegion(
                    problem.region_id, problem.op, f"quant_lightning_indexer requires '{req_attr}' attr", "missing_attr"
                )
    elif problem.op == "moe_gating_topk":
        if len(problem.inputs) != 2 or len(problem.outputs) != 3:
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                "moe_gating_topk requires 2 inputs (logits, bias) and 3 outputs (weights, ids, scores)",
                "arity",
            )
        # kernels/moe_gating_topk.py:184 & baseline tiling/ops/moe_gating_topk.py:148-154 fix E=256, K=8.
        if (
            len(problem.inputs[0].shape) < 2
            or problem.inputs[0].shape[-1] != 256
            or problem.inputs[1].shape[-1] != 256
            or problem.outputs[0].shape[-1] != 8
            or problem.outputs[1].shape[-1] != 8
        ):
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                f"moe_gating_topk TD kernel requires E=256 and K=8, got logits={problem.inputs[0].shape}, topk={problem.outputs[0].shape}",
                "expert_abi",
            )
    elif problem.op == "moe_sort_expertidx_and_token_count":
        if len(problem.inputs) != 1 or len(problem.outputs) != 4:
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                "moe_sort_expertidx_and_token_count requires 1 input and 4 outputs",
                "arity",
            )
        n_elem = math.prod(problem.inputs[0].shape)
        block_sort = max(64, 1 << (max(1, n_elem) - 1).bit_length())
        ws_min = ((n_elem + 7) // 8 * 8) * 2 + 257
        if (
            n_elem <= 0
            or block_sort > 4096
            or math.prod(problem.outputs[0].shape) < ws_min
            or math.prod(problem.outputs[1].shape) != n_elem
            or math.prod(problem.outputs[2].shape) != 256
            or math.prod(problem.outputs[3].shape) != 257
        ):
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                f"moe_sort_expertidx_and_token_count requires E=256, BLOCK_SORT<=4096, and valid 4-output ABI (got N={n_elem}, outs={[o.shape for o in problem.outputs]})",
                "sort_abi",
            )
    elif problem.op == "moe_finalize_routing_v2":
        if len(problem.inputs) != 5 or len(problem.outputs) != 1:
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                "moe_finalize_routing_v2 requires 5 semantic inputs (x, idx, skip1, weights, expert_idx) and 1 output",
                "arity",
            )
        for req_attr in ("topk", "routed_scaling_factor"):
            if req_attr not in problem.attrs:
                return UnsupportedRegion(
                    problem.region_id, problem.op, f"moe_finalize_routing_v2 requires '{req_attr}' attr", "missing_attr"
                )
        if abs(float(problem.attrs["routed_scaling_factor"]) - 2.5) > 1e-6:
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                f"TD moe_finalize_routing_v2 kernel requires routed_scaling_factor==2.5, got {problem.attrs['routed_scaling_factor']}",
                "kernel_scale_abi",
            )

    if problem.op == "moe_sort_expertidx_and_token_count":
        budget = problem.constraints.get("core_group_budget")
        res, err = resolve_with_plugin(
            problem,
            "moe_sort_expertidx.1d",
            op_type="moe_sort_expertidx_and_token_count",
            intended_block_dim=int(budget) if budget is not None else problem.target.aic_count,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        x_in = problem.inputs[0]
        # Match authoritative models_blade/tasks/moe_sort_expertidx_and_token_count.py:32-47:
        # SHORT_N is the REAL route count (only for 2D top_k==8 with 0 < routes <= 32), NEVER padded to BLOCK_SORT.
        short_n = 0
        log_n = 0
        if len(x_in.shape) == 2:
            tokens_s, top_k_s = int(x_in.shape[0]), int(x_in.shape[1])
            routes = tokens_s * top_k_s
            if top_k_s == 8 and 0 < routes <= 32:
                short_n = routes
                log_n = (routes - 1).bit_length()
        ib = dict(resolved.selection.inner_block)
        constexprs = {
            "BLOCK_SORT": int(ib["BLOCK_SORT"]),
            "BLOCK_E": int(ib["BLOCK_E"]),
            "SHORT_N": short_n,
            "LOG_N": log_n,
        }
        tile_count = int(resolved.runtime.tilecnt)
        ref = VariantRef(
            op=problem.op,
            provider="td",
            variant_id=(
                f"td.moe_sort_expertidx_and_token_count.bs{constexprs['BLOCK_SORT']}"
                f".sn{short_n}.v1"
            ),
            core_mode="aiv",
            inner_block=constexprs,
        )
        return VariantSolution(
            ref=ref,
            tile_count=tile_count,
            tile_geometry={"TILE_COUNT": tile_count},
            packed_args=resolved.packed_args,
            access_windows=windows,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
            workspaces=(),
            is_collective=False,
            co_resident_group=None,
        )
    if problem.op == "compact_active_experts":
        budget = problem.constraints.get("core_group_budget")
        res, err = resolve_with_plugin(
            problem,
            "compact_active_experts.single",
            op_type="compact_active_experts",
            intended_block_dim=int(budget) if budget is not None else problem.target.aic_count,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        ib = dict(resolved.selection.inner_block)
        constexprs = {"BLOCK_N": int(ib["BLOCK_N"]), "DTYPE": _TL_DTYPE[problem.inputs[0].dtype]}
        tile_count = int(resolved.runtime.tilecnt)
        ref = VariantRef(
            op=problem.op,
            provider="td",
            variant_id=f"td.compact_active_experts.bn{constexprs['BLOCK_N']}.{problem.inputs[0].dtype.name.lower()}.v1",
            core_mode="aiv",
            inner_block=constexprs,
        )
        return VariantSolution(
            ref=ref,
            tile_count=tile_count,
            tile_geometry={"TILE_COUNT": tile_count},
            packed_args=resolved.packed_args,
            access_windows=windows,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
            workspaces=(),
            is_collective=False,
            co_resident_group=None,
        )
    if problem.op == "quant_lightning_indexer":
        from ..tiling.ops.quant_lightning_indexer import key_window_tiles

        q_t = problem.inputs[0]
        key_t = problem.inputs[1]
        q_scale = problem.inputs[3]
        bt_t = problem.inputs[7]
        if len(q_t.shape) != 4:
            return UnsupportedRegion(
                problem.region_id, problem.op, f"quant_lightning_indexer requires rank-4 query, got {q_t.shape}", "rank_abi"
            )
        b_q, s1_q, g_q, _d_q = (int(v) for v in q_t.shape)
        key_layout = str(problem.attrs.get("key_layout", "PA_BSND")).upper()
        is_pa = key_layout == "PA_BSND"
        page = int(key_t.shape[1]) if (is_pa and len(key_t.shape) >= 2) else 128
        max_blocks = int(bt_t.shape[-1]) if (is_pa and bt_t.shape) else 1
        s2 = max_blocks * page if is_pa else (int(key_t.shape[1]) if len(key_t.shape) >= 2 else 128)
        sparse_cnt = int(problem.attrs["topk"])
        sparse_mode = int(problem.attrs["sparse_mode"])
        indices_only = bool(problem.attrs.get("indices_only", True))
        ws_width = (s2 if (q_t.dtype is DType.INT8 and s2 >= sparse_cnt) else 1) if indices_only else s2
        score_w = cdiv(s2, 32) * 16 if s2 > 4096 else 1
        qk_dt = DType.INT32 if q_t.dtype is DType.INT8 else DType.FP32
        ws_desc = RegionTensor(name="workspace", shape=(b_q, s1_q, ws_width), dtype=DType.FP32)
        qk_desc = RegionTensor(name="qk_workspace", shape=(b_q, s1_q, 1), dtype=qk_dt)
        sc_desc = RegionTensor(name="score_workspace", shape=(b_q, s1_q, score_w), dtype=DType.FP32)
        budget = problem.constraints.get("core_group_budget")
        res, err = resolve_with_plugin(
            problem,
            "quant_lightning_indexer.rows",
            op_type="quant_lightning_indexer",
            outputs=(*problem.outputs, ws_desc, qk_desc, sc_desc),
            semantic_attrs={
                "key_layout": key_layout,
                "sparse_count": sparse_cnt,
                "sparse_mode": sparse_mode,
                "indices_only": indices_only,
            },
            intended_block_dim=int(budget) if budget is not None else problem.target.aic_count,
        )
        if err is not None:
            return err
        resolved, _, res_fp = res
        ib = dict(resolved.selection.inner_block)
        block_s2 = int(ib["BLOCK_S2"])
        query_rows = int(resolved.selection.tile_geometry["TILE_ROWS"])
        tile_count_q = int(resolved.runtime.tilecnt)
        k_tiles = key_window_tiles(q_t, block_s2)
        scale_tiles = (math.gcd(16, page // block_s2) if is_pa else 16) if block_s2 >= 64 else 1
        constexprs_q: dict[str, Any] = {
            "BLOCK_S2": block_s2,
            "BLOCK_D": int(ib["BLOCK_D"]),
            "BLOCK_G": int(ib["BLOCK_G"]),
            "BLOCK_TOPK": int(ib["BLOCK_TOPK"]),
            "BLOCK_TOPK_KEEP": int(ib["BLOCK_TOPK_KEEP"]),
            "LOCAL_CAP": int(ib["LOCAL_CAP"]),
            "FP16_SCALE": int(q_scale.dtype is DType.FP16),
            "K_TILES": int(k_tiles),
            "IS_INT8": int(q_t.dtype is DType.INT8),
            "IS_PA": int(is_pa),
            "BLOCK_SIZE": page if is_pa else block_s2,
            "SCALE_TILES": int(scale_tiles),
            "ENCODED_STRIDE": 2 * score_w,
            "QUERY_ROWS": query_rows,
            "HEADS": g_q,
            "INDICES_ONLY": indices_only,
        }
        workspaces_q = (
            WorkspaceSpec(name="workspace", pool=MemoryPool.RECYCLABLE_GM, nbytes=max(64, tensor_nbytes(ws_desc)), role="scratch", io_position="after_outputs"),
            WorkspaceSpec(name="qk_workspace", pool=MemoryPool.RECYCLABLE_GM, nbytes=max(64, tensor_nbytes(qk_desc)), role="scratch", io_position="after_outputs"),
            WorkspaceSpec(name="score_workspace", pool=MemoryPool.RECYCLABLE_GM, nbytes=max(64, tensor_nbytes(sc_desc)), role="scratch", io_position="after_outputs"),
        )
        ref_q = VariantRef(
            op="quant_lightning_indexer",
            provider="td",
            variant_id=f"td.quant_lightning_indexer.r{b_q * s1_q}.t{tile_count_q}.v1",
            core_mode="mix",
            inner_block=constexprs_q,
        )
        return VariantSolution(
            ref=ref_q,
            tile_count=tile_count_q,
            tile_geometry={"TILE_ROWS": query_rows, "TILE_COUNT": tile_count_q},
            packed_args=resolved.packed_args,
            access_windows=full_tensor_windows(problem, tile_count_q),
            resources=ResourceFootprint(
                engine="mix",
                ub_bytes=res_fp.ub_bytes,
                l1_bytes=res_fp.l1_bytes,
                l0a_bytes=res_fp.l0a_bytes,
                l0b_bytes=res_fp.l0b_bytes,
                l0c_bytes=res_fp.l0c_bytes,
            ),
            task_cost=task_cost_for_core_mode("mix", moe_affinity=bool(problem.constraints.get("moe_affinity", True))),
            workspaces=workspaces_q,
        )

    if problem.op == "kv_quant_sparse_flash_attention":
        key_t = problem.inputs[0]
        query_t = problem.inputs[2]
        bt_t = problem.inputs[4]
        layout_kv = str(problem.attrs.get("layout_kv", "PA_BSND")).upper()
        is_pa = layout_kv == "PA_BSND"
        bs = int(key_t.shape[1]) if (is_pa and len(key_t.shape) >= 2) else 0
        max_blocks = int(bt_t.shape[-1]) if (is_pa and bt_t.shape) else 0
        budget = problem.constraints.get("core_group_budget")
        res, err = resolve_with_plugin(
            problem,
            "kv_quant_sparse_flash_attention.query",
            op_type="kv_quant_sparse_flash_attention",
            semantic_attrs={
                "layout_kv": layout_kv,
                "block_size": bs,
                "sparse_mode": int(problem.attrs["sparse_mode"]),
            },
            intended_block_dim=int(budget) if budget is not None else problem.target.aic_count,
        )
        if err is not None:
            return err
        resolved, windows_fa, res_fp = res
        ib = dict(resolved.selection.inner_block)
        pa_shift = (bs.bit_length() - 1) if (is_pa and bs > 0 and (bs & (bs - 1)) == 0) else -1
        q_dtype = "bf16" if query_t.dtype is DType.BF16 else "fp16"
        kv_dtype = "int8" if key_t.dtype is DType.INT8 else "fp8"
        tile_count_fa = int(resolved.runtime.tilecnt)
        constexprs_fa: dict[str, Any] = {
            "BM": int(ib["BM"]),
            "BN": int(ib["BN"]),
            "GR": int(ib["GR"]),
            "SOFTMAX_SCALE": float(problem.attrs["softmax_scale"]),
            "QUERY_DTYPE_STR": q_dtype,
            "KV_DTYPE_STR": kv_dtype,
            "KV_IS_PA": is_pa,
            "DOUBLE_BUF_SP": bool(ib["DOUBLE_BUF_SP"]),
            "Q_PARTIAL": bool(ib["Q_PARTIAL"]),
            "PA_BLOCK_SHIFT": pa_shift,
            "BT_IN_UB": is_pa and (0 < max_blocks <= 256),
        }
        ref_fa = VariantRef(
            op="kv_quant_sparse_flash_attention",
            provider="td",
            variant_id=f"td.kv_quant_sparse_flash_attention.t{tile_count_fa}.v1",
            core_mode="mix",
            inner_block=constexprs_fa,
        )
        return VariantSolution(
            ref=ref_fa,
            tile_count=tile_count_fa,
            tile_geometry={"TILE_COUNT": tile_count_fa},
            packed_args=resolved.packed_args,
            access_windows=windows_fa,
            resources=ResourceFootprint(
                engine="mix",
                ub_bytes=res_fp.ub_bytes,
                l1_bytes=res_fp.l1_bytes,
                l0a_bytes=res_fp.l0a_bytes,
                l0b_bytes=res_fp.l0b_bytes,
                l0c_bytes=res_fp.l0c_bytes,
            ),
            task_cost=task_cost_for_core_mode("mix", moe_affinity=bool(problem.constraints.get("moe_affinity", True))),
        )

    if problem.op == "moe_gating_topk":
        x = problem.inputs[0]
        rows = int(x.shape[0])
        num_experts = int(x.shape[-1])
        has_bias = len(problem.inputs) == 2
        group_count = int(problem.attrs.get("group_count", 1))
        group_stride = cdiv(num_experts // max(1, group_count), 128) * 128
        prepared_shape = (rows, group_count, group_stride)
        ws_outs = [RegionTensor(name="prepared", shape=prepared_shape, dtype=DType.FP32)]
        if has_bias:
            ws_outs.append(RegionTensor(name="prepared_bias", shape=prepared_shape, dtype=DType.FP32))
        sem_attrs = {
            "k": int(problem.attrs.get("topk", problem.attrs.get("k", 8))),
            "group_count": group_count,
            "k_group": int(problem.attrs.get("k_group", 1)),
            "group_select_mode": int(problem.attrs.get("group_select_mode", 0)),
            "norm_type": int(problem.attrs.get("norm_type", 1)),
            "renorm": int(problem.attrs.get("renorm", 0)),
            "routed_scaling_factor": float(problem.attrs.get("gating_routed_scaling_factor", 1.0)),
            "eps": float(problem.attrs.get("eps", 1e-20)),
            "has_bias": has_bias,
            "out_mode": 1 if len(problem.outputs) >= 3 else 0,
            "group_stride": group_stride,
            "round_bf16_io": bool(problem.attrs.get("round_bf16_io", True)),
        }
        res, err = resolve_with_plugin(
            problem,
            "moe_gating_topk.rows",
            op_type="moe_gating_topk",
            outputs=(*problem.outputs, *ws_outs),
            semantic_attrs=sem_attrs,
            intended_block_dim=problem.target.aiv_count,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        inner = dict(resolved.selection.inner_block)
        native_rows = int(inner["NATIVE_ROWS"])
        native_tail = int(inner["NATIVE_TAIL"])
        row_batch = min(16, 1 << (max(1, native_rows) - 1).bit_length())
        constexprs = {
            "NATIVE_ROWS": native_rows,
            "NATIVE_TAIL": native_tail,
            "ROW_BATCH": row_batch,
        }
        ws_nbytes = max(256, rows * group_count * group_stride * 4)
        workspaces = (
            WorkspaceSpec(name="prepared", pool=MemoryPool.RECYCLABLE_GM, nbytes=ws_nbytes, role="scratch", io_position="after_outputs"),
            WorkspaceSpec(name="prepared_bias", pool=MemoryPool.RECYCLABLE_GM, nbytes=ws_nbytes, role="scratch", io_position="after_outputs"),
        ) if has_bias else (
            WorkspaceSpec(name="prepared", pool=MemoryPool.RECYCLABLE_GM, nbytes=ws_nbytes, role="scratch", io_position="after_outputs"),
        )
        tile_count = int(resolved.runtime.tilecnt)
        ref = VariantRef(
            op="moe_gating_topk",
            provider="td",
            variant_id=f"td.moe_gating_topk.r{rows}.nr{native_rows}.nt{native_tail}.v1",
            core_mode="aiv",
            inner_block=constexprs,
        )
        return VariantSolution(
            ref=ref,
            tile_count=tile_count,
            tile_geometry=dict(resolved.selection.tile_geometry),
            packed_args=resolved.packed_args,
            access_windows=windows,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
            workspaces=workspaces,
        )

    if problem.op == "moe_init_routing_v3":
        if "topk" not in problem.attrs:
            return UnsupportedRegion(problem.region_id, problem.op, "moe_init_routing_v3 requires explicit 'topk' attr", "missing_attr")
        from ..tiling.ops.moe_init_routing_v3 import routing_column_window

        res, err = resolve_with_plugin(
            problem,
            "moe_init_routing_v3.rows",
            op_type="moe_init_routing_v3",
            semantic_attrs={},
            intended_block_dim=problem.target.aiv_count,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        inner = dict(resolved.selection.inner_block)
        x = problem.inputs[0]
        ids = problem.inputs[1]
        batch = int(inner["INDEX_BATCH"])
        last_batch = int(inner["LAST_INDEX_BATCH"])
        window = routing_column_window(int(inner["COLUMN_SPAN"]), int(inner["LAST_COLUMN_SPAN"]))
        constexprs = {
            "BLOCK_H": int(inner["BLOCK_H"]),
            "T": int(x.shape[0]),
            "H": int(x.shape[1]),
            "K": int(ids.shape[1]),
            "CORES": int(inner["CORE_COUNT"]),
            "BATCH": batch,
            "LAST_BATCH": last_batch,
            "INDEX_BLOCK": 1 << (max(1, batch, last_batch) - 1).bit_length(),
            "COLUMN_WINDOW": int(window),
        }
        tile_count = int(resolved.runtime.tilecnt)
        ref = VariantRef(
            op="moe_init_routing_v3",
            provider="td",
            variant_id=f"td.moe_init_routing_v3.t{x.shape[0]}.h{x.shape[1]}.bh{inner['BLOCK_H']}.c{tile_count}.v1",
            core_mode="aiv",
            inner_block=constexprs,
        )
        return VariantSolution(
            ref=ref,
            tile_count=tile_count,
            tile_geometry=dict(resolved.selection.tile_geometry),
            packed_args=resolved.packed_args,
            access_windows=windows,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
            workspaces=(),
        )

    if problem.op == "moe_finalize_routing_v2":
        if len(problem.inputs) != 5 or len(problem.outputs) != 1:
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                "moe_finalize_routing_v2 expects 5 semantic inputs (expanded, row_idx, skip1, scales, expert_idx) and 1 output",
                "arity",
            )
        expanded, row_idx, skip1, scales, expert_idx = problem.inputs
        null_skip2 = RegionTensor(name="null_skip2", shape=(1,), dtype=expanded.dtype)
        null_bias = RegionTensor(name="null_bias", shape=(1,), dtype=expanded.dtype)
        plugin_inputs = (expanded, row_idx, skip1, null_skip2, null_bias, scales, expert_idx)
        skip1_null = bool(problem.attrs.get("skip1_null", False))
        sem_attrs = {
            "skip1_null": skip1_null,
            "skip2_null": True,
            "bias_null": True,
            "scales_null": False,
            "round_routed_before_skip": bool(problem.attrs.get("round_routed_before_skip", True)),
            "drop_pad_mode": int(problem.attrs.get("drop_pad_mode", 0)),
            "moe_scale": float(problem.attrs.get("routed_scaling_factor", 2.5)),
        }
        res, err = resolve_with_plugin(
            problem,
            "moe_finalize_routing_v2.rows",
            op_type="moe_finalize_routing_v2",
            inputs=plugin_inputs,
            semantic_attrs=sem_attrs,
            intended_block_dim=problem.target.aiv_count,
        )
        if err is not None:
            return err
        resolved, windows, res_fp = res
        inner = dict(resolved.selection.inner_block)
        width = int(inner["BLOCK_H"])
        constexprs = {
            "WIDTH": width,
            "TOP_K": int(resolved.runtime.args["K"]),
            "SKIP1_NULL": skip1_null,
        }
        workspaces = (
            WorkspaceSpec(name="null_skip2", pool=MemoryPool.PERSISTENT_GM, nbytes=64, role="scratch", io_position="after_inputs", io_index=3),
            WorkspaceSpec(name="null_bias", pool=MemoryPool.PERSISTENT_GM, nbytes=64, role="scratch", io_position="after_inputs", io_index=4),
        )
        tile_count = int(resolved.runtime.tilecnt)
        ref = VariantRef(
            op="moe_finalize_routing_v2",
            provider="td",
            variant_id=f"td.moe_finalize_routing_v2.w{width}.t{tile_count}.v1",
            core_mode="aiv",
            inner_block=constexprs,
        )
        return VariantSolution(
            ref=ref,
            tile_count=tile_count,
            tile_geometry=dict(resolved.selection.tile_geometry),
            packed_args=resolved.packed_args,
            access_windows=windows,
            resources=res_fp,
            task_cost=task_cost_for_core_mode("aiv"),
            workspaces=workspaces,
        )

    return UnsupportedRegion(problem.region_id, problem.op, f"no authoritative resolver for {problem.op!r}", "op_unknown")
