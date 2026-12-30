# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L2 JointPlanner: sole candidate orchestrator connecting ir, operators (L1-A), and scheduling (L1-B)."""
from __future__ import annotations

from collections import defaultdict
import hashlib
from typing import Mapping

from ..ir.types import OpNode, Program
from ..ir.verify import specialize, verify
from ..operators.catalog import emit_artifact, resolve_region
from ..operators.contracts import (
    DeviceArtifact,
    RegionProblem,
    RegionTensor,
    UnsupportedRegion,
    VariantSolution,
)
from ..scheduling.contracts import (
    LaunchSpec,
    LinkedArtifactSpec,
    ScheduleConflict,
    ScheduleDraft,
    SchedulePolicy,
    TaskView,
)
from ..scheduling.control_encoder import encode_control_blob
from ..scheduling.planner import plan_schedule
from ..target.spec import MemoryPool
from .contracts import (
    CompilationFailure,
    CompileRequest,
    ExecutionPlan,
    GraphCostReport,
    MemoryPlan,
    TaskNode,
)
from .dependencies import derive_dependencies
from .memory import plan_memory


def _project_region(program: Program, op: OpNode, request: CompileRequest) -> RegionProblem:
    """Project an IR OpNode into an L1-A RegionProblem by value (L1-A never sees IR objects)."""
    in_tensors = []
    for vid in op.inputs:
        val = program.values[vid]
        in_tensors.append(
            RegionTensor(
                name=val.name,
                shape=val.type.concrete_shape(),
                dtype=val.type.dtype,
                layout=val.type.layout,
                strides=val.type.strides,
                is_weight=(val.kind == "weight"),
            )
        )
    out_tensors = []
    for vid in op.outputs:
        val = program.values[vid]
        out_tensors.append(
            RegionTensor(
                name=val.name,
                shape=val.type.concrete_shape(),
                dtype=val.type.dtype,
                layout=val.type.layout,
                strides=val.type.strides,
            )
        )
    # Merge op-type constraints and op-id constraints + explicit moe_affinity & provider policy.
    merged_constraints: dict[str, object] = {"moe_affinity": request.moe_affinity}
    prov = request.op_providers.get(op.id) or request.op_providers.get(op.op) or request.op_providers.get("*")
    if prov is not None:
        merged_constraints["provider"] = prov
    if op.op in request.op_constraints:
        merged_constraints.update(request.op_constraints[op.op])
    if op.id in request.op_constraints:
        merged_constraints.update(request.op_constraints[op.id])
    return RegionProblem(
        region_id=op.id,
        op=op.op,
        inputs=tuple(in_tensors),
        outputs=tuple(out_tensors),
        target=request.target,
        attrs=op.attrs,
        constraints=merged_constraints,
    )


def _to_schedule_views(
    tasks: tuple[TaskNode, ...],
    memory: MemoryPlan,
    variant_id_to_idx: Mapping[str, int],
) -> tuple[TaskView, ...]:
    """Project L2 tasks + L1-A TaskCost + memory required_order into L1-B TaskViews by value."""
    mem_preds_by_task: dict[int, list[int]] = defaultdict(list)
    for pred_tid, succ_tid in memory.required_order:
        mem_preds_by_task[succ_tid].append(pred_tid)

    views: list[TaskView] = []
    for t in tasks:
        in_slots = [memory.value_to_slot_id[vid] for vid in t.input_value_ids]
        out_slots = [memory.value_to_slot_id[vid] for vid in t.output_value_ids]
        ws_indexed: list[tuple[int, int]] = []
        ws_after_in: list[int] = []
        ws_after_out: list[int] = []
        for pos, sid, io_idx in memory.op_workspace_slots.get(t.op_id, ()):
            if io_idx is not None:
                ws_indexed.append((io_idx, sid))
            elif pos == "after_inputs":
                ws_after_in.append(sid)
            elif pos == "after_outputs":
                ws_after_out.append(sid)
        for io_idx, sid in sorted(ws_indexed):
            in_slots.insert(io_idx, sid)
        io_slots = tuple((*in_slots, *ws_after_in, *out_slots, *ws_after_out))
        views.append(
            TaskView(
                task_id=t.task_id,
                op_id=t.op_index,
                tile_id=t.tile_id,
                tile_count=t.tile_count,
                variant_id=t.variant.ref.variant_id,
                core_mode=t.variant.ref.core_mode,
                path_weight=t.variant.task_cost.path_weight,
                worker_increment=t.variant.task_cost.worker_increment,
                variant_idx=variant_id_to_idx[t.variant.ref.variant_id],
                predecessors=t.predecessors,
                memory_order_predecessors=tuple(sorted(mem_preds_by_task.get(t.task_id, ()))),
                co_resident_group=t.variant.co_resident_group,
                is_collective=t.variant.is_collective,
                io_slots=io_slots,
                args_bytes=t.variant.packed_args,
            )
        )
    return tuple(views)


def _verify_joint(
    tasks: tuple[TaskNode, ...],
    memory: MemoryPlan,
    schedule: ScheduleDraft,
) -> None:
    """Verify cross-pillar invariants: memory reuse ordering respected in schedule."""
    pos = {tid: rank for rank, tid in enumerate(schedule.ordered_task_ids)}
    if len(pos) != len(tasks):
        raise CompilationFailure(
            "joint_verify",
            f"schedule covers {len(pos)} tasks but candidate has {len(tasks)}",
        )
    for pred_tid, succ_tid in memory.required_order:
        if pos[pred_tid] >= pos[succ_tid]:
            raise CompilationFailure(
                "joint_verify",
                f"memory reuse ordering violated: task {pred_tid} must complete before {succ_tid}",
            )


def _program_fingerprint(program: Program) -> tuple:
    """Canonical structural + concrete-shape + named-port/weight digest of a specialized Program."""
    vals = tuple(
        (
            vid,
            val.name,
            val.kind,
            val.type.concrete_shape(),
            int(val.type.dtype),
            int(val.type.layout),
            val.type.strides,
            val.view,
            val.pin_no_reuse,
        )
        for vid, val in sorted(program.values.items())
    )
    weights = tuple(
        (k, w.value_id, w.weight_layout, w.scale_for, w.source_consumers)
        for k, w in sorted(program.weights.items())
    )
    ops = tuple(
        (
            op.id,
            op.op,
            op.inputs,
            op.outputs,
            tuple(sorted(op.attrs.items())),
            op.state_reads,
            op.state_writes,
        )
        for op in program.ops
    )
    return (
        program.entry,
        program.inputs,
        vals,
        weights,
        ops,
        tuple(sorted(program.outputs.items())),
        tuple(sorted(program.diagnostics.items())),
    )


def _derive_dynamic_expert_skip_groups(
    program: Program,
    variants: Mapping[str, VariantSolution],
    artifacts: Mapping[str, DeviceArtifact],
) -> tuple[tuple[tuple[int, int, int], ...], int, int, int]:
    """Derive exact driver.cpp::prepareInactiveExperts (producer, up, down) triples from graph topology.

    Strictly data-driven from L1-A DeviceArtifact.dynamic_expert_skip + concrete graph producer-consumer
    edges + tensor descriptors (zero op-name guessing in L1-B). Validates every driver.cpp:1172-1304
    structural invariant:
      - producer < up < down < op_count
      - down - up == skip_steps (uniform across all groups)
      - sort/count op < producer outputs compact (INT64 [E]) & active (INT32 [E+1]) consumed by up & down
      - producer emits >= 2 outputs consumed directly by up
      - contiguous chain op -> op+1 across [up .. down] with uniform tile_count == experts_per_tile
      - disjoint groups across layers (never merges different layers into one group).
    """
    from ..target.spec import DType

    op_count = len(program.ops)
    if op_count == 0:
        return (), 0, 0, 1

    def _is_skip_op(idx: int) -> bool:
        sol = variants[program.ops[idx].id]
        return bool(artifacts[sol.ref.variant_id].dynamic_expert_skip)

    groups: list[tuple[int, int, int]] = []
    occupied: set[int] = set()
    num_experts = 0
    skip_steps = 0
    experts_per_tile = 1

    i = 0
    while i < op_count:
        if not _is_skip_op(i):
            i += 1
            continue
        # Collect maximal contiguous run [up .. down] of skip-capable ops sharing a dataflow chain.
        up = i
        j = i
        while j + 1 < op_count and _is_skip_op(j + 1):
            prev_outs = set(program.ops[j].outputs)
            next_ins = {program.root_value_id(v) for v in program.ops[j + 1].inputs}
            if not (prev_outs & next_ins):
                break
            j += 1
        down = j
        i = j + 1

        if down <= up:
            continue
        up_op = program.ops[up]
        down_op = program.ops[down]
        up_roots = [program.root_value_id(v) for v in up_op.inputs]
        down_roots = [program.root_value_id(v) for v in down_op.inputs]
        up_root_set = set(up_roots)
        down_root_set = set(down_roots)

        # Find compact (INT64 [E]) & active (INT32 [E+1]) shared by up and down, produced by a single sort op < up.
        shared_compact = None
        shared_active = None
        sort_idx = None
        for cand_sort in range(up):
            s_outs = program.ops[cand_sort].outputs
            for first in s_outs:
                if first not in up_root_set or first not in down_root_set:
                    continue
                t1 = program.values[first].type
                if t1.dtype is not DType.INT64 or len(t1.shape) != 1:
                    continue
                e_cnt = int(t1.concrete_shape()[0])
                if e_cnt <= 0:
                    continue
                for second in s_outs:
                    if second == first or second not in up_root_set or second not in down_root_set:
                        continue
                    t2 = program.values[second].type
                    if t2.dtype is DType.INT32 and len(t2.shape) == 1 and int(t2.concrete_shape()[0]) >= e_cnt + 1:
                        shared_compact = first
                        shared_active = second
                        sort_idx = cand_sort
                        break
                if shared_compact is not None:
                    break
            if shared_compact is not None:
                break
        if shared_compact is None or shared_active is None or sort_idx is None:
            continue

        e_cnt = int(program.values[shared_compact].type.concrete_shape()[0])
        has_expert_weight = any(
            len(program.values[v].type.shape) >= 2 and int(program.values[v].type.concrete_shape()[0]) == e_cnt
            for v in up_roots
        )
        if not has_expert_weight:
            continue

        # Find producer op (> sort_idx, < up) with >= 2 outputs consumed directly by up.
        producer = None
        for cand_prod in range(up - 1, sort_idx, -1):
            prod_outs = set(program.ops[cand_prod].outputs)
            if len(prod_outs & up_root_set) >= 2:
                producer = cand_prod
                break
        if producer is None or producer in occupied:
            continue

        # Verify uniform tile_count == experts_per_tile across [up .. down].
        tile_counts = [variants[program.ops[k].id].tile_count for k in range(up, down + 1)]
        if not tile_counts or any(tc <= 0 or tc != tile_counts[0] for tc in tile_counts):
            continue
        grp_tiles = tile_counts[0]
        grp_steps = down - up
        if grp_tiles > e_cnt:
            continue
        if groups:
            if e_cnt != num_experts or grp_steps != skip_steps or grp_tiles != experts_per_tile:
                raise CompilationFailure(
                    "planning",
                    f"inconsistent dynamic expert skip group ({producer}, {up}, {down}): "
                    f"(E={e_cnt}, steps={grp_steps}, tiles={grp_tiles}) != "
                    f"({num_experts}, {skip_steps}, {experts_per_tile})",
                )
        else:
            num_experts = e_cnt
            skip_steps = grp_steps
            experts_per_tile = grp_tiles

        for k in (producer, *range(up, down + 1)):
            if k in occupied:
                raise CompilationFailure("planning", f"overlapping dynamic expert skip op index {k}")
            occupied.add(k)
        groups.append((producer, up, down))

    if not groups:
        return (), 0, 0, 1
    return tuple(groups), num_experts, skip_steps, experts_per_tile


class JointPlanner:
    """Sole owner of candidate compilation (v1 produces one deterministic candidate)."""

    def compile(self, program: Program, request: CompileRequest) -> ExecutionPlan:
        if not isinstance(program, Program):
            raise TypeError(f"expected Program, got {type(program).__name__}")
        if not isinstance(request, CompileRequest):
            raise TypeError(f"expected CompileRequest, got {type(request).__name__}")

        # 1. Verify and specialize (pure functional; never mutates caller's program/request).
        verify(program)
        concrete = specialize(program, request.dim_bindings) if program.symbols else program

        # 2. C05: resolve every op via L1-A operators catalog.
        variants: dict[str, VariantSolution] = {}
        for op in concrete.ops:
            region = _project_region(concrete, op, request)
            resolved = resolve_region(region)
            if isinstance(resolved, UnsupportedRegion):
                raise CompilationFailure("operators", resolved.reason, detail=resolved)
            variants[op.id] = resolved

        # 3. Emit deduplicated device artifacts via L1-A and verify variant_id -> build_identity injectivity.
        artifacts: dict[str, DeviceArtifact] = {}
        for sol in variants.values():
            exp_lib = (
                request.exported_libraries.get(sol.ref.variant_id)
                or request.exported_libraries.get(sol.ref.op)
            )
            art = emit_artifact(
                sol.ref,
                target_name=request.target.name,
                exported_library=exp_lib,
            )
            existing = artifacts.get(sol.ref.variant_id)
            if existing is None:
                artifacts[sol.ref.variant_id] = art
            elif existing.build_identity != art.build_identity:
                raise CompilationFailure(
                    "operators",
                    f"variant_id collision for {sol.ref.variant_id!r}: "
                    f"{existing.build_identity} != {art.build_identity}",
                )
        variant_id_to_idx = {vid: idx for idx, vid in enumerate(sorted(artifacts))}

        # 4. Derive dynamic expert skip groups BEFORE dependency/memory/scheduling so L2
        #    builds the exact per-lane DAG and terminal skip-op set required by driver.cpp.
        skip_groups, skip_num_e, skip_steps, skip_ept = _derive_dynamic_expert_skip_groups(
            concrete, variants, artifacts
        )
        dep_graph = derive_dependencies(concrete, variants, expert_skip_groups=skip_groups)
        memory = plan_memory(
            concrete,
            dep_graph.tasks,
            dep_graph.op_task_ranges,
            variants,
            reuse=request.memory_reuse,
            expert_skip_groups=skip_groups,
        )

        # Compute full skip_pre_dispatch_ops = [up .. down] PLUS every direct consumer of down
        # (required by driver.cpp:1309-1312: inactive lane consumer must skip device counter polling).
        skip_ops_set: set[int] = set()
        if skip_groups:
            tid_to_op_idx = {t.task_id: t.op_index for t in dep_graph.tasks}
            succ_ops_by_op: dict[int, set[int]] = {}
            for t in dep_graph.tasks:
                for p in t.predecessors:
                    p_op = tid_to_op_idx[p]
                    if p_op != t.op_index:
                        succ_ops_by_op.setdefault(p_op, set()).add(t.op_index)
            for p_tid, c_tid in memory.required_order:
                p_op = tid_to_op_idx[p_tid]
                c_op = tid_to_op_idx[c_tid]
                if p_op != c_op:
                    succ_ops_by_op.setdefault(p_op, set()).add(c_op)
            for _prod, up, down in skip_groups:
                for k in range(up, down + 1):
                    skip_ops_set.add(k)
                skip_ops_set.update(succ_ops_by_op.get(down, ()))
        dynamic_expert_skip_ops = tuple(sorted(skip_ops_set))

        # 5. C06: project TaskViews (carrying L1-A TaskCost + variant_idx + memory required_order) to L1-B scheduler.
        task_views = _to_schedule_views(dep_graph.tasks, memory, variant_id_to_idx)
        policy = SchedulePolicy(
            backend=request.execution_backend,
            target=request.target,
            core_group_budget=request.core_group_budget,
            moe_affinity=request.moe_affinity,
            completion_mode=request.completion_mode,
            prune_deps=request.prune_deps,
        )
        schedule = plan_schedule(task_views, policy)
        if isinstance(schedule, ScheduleConflict):
            raise CompilationFailure("scheduling", schedule.reason, detail=schedule)

        # 6. Verify all tasks were scheduled and memory reuse order holds (for both backends).
        _verify_joint(dep_graph.tasks, memory, schedule)

        # 7. Whole-graph cost snapshot (explicitly NotEstimated in v1).
        max_h = max(schedule.critical_path_heights.values(), default=0)
        cost_report = GraphCostReport(
            status="NotEstimated",
            op_count=len(concrete.ops),
            task_count=len(dep_graph.tasks),
            raw_dependency_edges=dep_graph.raw_dependency_edges,
            max_task_predecessors=dep_graph.max_task_predecessors,
            total_recyclable_gm_bytes=memory.pool_bytes[MemoryPool.RECYCLABLE_GM],
            max_critical_path_height=max_h,
        )

        # 8. Freeze image_identity, plan_key (covering full concrete program + packed_args + policy), LaunchSpec.
        image_payload = repr(
            (
                request.target.fingerprint,
                request.execution_backend,
                sorted((k, a.build_identity, a.symbol, a.core_mode) for k, a in artifacts.items()),
            )
        )
        image_identity = hashlib.sha256(image_payload.encode("utf-8")).hexdigest()[:16]

        plan_payload = repr(
            (
                _program_fingerprint(concrete),
                image_identity,
                request.core_group_budget,
                request.moe_affinity,
                request.completion_mode,
                request.memory_reuse,
                request.prune_deps,
                tuple(sorted(request.op_providers.items())),
                tuple(sorted(request.exported_libraries.items())),
                tuple(
                    (
                        op.id,
                        variants[op.id].ref.variant_id,
                        sorted(variants[op.id].tile_geometry.items()),
                        variants[op.id].packed_args,
                    )
                    for op in concrete.ops
                ),
            )
        )
        plan_key = hashlib.sha256(plan_payload.encode("utf-8")).hexdigest()[:16]

        slot_offsets_by_id = {
            memory.value_to_slot_id[vid]: entry
            for vid, entry in memory.slot_offsets.items()
        }
        # External root slots (inputs, non-weight output roots, state versions) are caller-bound;
        # external view slots derive their address automatically from slot_roots[view_sid].
        rebind_root_vids = (
            *concrete.inputs,
            *(
                root_vid
                for vid in concrete.outputs.values()
                for root_vid in (concrete.root_value_id(vid),)
                if concrete.values[root_vid].kind != "weight"
            ),
            *(v for sp in concrete.states.values() for v in sp.versions),
        )
        rebind_slots = tuple(
            sorted(
                {
                    memory.value_to_slot_id[vid]
                    for vid in rebind_root_vids
                    if vid in memory.value_to_slot_id
                }
            )
        )
        weight_slots = tuple(
            sorted(
                {
                    memory.value_to_slot_id[wspec.value_id]
                    for wspec in concrete.weights.values()
                    if wspec.value_id in memory.value_to_slot_id
                }
            )
        )
        alias_groups = tuple(
            tuple(memory.value_to_slot_id[vid] for vid in sport.versions if vid in memory.value_to_slot_id)
            for sport in concrete.states.values()
            if len(sport.versions) > 1
        )
        linked_artifacts = tuple(
            LinkedArtifactSpec(
                variant_id=k,
                symbol=a.symbol,
                core_mode=a.core_mode,
                source_kind=a.source_kind,
                required_symbols=a.required_symbols,
                constexprs=a.constexprs,
                compiler_options=a.compiler_options,
                library_path=a.library_path,
                dynamic_expert_skip=a.dynamic_expert_skip,
            )
            for k, a in sorted(artifacts.items())
        )
        op_profile_labels = tuple(
            {
                "op_id": op_idx,
                "operator": op.op,
                "invocation": op_idx,
                "provider": variants[op.id].ref.provider,
                "requested_provider": (
                    request.op_providers.get(op.id)
                    or request.op_providers.get(op.op)
                    or request.op_providers.get("*")
                    or variants[op.id].ref.provider
                ),
                "tile_count": int(variants[op.id].tile_count),
                "task_type": artifacts[variants[op.id].ref.variant_id].symbol,
            }
            for op_idx, op in enumerate(concrete.ops)
        )
        output_slots = {
            name: memory.value_to_slot_id[vid]
            for name, vid in concrete.outputs.items()
        }
        # Preserve distinct logical tensor IDs (never conflated by recyclable GM slot sharing)
        # so C++ OpGraph / driver.cpp::prepareInactiveExperts sees exact shapes, dtypes, and ports.
        logical_tensors: list[tuple[int, tuple[int, ...], int]] = []
        vid_to_ltid: dict[str, int] = {}
        for vid in sorted(concrete.values):
            if vid not in memory.value_to_slot_id:
                continue
            sid = memory.value_to_slot_id[vid]
            vtype = concrete.values[vid].type
            vid_to_ltid[vid] = len(logical_tensors)
            logical_tensors.append((sid, vtype.concrete_shape(), int(vtype.dtype)))
        ws_sid_to_ltid: dict[int, int] = {}

        def _ws_ltid(sid: int) -> int:
            lt = ws_sid_to_ltid.get(sid)
            if lt is None:
                nbytes = int(slot_offsets_by_id[sid][2])
                lt = len(logical_tensors)
                logical_tensors.append((sid, (nbytes,), 8))
                ws_sid_to_ltid[sid] = lt
            return lt

        op_io_roles = []
        for op in concrete.ops:
            in_tids = [vid_to_ltid[v] for v in op.inputs]
            out_tids = tuple(vid_to_ltid[v] for v in op.outputs)
            ws_indexed: list[tuple[int, int]] = []
            ws_after_in: list[int] = []
            ws_after_out: list[int] = []
            for pos, sid, io_idx in memory.op_workspace_slots.get(op.id, ()):
                lt = _ws_ltid(sid)
                if io_idx is not None:
                    ws_indexed.append((io_idx, lt))
                elif pos == "after_inputs":
                    ws_after_in.append(lt)
                else:
                    ws_after_out.append(lt)
            for io_idx, lt in sorted(ws_indexed):
                in_tids.insert(io_idx, lt)
            op_io_roles.append((tuple((*in_tids, *ws_after_in)), out_tids, tuple(ws_after_out)))
        control_blob = encode_control_blob(schedule, slot_offsets_by_id)
        launch_spec = LaunchSpec(
            backend=request.execution_backend,
            image_identity=image_identity,
            schedule=schedule,
            slot_offsets=slot_offsets_by_id,
            pool_bytes=memory.pool_bytes,
            rebind_slots=rebind_slots,
            weight_slots=weight_slots,
            slot_roots=memory.slot_roots,
            alias_groups=alias_groups,
            linked_artifacts=linked_artifacts,
            control_blob=control_blob,
            expert_skip_groups=skip_groups,
            expert_skip_num_experts=skip_num_e,
            expert_skip_steps=skip_steps,
            expert_skip_experts_per_tile=skip_ept,
            dynamic_expert_skip_ops=dynamic_expert_skip_ops,
            op_profile_labels=op_profile_labels,
            output_slots=output_slots,
            logical_tensors=tuple(logical_tensors),
            op_io_roles=tuple(op_io_roles),
        )
        return ExecutionPlan(
            entry=concrete.entry,
            target=request.target,
            plan_key=plan_key,
            image_identity=image_identity,
            program=concrete,
            variants=variants,
            tasks=dep_graph.tasks,
            memory=memory,
            schedule=schedule,
            artifacts=artifacts,
            launch_spec=launch_spec,
            cost_report=cost_report,
        )


def compile_program(program: Program, request: CompileRequest) -> ExecutionPlan:
    """Top-level L2 compilation entry (C01/C03)."""
    return JointPlanner().compile(program, request)
