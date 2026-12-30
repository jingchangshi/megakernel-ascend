# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L2 five-pool GM/SHMEM memory planner emitting slot offsets and required reuse order edges."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from ..ir.types import Program
from ..operators.contracts import VariantSolution
from ..target.spec import ALIGNMENT, MemoryPool, SHMEM_PREFIX_BYTES
from .contracts import MemoryPlan, TaskNode


def _align_up(size: int, alignment: int = ALIGNMENT) -> int:
    if size <= 0:
        return 0
    return ((size + alignment - 1) // alignment) * alignment


@dataclass
class _RecyclableSlot:
    offset: int
    size: int
    producer_tasks: tuple[int, ...]
    last_user_tasks: tuple[int, ...]
    released: bool = False


def _maximal_dag_frontier(
    candidates: set[int],
    succ_map: Mapping[int, tuple[int, ...]],
) -> tuple[int, ...]:
    """Return every task in ``candidates`` that does NOT transitively reach another task in ``candidates``.

    Preserves 100% of unfinished writers and final readers (e.g. when a downstream op only
    reads a slice of a producer tensor) while eliminating redundant edges already implied by
    data dependencies.
    """
    if len(candidates) <= 1:
        return tuple(sorted(candidates))
    max_cand = max(candidates)
    dominated: set[int] = set()
    for start in sorted(candidates):
        stack = [s for s in succ_map.get(start, ()) if s <= max_cand]
        visited: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            if cur in candidates:
                dominated.add(start)
                break
            for nxt in succ_map.get(cur, ()):
                if nxt <= max_cand and nxt not in visited:
                    stack.append(nxt)
    return tuple(sorted(candidates - dominated))


def plan_memory(
    program: Program,
    tasks: Sequence[TaskNode],
    op_task_ranges: Mapping[str, tuple[int, int]],
    variants: Mapping[str, VariantSolution],
    *,
    reuse: bool = True,
    expert_skip_groups: tuple[tuple[int, int, int], ...] = (),
) -> MemoryPlan:
    """Assign backing GM values and operator workspaces to the five pools with explicit reuse edges.

    Rules:
    - Program inputs, program outputs, diagnostics, states, and pinned values
      are never reused for later allocations.
    - Weights/consts live in PERSISTENT_GM.
    - Non-retained intermediates and RECYCLABLE_GM operator scratch workspaces
      share `_RecyclableSlot` reuse with explicit ``required_order`` edges
      ``(last_consumer_task, new_producer_task)``.
    - Collective SHMEM workspaces never reuse SHMEM across unconfirmed remote
      completion.
    """
    # Build forward adjacency from data-dependency predecessors for exact frontier pruning.
    succ_lists: dict[int, list[int]] = {}
    for t in tasks:
        for pred in t.predecessors:
            succ_lists.setdefault(pred, []).append(t.task_id)
    succ_map = {k: tuple(v) for k, v in succ_lists.items()}

    external_output_roots: set[str] = {program.root_value_id(vid) for vid in program.outputs.values()}
    retained_roots: set[str] = set(external_output_roots)
    for vid in program.inputs:
        retained_roots.add(program.root_value_id(vid))
    for sport in program.states.values():
        for vid in sport.versions:
            retained_roots.add(program.root_value_id(vid))
    for vid, val in program.values.items():
        if val.pin_no_reuse:
            retained_roots.add(program.root_value_id(vid))

    last_use_op_idx: dict[str, int] = {}
    consumer_tasks_by_val: dict[str, list[int]] = {}
    shared_ws_max_bytes: dict[tuple[MemoryPool, str], int] = {}
    for op in program.ops:
        for ws in variants[op.id].workspaces:
            if ws.shared_group is not None:
                key = (ws.pool, ws.shared_group)
                shared_ws_max_bytes[key] = max(shared_ws_max_bytes.get(key, 0), ws.nbytes)
    shared_ws_allocated: dict[tuple[MemoryPool, str], int] = {}
    shared_ws_last_tasks: dict[tuple[MemoryPool, str], tuple[int, ...]] = {}

    for op_idx, op in enumerate(program.ops):
        lo, hi = op_task_ranges[op.id]
        op_tids = list(range(lo, hi))
        for inp_vid in op.inputs:
            root = program.root_value_id(inp_vid)
            last_use_op_idx[root] = op_idx
            consumer_tasks_by_val.setdefault(root, []).extend(op_tids)

    # Match baseline models_blade/memory.py:1239-1257 single-heap SHMEM layout:
    # SHMEM_PERSISTENT occupies [0, SHMEM_PREFIX_BYTES), SHMEM_RECYCLABLE starts at SHMEM_PREFIX_BYTES.
    pool_cursors: dict[MemoryPool, int] = {
        MemoryPool.PERSISTENT_GM: 0,
        MemoryPool.RECYCLABLE_GM: 0,
        MemoryPool.EXTERNAL: 0,
        MemoryPool.SHMEM_RECYCLABLE: SHMEM_PREFIX_BYTES,
        MemoryPool.SHMEM_PERSISTENT: 0,
    }
    slot_offsets: dict[str, tuple[MemoryPool, int, int]] = {}
    value_to_slot_id: dict[str, int] = {}
    op_workspace_slots: dict[str, list[tuple[str, int, int | None]]] = {}

    def _assign(vid: str, pool: MemoryPool, offset: int, nbytes: int) -> int:
        slot_offsets[vid] = (pool, offset, nbytes)
        if vid not in value_to_slot_id:
            value_to_slot_id[vid] = len(value_to_slot_id)
        return value_to_slot_id[vid]

    # 1. Assign external inputs, states, and persistent weights/consts.
    for vid in program.inputs:
        _assign(vid, MemoryPool.EXTERNAL, 0, program.values[vid].type.nbytes())

    for sport in program.states.values():
        nbytes = sport.type.nbytes()
        for vid in sport.versions:
            _assign(vid, MemoryPool.EXTERNAL, 0, nbytes)

    # Caller-bound weights reside in caller-owned device buffers (resolved via LaunchSpec.weight_slots
    # and RuntimeInstance bindings, never copied into a duplicate managed PERSISTENT_GM arena).
    for wspec in program.weights.values():
        vid = wspec.value_id
        _assign(vid, MemoryPool.PERSISTENT_GM, 0, program.values[vid].type.nbytes())

    # 2. Walk ops in topological order, allocating intermediates and workspaces.
    active_slots: dict[str, _RecyclableSlot] = {}
    free_slots: list[_RecyclableSlot] = []
    required_order: list[tuple[int, int]] = []
    reused_values: list[str] = []

    # Ops inside dynamic expert skip groups (producer and [up .. down]) must not
    # receive extra incoming/outgoing reuse required_order edges that violate
    # driver.cpp::prepareInactiveExperts fanout / single-predecessor invariants.
    skip_chain_ops: set[int] = {
        k for _prod, up, down in expert_skip_groups for k in range(up, down + 1)
    }
    skip_protected_ops: set[int] = set(skip_chain_ops) | {prod for prod, _up, _down in expert_skip_groups}

    def _alloc_recyclable(
        vid: str,
        raw_bytes: int,
        prod_tids: tuple[int, ...],
        *,
        pool: MemoryPool = MemoryPool.RECYCLABLE_GM,
        free_list: list[_RecyclableSlot] | None = None,
        allow_reuse: bool = True,
    ) -> tuple[int, _RecyclableSlot]:
        fl = free_slots if free_list is None else free_list
        aligned_bytes = _align_up(raw_bytes)
        chosen: _RecyclableSlot | None = None
        if reuse and allow_reuse and fl:
            fitting = [s for s in fl if s.size >= aligned_bytes]
            if fitting:
                chosen = min(fitting, key=lambda s: (s.size, s.offset))
                fl.remove(chosen)
                for prev_user in chosen.last_user_tasks:
                    for new_prod in prod_tids:
                        required_order.append((prev_user, new_prod))
                reused_values.append(vid)
                sid = _assign(vid, pool, chosen.offset, raw_bytes)
                return sid, _RecyclableSlot(
                    offset=chosen.offset,
                    size=chosen.size,
                    producer_tasks=prod_tids,
                    last_user_tasks=prod_tids,
                )
        off = pool_cursors[pool]
        pool_cursors[pool] = off + aligned_bytes
        sid = _assign(vid, pool, off, raw_bytes)
        return sid, _RecyclableSlot(
            offset=off,
            size=aligned_bytes,
            producer_tasks=prod_tids,
            last_user_tasks=prod_tids,
        )

    for op_idx, op in enumerate(program.ops):
        lo, hi = op_task_ranges[op.id]
        prod_tids = tuple(range(lo, hi))

        var = variants[op.id]
        alias_list = sorted(var.alias_input_indices)
        transient_gm_slots: list[_RecyclableSlot] = []
        for out_idx, out_vid in enumerate(op.outputs):
            if out_vid in slot_offsets:
                continue
            if out_idx < len(alias_list) and alias_list[out_idx] < len(op.inputs):
                src_vid = op.inputs[alias_list[out_idx]]
                src_root = program.root_value_id(src_vid)
                if src_root in slot_offsets:
                    value_to_slot_id[out_vid] = value_to_slot_id[src_root]
                    slot_offsets[out_vid] = slot_offsets[src_root]
                    continue
            val = program.values[out_vid]
            raw_bytes = val.type.nbytes()
            aligned_bytes = _align_up(raw_bytes)
            if out_vid in retained_roots:
                pool = MemoryPool.EXTERNAL if out_vid in external_output_roots else MemoryPool.PERSISTENT_GM
                if pool is MemoryPool.EXTERNAL:
                    _assign(out_vid, MemoryPool.EXTERNAL, 0, raw_bytes)
                else:
                    off = pool_cursors[pool]
                    pool_cursors[pool] = off + aligned_bytes
                    _assign(out_vid, pool, off, raw_bytes)
                continue
            _, slot = _alloc_recyclable(
                out_vid, raw_bytes, prod_tids, allow_reuse=(op_idx not in skip_chain_ops)
            )
            if out_vid not in last_use_op_idx:
                # Zero-consumer output retires AFTER this op's outputs & workspaces finish allocating.
                if op_idx not in skip_protected_ops:
                    transient_gm_slots.append(slot)
            else:
                active_slots[out_vid] = slot

        # Allocate operator-declared workspaces. RECYCLABLE_GM scratch reuses freed
        # slots with explicit local required_order edges. SHMEM_RECYCLABLE collective
        # stage slots are NEVER recycled across collectives because local tile completion
        # does not prove remote ranks have finished reading our stage (baseline memory.py:1178-1179).
        ws_entries: list[tuple[str, int, int | None]] = []
        for ws_idx, ws in enumerate(variants[op.id].workspaces):
            ws_vid = f"__ws:{op.id}:{ws_idx}:{ws.name}"
            if ws.shared_group is not None:
                sg_key = (ws.pool, ws.shared_group)
                if sg_key in shared_ws_allocated:
                    ws_sid = shared_ws_allocated[sg_key]
                    # Enforce strict cross-stage & cross-layer remote-release ordering on
                    # shared SHMEM workspaces (e.g. moe_ep_comm across exchange -> dispatch -> combine
                    # and across MoE layers) before the next stage overwrites the shared region.
                    prev_tids = shared_ws_last_tasks.get(sg_key, ())
                    for ptid in prev_tids:
                        for ctid in prod_tids:
                            if ptid != ctid:
                                required_order.append((ptid, ctid))
                else:
                    sg_bytes = shared_ws_max_bytes[sg_key]
                    aligned_ws = _align_up(sg_bytes)
                    off = pool_cursors[ws.pool]
                    if ws.pool is MemoryPool.SHMEM_PERSISTENT and off + aligned_ws > SHMEM_PREFIX_BYTES:
                        raise ValueError(
                            f"SHMEM_PERSISTENT overflow: {off + aligned_ws} exceeds prefix {SHMEM_PREFIX_BYTES}"
                        )
                    pool_cursors[ws.pool] = off + aligned_ws
                    ws_sid = _assign(f"__ws_shared:{ws.pool.name}:{ws.shared_group}", ws.pool, off, sg_bytes)
                    shared_ws_allocated[sg_key] = ws_sid
                shared_ws_last_tasks[sg_key] = prod_tids
            elif ws.pool is MemoryPool.RECYCLABLE_GM:
                ws_sid, ws_slot = _alloc_recyclable(
                    ws_vid, ws.nbytes, prod_tids, allow_reuse=(op_idx not in skip_chain_ops)
                )
                if op_idx not in skip_protected_ops:
                    transient_gm_slots.append(ws_slot)
            else:
                aligned_ws = _align_up(ws.nbytes)
                off = pool_cursors[ws.pool]
                if ws.pool is MemoryPool.SHMEM_PERSISTENT and off + aligned_ws > SHMEM_PREFIX_BYTES:
                    raise ValueError(
                        f"SHMEM_PERSISTENT overflow: {off + aligned_ws} exceeds prefix {SHMEM_PREFIX_BYTES}"
                    )
                pool_cursors[ws.pool] = off + aligned_ws
                ws_sid = _assign(ws_vid, ws.pool, off, ws.nbytes)
            if ws.io_position != "none":
                ws_entries.append((ws.io_position, ws_sid, ws.io_index))
        if ws_entries:
            op_workspace_slots[op.id] = ws_entries

        for ws_slot in transient_gm_slots:
            ws_slot.last_user_tasks = prod_tids
            ws_slot.released = True
            free_slots.append(ws_slot)

        # Retire any recyclable input whose last consumer is this op.
        # Keep the maximal DAG frontier of (producer_tasks | consumer_tasks) so
        # partial-slice consumers NEVER release unfinished producer tiles early!
        # Do not free slots directly on skip-protected ops (producer/[up..down]) so
        # later ops cannot attach memory-reuse edges onto producer/down fanout.
        for inp_vid in op.inputs:
            root = program.root_value_id(inp_vid)
            if root in active_slots and last_use_op_idx.get(root) == op_idx:
                slot = active_slots.pop(root)
                if op_idx not in skip_protected_ops:
                    all_users = set(slot.producer_tasks) | set(consumer_tasks_by_val.get(root, ()))
                    slot.last_user_tasks = _maximal_dag_frontier(all_users, succ_map)
                    slot.released = True
                    free_slots.append(slot)

    # Map view values to their backing root's pool + accumulated root_byte_offset,
    # and record slot_roots[view_sid] = (root_sid, root_byte_offset) for runtime binding.
    slot_roots: dict[int, tuple[int, int]] = {}
    for vid, val in program.values.items():
        if val.view is not None and vid not in slot_offsets:
            root = program.root_value_id(vid)
            pool, root_off, _ = slot_offsets[root]
            rel_off = program.root_byte_offset(vid)
            view_sid = _assign(vid, pool, root_off + rel_off, val.type.nbytes())
            slot_roots[view_sid] = (value_to_slot_id[root], rel_off)

    # Single symmetric heap capacity: SHMEM_RECYCLABLE offsets start at SHMEM_PREFIX_BYTES,
    # so reported pool_bytes includes the prefix whenever recyclable SHMEM slots exist.
    shmem_recy_cursor = pool_cursors[MemoryPool.SHMEM_RECYCLABLE]
    pool_bytes = {
        MemoryPool.PERSISTENT_GM: pool_cursors[MemoryPool.PERSISTENT_GM],
        MemoryPool.RECYCLABLE_GM: pool_cursors[MemoryPool.RECYCLABLE_GM],
        MemoryPool.EXTERNAL: 0,
        MemoryPool.SHMEM_RECYCLABLE: shmem_recy_cursor if shmem_recy_cursor > SHMEM_PREFIX_BYTES else 0,
        MemoryPool.SHMEM_PERSISTENT: pool_cursors[MemoryPool.SHMEM_PERSISTENT],
    }
    return MemoryPlan(
        slot_offsets=slot_offsets,
        pool_bytes=pool_bytes,
        required_order=tuple(sorted(set(required_order))),
        value_to_slot_id=value_to_slot_id,
        reused_values=tuple(reused_values),
        op_workspace_slots={k: tuple(v) for k, v in op_workspace_slots.items()},
        slot_roots=slot_roots,
    )
