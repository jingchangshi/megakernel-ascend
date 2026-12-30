# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L1-B central AICPU control-table scheduler (backend-owned, no L1-A or L2 imports)."""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Sequence, Union

from .contracts import (
    AicpuTaskEntry,
    ScheduleConflict,
    ScheduleDraft,
    SchedulePolicy,
    TaskView,
)


def plan_aicpu_schedule(
    tasks: Sequence[TaskView],
    policy: SchedulePolicy,
) -> Union[ScheduleDraft, ScheduleConflict]:
    """Validate dependencies/co-residency and produce an immutable AICPU ScheduleDraft."""
    if not tasks:
        return ScheduleConflict(
            code="INVALID_POLICY",
            affected_tasks=(),
            reason="cannot schedule empty task list",
        )

    id_to_task = {t.task_id: t for t in tasks}
    avail_aiv = policy.num_core_groups * policy.aiv_per_group

    coll_groups: dict[str, list[int]] = defaultdict(list)
    for t in tasks:
        if t.is_collective:
            grp = t.co_resident_group or f"collective_op_{t.op_id}"
            coll_groups[grp].append(t.task_id)
    for grp, members in coll_groups.items():
        if len(members) > avail_aiv:
            return ScheduleConflict(
                code="CO_RESIDENCY_EXCEEDED",
                affected_tasks=tuple(members),
                group=grp,
                required_workers=len(members),
                available_workers=avail_aiv,
                reason=f"AICPU collective group {grp!r} requires {len(members)} AIVs > {avail_aiv}",
            )

    succs: dict[int, list[int]] = {t.task_id: [] for t in tasks}
    indeg: dict[int, int] = {t.task_id: 0 for t in tasks}
    for t in tasks:
        for p in t.all_predecessors:
            if p not in id_to_task:
                return ScheduleConflict(
                    code="INVALID_POLICY",
                    affected_tasks=(t.task_id,),
                    reason=f"unknown predecessor {p} on task {t.task_id}",
                )
            succs[p].append(t.task_id)
            indeg[t.task_id] += 1

    # Reject any dependency path between two members of the SAME co-resident collective group:
    # if member A waits for all-arrive and member B waits for A to complete, the group deadlocks.
    task_group: dict[int, str] = {}
    for grp, members in coll_groups.items():
        for tid in members:
            task_group[tid] = grp
    if coll_groups:
        # Build reachability over the DAG to catch both direct and transitive intra-group waits.
        for grp, members in coll_groups.items():
            member_set = set(members)
            for start in members:
                stack = list(succs[start])
                visited: set[int] = set()
                while stack:
                    cur = stack.pop()
                    if cur in visited:
                        continue
                    visited.add(cur)
                    if cur in member_set:
                        return ScheduleConflict(
                            code="CYCLE_DETECTED",
                            affected_tasks=(start, cur),
                            group=grp,
                            reason=f"AICPU intra-collective dependency between tasks {start} -> {cur} in co-resident group {grp!r}",
                        )
                    stack.extend(succs[cur])

    q = deque(sorted(tid for tid, d in indeg.items() if d == 0))
    ordered: list[int] = []
    while q:
        u = q.popleft()
        ordered.append(u)
        for v in sorted(succs[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    if len(ordered) != len(tasks):
        stuck = tuple(tid for tid, d in indeg.items() if d > 0)
        return ScheduleConflict(
            code="CYCLE_DETECTED",
            affected_tasks=stuck,
            reason="cycle detected in AICPU task dependencies",
        )

    aicpu_entries: list[AicpuTaskEntry] = []
    op_core_modes: dict[int, str] = {}
    op_tile_counts: dict[int, int] = {}
    for tid in ordered:
        t = id_to_task[tid]
        op_core_modes[t.op_id] = t.core_mode
        op_tile_counts[t.op_id] = t.tile_count
        aicpu_entries.append(
            AicpuTaskEntry(
                task_id=t.task_id,
                op_id=t.op_id,
                tile_id=t.tile_id,
                tile_count=t.tile_count,
                variant_id=t.variant_id,
                core_mode=t.core_mode,
                variant_idx=t.variant_idx,
                wait_tasks=t.all_predecessors,
                io_slots=t.io_slots,
                args_bytes=t.args_bytes,
            )
        )

    return ScheduleDraft(
        backend="aicpu",
        ordered_task_ids=tuple(ordered),
        worker_queues={},
        worker_loads={},
        critical_path_heights={},
        aicpu_tasks=tuple(aicpu_entries),
        collective_groups={g: tuple(m) for g, m in coll_groups.items()},
        control_metadata={
            "num_core_groups": policy.num_core_groups,
            "avail_aiv": avail_aiv,
            "op_core_modes": dict(sorted(op_core_modes.items())),
            "op_tile_counts": dict(sorted(op_tile_counts.items())),
        },
    )
