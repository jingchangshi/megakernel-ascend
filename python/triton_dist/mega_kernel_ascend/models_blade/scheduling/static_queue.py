# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L1-B decentralized static-queue scheduler consuming L1-A TaskCost via TaskView.

Preserves baseline collective co-resident supernodes, MIX core-group affinity,
per-role vs mix_leader publication, worker-load tie-break, frontier dependency
pruning, and FIFO + collective co-schedulability verification.
Never imports operators, tiling, ir, or planning.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import heapq
from types import MappingProxyType
from typing import Literal, Mapping, Sequence, Union

from ..target.spec import CoreRole
from .contracts import (
    ScheduleConflict,
    ScheduleDraft,
    SchedulePolicy,
    TaskView,
    WorkerQueueEntry,
)


@dataclass(frozen=True)
class PhysicalWorkerProjection:
    """Physical worker projection of a decentralized ScheduleDraft matching Ascend 950 hardware ABI.

    In ``mix`` mode every core group ``cg`` has 3 physical workers:
    - ``cg`` (AIC)
    - ``num_core_groups + 2 * cg`` (AIV0)
    - ``num_core_groups + 2 * cg + 1`` (AIV1)
    MIX tasks project onto all 3 workers in lockstep; AIC/AIV tasks project onto their single worker.
    In ``pure_aiv`` mode each core group has 1 physical worker ``cg``.
    """

    launch_mode: Literal["mix", "pure_aiv"]
    completion_mode: Literal["per_role", "mix_leader"]
    num_core_groups: int
    num_workers: int
    num_completion_slots: int
    task_slots: Mapping[int, tuple[int, ...]]
    worker_entries: tuple[tuple[tuple[WorkerQueueEntry, int, int], ...], ...]
    worker_queues: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_slots", MappingProxyType(dict(self.task_slots)))


def project_physical_worker_queues(draft: ScheduleDraft) -> PhysicalWorkerProjection:
    """Project a decentralized ScheduleDraft onto physical worker FIFO queues and verify acyclicity."""
    if draft.backend != "decentralized":
        raise ValueError(f"project_physical_worker_queues requires backend='decentralized', got {draft.backend!r}")

    launch_mode = draft.control_metadata.get("launch_mode", "mix")
    completion_mode = draft.control_metadata.get("completion_mode", "per_role")
    num_cg = int(draft.control_metadata.get("num_core_groups", 0))
    if launch_mode not in ("mix", "pure_aiv"):
        raise ValueError(f"invalid launch_mode {launch_mode!r}")
    if completion_mode not in ("per_role", "mix_leader"):
        raise ValueError(f"invalid completion_mode {completion_mode!r}")
    if num_cg < 1:
        raise ValueError(f"invalid num_core_groups {num_cg}")

    entries_by_tid: dict[int, WorkerQueueEntry] = {}
    for entries in draft.worker_queues.values():
        for entry in entries:
            if entry.task_id in entries_by_tid:
                raise ValueError(f"duplicate task_id {entry.task_id} in ScheduleDraft.worker_queues")
            entries_by_tid[entry.task_id] = entry

    if set(entries_by_tid) != set(draft.ordered_task_ids):
        raise ValueError("ScheduleDraft.ordered_task_ids does not match worker_queues task set")

    num_workers = num_cg if launch_mode == "pure_aiv" else 3 * num_cg
    worker_lists: list[list[tuple[WorkerQueueEntry, int, int]]] = [[] for _ in range(num_workers)]
    task_slots: dict[int, tuple[int, ...]] = {}
    next_slot = 0

    for tid in draft.ordered_task_ids:
        entry = entries_by_tid[tid]
        cg = int(entry.core_group)
        if not (0 <= cg < num_cg):
            raise ValueError(f"task {tid} core_group={cg} out of [0, {num_cg})")
        if launch_mode == "pure_aiv":
            if entry.role != "pure_aiv":
                raise ValueError(f"pure_aiv launch_mode requires role='pure_aiv', got {entry.role!r} on task {tid}")
            slot = next_slot
            next_slot += 1
            task_slots[tid] = (slot,)
            worker_lists[cg].append((entry, slot, 0))
        elif entry.role == "mix":
            aic_w = cg
            aiv0_w = num_cg + 2 * cg
            aiv1_w = num_cg + 2 * cg + 1
            if completion_mode == "per_role":
                s_aic, s_aiv0, s_aiv1 = next_slot, next_slot + 1, next_slot + 2
                next_slot += 3
                task_slots[tid] = (s_aic, s_aiv0, s_aiv1)
            else:
                s_aic, s_aiv0, s_aiv1 = next_slot, -1, -1
                next_slot += 1
                task_slots[tid] = (s_aic,)
            worker_lists[aic_w].append((entry, s_aic, 0))
            worker_lists[aiv0_w].append((entry, s_aiv0, 1))
            worker_lists[aiv1_w].append((entry, s_aiv1, 2))
        elif entry.role == "aic":
            slot = next_slot
            next_slot += 1
            task_slots[tid] = (slot,)
            worker_lists[cg].append((entry, slot, 0))
        elif entry.role == "aiv0":
            slot = next_slot
            next_slot += 1
            task_slots[tid] = (slot,)
            worker_lists[num_cg + 2 * cg].append((entry, slot, 0))
        elif entry.role == "aiv1":
            slot = next_slot
            next_slot += 1
            task_slots[tid] = (slot,)
            worker_lists[num_cg + 2 * cg + 1].append((entry, slot, 0))
        else:
            raise ValueError(f"unsupported worker role {entry.role!r} on task {tid}")

    # Verify every core group's 3 physical workers observe the exact same MIX subsequence.
    if launch_mode == "mix":
        for cg in range(num_cg):
            seqs = [
                tuple(e.task_id for e, _, _ in worker_lists[w] if e.role == "mix")
                for w in (cg, num_cg + 2 * cg, num_cg + 2 * cg + 1)
            ]
            if not (seqs[0] == seqs[1] == seqs[2]):
                raise ValueError(f"core_group {cg} physical workers disagree on MIX subsequence: {seqs}")

    # Verify combined physical intra-worker FIFO + wait_tasks + collective supernode acyclicity.
    tid_to_super: dict[int, int] = {}
    next_super = 0
    for grp, members in draft.collective_groups.items():
        phys_workers_used: list[int] = []
        for tid in members:
            e = entries_by_tid[tid]
            if launch_mode == "pure_aiv":
                phys_workers_used.append(int(e.core_group))
            elif e.role == "aiv0":
                phys_workers_used.append(num_cg + 2 * int(e.core_group))
            elif e.role == "aiv1":
                phys_workers_used.append(num_cg + 2 * int(e.core_group) + 1)
            else:
                raise ValueError(f"collective task {tid} in group {grp!r} has non-AIV role {e.role!r}")
        if len(set(phys_workers_used)) != len(members):
            raise ValueError(
                f"collective group {grp!r} serialized multiple tiles onto one physical worker: {phys_workers_used}"
            )
        sid = next_super
        next_super += 1
        for tid in members:
            tid_to_super[tid] = sid

    for tid in draft.ordered_task_ids:
        if tid not in tid_to_super:
            tid_to_super[tid] = next_super
            next_super += 1

    s_succs: list[set[int]] = [set() for _ in range(next_super)]
    s_indeg = [0] * next_super

    def _add_edge(u_tid: int, v_tid: int) -> None:
        su, sv = tid_to_super[u_tid], tid_to_super[v_tid]
        if su == sv:
            raise ValueError(f"physical FIFO/wait deadlock between task {u_tid} and {v_tid}")
        if sv not in s_succs[su]:
            s_succs[su].add(sv)
            s_indeg[sv] += 1

    for w_list in worker_lists:
        for (a_e, _, _), (b_e, _, _) in zip(w_list, w_list[1:]):
            _add_edge(a_e.task_id, b_e.task_id)
    for tid, entry in entries_by_tid.items():
        for wt in entry.wait_tasks:
            _add_edge(wt, tid)

    q = deque(s for s in range(next_super) if s_indeg[s] == 0)
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in s_succs[u]:
            s_indeg[v] -= 1
            if s_indeg[v] == 0:
                q.append(v)
    if visited != next_super:
        raise ValueError("cycle or cross-role MIX rendezvous deadlock detected across physical worker queues")

    return PhysicalWorkerProjection(
        launch_mode=launch_mode,
        completion_mode=completion_mode,
        num_core_groups=num_cg,
        num_workers=num_workers,
        num_completion_slots=next_slot,
        task_slots=task_slots,
        worker_entries=tuple(tuple(wl) for wl in worker_lists),
        worker_queues=tuple(tuple(e.task_id for e, _, _ in wl) for wl in worker_lists),
    )


def plan_static_queue(
    tasks: Sequence[TaskView],
    policy: SchedulePolicy,
) -> Union[ScheduleDraft, ScheduleConflict]:
    """Compute immutable static per-worker queues or return a structured ScheduleConflict."""
    if not tasks:
        return ScheduleConflict(
            code="INVALID_POLICY",
            affected_tasks=(),
            reason="cannot schedule empty task list",
        )

    num_cg = policy.num_core_groups
    aiv_per_group = policy.aiv_per_group
    id_to_idx: dict[int, int] = {}
    for idx, t in enumerate(tasks):
        if t.task_id in id_to_idx:
            return ScheduleConflict(
                code="INVALID_POLICY",
                affected_tasks=(t.task_id,),
                reason=f"duplicate task_id {t.task_id}",
            )
        id_to_idx[t.task_id] = idx

    total_nodes = len(tasks)
    real_modes = {t.core_mode for t in tasks}
    pure_aiv = real_modes == {"aiv"}
    avail_aiv = num_cg if pure_aiv else num_cg * aiv_per_group

    # 1. Validate collective co-residency constraints BEFORE placement.
    coll_groups: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(tasks):
        if t.is_collective:
            grp = t.co_resident_group or f"collective_op_{t.op_id}"
            if t.core_mode != "aiv":
                return ScheduleConflict(
                    code="CORE_MODE_UNSUPPORTED",
                    affected_tasks=(t.task_id,),
                    group=grp,
                    reason=f"collective task {t.task_id} must run on aiv, got {t.core_mode!r}",
                )
            coll_groups[grp].append(i)

    for grp, members in coll_groups.items():
        if len(members) > avail_aiv:
            return ScheduleConflict(
                code="CO_RESIDENCY_EXCEEDED",
                affected_tasks=tuple(tasks[i].task_id for i in members),
                group=grp,
                required_workers=len(members),
                available_workers=avail_aiv,
                reason=(
                    f"collective group {grp!r} requires {len(members)} concurrent AIV workers, "
                    f"exceeding available {avail_aiv} (num_core_groups={num_cg}, pure_aiv={pure_aiv})"
                ),
            )

    # 2. Build adjacency (data deps + memory reuse ordering edges).
    comp_preds: list[list[int]] = [[] for _ in range(total_nodes)]
    comp_succs: list[list[int]] = [[] for _ in range(total_nodes)]
    for i, t in enumerate(tasks):
        for pred_tid in t.all_predecessors:
            if pred_tid not in id_to_idx:
                return ScheduleConflict(
                    code="INVALID_POLICY",
                    affected_tasks=(t.task_id,),
                    reason=f"task {t.task_id} references unknown predecessor {pred_tid}",
                )
            p_idx = id_to_idx[pred_tid]
            if p_idx == i:
                return ScheduleConflict(
                    code="CYCLE_DETECTED",
                    affected_tasks=(t.task_id,),
                    reason=f"self-dependency on task {t.task_id}",
                )
            comp_preds[i].append(p_idx)
            comp_succs[p_idx].append(i)

    # 3. Contract collective supernodes and compute critical-path height using TaskView.path_weight.
    node_super = [-1] * total_nodes
    super_weight: list[int] = []
    coll_super: dict[str, int] = {}
    for u, t in enumerate(tasks):
        if t.is_collective:
            grp = t.co_resident_group or f"collective_op_{t.op_id}"
            sid = coll_super.get(grp)
            if sid is None:
                sid = len(super_weight)
                coll_super[grp] = sid
                super_weight.append(t.path_weight)
            node_super[u] = sid
        else:
            node_super[u] = len(super_weight)
            super_weight.append(t.path_weight)

    num_super = len(super_weight)
    super_succs: list[list[int]] = [[] for _ in range(num_super)]
    super_seen: list[set[int]] = [set() for _ in range(num_super)]
    super_indeg = [0] * num_super
    for u in range(total_nodes):
        su = node_super[u]
        for v in comp_succs[u]:
            sv = node_super[v]
            if su == sv:
                return ScheduleConflict(
                    code="CYCLE_DETECTED",
                    affected_tasks=(tasks[u].task_id, tasks[v].task_id),
                    reason=f"cycle or intra-collective dependency between task {tasks[u].task_id} and {tasks[v].task_id}",
                )
            if sv not in super_seen[su]:
                super_seen[su].add(sv)
                super_succs[su].append(sv)
                super_indeg[sv] += 1

    super_q = deque(s for s in range(num_super) if super_indeg[s] == 0)
    super_topo: list[int] = []
    while super_q:
        cur_s = super_q.popleft()
        super_topo.append(cur_s)
        for nxt_s in super_succs[cur_s]:
            super_indeg[nxt_s] -= 1
            if super_indeg[nxt_s] == 0:
                super_q.append(nxt_s)
    if len(super_topo) != num_super:
        stuck = tuple(tasks[u].task_id for u in range(total_nodes) if super_indeg[node_super[u]] > 0)
        return ScheduleConflict(
            code="CYCLE_DETECTED",
            affected_tasks=stuck,
            reason="cycle or collective co-scheduling deadlock detected in task DAG",
        )

    super_h = [0] * num_super
    for cur_s in reversed(super_topo):
        max_child = max((super_h[nxt_s] for nxt_s in super_succs[cur_s]), default=0)
        super_h[cur_s] = super_weight[cur_s] + max_child
    crit_height: dict[int, int] = {i: super_h[node_super[i]] for i in range(total_nodes)}

    # 4. Deterministic critical-path topological sort (exact baseline heap key).
    rem_indeg = [len(preds) for preds in comp_preds]
    heap: list[tuple[int, int, int, int, int]] = []
    for idx in range(total_nodes):
        if rem_indeg[idx] == 0:
            t = tasks[idx]
            heapq.heappush(
                heap,
                (-crit_height[idx], 0 if t.is_collective else 1, t.op_id, t.tile_id, idx),
            )

    ordered_nodes: list[int] = []
    while heap:
        _, _, _, _, cur = heapq.heappop(heap)
        ordered_nodes.append(cur)
        for nxt in comp_succs[cur]:
            rem_indeg[nxt] -= 1
            if rem_indeg[nxt] == 0:
                nt = tasks[nxt]
                heapq.heappush(
                    heap,
                    (-crit_height[nxt], 0 if nt.is_collective else 1, nt.op_id, nt.tile_id, nxt),
                )

    if len(ordered_nodes) != total_nodes:
        return ScheduleConflict(
            code="CYCLE_DETECTED",
            affected_tasks=tuple(tasks[i].task_id for i in range(total_nodes) if i not in set(ordered_nodes)),
            reason="cycle detected in task dependencies",
        )

    # 5. Topological worker placement (monotonic FIFO order, consuming TaskView.worker_increment).
    rr_aic = 0
    rr_aiv = 0
    rr_mix = 0
    aiv_slots = num_cg * aiv_per_group
    num_phys_workers = num_cg if pure_aiv else num_cg * (1 + aiv_per_group)
    worker_load = [0] * num_phys_workers
    coll_used_workers: dict[str, set[int]] = defaultdict(set)
    op_tile_to_cg: dict[tuple[int, int], int] = {}
    mix_op_used_cgs: dict[int, set[int]] = defaultdict(set)

    node_rank: dict[int, int] = {node_idx: rank for rank, node_idx in enumerate(ordered_nodes)}
    task_pub_workers: dict[int, tuple[int, ...]] = {}
    queues: dict[tuple[int, CoreRole], list[WorkerQueueEntry]] = defaultdict(list)

    for node_idx in ordered_nodes:
        t = tasks[node_idx]
        inc = t.worker_increment
        if pure_aiv:
            if t.is_collective:
                grp = t.co_resident_group or f"collective_op_{t.op_id}"
                used = coll_used_workers[grp]
                cands = [c for c in range(num_cg) if c not in used]
                core_group = min(cands, key=lambda c: (worker_load[c], (c - rr_aiv) % num_cg))
                used.add(core_group)
            else:
                core_group = min(range(num_cg), key=lambda c: (worker_load[c], (c - rr_aiv) % num_cg))
            worker_load[core_group] += inc
            rr_aiv = (core_group + 1) % num_cg
            role: CoreRole = "pure_aiv"
            pub_workers: tuple[int, ...] = (core_group,)
        elif t.core_mode == "aic":
            core_group = min(range(num_cg), key=lambda c: (worker_load[c], (c - rr_aic) % num_cg))
            worker_load[core_group] += inc
            rr_aic = (core_group + 1) % num_cg
            role = "aic"
            pub_workers = (core_group,)
        elif t.core_mode == "aiv":
            if t.is_collective:
                grp = t.co_resident_group or f"collective_op_{t.op_id}"
                used = coll_used_workers[grp]
                cands = [c for c in range(aiv_slots) if c not in used]
                aiv_idx = min(cands, key=lambda c: (worker_load[num_cg + c], (c - rr_aiv) % aiv_slots))
                used.add(aiv_idx)
            else:
                aiv_idx = min(range(aiv_slots), key=lambda c: (worker_load[num_cg + c], (c - rr_aiv) % aiv_slots))
            worker_load[num_cg + aiv_idx] += inc
            rr_aiv = (aiv_idx + 1) % aiv_slots
            core_group = aiv_idx // aiv_per_group
            role = "aiv0" if (aiv_idx % aiv_per_group) == 0 else "aiv1"
            pub_workers = (num_cg + aiv_idx,)
        else:
            preferred_cg = None
            if policy.moe_affinity:
                used_cgs = mix_op_used_cgs[t.op_id]
                best_same_tile: tuple[int, int] | None = None
                unique_pred_cgs: set[int] = set()
                for src in comp_preds[node_idx]:
                    st = tasks[src]
                    if st.core_mode == "mix":
                        cg = op_tile_to_cg.get((st.op_id, st.tile_id))
                        if cg is not None:
                            unique_pred_cgs.add(cg)
                            if st.tile_id == t.tile_id and (
                                best_same_tile is None or src < best_same_tile[0]
                            ):
                                best_same_tile = (src, cg)
                if best_same_tile is not None and best_same_tile[1] not in used_cgs:
                    preferred_cg = best_same_tile[1]
                elif len(unique_pred_cgs) == 1:
                    cand_cg = next(iter(unique_pred_cgs))
                    if cand_cg not in used_cgs:
                        preferred_cg = cand_cg
            if preferred_cg is not None:
                core_group = preferred_cg
            else:
                core_group = min(
                    range(num_cg),
                    key=lambda c: (
                        max(
                            worker_load[c],
                            *(worker_load[num_cg + aiv_per_group * c + s] for s in range(aiv_per_group)),
                        ),
                        (c - rr_mix) % num_cg,
                    ),
                )
            worker_load[core_group] += inc
            for s in range(aiv_per_group):
                worker_load[num_cg + aiv_per_group * core_group + s] += inc
            rr_mix = (core_group + 1) % num_cg
            op_tile_to_cg[(t.op_id, t.tile_id)] = core_group
            mix_op_used_cgs[t.op_id].add(core_group)
            role = "mix"
            if policy.completion_mode == "per_role":
                pub_workers = (
                    core_group,
                    *(num_cg + aiv_per_group * core_group + s for s in range(aiv_per_group)),
                )
            else:
                pub_workers = (core_group,)

        task_pub_workers[node_idx] = pub_workers

        if policy.prune_deps:
            best_by_worker: dict[int, int] = {}
            for src in comp_preds[node_idx]:
                r_val = node_rank[src]
                for w_idx in task_pub_workers[src]:
                    if r_val > best_by_worker.get(w_idx, -1):
                        best_by_worker[w_idx] = r_val
            # Preserve full per-publishing-worker frontier (matching decentralized_graph.py:965).
            wait_ranks = sorted(set(best_by_worker.values()))
            wait_tasks = tuple(tasks[ordered_nodes[r]].task_id for r in wait_ranks)
        else:
            wait_tasks = tuple(sorted(tasks[p].task_id for p in comp_preds[node_idx]))

        queues[(core_group, role)].append(
            WorkerQueueEntry(
                task_id=t.task_id,
                op_id=t.op_id,
                tile_id=t.tile_id,
                tile_count=t.tile_count,
                variant_id=t.variant_id,
                core_group=core_group,
                role=role,
                variant_idx=t.variant_idx,
                wait_tasks=wait_tasks,
                publish_workers=pub_workers,
                io_slots=t.io_slots,
                args_bytes=t.args_bytes,
            )
        )

    draft = ScheduleDraft(
        backend="decentralized",
        ordered_task_ids=tuple(tasks[i].task_id for i in ordered_nodes),
        worker_queues={k: tuple(v) for k, v in sorted(queues.items())},
        worker_loads={w: load for w, load in enumerate(worker_load)},
        critical_path_heights={tasks[i].task_id: crit_height[i] for i in range(total_nodes)},
        collective_groups={g: tuple(tasks[i].task_id for i in idxs) for g, idxs in coll_groups.items()},
        control_metadata={
            "launch_mode": "pure_aiv" if pure_aiv else "mix",
            "completion_mode": policy.completion_mode,
            "moe_affinity": policy.moe_affinity,
            "num_core_groups": num_cg,
            "avail_aiv": avail_aiv,
        },
    )
    validate_static_schedule(tasks, draft)
    return draft


def validate_static_schedule(tasks: Sequence[TaskView], draft: ScheduleDraft) -> None:
    """Always-on schedule invariant checker including FIFO + collective co-schedulability."""
    task_map = {t.task_id: t for t in tasks}
    if set(draft.ordered_task_ids) != set(task_map):
        raise ValueError("ScheduleDraft.ordered_task_ids does not match task set")
    pos = {tid: idx for idx, tid in enumerate(draft.ordered_task_ids)}

    seen_in_queues: dict[int, tuple[int, CoreRole]] = {}
    entries_by_tid: dict[int, WorkerQueueEntry] = {}
    for q_key, entries in draft.worker_queues.items():
        prev_rank = -1
        for entry in entries:
            if entry.task_id in seen_in_queues:
                raise ValueError(f"task {entry.task_id} scheduled on multiple queues")
            seen_in_queues[entry.task_id] = q_key
            entries_by_tid[entry.task_id] = entry
            cur_rank = pos[entry.task_id]
            if cur_rank <= prev_rank:
                raise ValueError(f"FIFO order inversion on queue {q_key}: task {entry.task_id}")
            prev_rank = cur_rank
            for wt in entry.wait_tasks:
                if pos[wt] >= cur_rank:
                    raise ValueError(f"task {entry.task_id} waits on non-preceding task {wt}")

    if set(seen_in_queues) != set(task_map):
        raise ValueError("worker_queues do not cover all tasks")

    for tid, t in task_map.items():
        for p in t.all_predecessors:
            if pos[p] >= pos[tid]:
                raise ValueError(f"dependency order violated: {p} must precede {tid}")

    # Verify collective co-residency and combined FIFO+wait supernode acyclicity.
    tid_to_super: dict[int, int] = {}
    next_super = 0
    for grp, members in draft.collective_groups.items():
        queues_used = [seen_in_queues[tid] for tid in members]
        if len(set(queues_used)) != len(members):
            raise ValueError(
                f"collective group {grp!r} serialized multiple tiles onto one worker queue: {queues_used}"
            )
        sid = next_super
        next_super += 1
        for tid in members:
            tid_to_super[tid] = sid

    if draft.collective_groups:
        for tid in task_map:
            if tid not in tid_to_super:
                tid_to_super[tid] = next_super
                next_super += 1
        s_succs: list[set[int]] = [set() for _ in range(next_super)]
        s_indeg = [0] * next_super

        def _add_edge(u_tid: int, v_tid: int) -> None:
            su, sv = tid_to_super[u_tid], tid_to_super[v_tid]
            if su == sv:
                raise ValueError(f"FIFO/wait collective deadlock between task {u_tid} and {v_tid}")
            if sv not in s_succs[su]:
                s_succs[su].add(sv)
                s_indeg[sv] += 1

        for entries in draft.worker_queues.values():
            for a, b in zip(entries, entries[1:]):
                _add_edge(a.task_id, b.task_id)
        for tid, entry in entries_by_tid.items():
            for wt in entry.wait_tasks:
                _add_edge(wt, tid)

        q = deque(s for s in range(next_super) if s_indeg[s] == 0)
        visited = 0
        while q:
            u = q.popleft()
            visited += 1
            for v in s_succs[u]:
                s_indeg[v] -= 1
                if s_indeg[v] == 0:
                    q.append(v)
        if visited != next_super:
            raise ValueError("collective co-schedulability cycle detected across worker FIFO queues")

    # Always validate physical 3-role MIX projection and physical FIFO+wait acyclicity.
    project_physical_worker_queues(draft)
