# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Minimal static-queue decentralized megakernel runner without AICPU scheduling."""

from __future__ import annotations

from array import array
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import textwrap
from typing import Dict, Iterator, Literal, Sequence

import torch

from triton_dist.language.extra.ascend.device_export import DeviceFunction
from triton_dist.mega_kernel_ascend.kernels.ascendc.device import CORE_TYPE as ASCENDC_CORE_TYPE
from .compiler import compile_dispatch, mega_target, observe_compile


CoreMode = Literal["aic", "aiv", "mix"]
CoreRole = Literal["aic", "aiv0", "aiv1", "mix", "pure_aiv"]
LaunchMode = Literal["mix", "pure_aiv"]
CompletionMode = Literal["per_role", "mix_leader"]

_TASK_STRIDE_U64 = 8
_DEBUG_STRIDE_U64 = 4
_TRACE_STRIDE_I64 = 10
_PROFILE_METRICS_BYTES = 640064

_ASCENDC_PLACEMENT_TO_MODE: Dict[str, CoreMode] = {
    "cube": "aic",
    "vector": "aiv",
    "cube_and_vector": "mix",
}


@dataclass(frozen=True)
class OpSpec:
    """Device operator descriptor backed by a TA DeviceFunction or AscendC object."""

    op_id: int
    name: str
    core_mode: CoreMode
    device_fn: DeviceFunction | None = None
    ascendc_symbol: str | None = None

    def __post_init__(self) -> None:
        if self.op_id < 0:
            raise ValueError(f"op_id must be non-negative, got {self.op_id}")
        if not self.name or not self.name.isidentifier():
            raise ValueError(f"op name must be a non-empty identifier, got {self.name!r}")
        if self.core_mode not in ("aic", "aiv", "mix"):
            raise ValueError(f"invalid core_mode {self.core_mode!r}")
        has_ta = self.device_fn is not None
        has_ascendc = self.ascendc_symbol is not None
        if has_ta == has_ascendc:
            raise ValueError(
                f"OpSpec({self.name!r}) must set exactly one of device_fn or ascendc_symbol"
            )
        if has_ta and self.device_fn.mode != self.core_mode:
            raise ValueError(
                f"OpSpec({self.name!r}) core_mode={self.core_mode!r} does not match "
                f"DeviceFunction.mode={self.device_fn.mode!r}"
            )
        if has_ascendc:
            placement = ASCENDC_CORE_TYPE.get(self.ascendc_symbol)
            if placement not in _ASCENDC_PLACEMENT_TO_MODE:
                raise ValueError(
                    f"Unsupported or unknown AscendC symbol {self.ascendc_symbol!r}"
                )
            expected_mode = _ASCENDC_PLACEMENT_TO_MODE[placement]
            if expected_mode != self.core_mode:
                raise ValueError(
                    f"OpSpec({self.name!r}) core_mode={self.core_mode!r} does not match "
                    f"AscendC placement {placement!r} ({expected_mode!r})"
                )


@dataclass(frozen=True)
class TaskSpec:
    """Single logical task executed by a core or 3-role MIX core group."""

    task_id: int
    op_name: str
    core_group: int
    role: CoreRole
    ios_ptrs: tuple[int, ...] = ()
    args_bytes: bytes = b""
    tile_id: int = 0
    tile_count: int = 1
    deps: tuple[int, ...] = ()
    delay_iters: int = 0
    role_delays: tuple[int, int, int] = (0, 0, 0)
    trace_slot: int = -1
    model_op_id: int = -1


@dataclass(frozen=True)
class StaticSchedule:
    """Validated static worker queues and packed GM control buffers."""

    launch_mode: LaunchMode
    completion_mode: CompletionMode
    num_core_groups: int
    num_workers: int
    slot_stride: int
    num_completion_slots: int
    task_slots: Dict[int, tuple[int, ...]]
    worker_queues: tuple[tuple[int, ...], ...]
    worker_queue_offsets: torch.Tensor
    worker_queue_counts: torch.Tensor
    task_table: torch.Tensor
    dep_slots: torch.Tensor
    ios_blob: torch.Tensor
    args_blob: torch.Tensor
    completion_buf: torch.Tensor
    debug_table: torch.Tensor | None = None
    trace_buf: torch.Tensor | None = None
    task_ios_offsets: Dict[int, int] | None = None
    ios_words_cpu: torch.Tensor | None = None


def pointer_as_i64(address: int) -> int:
    """Convert a uint64 device address into its two's-complement int64 bit pattern."""
    addr = int(address)
    if not (0 <= addr < (1 << 64)):
        raise ValueError(f"pointer address out of uint64 range: {addr}")
    return addr if addr < (1 << 63) else addr - (1 << 64)


def _check_flat_packing_abi() -> None:
    if sys.byteorder != "little":
        raise RuntimeError(f"static schedule flat packing requires little-endian host, got {sys.byteorder}")
    if array("Q").itemsize != 8 or array("q").itemsize != 8 or array("i").itemsize != 4:
        raise RuntimeError("host array.array item sizes do not match uint64/int64/int32 ABI")


def _tensor_from_buffer(buf, *, dtype: torch.dtype, device: torch.device, shape: tuple[int, ...] | None = None) -> torch.Tensor:
    view = torch.frombuffer(buf, dtype=dtype)
    if shape is not None:
        view = view.view(*shape)
    if device.type == "cpu":
        return view.clone()
    return view.to(device=device)


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _worker_index(launch_mode: LaunchMode, num_core_groups: int, core_group: int, role: CoreRole) -> int:
    if launch_mode == "pure_aiv":
        if role != "pure_aiv":
            raise ValueError(f"pure_aiv launch mode requires role='pure_aiv', got {role!r}")
        return core_group
    if role == "aic":
        return core_group
    if role == "aiv0":
        return num_core_groups + 2 * core_group
    if role == "aiv1":
        return num_core_groups + 2 * core_group + 1
    raise ValueError(f"cannot map role={role!r} to a single worker index")


def _validate_and_project(
    tasks: Sequence[TaskSpec],
    ops_by_name: Dict[str, OpSpec],
    *,
    num_core_groups: int,
    launch_mode: LaunchMode,
    completion_mode: CompletionMode,
) -> tuple[list[list[tuple[TaskSpec, int]]], Dict[int, tuple[int, ...]], int]:
    if num_core_groups < 1:
        raise ValueError(f"num_core_groups must be >= 1, got {num_core_groups}")
    if launch_mode not in ("mix", "pure_aiv"):
        raise ValueError(f"invalid launch_mode {launch_mode!r}")
    if completion_mode not in ("per_role", "mix_leader"):
        raise ValueError(f"invalid completion_mode {completion_mode!r}")

    tasks_by_id: Dict[int, TaskSpec] = {}
    for task in tasks:
        if task.task_id < 0:
            raise ValueError(f"task_id must be >= 0, got {task.task_id}")
        if task.task_id in tasks_by_id:
            raise ValueError(f"duplicate task_id {task.task_id}")
        if task.op_name not in ops_by_name:
            raise ValueError(f"unknown op_name {task.op_name!r} in task {task.task_id}")
        if not (0 <= task.core_group < num_core_groups):
            raise ValueError(
                f"task {task.task_id} core_group={task.core_group} out of [0, {num_core_groups})"
            )
        if task.delay_iters < 0:
            raise ValueError(f"task {task.task_id} delay_iters must be >= 0")
        if (
            task.tile_count < 0
            or (task.tile_count == 0 and task.tile_id != 0)
            or (task.tile_count > 0 and not (0 <= task.tile_id < task.tile_count))
        ):
            raise ValueError(
                f"task {task.task_id} has invalid tile bounds tile_id={task.tile_id}, "
                f"tile_count={task.tile_count}"
            )
        if len(task.role_delays) != 3 or any(d < 0 for d in task.role_delays):
            raise ValueError(
                f"task {task.task_id} role_delays must be 3 non-negative integers, got {task.role_delays}"
            )

        op = ops_by_name[task.op_name]
        if op.ascendc_symbol is not None and (task.tile_id > 0xFFFF or task.tile_count > 0xFFFF):
            raise ValueError(
                f"task {task.task_id} AscendC uint16 tile ABI overflow: "
                f"tile_id={task.tile_id}, tile_count={task.tile_count}"
            )
        if launch_mode == "pure_aiv":
            if op.core_mode != "aiv" or task.role != "pure_aiv":
                raise ValueError(
                    f"pure_aiv mode requires aiv op and pure_aiv role (task {task.task_id}: "
                    f"op.core_mode={op.core_mode!r}, role={task.role!r})"
                )
        else:
            if op.core_mode == "aic" and task.role != "aic":
                raise ValueError(
                    f"task {task.task_id} uses aic op {op.name!r} with role={task.role!r}"
                )
            if op.core_mode == "aiv" and task.role not in ("aiv0", "aiv1"):
                raise ValueError(
                    f"task {task.task_id} uses aiv op {op.name!r} with role={task.role!r}"
                )
            if op.core_mode == "mix" and task.role != "mix":
                raise ValueError(
                    f"task {task.task_id} uses mix op {op.name!r} with role={task.role!r}"
                )
        tasks_by_id[task.task_id] = task

    deps_monotonic = True
    for task in tasks:
        for dep in task.deps:
            if dep == task.task_id:
                raise ValueError(f"task {task.task_id} cannot depend on itself")
            if dep not in tasks_by_id:
                raise ValueError(f"task {task.task_id} references missing dependency {dep}")
            if dep >= task.task_id:
                deps_monotonic = False

    num_workers = num_core_groups if launch_mode == "pure_aiv" else 3 * num_core_groups
    worker_entries: list[list[tuple[TaskSpec, int, int]]] = [[] for _ in range(num_workers)]
    task_slots: Dict[int, tuple[int, ...]] = {}
    next_slot = 0

    for task in tasks:
        op = ops_by_name[task.op_name]
        if op.core_mode == "mix":
            aic_w = task.core_group
            aiv0_w = num_core_groups + 2 * task.core_group
            aiv1_w = num_core_groups + 2 * task.core_group + 1
            if completion_mode == "per_role":
                s_aic, s_aiv0, s_aiv1 = next_slot, next_slot + 1, next_slot + 2
                next_slot += 3
                task_slots[task.task_id] = (s_aic, s_aiv0, s_aiv1)
            else:
                s_aic = next_slot
                s_aiv0 = -1
                s_aiv1 = -1
                next_slot += 1
                task_slots[task.task_id] = (s_aic,)
            worker_entries[aic_w].append((task, s_aic, 0))
            worker_entries[aiv0_w].append((task, s_aiv0, 1))
            worker_entries[aiv1_w].append((task, s_aiv1, 2))
        else:
            slot = next_slot
            next_slot += 1
            task_slots[task.task_id] = (slot,)
            w = _worker_index(launch_mode, num_core_groups, task.core_group, task.role)
            worker_entries[w].append((task, slot, 0))

    # Verify every core group's 3 workers observe an identical MIX subsequence.
    if launch_mode == "mix":
        for cg in range(num_core_groups):
            seqs = [
                tuple(t.task_id for t, _, _ in worker_entries[w] if ops_by_name[t.op_name].core_mode == "mix")
                for w in (cg, num_core_groups + 2 * cg, num_core_groups + 2 * cg + 1)
            ]
            if not (seqs[0] == seqs[1] == seqs[2]):
                raise ValueError(
                    f"core_group {cg} roles disagree on MIX sequence: {seqs}"
                )

    # Fast-path: when every explicit dependency has dep < task_id AND every worker
    # queue is strictly increasing in task_id, sorted task_id order is already a
    # valid topological ordering of explicit deps + intra-worker FIFO edges.
    queues_monotonic = all(
        w_list[idx][0].task_id < w_list[idx + 1][0].task_id
        for w_list in worker_entries
        for idx in range(len(w_list) - 1)
    )
    if not (deps_monotonic and queues_monotonic):
        # Kahn topological sort across explicit deps and intra-worker program order.
        adj: Dict[int, set[int]] = {t.task_id: set() for t in tasks}
        indeg: Dict[int, int] = {t.task_id: 0 for t in tasks}

        def add_edge(src: int, dst: int) -> None:
            if dst not in adj[src]:
                adj[src].add(dst)
                indeg[dst] += 1

        for task in tasks:
            for dep in task.deps:
                add_edge(dep, task.task_id)

        for w_list in worker_entries:
            for idx in range(len(w_list) - 1):
                add_edge(w_list[idx][0].task_id, w_list[idx + 1][0].task_id)

        q = deque(tid for tid, deg in indeg.items() if deg == 0)
        visited = 0
        while q:
            cur = q.popleft()
            visited += 1
            for nxt in adj[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    q.append(nxt)

        if visited != len(tasks):
            raise ValueError(
                "Cycle or cross-role MIX rendezvous deadlock detected in static task schedule"
            )

    return worker_entries, task_slots, next_slot


def build_static_schedule(
    tasks: Sequence[TaskSpec],
    ops: Sequence[OpSpec],
    *,
    num_core_groups: int,
    launch_mode: LaunchMode = "mix",
    completion_mode: CompletionMode = "per_role",
    slot_stride: int = 1,
    device: str | torch.device = "cpu",
    include_debug: bool = False,
    prune_redundant_deps: bool = True,
) -> StaticSchedule:
    """Validate tasks and pack static per-worker queues into GM tensors."""
    if slot_stride < 1:
        raise ValueError(f"slot_stride must be >= 1, got {slot_stride}")

    ops_by_name: Dict[str, OpSpec] = {}
    seen_ids: set[int] = set()
    for op in ops:
        if op.name in ops_by_name:
            raise ValueError(f"duplicate op name {op.name!r}")
        if op.op_id in seen_ids:
            raise ValueError(f"duplicate op_id {op.op_id}")
        ops_by_name[op.name] = op
        seen_ids.add(op.op_id)

    worker_entries, task_slots, num_slots = _validate_and_project(
        tasks,
        ops_by_name,
        num_core_groups=num_core_groups,
        launch_mode=launch_mode,
        completion_mode=completion_mode,
    )
    num_workers = len(worker_entries)

    _check_flat_packing_abi()
    target_device = torch.device(device)

    # Deduplicate task payload blobs across the 3 projections of each MIX task,
    # and deduplicate identical read-only tiling args across tiles of the same op.
    ios_words = array("Q")
    args_buf = bytearray()
    args_cache: Dict[bytes, int] = {}
    task_ios_offset: Dict[int, int] = {}
    task_args_offset: Dict[int, int] = {}
    for task in tasks:
        if task.ios_ptrs:
            # Keep 64-byte (8 u64) alignment per task io array.
            pad = (-len(ios_words)) % 8
            if pad:
                ios_words.extend((0,) * pad)
            task_ios_offset[task.task_id] = len(ios_words)
            for raw_ptr in task.ios_ptrs:
                ptr_val = int(raw_ptr)
                if not (0 <= ptr_val < (1 << 64)):
                    raise ValueError(f"task {task.task_id} io pointer out of uint64 range: {ptr_val}")
                ios_words.append(ptr_val)
        else:
            task_ios_offset[task.task_id] = -1

        if task.args_bytes:
            cached_off = args_cache.get(task.args_bytes)
            if cached_off is None:
                aligned_len = _align_up(len(args_buf), 64)
                if aligned_len > len(args_buf):
                    args_buf.extend(b"\x00" * (aligned_len - len(args_buf)))
                cached_off = len(args_buf)
                args_buf.extend(task.args_bytes)
                args_cache[task.args_bytes] = cached_off
            task_args_offset[task.task_id] = cached_off
        else:
            task_args_offset[task.task_id] = -1

    if not ios_words:
        ios_words.append(0)
    ios_words_cpu = torch.frombuffer(ios_words, dtype=torch.int64).clone()
    ios_blob = (
        ios_words_cpu.to(device=target_device)
        if target_device.type != "cpu"
        else ios_words_cpu.clone()
    )
    if args_buf:
        args_blob = _tensor_from_buffer(args_buf, dtype=torch.uint8, device=target_device)
    else:
        args_blob = torch.zeros((1,), dtype=torch.uint8, device=target_device)
    ios_base_addr = int(ios_blob.data_ptr())
    args_base_addr = int(args_blob.data_ptr())

    worker_offsets = array("i")
    worker_counts = array("i")
    task_words = array("q")
    debug_words = array("q") if include_debug else None
    dep_list = array("i")
    dep_cache: Dict[tuple[int, ...], tuple[int, int]] = {}
    max_trace_slot = -1

    slot_producer: Dict[int, tuple[int, int]] = {}
    for w_idx, w_list in enumerate(worker_entries):
        for p_q, (_task, pub_slot, _role_idx) in enumerate(w_list):
            if pub_slot >= 0:
                slot_producer[int(pub_slot)] = (w_idx, p_q)

    published_slots_host: set[int] = set()
    for w_idx, w_list in enumerate(worker_entries):
        worker_offsets.append(len(task_words) // _TASK_STRIDE_U64)
        worker_counts.append(len(w_list))
        observed_frontier: Dict[int, int] = {}
        for task, pub_slot, role_idx in w_list:
            op = ops_by_name[task.op_name]
            if prune_redundant_deps:
                # Only elide slots already guaranteed completed by this consumer
                # worker's own FIFO or by an earlier wait on the same remote
                # physical producer worker (preserving cross-role waits).
                best_by_worker: Dict[int, tuple[int, int]] = {}
                for dep_tid in task.deps:
                    for raw_s in task_slots[dep_tid]:
                        s = int(raw_s)
                        p_w, p_q = slot_producer[s]
                        if p_w == w_idx:
                            continue
                        if p_q <= observed_frontier.get(p_w, -1):
                            continue
                        cur = best_by_worker.get(p_w)
                        if cur is None or p_q > cur[0]:
                            best_by_worker[p_w] = (p_q, s)
                kept_slots = tuple(sorted(slot for _, slot in best_by_worker.values()))
                for p_w, (p_q, _) in best_by_worker.items():
                    if p_q > observed_frontier.get(p_w, -1):
                        observed_frontier[p_w] = p_q
            else:
                kept_slots = tuple(int(s) for dep_tid in task.deps for s in task_slots[dep_tid])

            if not kept_slots:
                dep_start = 0
                dep_end = 0
            else:
                cached_dep = dep_cache.get(kept_slots)
                if cached_dep is None:
                    dep_start = len(dep_list)
                    dep_list.extend(kept_slots)
                    dep_end = len(dep_list)
                    dep_cache[kept_slots] = (dep_start, dep_end)
                else:
                    dep_start, dep_end = cached_dep

            ios_off = task_ios_offset[task.task_id]
            ios_ptr = pointer_as_i64(ios_base_addr + ios_off * 8) if ios_off >= 0 else 0
            args_off = task_args_offset[task.task_id]
            args_ptr = pointer_as_i64(args_base_addr + args_off) if args_off >= 0 else 0

            if pub_slot >= 0:
                if pub_slot >= num_slots:
                    raise ValueError(f"task {task.task_id} out-of-range pub_slot {pub_slot}")
                if pub_slot in published_slots_host:
                    raise ValueError(f"duplicate publisher for completion slot {pub_slot}")
                published_slots_host.add(pub_slot)

            task_words.extend((
                op.op_id,
                ios_ptr,
                args_ptr,
                int(task.tile_id),
                int(task.tile_count),
                dep_start,
                dep_end,
                pub_slot,
            ))
            if debug_words is not None:
                if op.core_mode == "mix":
                    delay_val = task.role_delays[role_idx] if any(task.role_delays) else task.delay_iters
                    row_trace_slot = (task.trace_slot + role_idx) if task.trace_slot >= 0 else -1
                else:
                    delay_val = task.delay_iters
                    row_trace_slot = task.trace_slot
                debug_words.extend((
                    int(task.task_id),
                    int(task.core_group),
                    int(delay_val),
                    int(row_trace_slot),
                ))
                if row_trace_slot > max_trace_slot:
                    max_trace_slot = row_trace_slot

    total_rows = len(task_words) // _TASK_STRIDE_U64
    if total_rows != sum(worker_counts):
        raise ValueError(f"packed task_table row count {total_rows} != sum(counts) {sum(worker_counts)}")
    if num_slots > 0 and len(published_slots_host) != num_slots:
        raise ValueError(f"published {len(published_slots_host)} slots != expected {num_slots}")

    if total_rows == 0:
        task_words.extend((0,) * _TASK_STRIDE_U64)
        total_rows = 1
        if debug_words is not None:
            debug_words.extend((0, 0, 0, -1))
    if not dep_list:
        dep_list.append(0)

    worker_queue_offsets = _tensor_from_buffer(worker_offsets, dtype=torch.int32, device=target_device)
    worker_queue_counts = _tensor_from_buffer(worker_counts, dtype=torch.int32, device=target_device)
    task_table = _tensor_from_buffer(
        task_words,
        dtype=torch.int64,
        device=target_device,
        shape=(total_rows, _TASK_STRIDE_U64),
    ).contiguous()
    dep_slots = _tensor_from_buffer(dep_list, dtype=torch.int32, device=target_device)
    completion_len = max(1, num_slots * slot_stride)
    completion_buf = torch.zeros((completion_len,), dtype=torch.int32, device=target_device)

    debug_table = None
    trace_buf = None
    if debug_words is not None:
        debug_table = _tensor_from_buffer(
            debug_words,
            dtype=torch.int64,
            device=target_device,
            shape=(total_rows, _DEBUG_STRIDE_U64),
        ).contiguous()
        trace_entries = max(1, max_trace_slot + 1)
        trace_buf = torch.full(
            (trace_entries * _TRACE_STRIDE_I64,), -1, dtype=torch.int64, device=target_device
        )

    worker_queues = tuple(tuple(t.task_id for t, _, _ in w_list) for w_list in worker_entries)

    return StaticSchedule(
        launch_mode=launch_mode,
        completion_mode=completion_mode,
        num_core_groups=num_core_groups,
        num_workers=num_workers,
        slot_stride=slot_stride,
        num_completion_slots=num_slots,
        task_slots=task_slots,
        worker_queues=worker_queues,
        worker_queue_offsets=worker_queue_offsets,
        worker_queue_counts=worker_queue_counts,
        task_table=task_table,
        dep_slots=dep_slots,
        ios_blob=ios_blob,
        args_blob=args_blob,
        completion_buf=completion_buf,
        debug_table=debug_table,
        trace_buf=trace_buf,
        task_ios_offsets=task_ios_offset,
        ios_words_cpu=ios_words_cpu,
    )


def validate_static_schedule_invariants(
    schedule: StaticSchedule,
    tasks: Sequence[TaskSpec],
    ops: Sequence[OpSpec],
) -> None:
    """Verify structural invariants on a packed StaticSchedule."""
    ops_by_name = {op.name: op for op in ops}
    _validate_and_project(
        tasks,
        ops_by_name,
        num_core_groups=schedule.num_core_groups,
        launch_mode=schedule.launch_mode,
        completion_mode=schedule.completion_mode,
    )
    offsets = schedule.worker_queue_offsets.detach().cpu().tolist()
    counts = schedule.worker_queue_counts.detach().cpu().tolist()
    task_rows = schedule.task_table.detach().cpu().tolist()
    dep_slots = schedule.dep_slots.detach().cpu().tolist()

    if len(offsets) != schedule.num_workers or len(counts) != schedule.num_workers:
        raise ValueError("worker queue header length mismatch")
    if len(schedule.worker_queues) != schedule.num_workers:
        raise ValueError("worker_queues tuple length mismatch")

    expected_total_rows = sum(counts)
    if expected_total_rows == 0 and len(task_rows) != 1:
        raise ValueError("empty task table sentinel size mismatch")
    if expected_total_rows > 0 and len(task_rows) != expected_total_rows:
        raise ValueError(f"task_table row count {len(task_rows)} != sum(counts) {expected_total_rows}")

    tasks_by_id = {t.task_id: t for t in tasks}
    role_counts: Dict[int, int] = {}
    published_slots: set[int] = set()
    for w_idx in range(schedule.num_workers):
        start = int(offsets[w_idx])
        cnt = int(counts[w_idx])
        q_tids = schedule.worker_queues[w_idx]
        if len(q_tids) != cnt:
            raise ValueError(f"worker {w_idx} queue length {len(q_tids)} != count {cnt}")
        for pos, tid in enumerate(q_tids):
            task = tasks_by_id[tid]
            op = ops_by_name[task.op_name]
            row = task_rows[start + pos]
            if int(row[0]) != op.op_id:
                raise ValueError(f"task {tid} op_id mismatch: {row[0]} != {op.op_id}")
            if int(row[3]) != task.tile_id or int(row[4]) != task.tile_count:
                raise ValueError(f"task {tid} tile mismatch in packed table")
            dep_start, dep_end, pub_slot = int(row[5]), int(row[6]), int(row[7])
            if not (0 <= dep_start <= dep_end <= len(dep_slots)):
                raise ValueError(f"task {tid} invalid dep range [{dep_start}, {dep_end})")
            for s in dep_slots[dep_start:dep_end]:
                if not (0 <= int(s) < schedule.num_completion_slots):
                    raise ValueError(f"task {tid} out-of-range dep slot {s}")
            if pub_slot >= 0:
                if pub_slot >= schedule.num_completion_slots:
                    raise ValueError(f"task {tid} out-of-range pub_slot {pub_slot}")
                if pub_slot in published_slots:
                    raise ValueError(f"duplicate publisher for completion slot {pub_slot}")
                published_slots.add(pub_slot)
            role_counts[tid] = role_counts.get(tid, 0) + 1

    for tid, task in tasks_by_id.items():
        op = ops_by_name[task.op_name]
        expected_projections = 3 if op.core_mode == "mix" else 1
        if role_counts.get(tid, 0) != expected_projections:
            raise ValueError(
                f"task {tid} projected {role_counts.get(tid, 0)} times, expected {expected_projections}"
            )
    if schedule.num_completion_slots > 0 and len(published_slots) != schedule.num_completion_slots:
        raise ValueError(
            f"published {len(published_slots)} slots != expected {schedule.num_completion_slots}"
        )


def _format_op_dispatch_call(
    op: OpSpec,
    *,
    emit_mix_sync: bool,
    launch_mode: LaunchMode = "mix",
) -> str:
    if op.device_fn is not None:
        call_line = (
            f"dl.ascend.mk_dispatch_arm_call(_export_{op.device_fn.symbol}, "
            f"[ios, args, tileid, tilecnt], bind_sub_block=-1)"
        )
    else:
        raw_call = (
            f"ascendc_device.call({op.ascendc_symbol!r}, "
            f"[ios, args, tileid, tilecnt])"
        )
        if launch_mode == "mix" and op.core_mode == "aiv":
            call_line = f'with al.scope(core_mode="vector"):\n    {raw_call}'
        elif launch_mode == "mix" and op.core_mode == "aic":
            call_line = f'with al.scope(core_mode="cube"):\n    {raw_call}'
        else:
            call_line = raw_call

    if op.core_mode != "mix" or not emit_mix_sync:
        return call_line

    return "\n".join([
        "tl.debug_barrier()",
        "_mix_entry_sync()",
        "tl.debug_barrier()",
        call_line,
        "tl.debug_barrier()",
        "if USE_DCCI:",
        "    al.dcci(completion_ptr, 1, 0)",
        "    tl.debug_barrier()",
        "_mix_exit_sync()",
    ])


def _emit_dispatch_tree(entries: list[tuple[int, str]]) -> str:
    """Emit balanced binary-search op dispatch when >4 distinct op_ids exist."""
    if len(entries) > 4:
        mid = len(entries) // 2
        bound = entries[mid][0]
        left = textwrap.indent(_emit_dispatch_tree(entries[:mid]), "    ")
        right = textwrap.indent(_emit_dispatch_tree(entries[mid:]), "    ")
        return f"if op_id < {bound}:\n{left}\nelse:\n{right}"
    lines: list[str] = []
    for idx, (op_id, body) in enumerate(entries):
        kw = "if" if idx == 0 else "elif"
        lines.append(f"{kw} op_id == {op_id}:")
        lines.append(textwrap.indent(body, "    "))
    return "\n".join(lines)


def generate_decentralized_kernel_src(
    ops: Sequence[OpSpec],
    *,
    launch_mode: LaunchMode = "mix",
    emit_mix_sync: bool = True,
    enable_instrumentation: bool = False,
    enable_device_profile: bool = False,
    enable_task_preload: bool = True,
) -> str:
    """Generate the self-contained AICPU-free static-queue caller source."""
    if not ops:
        raise ValueError("ops must be non-empty")

    sorted_ops = sorted(ops, key=lambda op: op.op_id)
    has_mix = any(op.core_mode == "mix" for op in sorted_ops)
    if launch_mode == "pure_aiv" and has_mix:
        raise ValueError("pure_aiv launch_mode cannot include mix ops")

    entries: list[tuple[int, str]] = []
    for op in sorted_ops:
        body = _format_op_dispatch_call(
            op,
            emit_mix_sync=emit_mix_sync and launch_mode == "mix",
            launch_mode=launch_mode,
        )
        entries.append((op.op_id, body))
    dispatch_block = textwrap.indent(_emit_dispatch_tree(entries), "        ")

    mix_sync_helpers = ""
    if launch_mode == "mix" and (has_mix or emit_mix_sync):
        mix_sync_helpers = textwrap.dedent("""
            @triton_dist.jit
            def _mix_entry_sync():
                with al.scope(core_mode="vector"):
                    al.sync_block_set("vector", "cube", 13, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
                    al.sync_block_wait("cube", "vector", 12, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
                with al.scope(core_mode="cube"):
                    al.sync_block_wait("vector", "cube", 13, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
                    al.sync_block_set("cube", "vector", 12, al.PIPE.PIPE_S, al.PIPE.PIPE_S)

            @triton_dist.jit
            def _mix_exit_sync():
                with al.scope(core_mode="vector"):
                    al.sync_block_set("vector", "cube", 15, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
                    al.sync_block_wait("cube", "vector", 14, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
                with al.scope(core_mode="cube"):
                    al.sync_block_wait("vector", "cube", 15, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
                    al.sync_block_set("cube", "vector", 14, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
        """).lstrip()

    worker_expr = (
        "dl.ascend.global_block_idx_mix()"
        if launch_mode == "mix"
        else "tl.program_id(0)"
    )
    if launch_mode == "mix":
        sub_vec_guard_line = (
            '\n    with al.scope(core_mode="vector"):'
            "\n        _sub_vec_guard = al.sub_vec_id().to(tl.int32)"
            '\n        al.compile_hint(_sub_vec_guard, "DO_NOT_DCE")'
        )
    else:
        sub_vec_guard_line = ""

    if enable_instrumentation:
        extra_params = (
            "    debug_table_ptr,\n"
            "    trace_buf_ptr,\n"
            "    trace_buf_addr,\n"
        )
        debug_load = textwrap.indent(
            textwrap.dedent(f"""
                dbg_base = debug_table_ptr + (q_start + i) * {_DEBUG_STRIDE_U64}
                dbg_task_id = tl.load(dbg_base + 0)
                dbg_core_group = tl.load(dbg_base + 1)
                dbg_delay = tl.load(dbg_base + 2).to(tl.int32)
                dbg_trace_slot = tl.load(dbg_base + 3).to(tl.int32)
            """).strip(),
            "        ",
        )
        if launch_mode == "mix":
            sub_vec_store = textwrap.dedent("""
                with al.scope(core_mode="cube"):
                    ascendc_device.call("dtile_st_dev_u64", [tr_addr + 16, tl.cast(-1, tl.int64)])
                with al.scope(core_mode="vector"):
                    ascendc_device.call("dtile_st_dev_u64", [tr_addr + 16, al.sub_vec_id().to(tl.int64)])
            """).strip()
        else:
            sub_vec_store = 'ascendc_device.call("dtile_st_dev_u64", [tr_addr + 16, tl.cast(0, tl.int64)])'
        pre_dispatch_hook = textwrap.indent(
            textwrap.dedent(f"""
                if dbg_delay > 0:
                    spin = tl.cast(0, tl.int32)
                    while spin < dbg_delay:
                        _delay_val = ascendc_device.call("dtile_ld_dev_u32", [completion_addr.to(tl.uint64)], ret_dtype=tl.int32)
                        al.compile_hint(_delay_val, "DO_NOT_DCE")
                        spin = spin + 1
                if dbg_trace_slot >= 0:
                    tr_addr = trace_buf_addr.to(tl.uint64) + dbg_trace_slot.to(tl.uint64) * {_TRACE_STRIDE_I64 * 8}
                    prev_cnt = ascendc_device.call("dtile_ld_dev_u64", [tr_addr + 72], ret_dtype=tl.int64)
                    next_cnt = tl.where(prev_cnt < 0, tl.cast(1, tl.int64), prev_cnt + 1)
                    ascendc_device.call("dtile_st_dev_u64", [tr_addr + 0, worker_id.to(tl.int64)])
                    ascendc_device.call("dtile_st_dev_u64", [tr_addr + 8, tl.program_id(0).to(tl.int64)])
{textwrap.indent(sub_vec_store, "                    ")}
                    ascendc_device.call("dtile_st_dev_u64", [tr_addr + 24, al.physical_core_id().to(tl.int64)])
                    ascendc_device.call("dtile_st_dev_u64", [tr_addr + 32, dbg_core_group.to(tl.int64)])
                    ascendc_device.call("dtile_st_dev_u64", [tr_addr + 40, dbg_task_id.to(tl.int64)])
                    ascendc_device.call("dtile_st_dev_u64", [tr_addr + 48, op_id.to(tl.int64)])
                    ascendc_device.call("dtile_st_dev_u64", [tr_addr + 56, tileid.to(tl.int64)])
                    ascendc_device.call("dtile_st_dev_u64", [tr_addr + 64, tilecnt.to(tl.int64)])
                    ascendc_device.call("dtile_st_dev_u64", [tr_addr + 72, next_cnt])
                    tl.debug_barrier()
            """).strip(),
            "        ",
        )
    else:
        extra_params = ""
        debug_load = ""
        pre_dispatch_hook = ""

    if enable_device_profile:
        extra_params = f"{extra_params}    profile_buf_addr,\n"
        profile_init = f"\n    profile_metrics = profile_buf_addr.to(tl.uint64) + worker_id.to(tl.uint64) * {_PROFILE_METRICS_BYTES}"
        profile_wait_begin = (
            "\n        _prof_wait_idx = i * 2"
            "\n        ascendc_device.profile_begin(profile_metrics, _prof_wait_idx, op_id, tl.cast(-1, tl.int32))"
        )
        profile_wait_end = "\n        ascendc_device.profile_end(profile_metrics, _prof_wait_idx)"
        profile_exec_begin = (
            "\n        _prof_exec_idx = i * 2 + 1"
            "\n        ascendc_device.profile_begin(profile_metrics, _prof_exec_idx, op_id, tileid)"
        )
        profile_exec_end = "\n        ascendc_device.profile_end(profile_metrics, _prof_exec_idx)"
        profile_finish_stmt = "\n    ascendc_device.profile_finish(profile_metrics, q_count * 2)"
    else:
        profile_init = ""
        profile_wait_begin = ""
        profile_wait_end = ""
        profile_exec_begin = ""
        profile_exec_end = ""
        profile_finish_stmt = ""

    if enable_task_preload:
        task_table_addr_param = "    task_table_addr,\n"
        task_preload_hook = "\n" + textwrap.indent(
            textwrap.dedent(f"""
                if ENABLE_TASK_PRELOAD:
                    if i + 1 < q_count:
                        _next_entry_addr = task_table_addr.to(tl.uint64) + (q_start + i + 1).to(tl.uint64) * {_TASK_STRIDE_U64 * 8}
                        dl.ascend.dc_preload(_next_entry_addr, 0)
            """).strip(),
            "        ",
        )
    else:
        task_table_addr_param = ""
        task_preload_hook = ""

    header = textwrap.dedent("""
        import triton
        import triton_dist
        import triton.language as tl
        import triton_dist.language as dl
        import triton.language.extra.cann.extension as al
        from triton_dist.mega_kernel_ascend.kernels.ascendc import device as ascendc_device

    """).lstrip()

    kernel_body = f"""{header}{mix_sync_helpers}@triton_dist.jit
def decentralized_worker_kernel(
    worker_queue_offsets_ptr,
    worker_queue_counts_ptr,
    task_table_ptr,
    dep_slots_ptr,
    completion_ptr,
    completion_addr,
{task_table_addr_param}{extra_params}    expected_gen,
    SLOT_STRIDE: tl.constexpr,
    USE_DCCI: tl.constexpr,
    ENABLE_TASK_PRELOAD: tl.constexpr,
):
    worker_id = {worker_expr}{sub_vec_guard_line}{profile_init}
    q_start = tl.load(worker_queue_offsets_ptr + worker_id)
    q_count = tl.load(worker_queue_counts_ptr + worker_id)

    i = tl.cast(0, tl.int32)
    while i < q_count:
        entry_base = task_table_ptr + (q_start + i) * {_TASK_STRIDE_U64}
        op_id = tl.load(entry_base + 0).to(tl.int32)
        ios = tl.load(entry_base + 1).to(tl.uint64)
        args = tl.load(entry_base + 2).to(tl.uint64)
        tileid = tl.load(entry_base + 3).to(tl.int32)
        tilecnt = tl.load(entry_base + 4).to(tl.int32)
        dep_start = tl.load(entry_base + 5).to(tl.int32)
        dep_end = tl.load(entry_base + 6).to(tl.int32)
        pub_slot = tl.load(entry_base + 7).to(tl.int32)
{debug_load}{profile_wait_begin}
        if dep_start < dep_end:
            d = dep_start
            while d < dep_end:
                slot_idx = tl.load(dep_slots_ptr + d)
                slot_addr = completion_addr.to(tl.uint64) + slot_idx.to(tl.uint64) * (SLOT_STRIDE * 4)
                val = ascendc_device.call("dtile_ld_dev_u32", [slot_addr], ret_dtype=tl.int32)
                while val != expected_gen:
                    val = ascendc_device.call("dtile_ld_dev_u32", [slot_addr], ret_dtype=tl.int32)
                    al.compile_hint(val, "DO_NOT_DCE")
                d = d + 1
            tl.debug_barrier()
            if USE_DCCI:
                al.dcci(completion_ptr, 1, 0)
                tl.debug_barrier(){profile_wait_end}
{pre_dispatch_hook}{task_preload_hook}{profile_exec_begin}
{dispatch_block}

        if pub_slot >= 0:
            tl.debug_barrier()
            if USE_DCCI:
                al.dcci(completion_ptr, 1, 0)
                tl.debug_barrier()
            pub_addr = completion_addr.to(tl.uint64) + pub_slot.to(tl.uint64) * (SLOT_STRIDE * 4)
            ascendc_device.call("dtile_st_dev_u32", [pub_addr, expected_gen]){profile_exec_end}

        i = i + 1{profile_finish_stmt}
"""
    return kernel_body


_DECENTRALIZED_KERNEL_MODULE_NAME = "_td_decentralized_worker_kernel"


@contextmanager
def _load_kernel_module(
    source: str,
    exported_functions: Sequence[DeviceFunction],
) -> Iterator[object]:
    with tempfile.TemporaryDirectory(prefix="mk-dec-kernel-") as tmp_dir:
        tmp_path = os.path.join(tmp_dir, "decentralized_worker_kernel.py")
        with open(tmp_path, "w", encoding="utf-8") as tmp:
            tmp.write(source)
        spec = importlib.util.spec_from_file_location(_DECENTRALIZED_KERNEL_MODULE_NAME, tmp_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.__dict__.update({
            f"_export_{fn.symbol}": module.tl.constexpr(fn)
            for fn in exported_functions
        })
        yield module


@dataclass
class CompiledDecentralizedKernel:
    """Compiled AICPU-free megakernel binary paired with its static dispatch source."""

    source: str
    compiled_kernel: object
    launch_mode: LaunchMode
    slot_stride: int
    use_dcci: bool
    enable_instrumentation: bool
    dispatch_cache_hit: bool
    npubin_path: str | None
    mix_mode: str = "mix"
    enable_device_profile: bool = False
    enable_task_preload: bool = True
    in_process_cache_hit: bool = False
    disk_cache_hit: bool = False

    def launch(
        self,
        schedule: StaticSchedule,
        *,
        expected_gen: int,
        profile_buf: torch.Tensor | None = None,
    ) -> None:
        if isinstance(expected_gen, bool) or not isinstance(expected_gen, int) or expected_gen < 1:
            raise ValueError(f"expected_gen must be a positive integer >= 1, got {expected_gen!r}")
        if schedule.launch_mode != self.launch_mode:
            raise ValueError(
                f"schedule launch_mode={schedule.launch_mode!r} != compiled {self.launch_mode!r}"
            )
        if schedule.slot_stride != self.slot_stride:
            raise ValueError(
                f"schedule slot_stride={schedule.slot_stride} != compiled {self.slot_stride}"
            )
        grid = (schedule.num_core_groups, 1, 1)
        completion_addr = int(schedule.completion_buf.data_ptr())
        extra_args: list[object] = []
        if self.enable_task_preload:
            extra_args.append(int(schedule.task_table.data_ptr()))
        if self.enable_instrumentation:
            if schedule.debug_table is None or schedule.trace_buf is None:
                raise ValueError("instrumented kernel requires include_debug=True on StaticSchedule")
            extra_args.extend([
                schedule.debug_table,
                schedule.trace_buf,
                int(schedule.trace_buf.data_ptr()),
            ])
        if self.enable_device_profile:
            if profile_buf is None:
                raise ValueError("device-profiled kernel requires profile_buf")
            if profile_buf.dtype != torch.uint8 or not profile_buf.is_contiguous():
                raise ValueError("profile_buf must be a contiguous uint8 tensor")
            if profile_buf.device != schedule.task_table.device:
                raise ValueError(
                    f"profile_buf device {profile_buf.device} != schedule device {schedule.task_table.device}"
                )
            required_bytes = schedule.num_workers * _PROFILE_METRICS_BYTES
            if profile_buf.numel() < required_bytes:
                raise ValueError(
                    f"profile_buf has {profile_buf.numel()} bytes, need >= {required_bytes}"
                )
            self._last_profile_buf = profile_buf
            extra_args.append(int(profile_buf.data_ptr()))
        elif profile_buf is not None:
            raise ValueError("profile_buf requires enable_device_profile=True")

        self.compiled_kernel[grid](
            schedule.worker_queue_offsets,
            schedule.worker_queue_counts,
            schedule.task_table,
            schedule.dep_slots,
            schedule.completion_buf,
            completion_addr,
            *extra_args,
            int(expected_gen),
        )


def compile_decentralized_kernel(
    ops: Sequence[OpSpec],
    *,
    launch_mode: LaunchMode = "mix",
    slot_stride: int = 1,
    use_dcci: bool = True,
    emit_mix_sync: bool = True,
    enable_instrumentation: bool = False,
    enable_device_profile: bool = False,
    enable_task_preload: bool = True,
    target=None,
    require_cached: bool = False,
) -> CompiledDecentralizedKernel:
    """Compile the AICPU-free static-queue worker kernel via MegaKernelBackend."""
    import triton
    from triton.compiler import ASTSource

    source = generate_decentralized_kernel_src(
        ops,
        launch_mode=launch_mode,
        emit_mix_sync=emit_mix_sync,
        enable_instrumentation=enable_instrumentation,
        enable_device_profile=enable_device_profile,
        enable_task_preload=enable_task_preload,
    )
    libraries = tuple(
        {op.device_fn.symbol: op.device_fn for op in ops if op.device_fn is not None}.values()
    )

    signature = {
        "worker_queue_offsets_ptr": "*i32",
        "worker_queue_counts_ptr": "*i32",
        "task_table_ptr": "*i64",
        "dep_slots_ptr": "*i32",
        "completion_ptr": "*i32",
        "completion_addr": "i64",
    }
    if enable_task_preload:
        signature["task_table_addr"] = "i64"
    if enable_instrumentation:
        signature["debug_table_ptr"] = "*i64"
        signature["trace_buf_ptr"] = "*i64"
        signature["trace_buf_addr"] = "i64"
    if enable_device_profile:
        signature["profile_buf_addr"] = "i64"
    signature["expected_gen"] = "i32"

    constants = {
        "SLOT_STRIDE": int(slot_stride),
        "USE_DCCI": bool(use_dcci),
        "ENABLE_TASK_PRELOAD": bool(enable_task_preload),
    }

    compile_target = target if target is not None else mega_target()
    options = {
        "disable_auto_inject_block_sync": True,
        "enable_auto_bind_sub_block": False,
        "multibuffer": True,
    }
    observation = {"compiled": False}

    with _load_kernel_module(source, libraries) as module:
        def compile_one():
            with observe_compile() as observed:
                compiled = triton.compile(
                    ASTSource(
                        fn=module.decentralized_worker_kernel,
                        signature=signature,
                        constexprs=constants,
                    ),
                    target=compile_target,
                    options=options,
                )
                observation.update(observed)
                return compiled

        compiled, cache_hit = compile_dispatch(
            source,
            compile_target,
            {**options, "constants": sorted(constants.items())},
            compile_one,
            libraries=libraries,
            require_cached=require_cached,
        )

    metadata_group = getattr(compiled, "metadata_group", {}) or {}
    npubin_path = next((p for k, p in metadata_group.items() if k.endswith(".npubin")), None)
    compiled_mix_mode = getattr(getattr(compiled, "metadata", None), "mix_mode", launch_mode)
    in_process_hit = bool(cache_hit)
    disk_hit = (not in_process_hit) and (not observation["compiled"])
    return CompiledDecentralizedKernel(
        source=source,
        compiled_kernel=compiled,
        launch_mode=launch_mode,
        slot_stride=slot_stride,
        use_dcci=use_dcci,
        enable_instrumentation=enable_instrumentation,
        dispatch_cache_hit=in_process_hit or disk_hit,
        npubin_path=npubin_path,
        mix_mode=compiled_mix_mode,
        enable_device_profile=enable_device_profile,
        enable_task_preload=enable_task_preload,
        in_process_cache_hit=in_process_hit,
        disk_cache_hit=disk_hit,
    )
