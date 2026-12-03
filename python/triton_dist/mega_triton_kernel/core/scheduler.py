################################################################################
#
# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
# CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#
################################################################################
import copy
from enum import Enum
import logging
from types import MappingProxyType
import torch

from .scoreboard_layout import SCOREBOARD_DEP_STRIDE

logger = logging.getLogger(__name__)


class SchedulingStrategy(Enum):
    ROUND_ROBIN = "round_robin"
    ZIG_ZAG = "zig_zag"

    def __eq__(self, other):
        if isinstance(other, str):
            return self.value == other
        return super().__eq__(other)


def work_queue_list_to_device_tensor(sm_wq_list, *, scoreboard_shape=None, device=None, scoreboard_factory=None):
    """Encode per-SM task queues into device tensors (+ scoreboard + deps).

    Args:
        sm_wq_list: list of per-worker task queues.
        scoreboard_shape: optional ``(layers, tasks, tiles)`` override; must be
            a superset of the minimum shape derived from the queued tasks.
        device: optional target device; ``None`` uses ``torch.cuda.current_device()``.
        scoreboard_factory: optional ``(shape, device) -> (tensor, logical_strides)``
            hook allowing backend-specific physical scoreboard layouts while
            keeping dependency offsets in pure logical row-major coordinates.
    """
    num_tasks_per_sm = [len(q) for q in sm_wq_list]
    max_num_tasks = max(num_tasks_per_sm)
    padding = -1
    max_tuple_len = 0
    all_task_deps = []

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("work_queue_list_to_device_tensor: num_workers=%d num_tasks=%s max_num_tasks=%d",
                     len(sm_wq_list), num_tasks_per_sm, max_num_tasks)
        for i, queue in enumerate(sm_wq_list):
            logger.debug("  worker=%d: %d task(s): %s", i, len(queue),
                         [(t.task_id, t.layer_id, t.num_tiles, t.dependency) for t in queue])

    max_num_tiles_per_op = 1
    max_layer_id = 0
    max_task_id = 0

    # task encoding
    for i in range(len(sm_wq_list)):
        for j in range(len(sm_wq_list[i])):
            task = sm_wq_list[i][j]
            deps_l = len(all_task_deps)
            if isinstance(task.dependency, (tuple, list)):
                deps_r = deps_l + len(task.dependency)
                all_task_deps += task.dependency
            else:
                deps_r = deps_l + 1
                all_task_deps += [task.dependency]

            max_num_tiles_per_op = max(max_num_tiles_per_op, task.num_tiles)
            max_layer_id = max(task.layer_id, max_layer_id)
            max_task_id = max(task.task_id, max_task_id)

            sm_wq_list[i][j] = task.encoding_with_deps(deps_l, deps_r)
            logger.debug("[encode] worker=%d slot=%d task_id=%s layer_id=%s deps=[%d, %d)",
                         i, j, task.task_id, task.layer_id, deps_l, deps_r)

    # task_id/layer_id start from zero
    derived_scoreboard_shape = (max_layer_id + 1, max_task_id + 1, max_num_tiles_per_op)
    if scoreboard_shape is None:
        scoreboard_shape = derived_scoreboard_shape
    else:
        scoreboard_shape = tuple(int(x) for x in scoreboard_shape)
        if len(scoreboard_shape) != 3:
            raise ValueError(f"scoreboard_shape must be (layers, tasks, tiles), got {scoreboard_shape}")
        undersized = [i for i, (given, need) in
                      enumerate(zip(scoreboard_shape, derived_scoreboard_shape)) if given < need]
        if undersized:
            raise ValueError(
                f"scoreboard_shape {scoreboard_shape} is smaller than the shape required "
                f"by the encoded queues/deps {derived_scoreboard_shape} on dims {undersized}; "
                "use the derived shape or a superset of it")

    if device is None:
        if hasattr(torch, "npu") and torch.npu.is_available():
            target_device = f"npu:{torch.npu.current_device()}"
        else:
            target_device = torch.cuda.current_device()
    else:
        target_device = device
    if scoreboard_factory is not None:
        scoreboard, logical_strides = scoreboard_factory(scoreboard_shape, target_device)
    else:
        scoreboard = torch.zeros(scoreboard_shape, dtype=torch.int32, device=target_device)
        logical_strides = tuple(scoreboard.stride())

    task_deps_entrys = []
    for dep in all_task_deps:
        sb_offset_base = dep.layer_id * logical_strides[0] + dep.task_id * logical_strides[1]
        sb_start = sb_offset_base + dep.start_tiles
        sb_end = sb_offset_base + dep.end_tiles
        task_deps_entrys.append((sb_start, sb_end))

    for que in sm_wq_list:
        for task in que:
            max_tuple_len = max(max_tuple_len, len(task))

    for i in range(len(sm_wq_list)):
        queue = sm_wq_list[i]
        for j in range(len(queue)):
            if len(queue[j]) < max_tuple_len:
                queue[j] = queue[j] + (padding, ) * (max_tuple_len - len(queue[j]))

        if len(queue) < max_num_tasks:
            sm_wq_list[i] = queue + (max_num_tasks - len(queue)) * [(padding, ) * max_tuple_len]

    # use uint32 to avoid data_ptr overflow
    wq_tensor = torch.tensor(sm_wq_list, dtype=torch.uint32, device=target_device)
    num_tasks_tensor = torch.tensor(num_tasks_per_sm, dtype=torch.int32, device=target_device)
    wq_tensor = wq_tensor.permute(1, 0, 2).contiguous()
    task_deps_tensor = torch.tensor(task_deps_entrys, dtype=torch.int32, device=target_device)
    if len(task_deps_entrys) == 0:
        task_deps_tensor = task_deps_tensor.reshape(0, SCOREBOARD_DEP_STRIDE)
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("[tensor] wq_tensor shape=%s strides=%s", tuple(wq_tensor.shape), tuple(wq_tensor.stride()))
        logger.debug("[tensor] num_tasks=%s task_deps shape=%s", num_tasks_tensor.tolist(),
                     tuple(task_deps_tensor.shape))
    return wq_tensor, num_tasks_tensor, scoreboard, task_deps_tensor


def round_robin_scheduler(num_sms, megakernel_tasks):
    sm_wq_list = [[] for i in range(num_sms)]
    for idx, task in enumerate(megakernel_tasks):
        sm_wq_list[idx % num_sms].append(task)
    return sm_wq_list


def zig_zag_scheduler(num_sms, megakernel_tasks):
    sm_wq_list = [[] for i in range(num_sms)]
    iter = 1
    for idx, task in enumerate(megakernel_tasks):
        if idx % num_sms == 0:
            iter = iter ^ 1

        if iter == 0:
            sm_wq_list[idx % num_sms].append(task)
        else:
            sm_wq_list[num_sms - 1 - idx % num_sms].append(task)

    for idx, wq in enumerate(sm_wq_list):
        print(f"len(wq) = {len(wq)}")
    return sm_wq_list


def task_dependency_opt(sm_wq_list):
    for sm_id in range(len(sm_wq_list)):
        wq = sm_wq_list[sm_id]
        num_tasks = len(wq)
        deps_range = {}

        if num_tasks > 0:
            for idx in range(0, num_tasks):
                new_dependency = []
                assert isinstance(wq[idx].dependency, list)
                for j in range(len(wq[idx].dependency)):
                    cur_dep = copy.deepcopy(wq[idx].dependency[j])
                    key = cur_dep.key()
                    if key not in deps_range:
                        deps_range[key] = []
                    range_list = deps_range.get(key, [])
                    convered_by_pre_task = False
                    for l, r in range_list:
                        if l <= cur_dep.start_tiles and r >= cur_dep.end_tiles:
                            convered_by_pre_task = True
                            break
                    if not convered_by_pre_task:
                        new_dependency.append(cur_dep)

                    deps_range[key] = range_list + [(cur_dep.start_tiles, cur_dep.end_tiles)]
                wq[idx].dependency = new_dependency
        sm_wq_list[sm_id] = wq
    return sm_wq_list


def enque_tasks(num_sms, megakernel_tasks, strategy: SchedulingStrategy = SchedulingStrategy.ROUND_ROBIN,
                enable_dependency_opt=True):

    if strategy == SchedulingStrategy.ROUND_ROBIN:
        sm_wq_list = round_robin_scheduler(num_sms, megakernel_tasks)
    elif strategy == SchedulingStrategy.ZIG_ZAG:
        sm_wq_list = zig_zag_scheduler(num_sms, megakernel_tasks)
    else:
        raise NotImplementedError(f"Unsupport strategy {strategy}")
    if enable_dependency_opt:
        sm_wq_list = task_dependency_opt(sm_wq_list)
    return work_queue_list_to_device_tensor(sm_wq_list)


_AIC_TASK_CLASS_NAMES = frozenset({
    "LinearTask",
    "MLPFC1Task",
    "MLPFC2Task",
    "QKVProjTask",
    "OProjTask",
})
_AIV_TASK_CLASS_NAMES = frozenset({
    "SiLUMulUpTask",
    "ElementwiseTask",
    "AddTask",
})


def resolve_core_type(task) -> str:
    """Resolve the Ascend core type (``"aic"`` or ``"aiv"``) for a task or task class.

    Checks an explicit ``core_type`` attribute first (for custom/test tasks),
    then falls back to the task class MRO so upstream task classes stay
    backend-agnostic.
    """
    cls = task if isinstance(task, type) else type(task)
    explicit = getattr(task, "core_type", None)
    if explicit is not None:
        if explicit in ("aic", "aiv"):
            return explicit
        raise ValueError(f"unsupported Ascend task core type: {explicit!r} ({cls.__name__})")

    for base in cls.__mro__:
        if base.__name__ in _AIC_TASK_CLASS_NAMES:
            return "aic"
        if base.__name__ in _AIV_TASK_CLASS_NAMES:
            return "aiv"
    raise ValueError(f"unsupported Ascend task core type for {cls.__name__}")


class CoreAffineSchedule(tuple):
    """6-tuple ``(aic_wq, aiv_wq, aic_counts, aiv_counts, scoreboard, deps)``
    carrying ``slot_stride`` and the precomputed 1D ``op_sb_base`` map.
    """

    def __new__(cls, aic_wq, aiv_wq, aic_counts, aiv_counts, scoreboard, deps, *,
                slot_stride: int, op_sb_base=None):
        obj = super().__new__(cls, (aic_wq, aiv_wq, aic_counts, aiv_counts, scoreboard, deps))
        obj.slot_stride = int(slot_stride)
        obj.op_sb_base = MappingProxyType(dict(op_sb_base or {}))
        return obj

    @property
    def aic_wq(self):
        return self[0]

    @property
    def aiv_wq(self):
        return self[1]

    @property
    def aic_counts(self):
        return self[2]

    @property
    def aiv_counts(self):
        return self[3]

    @property
    def scoreboard(self):
        return self[4]

    @property
    def deps(self):
        return self[5]


def _validate_no_schedule_cycle(queues) -> None:
    """Reject worker schedules that can deadlock on hardware scoreboard waits.

    Combines intra-worker program-order edges ``queue[k] -> queue[k + 1]`` with
    inter-task scoreboard dependency edges ``producer_tile -> consumer`` and
    verifies acyclicity via Kahn's topological sort.
    """
    from collections import deque

    nodes = []
    producer_map = {}
    task_at = {}

    for q_idx, queue in enumerate(queues):
        for pos, task in enumerate(queue):
            node = (q_idx, pos)
            nodes.append(node)
            task_at[node] = task
            key = (int(task.layer_id), int(task.task_id), int(task.tile_id_or_start))
            producer_map.setdefault(key, []).append(node)

    if not nodes:
        return

    adj = {node: [] for node in nodes}
    indegree = {node: 0 for node in nodes}

    def add_edge(src, dst) -> None:
        adj[src].append(dst)
        indegree[dst] += 1

    for q_idx, queue in enumerate(queues):
        for pos in range(len(queue) - 1):
            add_edge((q_idx, pos), (q_idx, pos + 1))

    for consumer_node, task in task_at.items():
        raw_deps = task.dependency
        if raw_deps is None:
            continue
        deps = raw_deps if isinstance(raw_deps, (list, tuple)) else [raw_deps]
        for dep in deps:
            if dep is None or dep.layer_id < 0 or dep.task_id < 0 or dep.end_tiles <= dep.start_tiles:
                continue
            for tile_id in range(dep.start_tiles, dep.end_tiles):
                for producer_node in producer_map.get((int(dep.layer_id), int(dep.task_id), int(tile_id)), ()):
                    add_edge(producer_node, consumer_node)

    ready = deque(node for node, deg in indegree.items() if deg == 0)
    visited = 0
    while ready:
        cur = ready.popleft()
        visited += 1
        for nxt in adj[cur]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready.append(nxt)

    if visited != len(nodes):
        blocked = [
            (node, type(task_at[node]).__name__, task_at[node].layer_id,
             task_at[node].task_id, task_at[node].tile_id_or_start)
            for node, deg in indegree.items()
            if deg > 0
        ]
        raise ValueError(
            f"core-affine schedule contains a dependency deadlock cycle across "
            f"{len(blocked)} task(s): {blocked[:8]}"
        )


def _iter_valid_deps(raw_deps):
    """Yield non-empty dependency entries, skipping unassigned sentinel deps."""
    if raw_deps is None:
        return
    deps = raw_deps if isinstance(raw_deps, (tuple, list)) else [raw_deps]
    for dep in deps:
        if dep is None or dep.layer_id < 0 or dep.task_id < 0 or dep.end_tiles <= dep.start_tiles:
            continue
        yield dep


def _encode_ascend_queues(
    all_queues,
    *,
    device=None,
    scoreboard_slots=None,
    slot_stride=None,
):
    """Encode Ascend AIC/AIV queues with a 1D compact prefix-sum scoreboard.

    Unlike CUDA's 3D ``(L, T, P)`` sparse allocation, each unique operator
    instance ``(layer_id, task_id)`` receives a tight contiguous slice of size
    ``num_tiles`` starting at ``op_sb_base[(layer_id, task_id)]``. That base
    is pre-encoded in descriptor slot ``[1]`` (``task_sb_base``), eliminating
    ``MAX_TASK_ID`` and ``MAX_NUM_TILES_PER_OP`` from the kernel ABI.
    """
    from .scoreboard_layout import ScoreboardLayout

    op_tiles = {}
    for queue in all_queues:
        for task in queue:
            num_tiles = int(task.num_tiles)
            tile_id = int(task.tile_id_or_start)
            if num_tiles <= 0:
                raise ValueError(f"task.num_tiles must be positive, got {num_tiles} ({task})")
            if not (0 <= tile_id < num_tiles):
                raise ValueError(
                    f"task.tile_id_or_start={tile_id} out of range [0, {num_tiles}) ({task})"
                )
            op_key = (int(task.layer_id), int(task.task_id))
            prev = op_tiles.get(op_key)
            if prev is not None and prev != num_tiles:
                raise ValueError(
                    f"inconsistent num_tiles for op {op_key}: {prev} vs {num_tiles}"
                )
            op_tiles[op_key] = num_tiles

    for queue in all_queues:
        for task in queue:
            for dep in _iter_valid_deps(task.dependency):
                if int(dep.start_tiles) < 0:
                    raise ValueError(f"dependency start_tiles must be >= 0, got {dep}")
                dep_key = (int(dep.layer_id), int(dep.task_id))
                op_tiles[dep_key] = max(op_tiles.get(dep_key, 0), int(dep.end_tiles))

    op_sb_base = {}
    running_offset = 0
    for key in sorted(op_tiles.keys()):
        op_sb_base[key] = running_offset
        running_offset += op_tiles[key]

    derived_slots = max(1, running_offset)
    if scoreboard_slots is not None:
        total_logical_slots = int(scoreboard_slots)
        if total_logical_slots < derived_slots:
            raise ValueError(
                f"scoreboard_slots={total_logical_slots} is smaller than required "
                f"compact slots={derived_slots}"
            )
    else:
        total_logical_slots = derived_slots

    if device is None:
        if hasattr(torch, "npu") and torch.npu.is_available():
            target_device = f"npu:{torch.npu.current_device()}"
        else:
            target_device = torch.cuda.current_device()
    else:
        target_device = device

    layout = ScoreboardLayout((total_logical_slots,), device=target_device, slot_stride=slot_stride)

    num_tasks_per_worker = [len(q) for q in all_queues]
    max_num_tasks = max(num_tasks_per_worker, default=0)
    task_deps_entries = []
    encoded_queues = []
    max_tuple_len = 0

    for worker_idx, queue in enumerate(all_queues):
        encoded_q = []
        for slot_idx, task in enumerate(queue):
            deps_l = len(task_deps_entries)
            for dep in _iter_valid_deps(task.dependency):
                dep_base = op_sb_base[(int(dep.layer_id), int(dep.task_id))]
                task_deps_entries.append((dep_base + int(dep.start_tiles), dep_base + int(dep.end_tiles)))
            deps_r = len(task_deps_entries)

            task_sb_base = op_sb_base[(int(task.layer_id), int(task.task_id))]
            entry = (
                (
                    int(task.get_task_type_id()),
                    int(task_sb_base),
                    int(task.task_id),
                    int(task.tile_id_or_start),
                    int(deps_l),
                    int(deps_r),
                )
                + tuple(task.io_to_tuple())
                + tuple(task.extra_params_to_tuple())
            )
            for val in entry:
                if not isinstance(val, int) or isinstance(val, bool):
                    raise ValueError(f"got unexpected non-int descriptor field {val!r}")
            max_tuple_len = max(max_tuple_len, len(entry))
            encoded_q.append(entry)
            logger.debug(
                "[encode_ascend] worker=%d slot=%d task_id=%d task_sb_base=%d deps=[%d, %d)",
                worker_idx,
                slot_idx,
                int(task.task_id),
                task_sb_base,
                deps_l,
                deps_r,
            )
        encoded_queues.append(encoded_q)

    padding = -1
    padded_queues = []
    for encoded_q in encoded_queues:
        padded_q = [
            row + (padding,) * (max_tuple_len - len(row)) if len(row) < max_tuple_len else row
            for row in encoded_q
        ]
        if len(padded_q) < max_num_tasks:
            padded_q.extend([(padding,) * max_tuple_len] * (max_num_tasks - len(padded_q)))
        padded_queues.append(padded_q)

    if max_num_tasks == 0 or max_tuple_len == 0:
        wq_tensor = torch.empty((max_num_tasks, len(all_queues), max_tuple_len), dtype=torch.uint32, device=target_device)
    else:
        # uint32 avoids signed int32 sign-extension when combining 64-bit data_ptr halves.
        wq_tensor = torch.tensor(padded_queues, dtype=torch.uint32, device=target_device)
        wq_tensor = wq_tensor.permute(1, 0, 2).contiguous()

    num_tasks_tensor = torch.tensor(num_tasks_per_worker, dtype=torch.int32, device=target_device)
    task_deps_tensor = torch.tensor(task_deps_entries, dtype=torch.int32, device=target_device)
    if len(task_deps_entries) == 0:
        task_deps_tensor = task_deps_tensor.reshape(0, SCOREBOARD_DEP_STRIDE)

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "_encode_ascend_queues: workers=%d max_tasks=%d slots=%d layout=%r op_sb_base=%s",
            len(all_queues),
            max_num_tasks,
            total_logical_slots,
            layout,
            op_sb_base,
        )
        logger.debug(
            "[tensor] wq_tensor shape=%s strides=%s task_deps shape=%s",
            tuple(wq_tensor.shape),
            tuple(wq_tensor.stride()),
            tuple(task_deps_tensor.shape),
        )

    return wq_tensor, num_tasks_tensor, layout.tensor, task_deps_tensor, layout.slot_stride, op_sb_base


def enque_tasks_ascend(
    num_blocks: int,
    megakernel_tasks,
    enable_dependency_opt: bool = True,
    num_sub_vectors: int = 2,
    device=None,
    scoreboard_slots=None,
    slot_stride=None,
) -> CoreAffineSchedule:
    """Ascend counterpart of :func:`enque_tasks`: build core-affine AIC/AIV queues.

    A logical MIX block owns one AIC worker and ``num_sub_vectors`` AIV workers.
    AIV queues are indexed by ``block_id * num_sub_vectors + sub_vec_id`` so
    each physical Vector sub-core consumes a disjoint queue without an extra
    runtime ownership test.
    """
    if num_blocks <= 0:
        raise ValueError(f"num_blocks must be positive, got {num_blocks}")
    if num_sub_vectors <= 0:
        raise ValueError(f"num_sub_vectors must be positive, got {num_sub_vectors}")

    aic_tasks = []
    aiv_tasks = []
    for task in megakernel_tasks:
        if resolve_core_type(task) == "aic":
            aic_tasks.append(task)
        else:
            aiv_tasks.append(task)

    aic_queues = round_robin_scheduler(num_blocks, aic_tasks)
    aiv_queues = round_robin_scheduler(num_blocks * num_sub_vectors, aiv_tasks)

    _validate_no_schedule_cycle(aic_queues + aiv_queues)

    if enable_dependency_opt:
        aic_queues = task_dependency_opt(aic_queues)
        aiv_queues = task_dependency_opt(aiv_queues)

    # Encode both queue families together so dependency entries and 1D prefix-sum
    # offsets share one compact scoreboard address space, then split workers apart.
    all_queues = aic_queues + aiv_queues
    wq, counts, scoreboard, deps, resolved_slot_stride, op_sb_base = _encode_ascend_queues(
        all_queues,
        device=device,
        scoreboard_slots=scoreboard_slots,
        slot_stride=slot_stride,
    )
    aic_workers = num_blocks
    # contiguous() compacts the sliced worker dimension, so kernel-side strides
    # are num_active_blocks for AIC and num_active_blocks * num_sub_vectors for AIV.
    aic_wq = wq[:, :aic_workers, :].contiguous()
    aiv_wq = wq[:, aic_workers:, :].contiguous()
    aic_counts = counts[:aic_workers].contiguous()
    aiv_counts = counts[aic_workers:].contiguous()
    return CoreAffineSchedule(
        aic_wq,
        aiv_wq,
        aic_counts,
        aiv_counts,
        scoreboard,
        deps,
        slot_stride=resolved_slot_stride,
        op_sb_base=op_sb_base,
    )
