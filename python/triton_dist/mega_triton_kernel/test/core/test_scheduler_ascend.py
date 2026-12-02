# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-side unit tests for ``enque_tasks_ascend`` (Ascend AIC/AIV scheduler)."""

import pytest
import torch

from triton_dist.mega_triton_kernel.core.scheduler import (
    CoreAffineSchedule,
    enque_tasks_ascend,
    resolve_core_type,
    round_robin_scheduler,
    task_dependency_opt,
    work_queue_list_to_device_tensor,
)
from triton_dist.mega_triton_kernel.core.task_base import TaskBase, TaskDependency


class _AICTask(TaskBase):
    core_type = "aic"


class _AIVTask(TaskBase):
    core_type = "aiv"


def _make_task(cls, layer_id, task_id, num_tiles=1, deps=(), tile_id=0):
    in_t = torch.zeros(8, dtype=torch.float32)
    out_t = torch.zeros(8, dtype=torch.float32)
    return cls(
        layer_id=layer_id,
        task_id=task_id,
        tile_id_or_start=tile_id,
        num_tiles=num_tiles,
        config=None,
        dependency=list(deps),
        io_tensors=[[in_t], [out_t]],
        extra_params={},
    )


def test_aic_aiv_split_and_worker_shape():
    tasks = [
        _make_task(_AICTask, 0, 0),
        _make_task(_AICTask, 0, 1),
        _make_task(_AIVTask, 0, 0),
        _make_task(_AIVTask, 0, 1),
    ]
    schedule = enque_tasks_ascend(2, tasks, num_sub_vectors=2, device="cpu")
    assert isinstance(schedule, CoreAffineSchedule)
    assert schedule.slot_stride == 1
    aic_wq, aiv_wq, aic_counts, aiv_counts, scoreboard, deps = schedule

    assert aic_wq.dim() == 3 and aic_wq.shape[0] == 1 and aic_wq.shape[1] == 2
    assert aiv_wq.shape[0] == 1 and aiv_wq.shape[1] == 4
    assert aic_wq.shape[2] == aiv_wq.shape[2]

    assert aic_counts.shape == (2,) and list(aic_counts.tolist()) == [1, 1]
    assert list(aiv_counts.tolist()) == [1, 1, 0, 0]

    assert aic_wq[0, 0, 0].item() == _AICTask.get_task_type_id()
    assert aic_wq[0, 1, 0].item() == _AICTask.get_task_type_id()
    assert aiv_wq[0, 0, 0].item() == _AIVTask.get_task_type_id()
    assert aiv_wq[0, 1, 0].item() == _AIVTask.get_task_type_id()
    assert aiv_wq[0, 2, 0].item() == 2**32 - 1
    assert aiv_wq[0, 3, 0].item() == 2**32 - 1
    assert aic_wq[0, 0, 1].item() == 0 and aic_wq[0, 0, 2].item() == 0
    assert aic_wq[0, 1, 1].item() == 0 and aic_wq[0, 1, 2].item() == 1


def test_more_than_one_task_per_worker_is_encoded():
    tasks = [_make_task(_AICTask, 0, 0), _make_task(_AICTask, 0, 1)]
    aic_wq, _, aic_counts, _, _, _ = enque_tasks_ascend(1, tasks, device="cpu")

    assert tuple(aic_wq.shape[:2]) == (2, 1)
    assert aic_counts.tolist() == [2]
    assert aic_wq[0, 0, 2].item() == 0
    assert aic_wq[1, 0, 2].item() == 1


def test_unsupported_core_type_raises():
    class _BadTask(TaskBase):
        core_type = "aixx"

    tasks = [_make_task(_BadTask, 0, 0)]
    with pytest.raises(ValueError, match="unsupported Ascend task core type"):
        enque_tasks_ascend(1, tasks, device="cpu")


def test_mro_core_type_resolution_without_mutating_upstream_tasks():
    from triton_dist.mega_triton_kernel.tasks.activation import SiLUMulUpTask
    from triton_dist.mega_triton_kernel.tasks.elementwise import AddTask
    from triton_dist.mega_triton_kernel.tasks.linear import LinearTask, MLPFC1Task, MLPFC2Task

    assert not hasattr(LinearTask, "core_type")
    assert not hasattr(SiLUMulUpTask, "core_type")
    assert resolve_core_type(LinearTask) == "aic"
    assert resolve_core_type(MLPFC1Task) == "aic"
    assert resolve_core_type(MLPFC2Task) == "aic"
    assert resolve_core_type(SiLUMulUpTask) == "aiv"
    assert resolve_core_type(AddTask) == "aiv"


def test_static_deadlock_cycle_is_rejected():
    t0 = _make_task(_AICTask, 0, 1, deps=[TaskDependency(0, 0, 0, 1)])
    t1 = _make_task(_AICTask, 0, 0, deps=[TaskDependency(0, 2, 0, 1)])
    t2 = _make_task(_AICTask, 0, 2)
    with pytest.raises(ValueError, match="deadlock cycle"):
        enque_tasks_ascend(2, [t0, t1, t2], device="cpu")


def test_dependency_entries_use_logical_offsets():
    dep = TaskDependency(layer_id=0, task_id=0, start_tiles=0, end_tiles=2)
    producer = _make_task(_AIVTask, 0, 0, num_tiles=2)
    consumer = _make_task(_AIVTask, 1, 0, num_tiles=1, deps=[dep])
    aic_wq, aiv_wq, aic_counts, aiv_counts, scoreboard, deps_t = enque_tasks_ascend(
        3, [producer, consumer], num_sub_vectors=2, device="cpu")

    assert tuple(scoreboard.shape) == (2, 1, 2)
    assert tuple(deps_t.shape) == (1, 2)
    assert deps_t[0, 0].item() == 0
    assert deps_t[0, 1].item() == 2

    assert aiv_wq[0, 1, 4].item() == 0
    assert aiv_wq[0, 1, 5].item() == 1
    assert aiv_wq[0, 1, 1].item() == 1 and aiv_wq[0, 1, 2].item() == 0


def test_round_robin_scheduler_basic():
    tasks = [_make_task(_AICTask, 0, i) for i in range(5)]
    queues = round_robin_scheduler(3, tasks)
    assert [len(q) for q in queues] == [2, 2, 1]


def test_task_dependency_opt_drops_covered_entries():
    d_wide = TaskDependency(layer_id=0, task_id=0, start_tiles=0, end_tiles=4)
    d_narrow = TaskDependency(layer_id=0, task_id=0, start_tiles=0, end_tiles=2)
    task = _make_task(_AIVTask, 1, 0, deps=[d_wide, d_narrow])
    task_dependency_opt([[task]])
    assert len(task.dependency) == 1
    assert task.dependency[0].start_tiles == 0
    assert task.dependency[0].end_tiles == 4


def test_scoreboard_shape_derived_is_minimum():
    producer = _make_task(_AIVTask, 0, 0, num_tiles=2)
    consumer = _make_task(
        _AIVTask, 1, 0, num_tiles=1,
        deps=[TaskDependency(layer_id=0, task_id=0, start_tiles=0, end_tiles=2)],
    )
    _, _, _, _, scoreboard, _ = enque_tasks_ascend(
        1, [producer, consumer], num_sub_vectors=2, device="cpu")
    assert tuple(scoreboard.shape) == (2, 1, 2)


def test_scoreboard_shape_undersized_raises():
    tasks = [_make_task(_AICTask, 1, 2, num_tiles=3)]
    with pytest.raises(ValueError, match="smaller than the shape required"):
        work_queue_list_to_device_tensor([[t] for t in tasks],
                                         scoreboard_shape=(1, 2, 3), device="cpu")
    with pytest.raises(ValueError, match="smaller than the shape required"):
        work_queue_list_to_device_tensor([[t] for t in tasks],
                                         scoreboard_shape=(2, 3, 2), device="cpu")


def test_scoreboard_shape_superset_accepted_and_used():
    tasks = [_make_task(_AICTask, 1, 2, num_tiles=3)]
    wq, counts, scoreboard, deps = work_queue_list_to_device_tensor(
        [[t] for t in tasks], scoreboard_shape=(4, 4, 8), device="cpu")
    assert tuple(scoreboard.shape) == (4, 4, 8)
    assert tuple(deps.shape) == (0, 2)
