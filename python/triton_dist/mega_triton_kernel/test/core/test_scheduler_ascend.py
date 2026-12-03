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
        _make_task(_AIVTask, 0, 2),
        _make_task(_AIVTask, 0, 3),
    ]
    schedule = enque_tasks_ascend(2, tasks, num_sub_vectors=2, device="cpu")
    assert isinstance(schedule, CoreAffineSchedule)
    assert schedule.slot_stride == 1
    assert dict(schedule.op_sb_base) == {(0, 0): 0, (0, 1): 1, (0, 2): 2, (0, 3): 3}
    aic_wq, aiv_wq, aic_counts, aiv_counts, scoreboard, deps = schedule

    assert aic_wq.dim() == 3 and aic_wq.shape[0] == 1 and aic_wq.shape[1] == 2
    assert aiv_wq.shape[0] == 1 and aiv_wq.shape[1] == 4
    assert aic_wq.shape[2] == aiv_wq.shape[2]
    assert tuple(scoreboard.shape) == (4,)

    assert aic_counts.shape == (2,) and list(aic_counts.tolist()) == [1, 1]
    assert list(aiv_counts.tolist()) == [1, 1, 0, 0]

    assert aic_wq[0, 0, 0].item() == _AICTask.get_task_type_id()
    assert aic_wq[0, 1, 0].item() == _AICTask.get_task_type_id()
    assert aiv_wq[0, 0, 0].item() == _AIVTask.get_task_type_id()
    assert aiv_wq[0, 1, 0].item() == _AIVTask.get_task_type_id()
    assert aiv_wq[0, 2, 0].item() == 2**32 - 1
    assert aiv_wq[0, 3, 0].item() == 2**32 - 1
    # Slot [1] holds task_sb_base; slot [2] holds task_id.
    assert aic_wq[0, 0, 1].item() == 0 and aic_wq[0, 0, 2].item() == 0
    assert aic_wq[0, 1, 1].item() == 1 and aic_wq[0, 1, 2].item() == 1
    assert aiv_wq[0, 0, 1].item() == 2 and aiv_wq[0, 0, 2].item() == 2
    assert aiv_wq[0, 1, 1].item() == 3 and aiv_wq[0, 1, 2].item() == 3


def test_more_than_one_task_per_worker_is_encoded():
    tasks = [_make_task(_AICTask, 0, 0, num_tiles=2, tile_id=0), _make_task(_AICTask, 0, 1, num_tiles=3, tile_id=0)]
    schedule = enque_tasks_ascend(1, tasks, device="cpu")
    aic_wq, _, aic_counts, _, scoreboard, _ = schedule

    assert tuple(aic_wq.shape[:2]) == (2, 1)
    assert aic_counts.tolist() == [2]
    assert tuple(scoreboard.shape) == (5,)
    assert aic_wq[0, 0, 1].item() == 0 and aic_wq[0, 0, 2].item() == 0
    assert aic_wq[1, 0, 1].item() == 2 and aic_wq[1, 0, 2].item() == 1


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


def test_compact_1d_prefix_sum_scoreboard_and_flat_deps():
    # Op (0, 0) has 100 tiles, op (0, 1) has 2 tiles, op (1, 0) has 3 tiles.
    # Compact 1D scoreboard size must be sum(100 + 2 + 3) = 105 rather than
    # sparse 3D (2 * 2 * 100 = 400).
    tasks = (
        [_make_task(_AICTask, 0, 0, num_tiles=100, tile_id=tile) for tile in range(100)]
        + [_make_task(_AIVTask, 0, 1, num_tiles=2, tile_id=tile, deps=[TaskDependency(0, 0, 98, 100)]) for tile in range(2)]
        + [
            _make_task(
                _AICTask,
                1,
                0,
                num_tiles=3,
                tile_id=tile,
                deps=[TaskDependency(0, 0, 0, 100), TaskDependency(0, 1, 0, 2)],
            )
            for tile in range(3)
        ]
    )
    schedule = enque_tasks_ascend(4, tasks, enable_dependency_opt=False, num_sub_vectors=2, device="cpu")
    aic_wq, aiv_wq, _, _, scoreboard, deps_t = schedule

    assert dict(schedule.op_sb_base) == {(0, 0): 0, (0, 1): 100, (1, 0): 102}
    assert tuple(scoreboard.shape) == (105,)

    # Check AIV op (0, 1) descriptor and its dep [98, 100) into op (0, 0).
    assert aiv_wq[0, 0, 1].item() == 100
    assert aiv_wq[0, 0, 2].item() == 1
    assert aiv_wq[0, 0, 3].item() == 0
    dep_l, dep_r = aiv_wq[0, 0, 4].item(), aiv_wq[0, 0, 5].item()
    assert dep_r - dep_l == 1
    assert tuple(deps_t[dep_l].tolist()) == (98, 100)

    # Check AIC op (1, 0) descriptors have task_sb_base == 102 and deps [0, 100), [100, 102).
    found_layer1_op = False
    for row_idx in range(aic_wq.shape[0]):
        for col_idx in range(aic_wq.shape[1]):
            if aic_wq[row_idx, col_idx, 1].item() == 102:
                found_layer1_op = True
                l = aic_wq[row_idx, col_idx, 4].item()
                r = aic_wq[row_idx, col_idx, 5].item()
                assert [tuple(deps_t[i].tolist()) for i in range(l, r)] == [(0, 100), (100, 102)]
    assert found_layer1_op


def test_dependency_entries_use_compact_1d_offsets():
    dep = TaskDependency(layer_id=0, task_id=0, start_tiles=0, end_tiles=2)
    producer = _make_task(_AIVTask, 0, 0, num_tiles=2)
    consumer = _make_task(_AIVTask, 1, 0, num_tiles=1, deps=[dep])
    schedule = enque_tasks_ascend(3, [producer, consumer], num_sub_vectors=2, device="cpu")
    _, aiv_wq, _, _, scoreboard, deps_t = schedule

    assert tuple(scoreboard.shape) == (3,)
    assert dict(schedule.op_sb_base) == {(0, 0): 0, (1, 0): 2}
    assert tuple(deps_t.shape) == (1, 2)
    assert tuple(deps_t[0].tolist()) == (0, 2)

    # Consumer sits on AIV worker 1, queue slot 0: task_sb_base=2, task_id=0, deps=[0, 1).
    assert aiv_wq[0, 1, 1].item() == 2 and aiv_wq[0, 1, 2].item() == 0
    assert aiv_wq[0, 1, 4].item() == 0 and aiv_wq[0, 1, 5].item() == 1


def test_sentinel_dependency_is_skipped_in_ascend_encoding():
    task = _make_task(_AICTask, 0, 0, deps=[TaskDependency(-1, -1, 0, 0)])
    _, _, _, _, scoreboard, deps_t = enque_tasks_ascend(1, [task], device="cpu")
    assert tuple(scoreboard.shape) == (1,)
    assert tuple(deps_t.shape) == (0, 2)


def test_ascend_inconsistent_num_tiles_and_undersized_slots_raise():
    t0 = _make_task(_AICTask, 0, 0, num_tiles=2, tile_id=0)
    t1 = _make_task(_AICTask, 0, 0, num_tiles=4, tile_id=1)
    with pytest.raises(ValueError, match="inconsistent num_tiles"):
        enque_tasks_ascend(2, [t0, t1], device="cpu")

    with pytest.raises(ValueError, match="smaller than required compact slots"):
        enque_tasks_ascend(1, [_make_task(_AICTask, 0, 0, num_tiles=3)], device="cpu", scoreboard_slots=2)

    schedule = enque_tasks_ascend(1, [_make_task(_AICTask, 0, 0, num_tiles=3)], device="cpu", scoreboard_slots=8)
    assert tuple(schedule.scoreboard.shape) == (8,)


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


def test_cuda_work_queue_list_scoreboard_shape_contract_preserved():
    tasks = [_make_task(_AICTask, 1, 2, num_tiles=3)]
    with pytest.raises(ValueError, match="smaller than the shape required"):
        work_queue_list_to_device_tensor([[t] for t in tasks],
                                         scoreboard_shape=(1, 2, 3), device="cpu")
    with pytest.raises(ValueError, match="smaller than the shape required"):
        work_queue_list_to_device_tensor([[t] for t in tasks],
                                         scoreboard_shape=(2, 3, 2), device="cpu")

    wq, counts, scoreboard, deps = work_queue_list_to_device_tensor(
        [[t] for t in tasks], scoreboard_shape=(4, 4, 8), device="cpu")
    assert tuple(scoreboard.shape) == (4, 4, 8)
    assert tuple(deps.shape) == (0, 2)
