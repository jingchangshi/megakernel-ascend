# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L1-B unified scheduling entry point (C06)."""
from __future__ import annotations

from typing import Sequence, Union

from .aicpu import plan_aicpu_schedule
from .contracts import ScheduleConflict, ScheduleDraft, SchedulePolicy, TaskView
from .static_queue import plan_static_queue


def plan_schedule(
    tasks: Sequence[TaskView],
    policy: SchedulePolicy,
) -> Union[ScheduleDraft, ScheduleConflict]:
    """Dispatch scheduling to the requested L1-B backend."""
    if policy.backend == "decentralized":
        return plan_static_queue(tasks, policy)
    if policy.backend == "aicpu":
        return plan_aicpu_schedule(tasks, policy)
    return ScheduleConflict(
        code="INVALID_POLICY",
        affected_tasks=(),
        reason=f"unsupported backend {policy.backend!r}",
    )
