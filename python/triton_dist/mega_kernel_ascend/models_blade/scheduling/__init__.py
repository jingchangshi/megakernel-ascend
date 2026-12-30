# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L1-B scheduling package: backend-owned control descriptions, static queue & AICPU planners."""
from __future__ import annotations

from .aicpu import plan_aicpu_schedule
from .contracts import (
    AicpuTaskEntry,
    LaunchSpec,
    LinkedArtifactSpec,
    ScheduleConflict,
    ScheduleDraft,
    SchedulePolicy,
    TaskView,
    WorkerQueueEntry,
)
from .control_encoder import decode_control_blob, encode_control_blob
from .planner import plan_schedule
from .static_queue import (
    PhysicalWorkerProjection,
    plan_static_queue,
    project_physical_worker_queues,
    validate_static_schedule,
)

__all__ = [
    "AicpuTaskEntry",
    "LaunchSpec",
    "LinkedArtifactSpec",
    "PhysicalWorkerProjection",
    "ScheduleConflict",
    "ScheduleDraft",
    "SchedulePolicy",
    "TaskView",
    "WorkerQueueEntry",
    "decode_control_blob",
    "encode_control_blob",
    "plan_aicpu_schedule",
    "plan_schedule",
    "plan_static_queue",
    "project_physical_worker_queues",
    "validate_static_schedule",
]
