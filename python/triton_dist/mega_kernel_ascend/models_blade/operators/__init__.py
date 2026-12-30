# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L1-A operators package: capability contracts, tiling/cost resolution, and device artifacts."""
from __future__ import annotations

from .catalog import SUPPORTED_OPS, emit_artifact, resolve_region
from .contracts import (
    AccessWindow,
    DeviceArtifact,
    RegionProblem,
    RegionTensor,
    ResourceFootprint,
    TaskCost,
    UnsupportedRegion,
    VariantRef,
    VariantSolution,
    WorkspaceSpec,
    task_cost_for_core_mode,
)

__all__ = [
    "AccessWindow",
    "DeviceArtifact",
    "RegionProblem",
    "RegionTensor",
    "ResourceFootprint",
    "SUPPORTED_OPS",
    "TaskCost",
    "UnsupportedRegion",
    "VariantRef",
    "VariantSolution",
    "WorkspaceSpec",
    "emit_artifact",
    "resolve_region",
    "task_cost_for_core_mode",
]
