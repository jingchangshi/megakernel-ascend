# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Unified correctness and Torch Event tooling for Ascend tutorials."""

from .operator_api import (
    InputBundle,
    LaunchPlan,
    OperatorCase,
    PrepareContext,
    RuntimeContext,
    ShmemConfig,
    ShmemEngine,
)
from .runner import (
    CaseRunResult,
    EventMeasurement,
    OperatorDefinition,
    OperatorReport,
    TimingStats,
    TorchEventTimer,
    build_cases,
    load_operator,
    run_operator,
    write_report,
)

__all__ = [
    "CaseRunResult",
    "EventMeasurement",
    "InputBundle",
    "LaunchPlan",
    "OperatorCase",
    "OperatorDefinition",
    "OperatorReport",
    "PrepareContext",
    "RuntimeContext",
    "ShmemConfig",
    "ShmemEngine",
    "TimingStats",
    "TorchEventTimer",
    "build_cases",
    "load_operator",
    "run_operator",
    "write_report",
]
