# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Generic StageGraphIR optimization and lowering passes."""
from .parallel_partition import ParallelPartitionPass
from .pipeline import run_pass_pipeline
from .provider_selection import ProviderSelectionPass
from .quant_specialization import QuantSpecializationPass

__all__ = [
    "ParallelPartitionPass",
    "QuantSpecializationPass",
    "ProviderSelectionPass",
    "run_pass_pipeline",
]
