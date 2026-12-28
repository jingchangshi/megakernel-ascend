# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Generic StageGraphIR optimization and lowering passes."""
from .parallel_partition import ParallelPartitionPass
from .pipeline import run_pass_pipeline
from .provider_selection import (
    ProviderSelectionPass,
    normalize_op_backends,
    use_moe_ub_for_policy,
)
from .quant_builders import SUPPORTED_LINEAR_QUANT_SCHEMES, QuantLoweringContext
from .quant_specialization import QuantSpecializationPass

__all__ = [
    "ParallelPartitionPass",
    "QuantLoweringContext",
    "SUPPORTED_LINEAR_QUANT_SCHEMES",
    "QuantSpecializationPass",
    "ProviderSelectionPass",
    "normalize_op_backends",
    "use_moe_ub_for_policy",
    "run_pass_pipeline",
]
