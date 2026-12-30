# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Backward-compatible provider adapter aliases for GLM5.2."""
from ...providers.contracts import (
    ASCENDC_DEBUG_BACKENDS,
    MOE_UB_COMPONENTS,
    TD_CONTRACT_DEFERRED,
    _NATIVE_MOE_EP_OPS,
    _grouped_matmul_w4a8_td_compatible,
    _kv_sparse_td_compatible,
    _swiglu_group_quant_td_compatible,
)
from ...providers.routed_builder import (
    ASCENDC_MOE_UB,
    RuntimeProviderBuilder,
    _unavailable,
    routed,
)
# Ensure GLM5.2 legacy ContextVar hook & weight derivers are active when
# tests/callers import RuntimeProviderBuilder from glm5_2.runtime_adapters.
from . import context as _context  # noqa: F401

__all__ = [
    "ASCENDC_DEBUG_BACKENDS",
    "ASCENDC_MOE_UB",
    "MOE_UB_COMPONENTS",
    "TD_CONTRACT_DEFERRED",
    "_NATIVE_MOE_EP_OPS",
    "_kv_sparse_td_compatible",
    "_grouped_matmul_w4a8_td_compatible",
    "_swiglu_group_quant_td_compatible",
    "routed",
    "RuntimeProviderBuilder",
]
