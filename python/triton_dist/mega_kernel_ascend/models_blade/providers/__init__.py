# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Model-agnostic graph builders and TD/AscendC provider routing."""
from .builder import BladeGraphBuilder, MOE_FINALIZE_WORKSPACE_BYTES
from .contracts import (
    ASCENDC_DEBUG_BACKENDS,
    MOE_UB_COMPONENTS,
    TD_CONTRACT_DEFERRED,
    _NATIVE_MOE_EP_OPS,
    _grouped_matmul_w4a8_td_compatible,
    _kv_sparse_td_compatible,
    _swiglu_group_quant_td_compatible,
)
from .routed_builder import ASCENDC_MOE_UB, RuntimeProviderBuilder, routed

__all__ = [
    "BladeGraphBuilder",
    "MOE_FINALIZE_WORKSPACE_BYTES",
    "MOE_UB_COMPONENTS",
    "ASCENDC_DEBUG_BACKENDS",
    "ASCENDC_MOE_UB",
    "TD_CONTRACT_DEFERRED",
    "_NATIVE_MOE_EP_OPS",
    "_kv_sparse_td_compatible",
    "_grouped_matmul_w4a8_td_compatible",
    "_swiglu_group_quant_td_compatible",
    "routed",
    "RuntimeProviderBuilder",
]
