# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Stable public API for Blade tiling."""

from .catalog import get_tiling_spec, tiling_specs
from .hardware import HardwareProfile
from .selector import (
    SelectionRecord,
    SelectionSource,
    SelectionSourceChain,
    TilingDecision,
    TilingOptions,
)
from .types import (
    OpTilingSpec,
    PackedLayout,
    ResolvedTiling,
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingContract,
    TilingProblem,
    TilingRequest,
    TilingSelection,
    TILING_BYTES_PER_OP,
    WorkEstimate,
    cdiv,
    coerce_tiling,
    normalize_request,
    pack_i32,
    require_pow2,
    resolve_selection,
    validate_resolved_assertions,
    validate_resolved_tiling,
    validate_spec,
    validate_user_tiling_fields,
)

__all__ = [
    "HardwareProfile",
    "OpTilingSpec",
    "PackedLayout",
    "ResolvedTiling",
    "ResourceEstimate",
    "resolve_selection",
    "RuntimeTiling",
    "SelectionRecord",
    "SelectionSource",
    "SelectionSourceChain",
    "TileFootprint",
    "TilingContract",
    "TilingDecision",
    "TilingOptions",
    "TilingProblem",
    "TilingRequest",
    "TilingSelection",
    "TILING_BYTES_PER_OP",
    "WorkEstimate",
    "get_tiling_spec",
    "tiling_specs",
]
