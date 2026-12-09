# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Hardware-aware dispatch tile budget helpers for AscendC strided matmuls."""
from __future__ import annotations

import os
from typing import Any, Mapping, Optional

from ...types import TilingProblem

_MAX_TILE_BUDGET = 65535


def validate_matmul_tile_budget(value: Any, *, name: str = "max_tiles") -> int:
    """Validate an explicit strided-matmul tile budget in [0, 65535]."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if not 0 <= value <= _MAX_TILE_BUDGET:
        raise ValueError(f"{name} must be in [0, {_MAX_TILE_BUDGET}], got {value}")
    return int(value)


def resolve_matmul_tile_budget(
    hardware: Optional[Any],
    intended_block_dim: Optional[int],
    semantic_attrs: Optional[Mapping[str, Any]] = None,
) -> Optional[int]:
    """Derive a legal matmul tile budget from explicit attrs, env, or hardware width.

    Precedence:
    1. Explicit ``semantic_attrs["max_tiles"]`` when provided (0 disables capping).
    2. External ``MK_MATMUL_MAX_TILES`` env var (returns None so C++ honors env verbatim).
    3. Known ``hardware.aic_count`` capped by ``intended_block_dim`` when positive.
    4. None when hardware is unknown (falls back to vendor legacy limit 32).
    """
    if semantic_attrs is not None and "max_tiles" in semantic_attrs:
        explicit = semantic_attrs["max_tiles"]
        if explicit is not None:
            return validate_matmul_tile_budget(explicit, name="max_tiles")
    if os.environ.get("MK_MATMUL_MAX_TILES") is not None:
        return None
    if hardware is not None:
        aic_count = getattr(hardware, "aic_count", None)
        if aic_count is not None and int(aic_count) > 0:
            if intended_block_dim is not None and int(intended_block_dim) > 0:
                return min(int(intended_block_dim), int(aic_count))
            return int(aic_count)
    return None


def matmul_tile_budget_attrs(problem: TilingProblem) -> Optional[dict[str, int]]:
    """Build ``make_ctx(..., attrs=...)`` dictionary for strided AscendC matmuls."""
    budget = resolve_matmul_tile_budget(
        problem.hardware,
        problem.intended_block_dim,
        problem.semantic_attrs,
    )
    return None if budget is None else {"max_tiles": budget}
