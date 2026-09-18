# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Selection helpers shared by fixed-InnerBlock tiling plugins."""
from __future__ import annotations

from types import MappingProxyType
from typing import Iterable, Mapping

from ..types import (
    TilingContract,
    TilingRequest,
    TilingSelection,
    normalize_request,
)


def readonly_int_mapping(values: Mapping[str, int]) -> Mapping[str, int]:
    """Own and freeze a string-to-integer mapping."""
    return MappingProxyType({str(name): int(value) for name, value in values.items()})


def fixed_selection(
    request: TilingRequest,
    contract: TilingContract,
    fixed_inner: Mapping[str, int],
    default_geometry: Mapping[str, int],
) -> TilingSelection:
    """Apply partial user pins to a fixed-InnerBlock baseline."""
    request = normalize_request(request, contract)
    requested_inner = dict(request.inner_block or {})
    for name, value in requested_inner.items():
        fixed = int(fixed_inner[name])
        if int(value) != fixed:
            raise ValueError(
                f"{name}={value} is unavailable; this spec fixes "
                f"InnerBlock {dict(fixed_inner)}")
    geometry = {name: int(value) for name, value in default_geometry.items()}
    geometry.update({name: int(value)
                     for name, value in (request.tile_geometry or {}).items()})
    return TilingSelection(fixed_inner, geometry)


def fixed_inner_candidates(
    request: TilingRequest,
    contract: TilingContract,
    fixed_inner: Mapping[str, int],
) -> tuple[Mapping[str, int], ...]:
    """Return the fixed InnerBlock after validating user assertions."""
    selection = fixed_selection(request, contract, fixed_inner, {})
    return (selection.inner_block,)


def merge_geometry(
    request: TilingRequest,
    contract: TilingContract,
    candidates: Iterable[Mapping[str, int]],
) -> tuple[Mapping[str, int], ...]:
    """Overlay geometry pins and deduplicate candidates in stable order."""
    request = normalize_request(request, contract)
    fixed = dict(request.tile_geometry or {})
    result = []
    seen = set()
    for candidate in candidates:
        geometry = {name: int(value) for name, value in candidate.items()}
        geometry.update(fixed)
        key = tuple(sorted(geometry.items()))
        if key not in seen:
            seen.add(key)
            result.append(readonly_int_mapping(geometry))
    return tuple(result)
