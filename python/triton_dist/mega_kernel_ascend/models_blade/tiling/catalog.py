# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Validated catalog of op tiling plugins."""
from __future__ import annotations

from types import MappingProxyType
from typing import Dict, Mapping, Optional

from .ops import discover_modules
from .types import OpTilingSpec, TILING_BYTES_PER_OP, TilingContract

_REQUIRED_METHODS = (
    "baseline",
    "generate_inner_blocks",
    "generate_tile_geometries",
    "resolve",
    "estimate_resources",
    "estimate_work",
    "tile_footprint",
)
_CATALOG: Optional[Mapping[str, OpTilingSpec]] = None


def _validate_spec(module_name: str, spec) -> None:
    """Validate one discovered plugin's identity, ABI, metadata, and hooks."""
    key = getattr(spec, "key", None)
    if not isinstance(key, str) or not key:
        raise TypeError(f"{module_name} exported a tiling spec without a non-empty key")
    dataclass_params = getattr(type(spec), "__dataclass_params__", None)
    if dataclass_params is None or not dataclass_params.frozen:
        raise TypeError(
            f"tiling spec {key!r} must be an immutable frozen dataclass")
    version = getattr(spec, "policy_version", None)
    if not isinstance(version, str) or not version:
        raise TypeError(f"tiling spec {key!r} has no policy_version")
    contract = getattr(spec, "contract", None)
    if not isinstance(contract, TilingContract):
        raise TypeError(f"tiling spec {key!r} has no TilingContract")
    overlap = contract.inner_block_fields & contract.tile_geometry_fields
    if overlap:
        raise ValueError(
            f"tiling spec {key!r} assigns fields to both InnerBlock and "
            f"TileGeometry: {sorted(overlap)}")
    if contract.packed_size > TILING_BYTES_PER_OP:
        raise ValueError(
            f"tiling spec {key!r} packs {contract.packed_size} bytes, exceeding "
            f"the per-op slot of {TILING_BYTES_PER_OP}")
    if getattr(spec, "engine", None) not in ("aic", "aiv"):
        raise ValueError(
            f"tiling spec {key!r} engine must be 'aic' or 'aiv'")
    depths = getattr(spec, "buffer_depths", None)
    if not isinstance(depths, Mapping):
        raise TypeError(f"tiling spec {key!r} buffer_depths must be a mapping")
    for name, value in depths.items():
        if not isinstance(name, str) or not isinstance(value, int) or value <= 0:
            raise ValueError(
                f"tiling spec {key!r} has invalid buffer depth {name!r}={value!r}")
    defaults = getattr(spec, "default_configs", None)
    if not isinstance(defaults, tuple):
        raise TypeError(
            f"tiling spec {key!r} default_configs must be an immutable tuple")
    missing = [name for name in _REQUIRED_METHODS
               if not callable(getattr(spec, name, None))]
    if missing:
        raise TypeError(
            f"tiling spec {key!r} is missing callable(s) {missing}")


def _load_catalog() -> Mapping[str, OpTilingSpec]:
    """Discover plugins and build an immutable key-to-spec catalog."""
    found: Dict[str, OpTilingSpec] = {}
    owners: Dict[str, str] = {}
    for module in discover_modules():
        specs = getattr(module, "TILING_SPECS", None)
        if not isinstance(specs, tuple):
            raise TypeError(
                f"tiling plugin module {module.__name__!r} must export "
                "TILING_SPECS as a tuple")
        for spec in specs:
            _validate_spec(module.__name__, spec)
            key = spec.key
            if key in found:
                raise ValueError(
                    f"duplicate tiling spec key {key!r} in "
                    f"{owners[key]!r} and {module.__name__!r}")
            found[key] = spec
            owners[key] = module.__name__
    return MappingProxyType(dict(sorted(found.items())))


def tiling_specs() -> Mapping[str, OpTilingSpec]:
    """Return the immutable catalog, loading and validating it once."""
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = _load_catalog()
    return _CATALOG


def get_tiling_spec(key: str) -> OpTilingSpec:
    """Look up one plugin by its stable catalog key."""
    specs = tiling_specs()
    if key not in specs:
        known = ", ".join(specs) or "(none)"
        raise KeyError(f"unknown tiling spec {key!r}; known: {known}")
    return specs[key]


def _reset_catalog_for_test() -> None:
    """Clear discovery state so catalog validation tests can isolate plugins."""
    global _CATALOG
    _CATALOG = None
