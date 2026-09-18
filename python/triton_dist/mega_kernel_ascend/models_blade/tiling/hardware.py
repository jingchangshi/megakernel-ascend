# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Hardware discovery and generic capacity filtering for Blade tiling."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping, Optional

from .types import ResourceEstimate

_LOGGER = logging.getLogger(__name__)
_QUERY_PLAUSIBLE_RATIO = 8
_CAPACITY_FIELDS = ("ub_bytes", "l1_bytes", "l0a_bytes", "l0b_bytes", "l0c_bytes")
_PRESETS = {
    "910B": dict(
        ub_bytes=192 * 1024,
        l1_bytes=512 * 1024,
        l0a_bytes=64 * 1024,
        l0b_bytes=64 * 1024,
        l0c_bytes=128 * 1024,
        aic_count=24,
        aiv_count=48,
    ),
    "950": dict(
        ub_bytes=512 * 1024,
        l1_bytes=512 * 1024,
        l0a_bytes=64 * 1024,
        l0b_bytes=64 * 1024,
        l0c_bytes=256 * 1024,
        aic_count=28,
        aiv_count=56,
    ),
}
_PRESET_ALIASES = {"a5": "950"}


def _readonly_mapping(values: Optional[Mapping]) -> Mapping:
    """Copy hardware provenance into an owned read-only mapping."""
    return MappingProxyType(dict(values or {}))


@dataclass(frozen=True)
class HardwareProfile:
    """Capacities and core counts used for hard candidate filtering."""

    name: str = "generic"
    ub_bytes: Optional[int] = None
    l1_bytes: Optional[int] = None
    l0a_bytes: Optional[int] = None
    l0b_bytes: Optional[int] = None
    l0c_bytes: Optional[int] = None
    aic_count: Optional[int] = None
    aiv_count: Optional[int] = None
    source: Literal[
        "query", "mixed", "table", "pinned", "explicit", "plan"
    ] = "explicit"
    field_sources: Optional[Mapping[str, str]] = None

    def __post_init__(self) -> None:
        """Own and freeze field provenance supplied by discovery."""
        object.__setattr__(self, "field_sources", _readonly_mapping(self.field_sources))

    @classmethod
    def pinned(cls, name: str) -> "HardwareProfile":
        """Build a profile pinned to a known hardware preset."""
        return cls(name=name, source="pinned", **_PRESETS.get(_preset_key(name), {}))

    @classmethod
    def detect(cls, device_id: int = 0) -> Optional["HardwareProfile"]:
        """Query the device, falling back to the model table."""
        arch, cores = _query_device(device_id)
        if arch is None and not cores:
            return None
        preset = _PRESETS.get(_preset_key(arch or ""), {})
        mem = _validated_query(_query_core_mem_sizes(device_id), preset)
        cores = _validated_query(cores, preset)
        fields = {**preset, **cores, **mem}
        if not any(field in fields for field in _CAPACITY_FIELDS):
            return None
        queried = set(cores) | set(mem)
        provenance = {
            name: ("query" if name in queried else "table") for name in fields
        }
        kinds = set(provenance.values())
        source = kinds.pop() if len(kinds) == 1 else "mixed"
        return cls(
            name=arch or "unknown",
            source=source,
            field_sources=provenance,
            **fields,
        )

    @property
    def fingerprint(self) -> str:
        """Return a stable identity for capacities and core counts."""
        return ":".join(str(getattr(self, field)) for field in (
            "name", "ub_bytes", "l1_bytes", "l0a_bytes", "l0b_bytes",
            "l0c_bytes", "aic_count", "aiv_count",
        ))


def _preset_key(name: str) -> str:
    """Resolve an architecture spelling to a known preset key."""
    lowered = name.lower()
    for alias, key in _PRESET_ALIASES.items():
        if alias in lowered:
            return key
    for key in _PRESETS:
        if key.lower() in lowered:
            return key
    return name


def _query_device(device_id: int) -> tuple[Optional[str], Mapping[str, int]]:
    """Return live architecture/core counts, or empty values without a device."""
    try:
        from triton.runtime.driver import driver
        target = driver.active.get_current_target()
        props = driver.active.utils.get_device_properties(device_id)
    except Exception:
        return None, {}
    cores = {}
    if props.get("num_aicore"):
        cores["aic_count"] = int(props["num_aicore"])
    if props.get("num_vectorcore"):
        cores["aiv_count"] = int(props["num_vectorcore"])
    return getattr(target, "arch", None), cores


def _query_core_mem_sizes(device_id: int) -> Mapping[str, int]:
    """Read on-chip capacities exposed by the CANN driver."""
    try:
        from triton.runtime.driver import driver
        props = driver.active.utils.get_device_properties(device_id)
    except Exception:
        return {}
    aliases = {
        "ub_bytes": ("ub_size", "unified_buffer_size"),
        "l1_bytes": ("l1_size", "l1_buffer_size"),
        "l0a_bytes": ("l0a_size",),
        "l0b_bytes": ("l0b_size",),
        "l0c_bytes": ("l0c_size",),
    }
    found = {}
    for field, keys in aliases.items():
        for key in keys:
            if props.get(key):
                found[field] = int(props[key])
                break
    return found


def _validated_query(
    queried: Mapping[str, int], preset: Mapping[str, int]
) -> Mapping[str, int]:
    """Drop queried values that are invalid or implausible."""
    kept = {}
    for name, value in queried.items():
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            _LOGGER.warning("ignoring non-positive queried %s=%r", name, value)
            continue
        reference = preset.get(name)
        if reference and not (
            reference / _QUERY_PLAUSIBLE_RATIO
            <= value
            <= reference * _QUERY_PLAUSIBLE_RATIO
        ):
            _LOGGER.warning(
                "ignoring queried %s=%d: implausible against model-table %d",
                name, value, reference,
            )
            continue
        kept[name] = value
    return kept


def default_intended_block_dim(
    hardware: Optional[HardwareProfile], mix_mode: Optional[str] = None
) -> Optional[int]:
    """Return the AIC launch width implied by the hardware profile."""
    del mix_mode
    return None if hardware is None else hardware.aic_count


def fits_hardware(
    hardware: HardwareProfile, estimate: ResourceEstimate
) -> tuple[bool, str]:
    """Apply engine-specific on-chip capacity hard limits."""
    required = (
        ("ub_bytes",)
        if estimate.engine == "aiv"
        else ("l1_bytes", "l0a_bytes", "l0b_bytes", "l0c_bytes")
        if estimate.engine == "aic"
        else ()
    )
    for field in required:
        if getattr(estimate, field) is None:
            return False, f"resource estimator did not provide required {field}"
        if getattr(hardware, field) is None:
            return False, f"hardware profile did not provide required {field}"
    for field in _CAPACITY_FIELDS:
        used, capacity = getattr(estimate, field), getattr(hardware, field)
        if used is not None and capacity is not None and used > capacity:
            return False, f"{field}={used} exceeds capacity {capacity}"
    return True, ""
