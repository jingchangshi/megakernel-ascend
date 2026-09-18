# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Tiling plan files: committed snapshots of per-op selections.
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, fields
from hashlib import sha256
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .types import TilingSelection
# Keep plan handling independent of device imports.
from .hardware import HardwareProfile
from .selector import (
    CANDIDATE_SPACE_VERSION,
    RESOURCE_MODEL_VERSION,
    SelectionRecord,
)

_LOGGER = logging.getLogger(__name__)

PLAN_FORMAT_VERSION = 5
# Unsupported versions are invalid explicit inputs, not cache misses.
SUPPORTED_PLAN_FORMAT_VERSIONS = (5, )

# Provisional (pre-compile) values are not exportable.
EXPORTABLE_ORIGINS = frozenset({"plan", "pinned", "default_config"})


class PlanError(ValueError):
    """An explicit plan is unusable.  Always fatal: never degrade to another source."""


@dataclass(frozen=True)
class PlanEntry:
    """One op's committed tiling plus the locator that finds it again.

    Locating by graph index would silently mis-apply every entry after an op is
    inserted or removed, so only op type plus occurrence are persisted.
    """

    op_type: str
    occurrence_index: int
    origin: str
    shape_key: str
    tiling_spec_key: str
    policy_version: str
    packed_fields: Tuple[str, ...]
    inner_block: Mapping[str, int]
    tile_geometry: Mapping[str, int]

    def __post_init__(self) -> None:
        """Own and freeze the selection mappings stored by this entry."""
        object.__setattr__(self, "inner_block",
                           MappingProxyType(dict(self.inner_block)))
        object.__setattr__(self, "tile_geometry",
                           MappingProxyType(dict(self.tile_geometry)))
        object.__setattr__(self, "packed_fields", tuple(self.packed_fields))

    @property
    def locator(self) -> Tuple[str, int]:
        """Return the stable graph-independent identity used for lookup."""
        return (self.op_type, self.occurrence_index)

    def selection(self) -> TilingSelection:
        """Reconstruct the structured selection stored by this entry."""
        return TilingSelection(dict(self.inner_block), dict(self.tile_geometry))

    def to_json(self) -> Dict[str, Any]:
        """Serialize the plan entry to JSON-compatible values."""
        return {
            "op_type": self.op_type,
            "occurrence_index": self.occurrence_index,
            "origin": self.origin,
            "shape_key": self.shape_key,
            "tiling_spec_key": self.tiling_spec_key,
            "policy_version": self.policy_version,
            "packed_fields": list(self.packed_fields),
            "inner_block": dict(self.inner_block),
            "tile_geometry": dict(self.tile_geometry),
        }

    @classmethod
    def from_json(cls, raw: Any, index: int) -> "PlanEntry":
        """Validate and deserialize one indexed plan entry."""
        where = f"entries[{index}]"
        if not isinstance(raw, dict):
            raise PlanError(f"{where} must be an object, got {type(raw).__name__}")
        allowed = {
            "op_type", "occurrence_index", "origin", "shape_key",
            "tiling_spec_key", "policy_version", "packed_fields",
            "inner_block", "tile_geometry",
        }
        unexpected = sorted(set(raw) - allowed)
        if unexpected:
            raise PlanError(f"{where} has unsupported fields {unexpected}")
        text = {name: _require(raw, name, str, where)
                for name in ("op_type", "origin", "shape_key",
                             "tiling_spec_key", "policy_version")}
        if text["origin"] not in EXPORTABLE_ORIGINS:
            raise PlanError(
                f"{where} has origin={text['origin']!r}; a committed plan may only "
                f"carry {sorted(EXPORTABLE_ORIGINS)}")
        occurrence = _require(raw, "occurrence_index", int, where)
        if occurrence < 0:
            raise PlanError(
                f"{where} has occurrence_index={occurrence}; expected a non-negative index")
        mappings = {}
        for field in ("inner_block", "tile_geometry"):
            values = _require(raw, field, dict, where)
            for key, value in values.items():
                if not isinstance(key, str) or not isinstance(value, int) or isinstance(value, bool):
                    raise PlanError(
                        f"{where}.{field} must map str -> int, got {key!r}={value!r}")
            mappings[field] = {k: int(v) for k, v in values.items()}
        packed_fields = _require(raw, "packed_fields", list, where)
        if not packed_fields or any(
            not isinstance(name, str) or not name for name in packed_fields
        ):
            raise PlanError(
                f"{where}.packed_fields must be a non-empty list of field names")
        if len(set(packed_fields)) != len(packed_fields):
            raise PlanError(f"{where}.packed_fields contains duplicate names")
        return cls(occurrence_index=occurrence,
                   packed_fields=tuple(packed_fields),
                   **mappings, **text)


@dataclass(frozen=True)
class TilingPlan:
    """Immutable collection of selections and replay validation metadata."""

    model_signature: str
    hardware: Mapping[str, Any]
    entries: Tuple[PlanEntry, ...]
    tiling_versions: Mapping[str, str]
    plan_format_version: int = PLAN_FORMAT_VERSION

    def __post_init__(self) -> None:
        """Own and freeze hardware, entries, and version metadata."""
        object.__setattr__(self, "hardware", MappingProxyType(dict(self.hardware)))
        object.__setattr__(self, "entries", tuple(self.entries))
        object.__setattr__(self, "tiling_versions",
                           MappingProxyType(dict(self.tiling_versions)))

    def to_json(self) -> Dict[str, Any]:
        """Serialize the complete plan to JSON-compatible values."""
        return {
            "plan_format_version": self.plan_format_version,
            "model_signature": self.model_signature,
            "hardware": dict(self.hardware),
            "tiling_versions": dict(self.tiling_versions),
            "entries": [entry.to_json() for entry in self.entries],
        }

    def lookup(self, locator: Tuple[str, int]) -> Optional[PlanEntry]:
        """Find the entry matching one stable op locator."""
        return self._by_locator().get(locator)

    def _by_locator(self) -> Dict[Tuple[str, int], PlanEntry]:
        """Build the locator index used by plan replay."""
        return {entry.locator: entry for entry in self.entries}


@dataclass(frozen=True)
class PlanSelectionSource:
    """Expose a plan through the common structured-selection source boundary."""

    plan: TilingPlan

    def lookup(self, locator, problem, spec) -> Optional[SelectionRecord]:
        """Expose a matching plan entry as a generic selection record."""
        del problem, spec
        entry = self.plan.lookup(locator)
        if entry is None:
            return None
        return SelectionRecord(
            selection=entry.selection(),
            origin="plan",
            validation_key={
                "shape_key": entry.shape_key,
                "tiling_spec_key": entry.tiling_spec_key,
                "policy_version": entry.policy_version,
                "packed_fields": entry.packed_fields,
            },
        )


def model_structure_signature(ops: Sequence[Sequence[str]]) -> str:
    """Fingerprint ordered op identities, policy versions, and ABI identities."""
    digest = sha256()
    for identity in ops:
        digest.update("\x1f".join(identity).encode())
        digest.update(b"\x1e")
    return f"sha256:{digest.hexdigest()}"


def tensor_shape_key(inputs, outputs) -> str:
    """Return the exact tensor signature used to validate plan entries."""
    digest = sha256()
    for role, tensors in (("input", inputs), ("output", outputs)):
        for index, tensor in enumerate(tensors):
            shape = ",".join(str(int(extent)) for extent in tensor.shape)
            dtype = str(getattr(tensor, "dtype", "unknown"))
            layout = str(getattr(tensor, "layout", "unknown"))
            digest.update(
                f"{role}:{index}:{shape}:{dtype}:{layout}\x1e".encode())
    return f"sha256:{digest.hexdigest()}"


def profile_to_json(hardware) -> Dict[str, Any]:
    """Serialize a HardwareProfile without field provenance."""
    if hardware is None:
        return {}
    out = {f.name: getattr(hardware, f.name) for f in fields(hardware)
           if f.name != "field_sources"}
    out["fingerprint"] = hardware.fingerprint
    return out


def build_plan(
    entries: Sequence[PlanEntry],
    *,
    model_signature: str,
    hardware: Mapping[str, Any],
    tiling_versions: Mapping[str, str],
) -> TilingPlan:
    """Build a non-empty immutable plan from selected op entries."""
    entries = tuple(entries)
    if not entries:
        raise PlanError("a plan with no entries constrains nothing; refusing it")
    return TilingPlan(
        model_signature=model_signature,
        hardware=dict(hardware),
        entries=entries,
        tiling_versions=dict(tiling_versions),
    )


def dump_plan(plan: TilingPlan, path: str) -> None:
    """Write a plan as deterministic, human-readable JSON."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(plan.to_json(), handle, indent=2, sort_keys=True)
        handle.write("\n")


def load_plan(
    path: str,
    *,
    expect_hardware=None,
) -> TilingPlan:
    """Parse and validate a plan file.  Every failure here is fatal.

    ``expect_hardware`` is the profile the caller intends to build on; when given,
    its fingerprint must match the one recorded in the plan.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except FileNotFoundError as exc:
        raise PlanError(f"tiling plan {path!r} does not exist") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise PlanError(f"tiling plan {path!r} could not be read: {exc}") from exc
    if not isinstance(raw, dict):
        raise PlanError(f"tiling plan {path!r} must contain an object")
    allowed = {
        "plan_format_version", "model_signature", "hardware", "entries",
        "tiling_versions",
    }
    unexpected = sorted(set(raw) - allowed)
    if unexpected:
        raise PlanError(
            f"tiling plan {path!r} has unsupported fields {unexpected}")

    version = _require(raw, "plan_format_version", int, "plan")
    if version not in SUPPORTED_PLAN_FORMAT_VERSIONS:
        raise PlanError(
            f"tiling plan {path!r} has plan_format_version={version}; this build "
            f"reads {list(SUPPORTED_PLAN_FORMAT_VERSIONS)}. Re-export the plan "
            "with a matching build.")
    entries_raw = _require(raw, "entries", list, "plan")
    entries = tuple(PlanEntry.from_json(item, i) for i, item in enumerate(entries_raw))
    seen = set()
    for entry in entries:
        if entry.locator in seen:
            raise PlanError(
                f"tiling plan {path!r} has two entries for {entry.locator}; a "
                "locator must identify exactly one op")
        seen.add(entry.locator)

    plan = TilingPlan(
        model_signature=_require(raw, "model_signature", str, "plan"),
        hardware=_validate_hardware_snapshot(
            _require(raw, "hardware", dict, "plan"), "plan.hardware"),
        entries=entries,
        tiling_versions=_validate_tiling_versions(
            raw.get("tiling_versions"), "plan.tiling_versions"),
        plan_format_version=version,
    )
    check_plan_versions(plan, path)
    if expect_hardware is not None:
        check_plan_hardware(plan, expect_hardware, path)
    _LOGGER.info("loaded tiling plan %r with %d entries", path, len(entries))
    return plan


_HARDWARE_INT_FIELDS = ("ub_bytes", "l1_bytes", "l0a_bytes", "l0b_bytes",
                        "l0c_bytes", "aic_count", "aiv_count")


def profile_from_snapshot(snapshot: Mapping[str, Any]) -> Optional[HardwareProfile]:
    """Rebuild the profile a plan was exported against, or None if it carries none."""
    known = {f for f in HardwareProfile.__dataclass_fields__
             if f not in ("source", "field_sources")}
    values = {k: v for k, v in snapshot.items() if k in known}
    if not values:
        return None
    return HardwareProfile(source="plan", **values)


def _validate_hardware_snapshot(raw: Mapping[str, Any], where: str) -> Dict[str, Any]:
    """Schema-check the stored profile and confirm it matches its own fingerprint.

    Recomputing the fingerprint from the fields is what catches a hand-edited
    capacity: the value would otherwise flow into the resource estimator and
    surface much later as an arithmetic error or, worse, as a tiling that was
    validated against numbers nobody wrote.
    """
    if not raw:
        return {}
    for name in _HARDWARE_INT_FIELDS:
        value = raw.get(name)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise PlanError(
                f"{where}.{name} must be a positive integer or null, got {value!r}")
    for name in ("name", "source"):
        if name in raw and not isinstance(raw[name], str):
            raise PlanError(f"{where}.{name} must be a string, got {raw[name]!r}")
    stored = raw.get("fingerprint")
    if not isinstance(stored, str) or not stored:
        raise PlanError(
            f"{where} is missing a string 'fingerprint'; a profile snapshot without "
            "one cannot be checked against the machine replaying the plan")
    rebuilt = profile_from_snapshot(raw)
    if rebuilt is None:
        raise PlanError(
            f"{where} has a fingerprint but no capacity fields; the snapshot is "
            "incomplete")
    if rebuilt.fingerprint != stored:
        raise PlanError(
            f"{where}.fingerprint {stored!r} does not match its own fields "
            f"({rebuilt.fingerprint!r}); the snapshot was edited by hand")
    return dict(raw)


def _validate_tiling_versions(raw: Any, where: str) -> Dict[str, str]:
    """Validate and copy a plan's tiling-version mapping."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise PlanError(f"{where} must be an object mapping str -> str, got {raw!r}")
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise PlanError(
                f"{where} must map str -> str, got {key!r}={value!r}")
    return dict(raw)


def check_plan_versions(plan: "TilingPlan", path: str) -> None:
    """Compare the recorded tiling versions with this build.

    ``resource_model`` is fatal: it decides whether a committed tiling is still
    considered legal, so replaying across a change would validate the entry
    against rules it was never checked under.  ``candidate_space`` only affects
    which candidates *would have been* generated, and the committed value is
    already fixed, so a mismatch is a warning telling the caller a re-tune may
    now find something better.
    """
    recorded = plan.tiling_versions
    resource = recorded.get("resource_model")
    if resource is not None and resource != RESOURCE_MODEL_VERSION:
        raise PlanError(
            f"tiling plan {path!r} was exported under resource_model={resource!r} "
            f"but this build uses {RESOURCE_MODEL_VERSION!r}; the entries were "
            "validated against different capacity rules. Re-export the plan."
        )
    candidates = recorded.get("candidate_space")
    if candidates is not None and candidates != CANDIDATE_SPACE_VERSION:
        _LOGGER.warning(
            "tiling plan %r was exported under candidate_space=%s, this build uses "
            "%s; the committed values stay valid, but re-tuning may now find a "
            "better candidate", path, candidates, CANDIDATE_SPACE_VERSION)


def check_plan_hardware(plan: "TilingPlan", hardware, path: str) -> None:
    """Fail when a plan is replayed against a different profile.

    Design section 7's failure table lists a hardware fingerprint mismatch as an
    invalid explicit input, not a cache miss: a tiling that merely happens to fit
    a second SKU was never chosen for it.
    """
    stored = plan.hardware.get("fingerprint")
    if hardware is None or not stored:
        return
    if hardware.fingerprint != stored:
        raise PlanError(
            f"tiling plan {path!r} was exported for hardware {stored!r} but this "
            f"build runs on {hardware.fingerprint!r}. Re-tune for this device; a "
            "plan is only reproducible on the profile it was measured against."
        )


def _require(raw: Mapping[str, Any], name: str, kind: type, where: str):
    """Read one required plan field and enforce its exact value type."""
    if name not in raw:
        raise PlanError(f"{where} is missing required field {name!r}")
    value = raw[name]
    # bool is an int subclass; a plan that says tilecnt=true is malformed.
    if isinstance(value, bool) and kind is int:
        raise PlanError(f"{where} field {name!r} must be {kind.__name__}, got bool")
    if not isinstance(value, kind):
        raise PlanError(
            f"{where} field {name!r} must be {kind.__name__}, got "
            f"{type(value).__name__}")
    return value
