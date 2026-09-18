"""Generic, deterministic tiling selection orchestration."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Iterable, Literal, Mapping, Optional, Protocol, Sequence, Tuple

from .hardware import HardwareProfile, default_intended_block_dim, fits_hardware
from .types import (
    OpTilingSpec,
    ResolvedTiling,
    TilingContract,
    TilingProblem,
    TilingRequest,
    TilingSelection,
    describe_config,
    ignored_config_fields,
    resolve_selection as _resolve_selection,
    resolve_tiling,
)

_LOGGER = logging.getLogger(__name__)


def _readonly_mapping(values: Optional[Mapping]) -> Mapping:
    """Own and freeze mapping-valued diagnostic state."""
    return MappingProxyType(dict(values or {}))


@dataclass(frozen=True)
class TilingOptions:
    """Controls for candidate generation and tiling selection.

    autotune=True is reserved for measured selection; prune=True only ranks
    candidates with the analytical model.
    """

    autotune: Optional[bool] = None
    prune: Optional[bool] = None
    configs: Optional[Sequence] = None
    ignore_config_keys: Sequence[str] = ()
    max_candidates: int = 8
    fallback: Literal["builtin", "error"] = "builtin"

    def __post_init__(self):
        """Freeze option sequences and reject contradictory selection modes."""
        if self.configs is not None:
            object.__setattr__(self, "configs", tuple(self.configs))
        object.__setattr__(
            self, "ignore_config_keys", tuple(self.ignore_config_keys))
        if self.autotune is not None and self.prune is not None:
            raise ValueError(
                f"autotune={self.autotune!r} and prune={self.prune!r} ask for "
                "different things: prune= orders candidates by the cost model, "
                "autotune=False takes a recorded value without measuring. Pass one."
            )
        if self.autotune:
            raise NotImplementedError(
                "autotune=True means measure the candidates and keep the fastest, "
                "and the measurement layer is not built yet. Use prune=True for "
                "cost-model ordering with origin='provisional', or autotune=False "
                "to take the op's recorded config without measuring."
            )
        if self.fallback not in ("builtin", "error"):
            raise ValueError(f"unsupported tiling fallback: {self.fallback!r}")
        if self.max_candidates <= 0:
            raise ValueError("max_candidates must be positive")

    def selection_path(self) -> str:
        """Return the active selection path."""
        if self.prune:
            return "provisional"
        if self.autotune is not None:
            return "default_config"
        return "builtin"

    def explores_candidates(self) -> bool:
        """Return whether this option set evaluates an explicit candidate list."""
        return self.selection_path() in ("provisional", "default_config")


@dataclass(frozen=True)
class TilingDecision:
    """Resolved tiling plus selection diagnostics for one op."""

    resolved: ResolvedTiling
    origin: str
    rationale: str
    rejected_reasons: Mapping[str, str]
    candidate_count: int
    hardware_key: str
    hardware_source: Optional[str] = None
    fallback_reason: Optional[str] = None
    ignored_config_fields: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Own and freeze diagnostic mappings and field sequences."""
        object.__setattr__(
            self, "rejected_reasons", _readonly_mapping(self.rejected_reasons))
        object.__setattr__(
            self, "ignored_config_fields", tuple(self.ignored_config_fields))


@dataclass(frozen=True)
class SelectionRecord:
    """A structured selection returned by plan and future frozen/cache sources."""

    selection: TilingSelection
    origin: str
    validation_key: Mapping[str, object]

    def __post_init__(self) -> None:
        """Own and freeze source validation metadata."""
        object.__setattr__(
            self, "validation_key", _readonly_mapping(self.validation_key))


class SelectionSource(Protocol):
    """Lookup boundary shared by plan and future frozen/cache sources."""

    def lookup(self, locator, problem, spec) -> Optional[SelectionRecord]:
        """Return a reusable selection for one op locator when available."""
        ...


@dataclass(frozen=True)
class SelectionSourceChain:
    """Query ordered selection sources and return the first matching record."""

    sources: Sequence[SelectionSource]

    def __post_init__(self) -> None:
        """Freeze source priority so lookup order cannot change mid-build."""
        object.__setattr__(self, "sources", tuple(self.sources))

    def lookup(self, locator, problem, spec) -> Optional[SelectionRecord]:
        """Return the first source match while preserving strict source errors."""
        for source in self.sources:
            record = source.lookup(locator, problem, spec)
            if record is not None:
                return record
        return None


def candidate_key(candidate) -> str:
    """Canonical candidate identity for deduplication and diagnostics."""
    if isinstance(candidate, TilingSelection):
        fields = {
            **dict(candidate.inner_block),
            **dict(candidate.tile_geometry),
        }
    else:
        fields = candidate.all_fields()
    if not fields:
        return "<spec default>"
    return ";".join(
        f"{name}={value}" for name, value in sorted(fields.items()))


def generate_candidates(
    spec: OpTilingSpec,
    fixed: TilingRequest,
    limit: int,
    problem: TilingProblem,
) -> Iterable[TilingSelection]:
    """Compose plugin outputs into complete, deduplicated selections."""
    if limit <= 0:
        return ()
    result = []
    seen = set()
    for inner_block in spec.generate_inner_blocks(problem, fixed):
        for geometry in spec.generate_tile_geometries(
            problem, inner_block, fixed
        ):
            candidate = TilingSelection(inner_block, geometry)
            key = candidate_key(candidate)
            if key in seen:
                continue
            seen.add(key)
            result.append(candidate)
            if len(result) >= limit:
                return tuple(result)
    return tuple(result)


def normalize_configs(
    configs: Sequence,
    contract: TilingContract,
    *,
    ignore: Sequence[str] = (),
    limit: int,
) -> tuple[list[tuple[TilingRequest, str]], tuple[str, ...]]:
    """Convert caller configs into ordered, deduplicated requests."""
    configs = list(configs)
    if not configs:
        raise ValueError(
            "configs= is empty; pass at least one triton.Config, "
            "TilingRequest or dict, or omit configs= to use plugin candidates")
    result: list[tuple[TilingRequest, str]] = []
    seen: set[str] = set()
    dropped: set[str] = set()
    duplicates = 0
    for config in configs:
        request = TilingRequest.from_triton_config(
            config, contract, ignore=ignore)
        dropped.update(ignored_config_fields(config))
        key = candidate_key(request)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        result.append((request, describe_config(config)))
    if duplicates:
        _LOGGER.info(
            "dropped %d config(s) that normalise to an existing candidate",
            duplicates,
        )
    if len(result) > limit:
        _LOGGER.info(
            "evaluating the first %d of %d configs (max_candidates)",
            limit, len(result),
        )
    return result[:limit], tuple(sorted(dropped))


def estimate_resources(
    spec: OpTilingSpec,
    problem: TilingProblem,
    selection: TilingSelection,
):
    """Delegate resident-resource estimation to the selected plugin."""
    return spec.estimate_resources(problem, selection.inner_block)


UTILIZATION_BUCKETS = 16
CANDIDATE_SPACE_VERSION = "v4-geometry-only"
RESOURCE_MODEL_VERSION = "v5-inner-block-only"


def candidate_score(
    spec: OpTilingSpec,
    problem: TilingProblem,
    selection: TilingSelection,
    runtime,
    estimate,
) -> tuple:
    """Order candidates deterministically using plugin-provided work facts."""
    parallelism = (
        estimate.aiv_parallelism_limit
        if estimate.engine == "aiv"
        else estimate.aic_parallelism_limit
    )
    active = max(min(
        problem.intended_block_dim,
        parallelism or problem.intended_block_dim,
    ), 1)
    waves = max((runtime.tilecnt + active - 1) // active, 1)
    utilization = Fraction(runtime.tilecnt, waves * active)
    utilization_bucket = int(utilization * UTILIZATION_BUCKETS)
    work = spec.estimate_work(problem, selection, runtime)
    # FIXME: add an explicit tilecnt * dispatch_cost term once dispatch timing
    # is measured; utilization is only a proxy for that overhead today.
    return (
        -utilization_bucket,
        -int(work.tile_volume),
        int(work.padding),
        candidate_key(selection),
    )


def resolve_request(
    spec: OpTilingSpec,
    problem: TilingProblem,
    request: TilingRequest,
) -> ResolvedTiling:
    """Resolve through the one selection-to-runtime path."""
    return resolve_tiling(spec, problem, request)


def resolve_selection(
    spec: OpTilingSpec,
    problem: TilingProblem,
    selection: TilingSelection,
) -> ResolvedTiling:
    """Resolve a complete candidate through the shared runtime derivation path."""
    return _resolve_selection(spec, problem, selection)


__all__ = [
    "CANDIDATE_SPACE_VERSION",
    "RESOURCE_MODEL_VERSION",
    "HardwareProfile",
    "SelectionRecord",
    "SelectionSource",
    "SelectionSourceChain",
    "TilingDecision",
    "TilingOptions",
    "candidate_key",
    "candidate_score",
    "default_intended_block_dim",
    "estimate_resources",
    "fits_hardware",
    "generate_candidates",
    "normalize_configs",
    "resolve_request",
    "resolve_selection",
]
