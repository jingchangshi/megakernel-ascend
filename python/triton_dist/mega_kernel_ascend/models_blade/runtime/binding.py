# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L1-B runtime binding, root-view derivation, async completion ownership, and quarantine lifecycle."""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional

from ..scheduling.contracts import LaunchSpec
from ..target.spec import MemoryPool
from .linker import DispatchNotPreparedError
from .native_backend import AsyncCompletionHandle


# Process-wide quarantine retainer: ensures owners from uncertain/unconfirmed device
# executions outlive even Session.close() and RuntimeInstance garbage collection.
_QUARANTINE_LOCK = threading.Lock()
_PROCESS_QUARANTINED_OWNERS: list[Any] = []


def quarantined_owner_count() -> int:
    """Return total owner objects currently pinned in the process-wide quarantine registry."""
    with _QUARANTINE_LOCK:
        return len(_PROCESS_QUARANTINED_OWNERS)


class DeviceUnavailableError(RuntimeError):
    """Raised when device submission is requested without an active device executor (e.g. CPU host)."""


class QuarantinedInstanceError(RuntimeError):
    """Raised when an instance experienced uncertain device completion and retained owners."""


@dataclass(frozen=True)
class BufferBinding:
    """Real device/storage binding for one LaunchSpec slot."""

    slot_id: int
    data_ptr: int
    nbytes: int
    owner: Any = None

    def __post_init__(self) -> None:
        if type(self.slot_id) is not int or self.slot_id < 0:
            raise ValueError(f"slot_id must be non-negative int, got {self.slot_id!r}")
        if type(self.data_ptr) is not int or self.data_ptr < 0:
            raise ValueError(f"data_ptr must be non-negative int, got {self.data_ptr!r}")
        if type(self.nbytes) is not int or self.nbytes < 0:
            raise ValueError(f"nbytes must be non-negative int, got {self.nbytes!r}")
        if self.nbytes > 0 and self.data_ptr == 0:
            raise ValueError(f"non-empty slot {self.slot_id} cannot bind null pointer 0")


@dataclass(frozen=True)
class Completion:
    """Immutable submission receipt with explicit completion / wait protocol."""

    generation: int
    stream_id: int
    backend: str
    submitted_tasks: int
    image_identity: str
    profile_record: Optional[Mapping[str, Any]] = None
    _handle: Optional[AsyncCompletionHandle] = field(default=None, repr=False, compare=False)
    _retained_owners: tuple[Any, ...] = field(default=(), repr=False, compare=False)

    @property
    def is_complete(self) -> bool:
        return True if self._handle is None else self._handle.is_complete

    def mark_complete(self) -> None:
        if self._handle is not None:
            self._handle.mark_complete()

    def wait(self, timeout: Optional[float] = None) -> bool:
        if self._handle is None:
            return True
        return self._handle.wait(timeout=timeout)


class RuntimeInstance:
    """Bound L1-B execution instance owning live per-slot bindings, view derivation, and async owners.

    L1-B never imports L2 ExecutionPlan or L1-A operators: it consumes only a frozen LaunchSpec.
    """

    def __init__(
        self,
        launch_spec: LaunchSpec,
        bindings: Mapping[int, BufferBinding],
        *,
        executor: Optional[Callable[..., Any]] = None,
        compiled_image: Any = None,
        require_prepared_image: bool = False,
    ) -> None:
        self._launch_spec = launch_spec
        self._executor = executor
        self._compiled_image = compiled_image
        self._require_prepared_image = bool(require_prepared_image)
        self._rebind_set = frozenset(launch_spec.rebind_slots)
        self._weight_set = frozenset(launch_spec.weight_slots)
        self._derived_views_by_root: dict[int, list[tuple[int, int, int]]] = {}
        for view_sid, (root_sid, rel_off) in launch_spec.slot_roots.items():
            _, _, view_bytes = launch_spec.slot_offsets[view_sid]
            self._derived_views_by_root.setdefault(root_sid, []).append((view_sid, rel_off, view_bytes))
        self._alias_group_of: dict[int, int] = {}
        for gid, grp in enumerate(launch_spec.alias_groups):
            for sid in grp:
                self._alias_group_of[sid] = gid
        self._bindings: dict[int, BufferBinding] = {}
        self._slot_owners: dict[int, Any] = {}
        self._in_flight_owners: dict[int, tuple[Any, ...]] = {}
        self._in_flight_handles: dict[int, AsyncCompletionHandle] = {}
        self._next_submit_id = 0
        self._execution_count = 0
        self._last_profile_record: Optional[Mapping[str, Any]] = None
        self._quarantined_owners: list[Any] = []
        self._generation = 0
        self._frozen = False
        self._closed = False
        self._quarantined = False

        self._apply_bindings(bindings, initial=True, allow_weights=True)

    @property
    def launch_spec(self) -> LaunchSpec:
        return self._launch_spec

    @property
    def compiled_image(self) -> Any:
        return self._compiled_image

    @property
    def image_identity(self) -> str:
        if self._compiled_image is not None:
            return str(self._compiled_image.image_identity)
        return str(self._launch_spec.image_identity)

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def is_quarantined(self) -> bool:
        return self._quarantined

    def _reap_completed_submissions(self) -> None:
        """Poll tracked async handles and immediately reclaim finished owners even if caller dropped Completion."""
        for sid, handle in list(self._in_flight_handles.items()):
            if handle.is_complete:
                self._in_flight_handles.pop(sid, None)
                self._in_flight_owners.pop(sid, None)

    @property
    def in_flight_generations(self) -> tuple[int, ...]:
        self._reap_completed_submissions()
        return tuple(sorted(self._in_flight_owners))

    @property
    def retained_owners(self) -> tuple[Any, ...]:
        if self._quarantined:
            return tuple(self._quarantined_owners)
        self._reap_completed_submissions()
        owners: list[Any] = list(self._slot_owners.values())
        for gen_owners in self._in_flight_owners.values():
            owners.extend(gen_owners)
        return tuple(owners)

    @property
    def bindings(self) -> Mapping[int, BufferBinding]:
        return MappingProxyType(self._bindings)

    def _same_state_alias_group(self, sid_a: int, sid_b: int) -> bool:
        ga = self._alias_group_of.get(sid_a)
        return ga is not None and ga == self._alias_group_of.get(sid_b)

    def _validate_external_aliases(self, candidate: Mapping[int, BufferBinding]) -> None:
        """Reject address overlap between distinct root EXTERNAL slots except declared StatePort groups."""
        ext_ranges: list[tuple[int, int, int]] = []
        for sid, binding in sorted(candidate.items()):
            # View slots derive directly from their root slot and legitimately live inside it.
            if sid in self._launch_spec.slot_roots:
                continue
            pool, _, _ = self._launch_spec.slot_offsets[sid]
            if pool is MemoryPool.EXTERNAL and binding.nbytes > 0:
                start = binding.data_ptr
                end = start + binding.nbytes
                for prev_sid, prev_start, prev_end in ext_ranges:
                    if start < prev_end and prev_start < end:
                        same_exact = start == prev_start and end == prev_end
                        if same_exact and self._same_state_alias_group(prev_sid, sid):
                            continue
                        raise ValueError(
                            f"illegal external address overlap between slot {prev_sid} [{prev_start:#x}, {prev_end:#x}) "
                            f"and slot {sid} [{start:#x}, {end:#x})"
                        )
                ext_ranges.append((sid, start, end))

    def _derive_view_bindings(self, merged: dict[int, BufferBinding]) -> None:
        """Project every root slot binding to all dependent view slots with exact accumulated byte offsets."""
        for root_sid, views in self._derived_views_by_root.items():
            root_b = merged.get(root_sid)
            if root_b is None:
                continue
            for view_sid, rel_off, view_bytes in views:
                if rel_off + view_bytes > root_b.nbytes:
                    raise ValueError(
                        f"derived view slot {view_sid} [{rel_off}, {rel_off + view_bytes}) "
                        f"exceeds root slot {root_sid} size {root_b.nbytes}"
                    )
                merged[view_sid] = BufferBinding(
                    slot_id=view_sid,
                    data_ptr=root_b.data_ptr + rel_off,
                    nbytes=view_bytes,
                    owner=root_b.owner,
                )

    def _apply_bindings(
        self,
        updates: Mapping[int, BufferBinding],
        *,
        initial: bool,
        allow_weights: bool = False,
    ) -> None:
        merged = dict(self._bindings)
        allowed_rebind = self._rebind_set | (self._weight_set if allow_weights else frozenset())
        for sid, binding in updates.items():
            if sid != binding.slot_id:
                raise ValueError(f"binding key {sid} != BufferBinding.slot_id {binding.slot_id}")
            if sid not in self._launch_spec.slot_offsets:
                raise KeyError(f"slot {sid} does not exist in LaunchSpec")
            if sid in self._launch_spec.slot_roots:
                raise ValueError(
                    f"slot {sid} is a derived view of root slot {self._launch_spec.slot_roots[sid][0]}; "
                    "bind the root slot instead"
                )
            if not initial and sid not in allowed_rebind:
                raise ValueError(f"slot {sid} is not declared rebindable in LaunchSpec.rebind_slots")
            _, _, expected_bytes = self._launch_spec.slot_offsets[sid]
            if binding.nbytes != expected_bytes:
                raise ValueError(
                    f"slot {sid} byte size mismatch: bound {binding.nbytes} != planned {expected_bytes}"
                )
            merged[sid] = binding

        if initial:
            missing = [sid for sid in self._rebind_set if sid not in merged]
            if missing:
                raise ValueError(f"initial bind missing required external/state slots: {missing}")

        self._derive_view_bindings(merged)
        self._validate_external_aliases(merged)
        self._bindings = merged
        # Replace owners per root slot so repeated rebind() never leaks prior tensors.
        for sid, binding in updates.items():
            if binding.owner is not None:
                self._slot_owners[sid] = binding.owner
            else:
                self._slot_owners.pop(sid, None)
        self._generation += 1

    def rebind(self, updates: Mapping[int, BufferBinding], *, allow_weights: bool = False) -> int:
        """Safely update declared rebindable slots without recompiling."""
        if self._quarantined:
            raise QuarantinedInstanceError("instance is quarantined; restart required")
        if self._closed:
            raise RuntimeError("instance is closed")
        if allow_weights and self._frozen:
            raise RuntimeError("cannot rebind weights on a frozen RuntimeInstance")
        self._reap_completed_submissions()
        self._apply_bindings(updates, initial=False, allow_weights=allow_weights)
        return self._generation

    def prepare_native(self, *, stream_id: int = 0) -> Optional[dict[str, Any]]:
        """Precompile device binary and seed stable native Session identity ahead of freeze()."""
        if self._executor is None or not hasattr(self._executor, "prepare_instance"):
            return None
        rep = self._executor.prepare_instance(
            id(self),
            self._launch_spec,
            self.bindings,
            self._compiled_image,
            generation=self._generation,
            stream_id=int(stream_id),
        )
        if isinstance(rep, Mapping):
            self._last_profile_record = dict(rep)
        return rep

    def freeze(self) -> None:
        """Freeze this instance for hot-path replay (rebind still allowed on declared rebind_slots)."""
        if self._quarantined:
            raise QuarantinedInstanceError("instance is quarantined")
        if self._closed:
            raise RuntimeError("instance is closed")
        self._frozen = True

    @property
    def execution_count(self) -> int:
        return self._execution_count

    @property
    def profile_labels(self) -> tuple[Mapping[str, Any], ...]:
        return self._launch_spec.op_profile_labels

    @property
    def last_profile_metadata(self) -> Optional[Mapping[str, Any]]:
        if self._last_profile_record is None:
            return None
        meta = self._last_profile_record.get("profile_metadata")
        return meta if isinstance(meta, Mapping) else None

    @property
    def output_owners(self) -> Mapping[str, Any]:
        return MappingProxyType({
            name: self._bindings[sid].owner
            for name, sid in self._launch_spec.output_slots.items()
            if sid in self._bindings and self._bindings[sid].owner is not None
        })

    def runtime_report(self) -> dict[str, Any]:
        """Stable per-entry runtime lifecycle report consumed by Golden & observers."""
        all_entries = (
            self._launch_spec.schedule.aicpu_tasks
            if self._launch_spec.backend == "aicpu"
            else tuple(e for q in self._launch_spec.schedule.worker_queues.values() for e in q)
        )
        op_len = len({e.op_id for e in all_entries})
        meta = self._launch_spec.schedule.control_metadata
        if self._launch_spec.backend == "aicpu":
            block_dim = int(meta.get("num_core_groups", 0))
        else:
            lm = str(meta.get("launch_mode", "mix"))
            block_dim = int(meta.get("num_core_groups", 0) if lm == "mix" else meta.get("num_workers", 0))
        rec = self._last_profile_record or {}
        return {
            "graph_id": self.image_identity,
            "image_identity": self.image_identity,
            "backend": self._launch_spec.backend,
            "device_id": int(rec.get("device_id", 0)),
            "op_len": op_len,
            "block_dim": block_dim,
            "generation": self._generation,
            "execution_count": self._execution_count,
            "frozen": self._frozen,
            "device_graphs": 1,
            "aic_context": rec.get("aic_context"),
            "aic_stream": rec.get("aic_stream"),
            "host_staging": rec.get("host_staging"),
            "context_uploads": self._generation,
            "callback_uploads": 1 if self._compiled_image is not None else 0,
        }

    def compilation_report(self) -> dict[str, Any]:
        if self._compiled_image is not None and hasattr(self._compiled_image, "compilation_report"):
            return self._compiled_image.compilation_report()
        return {
            "image_identity": self.image_identity,
            "backend": self._launch_spec.backend,
            "executable": callable(self._compiled_image),
        }

    def _pin_quarantine(self, owners: list[Any]) -> None:
        self._quarantined = True
        self._quarantined_owners = list(owners)
        with _QUARANTINE_LOCK:
            _PROCESS_QUARANTINED_OWNERS.extend(owners)

    def submit(self, *, stream_id: int = 0) -> Completion:
        """Submit the bound LaunchSpec onto ``stream_id`` via the bound executor."""
        if self._quarantined:
            raise QuarantinedInstanceError("instance is quarantined; storage owners retained")
        if self._closed:
            raise RuntimeError("instance is closed")
        if self._require_prepared_image and self._compiled_image is None:
            raise DispatchNotPreparedError(
                f"compiled dispatch image for {self._launch_spec.image_identity!r} is not prepared"
            )
        if self._executor is None:
            raise DeviceUnavailableError(
                f"no device executor bound for backend={self._launch_spec.backend!r} "
                f"(image={self._launch_spec.image_identity}); cannot run on CPU-only host"
            )
        self._reap_completed_submissions()
        gen = self._generation
        submit_id = self._next_submit_id
        self._next_submit_id += 1
        snapshot_owners = tuple(self._slot_owners.values())
        try:
            if hasattr(self._executor, "submit_instance"):
                res = self._executor.submit_instance(
                    id(self),
                    self._launch_spec,
                    self.bindings,
                    int(stream_id),
                    self._compiled_image,
                    generation=gen,
                    frozen=self._frozen,
                )
            else:
                res = self._executor(self._launch_spec, self.bindings, int(stream_id), self._compiled_image)
        except Exception:
            all_owners = list(snapshot_owners)
            for s_own in self._in_flight_owners.values():
                all_owners.extend(s_own)
            self._pin_quarantine(all_owners)
            raise

        handle: Optional[AsyncCompletionHandle] = None
        profile_record: Optional[Mapping[str, Any]] = None
        extra_owners: tuple[Any, ...] = ()
        if isinstance(res, Completion):
            handle = res._handle
            profile_record = res.profile_record
            extra_owners = res._retained_owners
        elif isinstance(res, AsyncCompletionHandle):
            handle = res
        elif isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], AsyncCompletionHandle):
            handle, profile_record = res
        elif isinstance(res, Mapping):
            profile_record = res

        self._execution_count += 1
        if profile_record is not None:
            self._last_profile_record = profile_record
        retained = snapshot_owners + extra_owners
        if handle is not None and not handle.is_complete:
            # Key by unique per-submission submit_id (never generation) so concurrent
            # multi-stream async launches cannot release each other's backing owners.
            self._in_flight_owners[submit_id] = retained
            self._in_flight_handles[submit_id] = handle

            def _release(sid: int = submit_id) -> None:
                self._in_flight_owners.pop(sid, None)
                self._in_flight_handles.pop(sid, None)

            handle.on_complete(_release)

        return Completion(
            generation=gen,
            stream_id=int(stream_id),
            backend=self._launch_spec.backend,
            submitted_tasks=len(self._launch_spec.schedule.ordered_task_ids),
            image_identity=self._launch_spec.image_identity,
            profile_record=profile_record,
            _handle=handle,
            _retained_owners=retained if (handle is not None and not handle.is_complete) else (),
        )

    def close(self) -> None:
        """Release per-slot owners unless quarantined or unconfirmed async work is still in flight."""
        if self._quarantined:
            self._closed = True
            return
        self._reap_completed_submissions()
        if self._in_flight_owners:
            # Unconfirmed async work still holds storage -> promote owners to process-wide quarantine!
            pinned: list[Any] = []
            for g_own in self._in_flight_owners.values():
                pinned.extend(g_own)
            self._pin_quarantine(pinned)
            self._in_flight_owners.clear()
            self._in_flight_handles.clear()
            self._slot_owners.clear()
            self._bindings.clear()
            self._closed = True
            return
        self._in_flight_handles.clear()
        self._slot_owners.clear()
        self._bindings.clear()
        if hasattr(self._executor, "close_instance"):
            self._executor.close_instance(id(self))
        self._closed = True
