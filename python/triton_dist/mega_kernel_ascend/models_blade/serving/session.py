# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L3 Session (model-agnostic; zero LLM assumptions; zero L1-A imports; zero L3->L4 callbacks)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional

from ..ir.types import Program
from ..planning.contracts import CompileRequest, ExecutionPlan
from ..planning.planner import compile_program
from ..runtime.binding import BufferBinding, Completion, RuntimeInstance
from ..runtime.executor import DeviceBackendExecutor, SymmetricShmemArena, make_torch_arena_allocator
from ..runtime.linker import (
    CompiledImage,
    CompiledImageCache,
    DispatchNotPreparedError,
    compile_launch_spec_image,
    dispatch_image_key,
    generate_backend_kernel_source,
)


def make_device_executor(
    *,
    arena_allocator: Optional[Callable[..., Any]] = None,
    launch_hook: Optional[Callable[..., Any]] = None,
    launcher_factory: Optional[Callable[[], Any]] = None,
    compile_fn: Optional[Callable[[Any, Any, dict[str, Any]], Any]] = None,
) -> DeviceBackendExecutor:
    """Create a production L1-B DeviceBackendExecutor through L3 serving (keeps L4 decoupled from L1-B)."""
    return DeviceBackendExecutor(
        arena_allocator=arena_allocator,
        launch_hook=launch_hook,
        launcher_factory=launcher_factory,
        compile_fn=compile_fn,
    )


def make_image_cache(cache_dir: Optional[str | Path] = None) -> CompiledImageCache:
    """Create an L1-B CompiledImageCache through L3 serving (keeps L4 decoupled from L1-B)."""
    return CompiledImageCache(Path(cache_dir) if cache_dir is not None else None)


def make_image_compiler(cache_dir: Optional[str | Path] = None) -> Callable[[Any, str], CompiledImage]:
    """Create the default L1-B LaunchSpec image compiler through L3 serving."""
    root = Path(cache_dir) if cache_dir is not None else None
    return lambda spec, src: compile_launch_spec_image(spec, src, cache_root=root)


@dataclass(frozen=True)
class PreparedEntry:
    """One prepared (entry, plan_key) pair held by Session."""

    entry: str
    plan: ExecutionPlan
    instance: RuntimeInstance


@dataclass(frozen=True)
class SessionRunResult:
    """Named output bindings and L1-B Completion receipt returned by Session.run()."""

    entry: str
    plan_key: str
    outputs: Mapping[str, BufferBinding]
    state_bindings: Mapping[str, BufferBinding]
    completion: Completion


class Session:
    """Online multi-program session owning plan selection, freeze, rebind, and cross-step states.

    Zero LLM assumptions: does not require positions, KV caches, or sequence lengths.
    """

    def __init__(
        self,
        *,
        executor: Optional[Callable[..., Any]] = None,
        image_cache: Optional[CompiledImageCache] = None,
        image_compiler: Optional[Callable[[Any, str], Any]] = None,
        toolchain_identity: str = "host-v1",
    ) -> None:
        self._programs: dict[str, Program] = {}
        self._prepared: dict[tuple[str, str], PreparedEntry] = {}
        self._entry_by_dims: dict[tuple[str, tuple[tuple[str, int], ...]], str] = {}
        self._executor = executor
        self._image_cache = (
            image_cache
            if image_cache is not None
            else (CompiledImageCache() if image_compiler is not None else None)
        )
        self._image_compiler = image_compiler
        self._toolchain_identity = str(toolchain_identity)
        self._frozen = False
        self._closed = False

    def register_program(self, program: Program) -> None:
        if self._frozen:
            raise RuntimeError("cannot register new programs on a frozen Session")
        if self._closed:
            raise RuntimeError("Session is closed")
        self._programs[program.entry] = program

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    @property
    def prepared_keys(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(self._prepared))

    def _resolve_slot_bindings(
        self,
        plan: ExecutionPlan,
        named_buffers: Mapping[str, tuple[int, int, Any]],
        *,
        include_weights: bool = False,
    ) -> dict[int, BufferBinding]:
        """Map named input/output/state(/weight) buffers (name -> (ptr, nbytes, owner)) to root LaunchSpec slot IDs."""
        slot_bindings: dict[int, BufferBinding] = {}
        name_to_root_vids: dict[str, list[str]] = {}

        for vid in plan.program.inputs:
            name_to_root_vids.setdefault(plan.program.values[vid].name, []).append(vid)
        for out_name, vid in plan.program.outputs.items():
            # If output is a view over a root op_out, bind the root backing storage once;
            # RuntimeInstance derives the view slot at root_ptr + root_byte_offset.
            root_vid = plan.program.root_value_id(vid)
            name_to_root_vids.setdefault(out_name, []).append(root_vid)
        for sname, sport in plan.program.states.items():
            # All versions of a StatePort alias the same caller-owned backing storage.
            name_to_root_vids.setdefault(sname, []).extend(sport.versions)
        if include_weights:
            for wname, wspec in plan.program.weights.items():
                name_to_root_vids.setdefault(wname, []).append(wspec.value_id)

        for name, (ptr, nbytes, owner) in named_buffers.items():
            if name not in name_to_root_vids:
                raise KeyError(f"unknown buffer port {name!r} for entry {plan.entry!r}")
            for vid in name_to_root_vids[name]:
                sid = plan.memory.value_to_slot_id[vid]
                existing = slot_bindings.get(sid)
                if existing is not None and (existing.data_ptr != ptr or existing.nbytes != nbytes):
                    raise ValueError(
                        f"conflicting buffer bindings for aliased slot {sid} via port {name!r}: "
                        f"existing=({existing.data_ptr:#x}, {existing.nbytes}B) vs new=({ptr:#x}, {nbytes}B)"
                    )
                slot_bindings[sid] = BufferBinding(slot_id=sid, data_ptr=ptr, nbytes=nbytes, owner=owner)
        return slot_bindings

    def _resolve_weight_bindings(
        self,
        entry: str,
        plan: ExecutionPlan,
        weight_buffers: Optional[Mapping[str, Any]],
    ) -> dict[int, BufferBinding]:
        if not plan.program.weights:
            return {}
        if weight_buffers is None:
            raise ValueError(
                f"entry {entry!r} declares {len(plan.program.weights)} weights; "
                "pass pre-derived weight_buffers to Session.prepare()"
            )
        missing_w = [w for w in plan.program.weights if w not in weight_buffers]
        if missing_w:
            raise KeyError(f"missing weight_buffers for entry {entry!r}: {missing_w[:5]}")
        return self._resolve_slot_bindings(plan, weight_buffers, include_weights=True)

    def prepare(
        self,
        entry: str,
        request: CompileRequest,
        named_buffers: Mapping[str, tuple[int, int, Any]],
        *,
        weight_buffers: Optional[Mapping[str, Any]] = None,
    ) -> PreparedEntry:
        """Compile (if not already prepared) and bind a RuntimeInstance for ``entry``."""
        if self._closed:
            raise RuntimeError("Session is closed")
        if entry not in self._programs:
            raise KeyError(f"unregistered program entry {entry!r}")
        if self._frozen:
            raise DispatchNotPreparedError(
                f"Session is frozen; cannot prepare entry={entry!r} on the hot path"
            )
        program = self._programs[entry]
        plan = compile_program(program, request)
        key = (entry, plan.plan_key)
        dim_key = (entry, tuple(sorted(request.dim_bindings.items())))
        slot_bindings = self._resolve_slot_bindings(plan, named_buffers)
        if key in self._prepared:
            existing = self._prepared[key]
            allow_weights = False
            if weight_buffers is not None and plan.program.weights:
                slot_bindings.update(self._resolve_weight_bindings(entry, plan, weight_buffers))
                allow_weights = True
            existing.instance.rebind(slot_bindings, allow_weights=allow_weights)
            self._entry_by_dims[dim_key] = plan.plan_key
            return existing
        slot_bindings.update(self._resolve_weight_bindings(entry, plan, weight_buffers))
        compiled_image = None
        require_image = self._image_cache is not None
        if self._image_cache is not None:
            src = generate_backend_kernel_source(plan.launch_spec)
            img_key = dispatch_image_key(
                plan.launch_spec, src, toolchain_identity=self._toolchain_identity
            )
            if self._image_compiler is not None:
                compiled_image, _ = self._image_cache.get_or_compile(
                    img_key,
                    lambda: self._image_compiler(plan.launch_spec, src),
                    require_cached=self._frozen,
                )
        instance = RuntimeInstance(
            plan.launch_spec,
            slot_bindings,
            executor=self._executor,
            compiled_image=compiled_image,
            require_prepared_image=require_image,
        )
        # Precompile native device binary and establish stable native Session identity
        # ahead of freeze() for BOTH AICPU and decentralized backends.
        instance.prepare_native()
        prepared = PreparedEntry(entry=entry, plan=plan, instance=instance)
        self._prepared[key] = prepared
        self._entry_by_dims[dim_key] = plan.plan_key
        return prepared

    def freeze(self) -> None:
        """Freeze session and all prepared instances: hot-path misses fail instead of compiling."""
        if self._closed:
            raise RuntimeError("Session is closed")
        for prepared in self._prepared.values():
            prepared.instance.freeze()
        self._frozen = True

    def run(
        self,
        entry: str,
        *,
        dim_bindings: Mapping[str, int] = (),
        named_buffers: Mapping[str, tuple[int, int, Any]] = (),
        stream_id: int = 0,
    ) -> SessionRunResult:
        """Execute a prepared entry, safely rebinding changed external addresses within the same domain."""
        if self._closed:
            raise RuntimeError("Session is closed")
        dim_key = (entry, tuple(sorted(dict(dim_bindings).items())))
        if dim_key not in self._entry_by_dims:
            raise DispatchNotPreparedError(
                f"no prepared plan for entry={entry!r}, dim_bindings={dict(dim_bindings)}; "
                "call prepare() before freeze()/run()"
            )
        plan_key = self._entry_by_dims[dim_key]
        prepared = self._prepared[(entry, plan_key)]
        if named_buffers:
            updates = self._resolve_slot_bindings(prepared.plan, named_buffers)
            prepared.instance.rebind(updates)
        completion = prepared.instance.submit(stream_id=stream_id)

        out_map = {
            out_name: prepared.instance.bindings[prepared.plan.memory.value_to_slot_id[vid]]
            for out_name, vid in prepared.plan.program.outputs.items()
        }
        state_map = {
            sname: prepared.instance.bindings[prepared.plan.memory.value_to_slot_id[sport.final_value_id]]
            for sname, sport in prepared.plan.program.states.items()
        }
        return SessionRunResult(
            entry=entry,
            plan_key=plan_key,
            outputs=MappingProxyType(out_map),
            state_bindings=MappingProxyType(state_map),
            completion=completion,
        )

    def get_prepared_entry(
        self,
        entry: str,
        *,
        dim_bindings: Mapping[str, int] = (),
    ) -> Optional[PreparedEntry]:
        """Return the stable PreparedEntry for ``entry`` (never depends on last executor submission)."""
        dim_key = (entry, tuple(sorted(dict(dim_bindings).items())))
        plan_key = self._entry_by_dims.get(dim_key)
        if plan_key is None:
            return None
        return self._prepared.get((entry, plan_key))

    def evict_entries(self, entry_names: Any) -> int:
        """Close and evict explicitly named prepared entries (zero L3->L4 predicate callback)."""
        if self._closed:
            return 0
        target_names = frozenset(entry_names)
        if not target_names:
            return 0
        removed = 0
        for key in list(self._prepared):
            entry, _plan_key = key
            if entry in target_names:
                self._prepared.pop(key).instance.close()
                removed += 1
        for dim_key in list(self._entry_by_dims):
            entry, _dims = dim_key
            if entry in target_names:
                self._entry_by_dims.pop(dim_key, None)
        for entry in list(self._programs):
            if entry in target_names:
                self._programs.pop(entry, None)
        if removed:
            self._frozen = False
        return removed

    def close(self) -> None:
        if self._closed:
            return
        for prepared in self._prepared.values():
            prepared.instance.close()
        self._prepared.clear()
        self._entry_by_dims.clear()
        self._closed = True
