# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Megakernel backend for the Blade route.
#
# AscendBackend compiles the dispatch kernel. TD supplies the runtime and
# fusion bitcode, plus the AscendC objects called by native fusion wrappers.
# TA links the objects and caches the finished npubin.
#
# Lives under a distinct target backend string so that ``make_backend``'s
# single-active-backend assertion still sees exactly one candidate for plain
# "npu" compiles. Registration happens in this package's __init__; selection is
# by passing ``target=`` explicitly to ``triton.compile``.
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import fcntl
import hashlib
import os
import shlex
import tempfile
import threading
from .runtime_artifacts import device_bitcode_identity
from pathlib import Path
from typing import Any

from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.runtime.driver import driver

# NOTE: importing AscendBackend at module scope means this module exposes two
# concrete BaseBackend subclasses, which triton's _find_concrete_subclasses
# rejects. That only runs on the entry-point discovery path; registration here
# is done at runtime from __init__, which bypasses it. Switching to an entry
# point would require hiding this import inside a function.

MEGA_BACKEND = "npu-mega"
_compile_observer = ContextVar("td_megakernel_compile_observer", default=None)

# A model can capture separate prefill and decode graphs in one process.  Those
# graphs may have different op/tile metadata while emitting the same dispatch
# program.  Keep the completed Triton artifact in-process so the second graph
# does not invoke the bishengir stage again.  The key includes the generated
# source and all compile inputs; a different dispatch program or toolchain
# identity still gets its own artifact.
_DISPATCH_ARTIFACT_CACHE = {}
_DISPATCH_ARTIFACT_LOCK = threading.RLock()


def dispatch_artifact_key(source: str, target, options, libraries=()) -> str:
    """Return the identity of a compiled megakernel dispatch artifact."""
    options = dict(options)
    if "bisheng_options" in options:
        flags = shlex.split(options["bisheng_options"])
        for i, flag in enumerate(flags[:-1]):
            if flag == "-cce-link-aicore-ll-module":
                # PR360 publishes each build under a fresh path. Reuse depends
                # on selected bitcode contents, not that temporary directory.
                flags[i + 1] = hashlib.sha256(Path(flags[i + 1]).read_bytes()).hexdigest()
        options["bisheng_options"] = flags
    options_repr = repr(sorted(options.items(), key=lambda item: str(item[0])))
    library_keys = sorted({(lib.symbol, lib.mode, lib.content_hash) for lib in libraries})
    payload = "\0".join((str(target), options_repr, device_bitcode_identity(), source, repr(library_keys)))
    digest = hashlib.sha256(payload.encode("utf-8"))
    return digest.hexdigest()


class DispatchNotPreparedError(RuntimeError):
    """Inference requested a dispatch binary that startup did not prepare."""


def _canonical_triton_cache_dir() -> Path:
    """Resolve the canonical Triton cache root for cross-process compile locks."""
    try:
        from triton import knobs

        raw = getattr(getattr(knobs, "cache", None), "dir", None)
    except Exception:
        raw = None
    if not raw:
        raw = os.environ.get("TRITON_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".triton", "cache")
    return Path(os.path.realpath(os.path.expanduser(str(raw))))


@contextmanager
def cross_process_compile_lock(artifact_key: str):
    """Serialize identical cold compilations across processes sharing one cache root.

    Using an OS-managed ``flock`` scoped to ``(canonical_cache_dir, artifact_key)``
    avoids multi-rank cold compilation storms without introducing cross-rank barrier
    deadlocks or store timeouts; the kernel releases the lock automatically on
    process exit or crash.
    """
    digest = hashlib.sha256(artifact_key.encode("utf-8")).hexdigest()
    lock_dir = _canonical_triton_cache_dir() / ".td_compile_locks"
    try:
        lock_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        lock_dir = Path(tempfile.gettempdir()) / "td_compile_locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
    lock_file = lock_dir / f"{digest}.lock"
    fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def compile_dispatch(source: str, target, options, compile_fn, *, libraries=(), require_cached=False):
    """Compile once per dispatch identity and report whether it was reused.

    ``compile_fn`` is called while holding the process-local lock and a
    cache-root-scoped cross-process file lock.  This keeps concurrent graph
    captures and multi-rank cold starts from racing into duplicate bishengir
    compilations while remaining deadlock-free if ranks diverge or fail.
    The returned object is immutable for the purposes of ``ModelBuilder`` and
    is retained until process exit. With ``require_cached`` a miss raises before
    calling ``compile_fn``, even if Triton's disk cache might have contained
    the artifact.
    """
    key = dispatch_artifact_key(source, target, options, libraries)
    with _DISPATCH_ARTIFACT_LOCK:
        compiled = _DISPATCH_ARTIFACT_CACHE.get(key)
        if compiled is not None:
            return compiled, True
        if require_cached:
            raise DispatchNotPreparedError(
                f"dispatch binary was not prepared (key={key}); inference compilation is disabled. "
                "Prepare this layout/configuration before freeze_dispatch(), or route the request "
                "to a prepared layout.")
        with cross_process_compile_lock(f"dispatch:{key}"):
            compiled = compile_fn()
        _DISPATCH_ARTIFACT_CACHE[key] = compiled
        return compiled, False


def clear_dispatch_artifact_cache() -> None:
    """Clear process-local dispatch artifacts (primarily for isolated tests)."""
    with _DISPATCH_ARTIFACT_LOCK:
        _DISPATCH_ARTIFACT_CACHE.clear()


@contextmanager
def observe_compile():
    """The npubin stage runs only on a whole-kernel compilation cache miss."""
    observation = {"compiled": False}
    token = _compile_observer.set(observation)
    try:
        yield observation
    finally:
        _compile_observer.reset(token)




def inline_fusion_options(op_table, registry, entries, options):
    """Inline phases share the caller's options instead of separate export builds."""
    result = dict(options)
    for op_id, task in op_table.items():
        if task.fusion is None or op_id in entries:
            continue
        for child in task.fusion.tasks:
            for key, value in registry.get_op_mapping(child.op_type).compiler_options.items():
                if key in result and result[key] != value:
                    raise ValueError(f"inline fusion requires incompatible compiler options for {key!r}")
                result[key] = value
    return result


def compile_fusion_groups(op_table, registry, target, options):
    from .fusion_cache import compile_fusions
    if not any(task.fusion is not None for task in op_table.values()):
        return {}, (), dict(groups=0, hits=0, compiles=0, inline_groups=0, artifacts=[])
    backend = MegaKernelBackend(target)
    parsed = backend.parse_options(dict(options))
    # This also invalidates generated wrappers when the Python side of the
    # native ABI or its code generator changes. Child bitcode is in hash().
    files = (Path(__file__), Path(__file__).with_name("fusion_cache.py"),
             Path(__file__).with_name("static_fusion.py"),
             Path(__file__).parents[1] / "kernels/ascendc/device.py")
    context = (str(target), backend.hash(), parsed.hash(),
               tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in files))
    return compile_fusions(op_table, registry, context)


def fusion_device_objects(op_table, registry, entries):
    """Pin native children called by fusion bitcode, which are absent from the caller IR."""
    from triton.backends.ascend.device_object import cache_import
    from triton.language.extra.cann.extension.custom_op import _get_op_class

    symbols = {registry.get_op_mapping(child.op_type).native_fusion_symbol
               for op_id in entries for child in op_table[op_id].fusion.tasks}
    return tuple(cache_import(_get_op_class(symbol))[0] for symbol in sorted(symbols)
                 if symbol.startswith("dtile_ascendc_"))


def get_tritondist(arch: str) -> str:
    """Path to the megakernel device bitcode.

    Installed alongside ``libdevice.10.bc`` in the ascend backend's ``lib/``, so
    the directory is derived from ``get_libdevice()`` rather than recomputed --
    that path has to be correct already or ordinary compiles would fail.
    """
    from triton.backends.ascend.compiler import get_libdevice

    arch = driver.active.get_current_target().arch
    return str(Path(get_libdevice(arch)).parent)


def ensure_mega_backend_registered() -> None:
    """Register ``MEGA_BACKEND`` with Triton's backend table (idempotent).

    Shared by both the AICPU-scheduled and decentralized Ascend megakernel
    builders so both compile through ``MegaKernelBackend``.
    """
    from triton.backends import Backend, backends
    from .driver import MegaKernelDriver

    backends.setdefault(MEGA_BACKEND, Backend(MegaKernelBackend, MegaKernelDriver))


def mega_target() -> GPUTarget:
    """The current Ascend target, renamed to select :class:`MegaKernelBackend`.

    Derived from the live driver target rather than rebuilt, so arch and
    warp_size stay whatever the Ascend driver reports (it uses warp_size=0);
    only the backend string differs.
    """
    from triton.runtime.driver import driver
    ensure_mega_backend_registered()
    npu = driver.active.get_current_target()
    return GPUTarget(MEGA_BACKEND, npu.arch, npu.warp_size)


class MegaKernelBackend(AscendBackend):
    """AscendBackend that links the megakernel bitcode and publishes the ``.o``.
    """

    @staticmethod
    def supports_target(target: GPUTarget):
        # Strictly MEGA_BACKEND: accepting "npu" too would make this a second
        # candidate in make_backend() and break every ordinary compile.
        return target.backend == MEGA_BACKEND

    def __init__(self, target: GPUTarget) -> None:
        self.mega_target = target
        super().__init__(target)
        object.__setattr__(self, "target", GPUTarget("npu", target.arch, target.warp_size))
        self.binary_ext = "npubin"
        self.binary_extensions = {"npubin", "mlirbc"}

    def hash(self):
        return str(self.mega_target) + str(super().hash()) + device_bitcode_identity()

    def parse_options(self, opts) -> Any:
        opts = dict(opts)
        bitcodes = tuple(opts.pop("mega_fusion_bitcodes", ()))
        objects = opts.pop("extern_device_objects", ())
        options = super().parse_options(opts)
        if objects:
            object.__setattr__(options, "extern_device_objects", objects)
        lib_dir = get_tritondist(options.arch)

        megakernel_bitcodes = [
            "megakernel_op.mix.aic.c310.bc",
            "megakernel_op.mix.aiv.c310.bc",
            "megakernel_op.aiv.c310.bc",
            "megakernel_op.aic.c310.bc",
        ]
        # Fusion wrappers introduce references to child entries and fences.
        # Link them before the device bundle so its needed-symbol selection
        # sees those references when resolving the helper implementations.
        paths = list(bitcodes)
        paths.extend(str(Path(lib_dir) / bc) for bc in megakernel_bitcodes)
        # Paths alone do not protect an existing whole-graph cache from a
        # corrupted/replaced independently cached module.
        identity = tuple((str(path), hashlib.sha256(Path(path).read_bytes()).hexdigest()) for path in bitcodes)
        object.__setattr__(options, "td_fusion_bitcodes", identity)
        extra = shlex.join([part for path in paths for part in ("-cce-link-aicore-ll-module", str(path))])
        object.__setattr__(options, "bisheng_options", options.bisheng_options + " " + extra)
        return options

    def add_stages(self, stages, options, language):
        super().add_stages(stages, options, language)
        if "ttadapter" in stages:
            orig = stages["ttadapter"]

            def ttadapter_megakernel(src, metadata):
                result = orig(src, metadata)
                metadata["has_auto_blockify_blacklist_op"] = True
                return result

            stages["ttadapter"] = ttadapter_megakernel
        stage = stages["npubin"]

        def compile_binary(src, metadata):
            observation = _compile_observer.get()
            if observation is not None:
                observation["compiled"] = True
            return stage(src, metadata)

        stages["npubin"] = compile_binary
