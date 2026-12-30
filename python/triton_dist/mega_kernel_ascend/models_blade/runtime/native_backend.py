# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L1-B native Ascend backend registration, C++ driver loader, and async event handle.

Owns the clean target ``npu-mega`` Triton backend registration and ``driver.cpp``
extension loading directly inside L1-B (zero imports from legacy ``models_blade.compiler``,
``models_blade.driver``, ``models_blade.memory``, or ``core.*``; zero NPU probes on import).
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import shlex
import subprocess
import sysconfig
import tempfile
import threading
from typing import Any, Callable, NamedTuple, Optional

MEGA_BACKEND = "npu-mega-target"

_MODELS_BLADE_DIR = Path(__file__).resolve().parents[1]
_DRIVER_CPP_PATH = _MODELS_BLADE_DIR / "driver.cpp"
_LOCAL_INCLUDE_DIR = _MODELS_BLADE_DIR / "include"

_DRIVER_MOD_LOCK = threading.RLock()
_DRIVER_MOD_CACHE: dict[tuple[str, bool, bool], Any] = {}


class AsyncCompletionHandle:
    """Explicit completion fence backed by an event or device stream query/sync pair."""

    def __init__(
        self,
        *,
        query_fn: Optional[Callable[[], bool]] = None,
        sync_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        self._event = threading.Event()
        self._callbacks: list[Callable[[], None]] = []
        self._lock = threading.Lock()
        self._query_fn = query_fn
        self._sync_fn = sync_fn

    @property
    def is_complete(self) -> bool:
        if self._event.is_set():
            return True
        if self._query_fn is not None and bool(self._query_fn()):
            self.mark_complete()
            return True
        return False

    def on_complete(self, cb: Callable[[], None]) -> None:
        run_now = False
        with self._lock:
            if self._event.is_set():
                run_now = True
            else:
                self._callbacks.append(cb)
        if run_now:
            cb()

    def mark_complete(self) -> None:
        with self._lock:
            if self._event.is_set():
                return
            self._event.set()
            cbs = list(self._callbacks)
            self._callbacks.clear()
        for cb in cbs:
            cb()

    def wait(self, timeout: Optional[float] = None) -> bool:
        if self._event.is_set():
            return True
        if self._sync_fn is not None:
            self._sync_fn()
            self.mark_complete()
            return True
        return self._event.wait(timeout=timeout)


class CallbackArtifact(NamedTuple):
    """Resolved AICPU callback library metadata matching driver.cpp Session::build ABI."""

    path: str
    identity: str
    context: int

    def __fspath__(self) -> str:
        return self.path


def driver_include_paths(directory: Optional[Path] = None) -> tuple[Path, ...]:
    """Return include roots containing TritonDistributed/{OpGraph,TileGraph,WireEndian}.h."""
    base = (_MODELS_BLADE_DIR if directory is None else Path(directory)).resolve()
    local = base / "include"
    required = ("OpGraph.h", "TileGraph.h", "WireEndian.h")
    if (local / "TritonDistributed").exists():
        if all((local / "TritonDistributed" / name).is_file() for name in required):
            return (local,)
        raise RuntimeError("megakernel wire headers are incomplete under installed package include/")
    source = base.parents[3] / "include" if len(base.parents) > 3 else local
    if all((source / "TritonDistributed" / name).is_file() for name in required):
        return (local, source)
    raise RuntimeError("megakernel wire headers (OpGraph.h, TileGraph.h, WireEndian.h) not found")


def resolve_callback_artifact(path: Optional[str | os.PathLike[str]] = None) -> CallbackArtifact:
    """Resolve callback .so path, SHA-256 identity, and driver.cpp context kind (0/1/2)."""
    previous = path if isinstance(path, CallbackArtifact) else None
    candidate = Path(os.fspath(path) if path is not None else "libdefault_callback.so")
    if (
        not candidate.is_absolute()
        and len(candidate.parts) == 1
        and candidate.name in ("libdefault_callback.so", "libprint_callback.so", "libskip_inactive_callback.so")
    ):
        candidate = Path(os.environ.get("MEGA_KERNEL_HOME", ".")) / candidate
    candidate = candidate.parent.resolve(strict=True) / candidate.name
    context = {"libdefault_callback.so": 0, "libskip_inactive_callback.so": 2}.get(candidate.name, 1)
    resolved = candidate.resolve(strict=True)
    identity = f"{resolved}:{hashlib.sha256(resolved.read_bytes()).hexdigest()}"
    result = CallbackArtifact(str(candidate), identity, context)
    if previous is not None and result != previous:
        raise RuntimeError("callback artifact changed; rebuild the prepared session")
    return result


def pre_dispatch_enabled() -> bool:
    return os.getenv("ENABLE_PRE_DISPATCH", "").lower() in ("1", "on", "true")


def aicore_profile_enabled() -> bool:
    return os.getenv("ENABLE_PROFILE_AICORE", "").lower() in ("1", "on", "true")


def aligned_profile_enabled() -> bool:
    return aicore_profile_enabled() and os.getenv("ENABLE_ALIGNED_PROFILE", "").lower() in ("1", "on", "true")


def _get_ascend_home() -> str:
    asc = os.getenv("ASCEND_HOME_PATH", "")
    if not asc:
        raise EnvironmentError("ASCEND_HOME_PATH is not set; source <ascend-toolkit>/set_env.sh first")
    return asc


def _build_driver_ext_bytes(defines: tuple[str, ...]) -> bytes:
    """Compile models_blade/driver.cpp as a pybind11 C++17 extension (safe on pure-CPU host)."""
    import pybind11

    cxx = os.environ.get("CXX", "g++")
    asc = _get_ascend_home()
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    scheme = (
        sysconfig.get_default_scheme()
        if hasattr(sysconfig, "get_default_scheme")
        else sysconfig._get_default_scheme()
    )
    if scheme == "posix_local":
        scheme = "posix_prefix"
    py_inc = sysconfig.get_paths(scheme=scheme)["include"]

    cc_cmd = [cxx, str(_DRIVER_CPP_PATH), "-O2", "-w", f"-I{py_inc}"]
    cc_cmd.extend(f"-I{p}" for p in driver_include_paths())
    for d in defines:
        cc_cmd.append(f"-D{d}")
    rt_path = os.path.join(asc, "include", "experiment", "runtime", "runtime", "rt.h")
    if not os.path.exists(rt_path):
        cc_cmd.extend([
            f"-I{os.path.join(asc, 'pkg_inc')}",
            f"-I{os.path.join(asc, 'pkg_inc', 'profiling')}",
        ])
    cc_cmd.extend([
        f"-I{os.path.join(asc, 'include')}",
        f"-I{os.path.join(asc, 'include', 'experiment')}",
        f"-I{os.path.join(asc, 'include', 'experiment', 'msprof')}",
        f"-I{pybind11.get_include()}",
        f"-L{os.path.join(asc, 'lib64')}",
        f"-Wl,-rpath,{os.path.join(asc, 'lib64')}",
        "-lruntime",
        "-lascendcl",
    ])
    with tempfile.TemporaryDirectory(prefix="mk_target_driver_") as build_dir:
        so_path = os.path.join(build_dir, f"megakernel_driver{suffix}")
        cc_cmd.extend(["-std=c++17", "-shared", "-fPIC", "-o", so_path])
        res = subprocess.run(cc_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to compile {_DRIVER_CPP_PATH}: {res.stderr}\ncmd={cc_cmd}")
        return Path(so_path).read_bytes()


def load_native_driver_module(
    *,
    arch: str = "Ascend950DT",
    pre_dispatch: Optional[bool] = None,
    tensor_dump: Optional[bool] = None,
) -> Any:
    """Compile (once) and load the native ``driver.cpp`` pybind11 module (never probes NPU)."""
    if not ("Ascend950" in arch or "958" in arch or "910D" in arch):
        raise RuntimeError(f"mega_kernel_ascend sessions require Ascend A5/950, got {arch!r}")
    eff_pre = pre_dispatch_enabled() if pre_dispatch is None else bool(pre_dispatch)
    eff_dump = (os.environ.get("BLADE_TENSOR_DUMP") == "1") if tensor_dump is None else bool(tensor_dump)
    cache_key = (arch, eff_pre, eff_dump)
    with _DRIVER_MOD_LOCK:
        cached = _DRIVER_MOD_CACHE.get(cache_key)
        if cached is not None:
            return cached

        defines: list[str] = ["ENABLE_PLATFORM_A5"]
        if eff_pre:
            defines.append("ENABLE_PRE_DISPATCH")
        if eff_dump:
            defines.append("ENABLE_TENSOR_DUMP")

        import pybind11

        cxx = os.environ.get("CXX", "g++")
        asc = Path(_get_ascend_home()).resolve()
        digest = hashlib.sha256(_DRIVER_CPP_PATH.read_bytes())
        digest.update(Path(__file__).read_bytes())
        inc_paths = driver_include_paths()
        header_roots = (_LOCAL_INCLUDE_DIR,) + tuple(p / "TritonDistributed" for p in inc_paths[1:])
        for root in header_roots:
            if root.is_dir():
                for hdr in sorted(root.rglob("*.h")):
                    digest.update(str(hdr.relative_to(root)).encode("utf-8"))
                    digest.update(hdr.read_bytes())
        compiler_ver = subprocess.run([cxx, "--version"], capture_output=True, text=True, check=True).stdout
        digest.update(
            repr((tuple(defines), sysconfig.get_config_var("SOABI"), pybind11.__version__, str(asc), compiler_ver)).encode("utf-8")
        )
        for lib_name in ("libruntime.so", "libascendcl.so"):
            lp = asc / "lib64" / lib_name
            if lp.is_file():
                st = lp.stat()
                digest.update(repr((str(lp.resolve()), st.st_size, st.st_mtime_ns)).encode("utf-8"))

        key = digest.hexdigest()[:32]
        suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        cache_root = Path(os.environ.get("TRITON_CACHE_DIR") or (Path.home() / ".triton" / "cache")) / "mk_target_driver"
        cache_root.mkdir(parents=True, exist_ok=True)
        so_file = cache_root / f"megakernel_driver_{key}{suffix}"
        if not so_file.is_file():
            blob = _build_driver_ext_bytes(tuple(defines))
            tmp = cache_root / f".{so_file.name}.{os.getpid()}.tmp"
            tmp.write_bytes(blob)
            os.replace(tmp, so_file)

        spec = importlib.util.spec_from_file_location("megakernel_driver", str(so_file))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load native driver extension from {so_file}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _DRIVER_MOD_CACHE[cache_key] = mod
        return mod


class TargetMegaKernelLauncher:
    """Native AICPU Session launcher wired directly to models_blade/driver.cpp."""

    def __init__(self, *, arch: str = "Ascend950DT") -> None:
        self._arch = arch
        self._mod = load_native_driver_module(arch=arch)

    def build(
        self,
        device_id: int,
        block_dim: int,
        aicpu_block_dim: int,
        object_path: str,
        graph_path: str,
        callback_path: str,
        kernel_type: int = 2,
        tilegraph_path: str = "",
        tiling_data: tuple[bytes, ...] = (),
        op_kernel_types: tuple[int, ...] = (),
        dispatch_types: tuple[int, ...] = (),
        owners: tuple[Any, ...] = (),
        num_experts: int = 0,
        skip_steps: int = 0,
        moe_experts_per_tile: int = 1,
        inactive_expert_groups: tuple[tuple[int, int, int], ...] = (),
        skip_pre_dispatch_ops: tuple[int, ...] = (),
        memory_manager: Any = None,
        cached_plan: Any = None,
        reset_sync_block_lock: bool = True,
    ) -> Any:
        cb = resolve_callback_artifact(callback_path)
        sess = self._mod.create_session()
        sess.build(
            int(device_id),
            int(block_dim),
            int(aicpu_block_dim),
            str(object_path),
            str(graph_path),
            str(tilegraph_path),
            cb.path,
            int(kernel_type),
            list(tiling_data),
            list(op_kernel_types),
            list(dispatch_types),
            tuple(owners),
            cb.identity,
            int(num_experts),
            int(skip_steps),
            int(moe_experts_per_tile),
            list(inactive_expert_groups),
            list(skip_pre_dispatch_ops),
            memory_manager,
            cached_plan,
            reset_sync_block_lock=bool(reset_sync_block_lock),
        )
        return sess


def _device_bitcode_identity(arch: str) -> str:
    from triton.backends.ascend.compiler import get_libdevice
    from triton.backends.ascend.device_object import file_digest

    directory = Path(get_libdevice(arch)).parent
    paths = [directory / f"megakernel_op.{v}.c310.bc" for v in ("aic", "aiv", "mix.aic", "mix.aiv")]
    paths.extend(sorted(directory.glob("dtile_ascendc_*.c310.o")))
    digest = hashlib.sha256()
    for p in paths:
        if p.is_file():
            digest.update(p.name.encode("utf-8"))
            digest.update(bytes.fromhex(file_digest(p)))
    return digest.hexdigest()


def ensure_mega_backend_registered() -> bool:
    """Explicitly register the ``npu-mega`` Triton backend in a clean process (idempotent).

    Zero dependency on legacy ``models_blade/__init__.py`` or ``ModelBuilder`` side effects.
    Returns True if registered (or already present), False only when triton's Ascend backend
    package is absent on a minimal CPU-only installation.
    """
    from triton.backends import Backend, backends

    if MEGA_BACKEND in backends:
        return True
    try:
        from triton.backends.ascend.compiler import AscendBackend, get_libdevice
        from triton.backends.compiler import GPUTarget
        from triton.backends.driver import DriverBase
    except ImportError:
        return False

    class TargetMegaKernelBackend(AscendBackend):
        """AscendBackend linking megakernel device bitcode and producing .npubin artifacts."""

        @staticmethod
        def supports_target(target: GPUTarget) -> bool:
            return target.backend == MEGA_BACKEND

        def __init__(self, target: GPUTarget) -> None:
            self.mega_target = target
            super().__init__(target)
            object.__setattr__(self, "target", GPUTarget("npu", target.arch, target.warp_size))
            self.binary_ext = "npubin"
            self.binary_extensions = {"npubin", "mlirbc"}

        def hash(self) -> str:
            return str(self.mega_target) + str(super().hash()) + _device_bitcode_identity(self.target.arch)

        def parse_options(self, opts: dict[str, Any]) -> Any:
            opts = dict(opts)
            bitcodes = tuple(opts.pop("mega_fusion_bitcodes", ()))
            objects = opts.pop("extern_device_objects", ())
            options = super().parse_options(opts)
            from ...kernels.ascendc.device import ensure_device_helpers_registered

            ensure_device_helpers_registered(options.arch)
            if objects:
                object.__setattr__(options, "extern_device_objects", objects)
            lib_dir = str(Path(get_libdevice(options.arch)).parent)
            megakernel_bitcodes = [
                "megakernel_op.mix.aic.c310.bc",
                "megakernel_op.mix.aiv.c310.bc",
                "megakernel_op.aiv.c310.bc",
                "megakernel_op.aic.c310.bc",
            ]
            paths = list(bitcodes) + [str(Path(lib_dir) / bc) for bc in megakernel_bitcodes]
            identity = tuple(
                (str(p), hashlib.sha256(Path(p).read_bytes()).hexdigest()) for p in bitcodes
            )
            object.__setattr__(options, "td_fusion_bitcodes", identity)
            extra = shlex.join([part for p in paths for part in ("-cce-link-aicore-ll-module", str(p))])
            object.__setattr__(options, "bisheng_options", options.bisheng_options + " " + extra)
            return options

        def add_stages(self, stages: dict[str, Any], options: Any, language: Any) -> None:
            super().add_stages(stages, options, language)
            if "ttadapter" in stages:
                orig = stages["ttadapter"]

                def _ttadapter_mk(src: Any, metadata: dict[str, Any]) -> Any:
                    res = orig(src, metadata)
                    metadata["has_auto_blockify_blacklist_op"] = True
                    return res

                stages["ttadapter"] = _ttadapter_mk

    class TargetMegaKernelDriver(DriverBase):
        """DriverBase paired with TargetMegaKernelBackend."""

        def __init__(self) -> None:
            self.launcher_cls = TargetMegaKernelLauncher
            super().__init__()

        @classmethod
        def is_active(cls) -> bool:
            return False

        def map_python_to_cpp_type(self, ty: str) -> str:
            if ty and ty[0] == "*":
                return "void*"
            return {
                "i32": "int32_t",
                "i64": "int64_t",
                "fp16": "uint16_t",
                "bf16": "uint16_t",
                "fp32": "float",
            }.get(ty, "void*")

        def get_current_target(self) -> Any:
            from triton.runtime.driver import driver

            return driver.active.get_current_target()

        def get_active_torch_device(self) -> Any:
            from triton.runtime.driver import driver

            return driver.active.get_active_torch_device()

        def get_benchmarker(self) -> Any:
            from triton.testing import do_bench

            return do_bench

    backends.setdefault(MEGA_BACKEND, Backend(TargetMegaKernelBackend, TargetMegaKernelDriver))
    return True


def mega_target(arch: Optional[str] = None, *, warp_size: int = 0) -> Any:
    """Register ``npu-mega`` and return a concrete ``GPUTarget`` without probing NPU if arch is given."""
    from triton.backends.compiler import GPUTarget

    registered = ensure_mega_backend_registered()
    if not registered and arch is None:
        raise RuntimeError("cannot resolve npu-mega target: triton Ascend backend is not installed")
    if arch is None:
        from triton.runtime.driver import driver

        live = driver.active.get_current_target()
        return GPUTarget(MEGA_BACKEND, live.arch, live.warp_size)
    return GPUTarget(MEGA_BACKEND, str(arch), int(warp_size))
