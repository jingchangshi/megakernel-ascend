import os
import sysconfig
import hashlib
import subprocess
import tempfile
from pathlib import Path

from triton.backends.driver import DriverBase
from .memory import check_tensor_dump_support
from ..core.code_generator import pre_dispatch_enabled
from .runtime_artifacts import resolve_callback, driver_include_paths

_dir = Path(__file__).parent
_src_path = _dir / "driver.cpp"
_include_dir = _dir / "include"


def _get_ascend_path():
    p = os.getenv("ASCEND_HOME_PATH", "")
    if not p:
        raise EnvironmentError("ASCEND_HOME_PATH is not set, source <ascend-toolkit>/set_env.sh first")
    return p


def _build_npu_ext(obj_name, src_path, defines=None):
    """Compile C++ extension, same as triton-ascend _build_npu_ext but with -D support."""
    import pybind11
    from triton.backends.ascend.utils import _get_cxx

    cxx = _get_cxx()
    asc = _get_ascend_path()
    suffix = sysconfig.get_config_var("EXT_SUFFIX")

    if hasattr(sysconfig, "get_default_scheme"):
        scheme = sysconfig.get_default_scheme()
    else:
        scheme = sysconfig._get_default_scheme()
    if scheme == "posix_local":
        scheme = "posix_prefix"
    py_include_dir = sysconfig.get_paths(scheme=scheme)["include"]

    cc_cmd = [cxx, src_path, "-O2", "-w"]
    cc_cmd += [f"-I{py_include_dir}"]
    cc_cmd += [f"-I{path}" for path in driver_include_paths()]
    if defines:
        for d in defines:
            cc_cmd.append(f"-D{d}")
    rt_path = os.path.join(asc, "include", "experiment", "runtime", "runtime", "rt.h")
    if not os.path.exists(rt_path):
        cc_cmd += [
            f"-I{os.path.join(asc, 'pkg_inc')}",
            f"-I{os.path.join(asc, 'pkg_inc', 'profiling')}",
        ]
    cc_cmd += [
        f"-I{os.path.join(asc, 'include')}",
        f"-I{os.path.join(asc, 'include', 'experiment')}",
        f"-I{os.path.join(asc, 'include', 'experiment', 'msprof')}",
        f"-I{pybind11.get_include()}",
        f"-L{os.path.join(asc, 'lib64')}",
        "-lruntime",
        "-lascendcl",
    ]
    # Ranks can miss the same cache entry concurrently. Never link into the
    # source directory: another rank could still be rewriting that ELF while
    # it is being read or loaded. Publish only a completed, private build.
    with tempfile.TemporaryDirectory(prefix="megakernel_driver_") as build_dir:
        so_path = os.path.join(build_dir, f"{obj_name}{suffix}")
        cc_cmd += ["-std=c++17", "-shared", "-fPIC", "-o", so_path]
        result = subprocess.run(cc_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Failed to compile {src_path}, error: {result.stderr}, cmd={cc_cmd}")
        return Path(so_path).read_bytes()


class MegaKernelUtils:
    """Singleton: compiles driver.cpp on first use, caches .so."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = object.__new__(cls)
        return cls._instance

    def __init__(self):
        if hasattr(self, 'create_session'):
            if pre_dispatch_enabled() != self.pre_dispatch_enabled:
                raise RuntimeError("ENABLE_PRE_DISPATCH changed after loading the driver; restart the process")
            if (os.environ.get("BLADE_TENSOR_DUMP") == "1") != self.tensor_dump_enabled:
                raise RuntimeError("BLADE_TENSOR_DUMP changed after loading the driver; restart the process")
            check_tensor_dump_support(self.module)
            return
        from triton.runtime.cache import get_cache_manager
        import importlib.util

        # Detect platform
        from triton.backends.ascend.utils import get_ascend_arch_from_env
        arch = get_ascend_arch_from_env()
        if not arch:
            try:
                import torch_npu  # noqa: F401 - ensure libtorch_npu.so is loaded before Triton Ascend driver probe
            except ImportError:
                pass
            from triton.runtime.driver import driver
            arch = driver.active.get_current_target().arch

        self.pre_dispatch_enabled = pre_dispatch_enabled()
        defines = ["ENABLE_PRE_DISPATCH"] if self.pre_dispatch_enabled else []
        if os.environ.get("BLADE_TENSOR_DUMP") == "1":
            defines.append("ENABLE_TENSOR_DUMP")
        if "Ascend950" in arch or "958" in arch or "910D" in arch:
            defines.append("ENABLE_PLATFORM_A5")
        else:
            raise RuntimeError(f"mega_kernel_ascend sessions require A5, got {arch}")

        # Local ABI headers change independently of driver.cpp. Do not reuse an
        # extension compiled against another layout, SDK or Python ABI.
        import pybind11
        from triton.backends.ascend.utils import _get_cxx
        digest = hashlib.sha256(_src_path.read_bytes())
        # Keep upstream's build/publication protocol in the cache identity.
        digest.update(Path(__file__).read_bytes())
        include_paths = driver_include_paths()
        header_roots = (_include_dir,) + tuple(path / "TritonDistributed" for path in include_paths[1:])
        for root in header_roots:
            for header in sorted(root.rglob("*.h")):
                digest.update(str(header.relative_to(root)).encode())
                digest.update(header.read_bytes())
        asc = Path(_get_ascend_path()).resolve()
        compiler = subprocess.run([_get_cxx(), "--version"], capture_output=True, text=True, check=True).stdout
        digest.update(repr((defines, sysconfig.get_config_var("SOABI"),
                            pybind11.__version__, str(asc), compiler)).encode())
        for name in ("libruntime.so", "libascendcl.so"):
            path = asc / "lib64" / name
            stat = path.stat()
            digest.update(repr((str(path.resolve()), stat.st_size, stat.st_mtime_ns)).encode())
        key = digest.hexdigest()
        cache = get_cache_manager(key)
        suffix = sysconfig.get_config_var("EXT_SUFFIX")
        cache_path = cache.get_file(f"megakernel_driver{suffix}")

        if cache_path is None or not os.path.exists(cache_path):
            binary = _build_npu_ext("megakernel_driver", str(_src_path), defines=defines)
            cache_path = cache.put(binary, f"megakernel_driver{suffix}", binary=True)

        spec = importlib.util.spec_from_file_location("megakernel_driver", cache_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.tensor_dump_enabled = check_tensor_dump_support(mod)
        if self.tensor_dump_enabled != ("ENABLE_TENSOR_DUMP" in defines):
            raise RuntimeError("loaded driver Dump capability differs from its build configuration; rebuild and restart")
        self.module = mod
        self.buffer_cls = mod.BufferManager
        self.create_session = mod.create_session


class SessionPreparationError(RuntimeError):
    """Expose uncertain native cleanup even when build returns no Session."""

    def __init__(self, message, *, quarantined=False):
        super().__init__(message)
        self.quarantined = bool(quarantined)


class MegaKernelLauncher:
    """Create and build a native Session; run() takes a caller stream."""

    def __init__(self):
        self.create_session = MegaKernelUtils().create_session

    def build(self, device_id, block_dim, aicpu_block_dim,
                object_path, graph_path, callback_path, kernel_type=2,
                tilegraph_path="", tiling_data=(), op_kernel_types=(),
                dispatch_types=(), owners=(), num_experts=0, skip_steps=0,
                moe_experts_per_tile=1, inactive_expert_groups=(), skip_pre_dispatch_ops=(), memory_manager=None,
                cached_plan=None, reset_sync_block_lock=True):
        callback = resolve_callback(callback_path)
        session = None
        try:
            session = self.create_session()
            session.build(device_id, block_dim, aicpu_block_dim,
                          object_path, graph_path, tilegraph_path,
                          callback.path, kernel_type, tiling_data,
                          list(op_kernel_types), list(dispatch_types), tuple(owners), callback.identity,
                          num_experts, skip_steps, moe_experts_per_tile,
                          list(inactive_expert_groups), list(skip_pre_dispatch_ops), memory_manager, cached_plan,
                          reset_sync_block_lock=reset_sync_block_lock)
            return session
        except Exception as error:
            raise SessionPreparationError(
                f"MegaKernel preparation failed on device {device_id}: "
                f"object={object_path}, graph={graph_path}; {error}",
                quarantined=getattr(session, "quarantined", False),
            ) from error


class MegaKernelDriver(DriverBase):
    """DriverBase for backend registration + holds utils + launcher_cls."""

    def __init__(self):
        self.utils = MegaKernelUtils()
        self.launcher_cls = MegaKernelLauncher
        super().__init__()

    @classmethod
    def is_active(cls):
        return False

    def map_python_to_cpp_type(self, ty: str) -> str:
        if ty[0] == '*': return 'void*'
        return {'i32': 'int32_t', 'i64': 'int64_t', 'fp16': 'uint16_t',
                'bf16': 'uint16_t', 'fp32': 'float'}.get(ty, 'void*')

    def get_current_target(self):
        from triton.runtime.driver import driver
        return driver.active.get_current_target()

    def get_active_torch_device(self):
        from triton.runtime.driver import driver
        return driver.active.get_active_torch_device()

    def get_benchmarker(self):
        from triton.testing import do_bench
        return do_bench
