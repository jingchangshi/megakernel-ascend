import os
import sysconfig
import hashlib
import subprocess
from pathlib import Path

from triton.backends.driver import DriverBase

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
    src_dir = os.path.dirname(src_path)
    so_path = os.path.join(src_dir, f"{obj_name}{suffix}")

    if hasattr(sysconfig, "get_default_scheme"):
        scheme = sysconfig.get_default_scheme()
    else:
        scheme = sysconfig._get_default_scheme()
    if scheme == "posix_local":
        scheme = "posix_prefix"
    py_include_dir = sysconfig.get_paths(scheme=scheme)["include"]

    cc_cmd = [cxx, src_path, "-w"]
    cc_cmd += [f"-I{py_include_dir}"]
    cc_cmd += [f"-I{str(_include_dir)}"]
    # The driver includes the repository-level TritonDistributed headers.
    repo_include = _dir.parents[3] / "include"
    if repo_include.exists():
        cc_cmd += [f"-I{str(repo_include)}"]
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
    cc_cmd += ["-std=c++17", "-shared", "-fPIC", "-o", so_path]

    result = subprocess.run(cc_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Failed to compile {src_path}, error: {result.stderr}, cmd={cc_cmd}")
    return so_path


class MegaKernelUtils:
    """Singleton: compiles driver.cpp on first use, caches .so."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = object.__new__(cls)
        return cls._instance

    def __init__(self):
        if hasattr(self, 'launch'):
            return
        from triton.runtime.cache import get_cache_manager
        import importlib.util

        # Detect platform
        from triton.backends.ascend.utils import get_ascend_arch_from_env
        arch = get_ascend_arch_from_env()
        if not arch:
            from triton.runtime.driver import driver
            arch = driver.active.get_current_target().arch

        defines = []
        if "Ascend950" in arch or "958" in arch:
            defines.append("ENABLE_PLATFORM_A5")
        elif "910B" in arch or "910_" in arch:
            defines.append("ENABLE_PLATFORM_A3")

        src = _src_path.read_text()
        key = hashlib.sha256((src + str(defines)).encode("utf-8")).hexdigest()
        cache = get_cache_manager(key)
        suffix = sysconfig.get_config_var("EXT_SUFFIX")
        cache_path = cache.get_file(f"megakernel_driver{suffix}")

        if cache_path is None or not os.path.exists(cache_path):
            so = _build_npu_ext("megakernel_driver", str(_src_path), defines=defines)
            with open(so, "rb") as f:
                cache_path = cache.put(f.read(), f"megakernel_driver{suffix}", binary=True)

        spec = importlib.util.spec_from_file_location("megakernel_driver", cache_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.launch = mod.launch


class MegaKernelLauncher:
    """Stores launch in __init__, calls it in __call__ (NPULauncher pattern)."""

    def __init__(self):
        self.launch = MegaKernelUtils().launch

    def __call__(self, device_id, block_dim, aicpu_block_dim,
                 object_path, graph_path, callback_path, kernel_type=2,
                 tilegraph_path="", tiling_data=b""):
        # tilegraph_path defaults to empty so an older caller still launches;
        # the driver says loudly which path it took.
        self.launch(device_id, block_dim, aicpu_block_dim,
                    object_path, graph_path, tilegraph_path,
                    callback_path, kernel_type, tiling_data)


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
