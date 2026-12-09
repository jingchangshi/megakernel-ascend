import importlib.util
from pathlib import Path
import sysconfig

# Directory layout: this file lives in .../models_blade/tiling/ops/ascendc;
# the cmake build (CMakeLists.txt here) drops the built ext into _prebuilt/.
_ASCENDC_DIR = Path(__file__).parent
_PREBUILT_DIR = _ASCENDC_DIR / "_prebuilt"

# ONE module for all manifest ops (see CMakeLists.txt): its generated
# master TU binds the framework types once; each op's glue registers its
# ABI struct and a ``<op>_tiling`` entry on it.
_MODULE_NAME = "megakernel_ascendc_tiling"
_EXPECTED_TILING_ABI_VERSION = 2

_module_cache: dict = {}


def _candidate_prebuilt_dirs() -> list[Path]:
    """Return local _prebuilt dir followed by installed site-packages fallbacks for source overlays."""
    dirs = [_PREBUILT_DIR]
    sys_paths = sysconfig.get_paths()
    rel = Path("triton_dist/mega_kernel_ascend/models_blade/tiling/ops/ascendc/_prebuilt")
    for key in ("platlib", "purelib"):
        base = sys_paths.get(key)
        if not base:
            continue
        cand = Path(base) / rel
        if cand not in dirs:
            dirs.append(cand)
    return dirs


def _load_module():
    if "ext" in _module_cache:
        return _module_cache["ext"]

    searched = _candidate_prebuilt_dirs()
    cands: list[Path] = []
    for d in searched:
        if d.is_dir():
            cands = sorted(d.glob(f"{_MODULE_NAME}*.so"))
            if cands:
                break
    if not cands:
        searched_str = ", ".join(str(d) for d in searched)
        raise RuntimeError(
            f"no prebuilt ascendc tiling ext: looked for {_MODULE_NAME}*.so in "
            f"[{searched_str}]. Build it: "
            f"cmake --build <build-dir> --target {_MODULE_NAME} "
            f"(manifest: _ascendc_tiling_ops in ascendc/CMakeLists.txt)")
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, str(cands[-1]))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    abi_ver = getattr(mod, "_TD_TILING_ABI_VERSION", None)
    if abi_ver != _EXPECTED_TILING_ABI_VERSION:
        raise RuntimeError(
            f"ascendc tiling ext {cands[-1]} ABI version {abi_ver!r} != expected "
            f"{_EXPECTED_TILING_ABI_VERSION}; rebuild target {_MODULE_NAME}"
        )
    _module_cache["ext"] = mod
    return mod


def load_op_tiling_ext(op_name):
    """Load the cmake-built AscendC host tiling ext and check the op entry.

    The ext is ONE module for all ops; each op's glue registers its ABI
    struct and a ``<op>_tiling`` entry on it. Build inputs (bundle layout,
    compat shim, include dirs, platform define) live in this dir's
    CMakeLists.txt as the single source of truth; freshness is owned by
    make like every other artifact here (libtriton.so, megakernel bitcode).
    """
    ext = _load_module()
    entry = f"{op_name}_tiling"
    if not hasattr(ext, entry):
        entries = sorted(n for n in dir(ext) if n.endswith("_tiling"))
        raise RuntimeError(
            f"the ascendc tiling ext has no {entry!r} entry "
            f"(available: {entries}). Add the op to _ascendc_tiling_ops in "
            f"ascendc/CMakeLists.txt, write its _glue_<op>.cpp "
            f"(td_register_<op>), then rebuild target {_MODULE_NAME}")
    return ext


def make_ctx(op_type: str, inputs, outputs, *, attrs=None, input_shape_overrides=None):
    """Build an ``OpTilingContext`` from torch tensors.

    dtypes use the OpGraph DType enum values (op_graph.py::_dtype_to_enum),
    which match the C++ enum.  Attr values are stored by Python type: ints
    land in the variant's int64_t slot, floats in the double slot (the C++
    getter is exact-typed, so a mismatch would throw).
    """
    ext = load_op_tiling_ext(op_type)
    from ....input_shapes import normalize_input_shapes, resolve_input_tensors
    inputs = resolve_input_tensors(inputs, normalize_input_shapes(inputs, input_shape_overrides))
    ctx = ext.OpTilingContext()
    ctx.type = op_type
    ctx.inputs = [_desc_tensor(ext, t) for t in inputs]
    ctx.outputs = [_desc_tensor(ext, t) for t in outputs]
    for key, value in (attrs or {}).items():
        if isinstance(value, bool):
            ctx.set_attr_i64(key, int(value))
        elif isinstance(value, int):
            ctx.set_attr_i64(key, value)
        elif isinstance(value, str):
            ctx.set_attr_str(key, value)
        else:
            ctx.set_attr(key, float(value))
    return ctx


def _desc_tensor(ext, t):
    """torch tensor -> bound TensorDesc (only the fields tiling reads)."""
    from triton_dist.mega_triton_kernel.core.op_graph import _dtype_to_enum
    from ....input_shapes import tensor_layout

    d = ext.TensorDesc()
    d.shape = list(t.shape)
    d.stride = list(t.stride())
    d.set_layout(int(tensor_layout(t)))
    d.set_dtype(int(_dtype_to_enum(t.dtype)))
    return d
