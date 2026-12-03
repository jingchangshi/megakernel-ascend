# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Standalone TA device-object export for pure Triton Ascend scoreboard tasks.

Each supported task specialization (e.g. ``MLPFC1Task``, ``MLPFC2Task``,
``LinearTask``, ``SiLUMulUpTask``, ``AddTask``) is lowered and compiled
independently with ``emit="obj"`` under a pure-scalar ABI
``{"io_tensors_u64": "u64", "tile_id": "i32"}``.

The standalone wrapper executes ONLY compute (inside ``al.scope(core_mode=...)``)
and never touches ``Scoreboard``; ``scoreboard.wait_deps`` and
``scoreboard.release_tile`` remain in the outer ``MEGA_TRITON_KERNEL`` dispatch
loop, which invokes each exported op via ``dl.ascend.mk_dispatch_arm_call`` and
pins/links the resulting ``DeviceFunction`` objects through
``compile_dispatch(..., libraries=...)``.  This compiler boundary isolates per-op
register/UB allocation and allows removing outer ``inject_barrier_all=True``.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import logging
from pathlib import Path
import tempfile
import textwrap
import threading
from typing import Any, Mapping

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import triton.language as tl

from ..core.task_base import MAX_NUM_TENSOR_DIMS
from ..kernels.activation import act_mul_up_tile_compute
from ..kernels.elementwise import add_tile_compute
from ..kernels.linear import tile_wise_matmul_compute
from ..kernels.task_context import TensorDesc

_LOGGER = logging.getLogger(__name__)

EXPORT_SIGNATURE = {"io_tensors_u64": "u64", "tile_id": "i32"}

_EXPORTED_OP_CACHE: dict[tuple[str, str, str], Any] = {}
_EXPORTED_OP_LOCK = threading.RLock()


@dataclass(frozen=True)
class TaskExportSpec:
    """Deterministic description of one standalone Ascend task export."""

    op_name: str
    core_type: str
    symbol: str
    wrapper_source: str
    compute_globals: tuple[tuple[str, Any], ...]
    compile_options: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class ExportedTaskCall:
    """Bound standalone device function for one Ascend ``task_type_id``."""

    spec: TaskExportSpec
    function: Any
    bind_sub_block: int = -1
    cache_hit: bool = False


def default_export_dir(arch: str) -> Path:
    """Directory storing content-addressed relocatable ``.o`` task exports."""
    try:
        cache_root = triton.knobs.cache.dir
        if cache_root:
            return (Path(cache_root) / "sb_op_exports" / arch).resolve()
    except Exception:
        pass
    return (Path(tempfile.gettempdir()) / "triton_sb_op_exports" / arch).resolve()


def clear_exported_op_cache() -> None:
    """Clear the process-local exported-op handle cache (for isolated tests)."""
    with _EXPORTED_OP_LOCK:
        _EXPORTED_OP_CACHE.clear()


def _merge_compile_options(
    op_name: str,
    defaults: Mapping[str, Any],
    overrides: Mapping[str, Mapping[str, Any]] | None,
) -> tuple[tuple[str, Any], ...]:
    merged = dict(defaults)
    if overrides:
        merged.update(overrides.get("*", {}))
        merged.update(overrides.get(op_name, {}))
    return tuple(sorted((str(k), v) for k, v in merged.items()))


def _canonical_symbol(
    op_name: str,
    core_type: str,
    config_tag: str,
    body_source: str,
    compute_fn: Any,
    compile_options: tuple[tuple[str, Any], ...],
) -> tuple[str, str]:
    normalized_body = ast.unparse(ast.parse(textwrap.dedent(body_source)))
    compute_module = getattr(compute_fn, "__module__", "")
    compute_key = getattr(compute_fn, "cache_key", "")
    identity = "\0".join((
        op_name,
        core_type,
        normalized_body,
        compute_module,
        str(compute_key),
        repr(compile_options),
        repr(TensorDesc.data_ptr.cache_key) if hasattr(TensorDesc.data_ptr, "cache_key") else "",
    ))
    hash8 = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:8]
    symbol = f"td_sb_{op_name}_{config_tag}_{hash8}"
    wrapper_source = (
        f"@triton.jit\n"
        f"def {symbol}(io_tensors_u64, tile_id):\n"
        f"{textwrap.indent(normalized_body, '    ')}\n"
    )
    return symbol, wrapper_source


def _build_matmul_spec(
    task,
    op_name: str,
    *,
    alignment_k: int,
    op_compile_options: Mapping[str, Mapping[str, Any]] | None,
) -> TaskExportSpec:
    cfg = task.config
    int_per_tensor = MAX_NUM_TENSOR_DIMS + 2
    bm = int(cfg.BLOCK_SIZE_M)
    bn = int(cfg.BLOCK_SIZE_N)
    bk = int(cfg.BLOCK_SIZE_K)
    stages = int(cfg.NUM_STAGES)
    body = f"""
    with al.scope(core_mode="cube"):
        io_ptr = io_tensors_u64.to(tl.pointer_type(tl.uint32))
        inp = TensorDesc(io_ptr + 0 * {int_per_tensor})
        weight = TensorDesc(io_ptr + 1 * {int_per_tensor})
        out = TensorDesc(io_ptr + 2 * {int_per_tensor})
        M = inp.size(0)
        K = inp.size(1, {int(alignment_k)})
        N = weight.size(0)
        a_ptr = inp.data_ptr(tl.bfloat16)
        b_ptr = weight.data_ptr(tl.bfloat16)
        c_ptr = out.data_ptr(tl.bfloat16)
        tile_wise_matmul_compute(tile_id, a_ptr, b_ptr, c_ptr, M, N, K, {bm}, {bn}, {bk}, {stages})
    """
    compile_options = _merge_compile_options(
        op_name,
        {
            "disable_auto_inject_block_sync": True,
            "enable_auto_bind_sub_block": False,
            "multibuffer": True,
            "num_stages": stages,
        },
        op_compile_options,
    )
    tag = f"{bm}x{bn}x{bk}_s{stages}_ak{int(alignment_k)}"
    symbol, wrapper_source = _canonical_symbol(
        op_name, "aic", tag, body, tile_wise_matmul_compute, compile_options
    )
    return TaskExportSpec(
        op_name=op_name,
        core_type="aic",
        symbol=symbol,
        wrapper_source=wrapper_source,
        compute_globals=(("tile_wise_matmul_compute", tile_wise_matmul_compute),),
        compile_options=compile_options,
    )


def _build_silu_mul_up_spec(
    task,
    op_compile_options: Mapping[str, Mapping[str, Any]] | None,
) -> TaskExportSpec:
    cfg = task.config
    int_per_tensor = MAX_NUM_TENSOR_DIMS + 2
    bm = int(cfg.BLOCK_SIZE_M)
    bn = int(cfg.BLOCK_SIZE_N)
    body = f"""
    with al.scope(core_mode="vector"):
        io_ptr = io_tensors_u64.to(tl.pointer_type(tl.uint32))
        inp = TensorDesc(io_ptr + 0 * {int_per_tensor})
        out = TensorDesc(io_ptr + 1 * {int_per_tensor})
        M = out.size(0)
        N = out.size(1, 16)
        a_ptr = inp.data_ptr(tl.bfloat16)
        b_ptr = out.data_ptr(tl.bfloat16)
        act_mul_up_tile_compute(tile_id, a_ptr, b_ptr, M, N, tl.constexpr("silu"), {bm}, {bn})
    """
    compile_options = _merge_compile_options(
        "silu_mul_up",
        {
            "disable_auto_inject_block_sync": True,
            "enable_auto_bind_sub_block": False,
            "multibuffer": True,
        },
        op_compile_options,
    )
    tag = f"{bm}x{bn}"
    symbol, wrapper_source = _canonical_symbol(
        "silu_mul_up", "aiv", tag, body, act_mul_up_tile_compute, compile_options
    )
    return TaskExportSpec(
        op_name="silu_mul_up",
        core_type="aiv",
        symbol=symbol,
        wrapper_source=wrapper_source,
        compute_globals=(("act_mul_up_tile_compute", act_mul_up_tile_compute),),
        compile_options=compile_options,
    )


def _build_add_spec(
    task,
    op_compile_options: Mapping[str, Mapping[str, Any]] | None,
) -> TaskExportSpec:
    cfg = task.config
    int_per_tensor = MAX_NUM_TENSOR_DIMS + 2
    bs = int(cfg.BLOCK_SIZE)
    body = f"""
    with al.scope(core_mode="vector"):
        io_ptr = io_tensors_u64.to(tl.pointer_type(tl.uint32))
        lhs = TensorDesc(io_ptr + 0 * {int_per_tensor})
        rhs = TensorDesc(io_ptr + 1 * {int_per_tensor})
        out = TensorDesc(io_ptr + 2 * {int_per_tensor})
        lhs_ptr = lhs.data_ptr(tl.bfloat16)
        rhs_ptr = rhs.data_ptr(tl.bfloat16)
        out_ptr = out.data_ptr(tl.bfloat16)
        n_elements = out.size(0)
        add_tile_compute(tile_id, lhs_ptr, rhs_ptr, out_ptr, n_elements, {bs})
    """
    compile_options = _merge_compile_options(
        "add",
        {
            "disable_auto_inject_block_sync": True,
            "enable_auto_bind_sub_block": False,
            "multibuffer": True,
        },
        op_compile_options,
    )
    tag = f"b{bs}"
    symbol, wrapper_source = _canonical_symbol(
        "add", "aiv", tag, body, add_tile_compute, compile_options
    )
    return TaskExportSpec(
        op_name="add",
        core_type="aiv",
        symbol=symbol,
        wrapper_source=wrapper_source,
        compute_globals=(("add_tile_compute", add_tile_compute),),
        compile_options=compile_options,
    )


def build_task_export_spec(
    task,
    op_compile_options: Mapping[str, Mapping[str, Any]] | None = None,
) -> TaskExportSpec | None:
    """Build a standalone pure-compute export spec for ``task``, or ``None``.

    Custom/test task classes without a standalone export wrapper return ``None``
    and stay on the inline dispatch branch.
    """
    mro_names = [cls.__name__ for cls in type(task).__mro__]
    if "MLPFC1Task" in mro_names:
        return _build_matmul_spec(task, "mlp_fc1", alignment_k=16, op_compile_options=op_compile_options)
    if "MLPFC2Task" in mro_names:
        return _build_matmul_spec(task, "mlp_fc2", alignment_k=16, op_compile_options=op_compile_options)
    if "QKVProjTask" in mro_names:
        return _build_matmul_spec(task, "qkv_proj", alignment_k=16, op_compile_options=op_compile_options)
    if "OProjTask" in mro_names:
        return _build_matmul_spec(task, "o_proj", alignment_k=16, op_compile_options=op_compile_options)
    if "LinearTask" in mro_names:
        a = task.io_tensors[0][0]
        alignment_k = 16 if (len(a.shape) >= 2 and int(a.shape[1]) % 16 == 0) else 1
        return _build_matmul_spec(task, "linear", alignment_k=alignment_k, op_compile_options=op_compile_options)
    if "SiLUMulUpTask" in mro_names:
        return _build_silu_mul_up_spec(task, op_compile_options=op_compile_options)
    if "AddTask" in mro_names:
        return _build_add_spec(task, op_compile_options=op_compile_options)
    return None


def _target_arch_and_warp(target) -> tuple[str, int]:
    if hasattr(target, "arch"):
        return str(target.arch), int(getattr(target, "warp_size", 0))
    if isinstance(target, (tuple, list)) and len(target) >= 3:
        return str(target[1]), int(target[2])
    raise TypeError(f"unsupported Ascend compile target: {target!r}")


def _wrap_device_function(library, core_type: str, arch: str):
    """Pin an exported ``DeviceObject`` into a ``DeviceFunction`` handle."""
    from triton_dist.language.extra.ascend.device_export import DeviceFunction

    return DeviceFunction(library, core_type, arch)


def _compile_spec(spec: TaskExportSpec, export_dir: Path, *, target):
    """Compile one standalone pure-scalar TA device object (``emit='obj'``)."""
    import triton.language.extra.cann.extension as al

    export_dir.mkdir(parents=True, exist_ok=True)
    arch, warp_size = _target_arch_and_warp(target)
    npu_target = GPUTarget("npu", arch, warp_size)
    with tempfile.TemporaryDirectory(prefix="td-sb-op-") as temporary:
        path = Path(temporary) / f"{spec.symbol}.py"
        path.write_text(spec.wrapper_source, encoding="utf-8")
        namespace = {
            "__name__": "_td_sb_op",
            "triton": triton,
            "tl": tl,
            "al": al,
            "TensorDesc": TensorDesc,
            **dict(spec.compute_globals),
        }
        exec(compile(spec.wrapper_source, str(path), "exec"), namespace)
        ast_src = ASTSource(namespace[spec.symbol], EXPORT_SIGNATURE)
        options = dict(spec.compile_options)
        options.update(emit="obj", output_file=str(export_dir), export_symbol=spec.symbol)
        library = triton.compile(ast_src, target=npu_target, options=options)
    return _wrap_device_function(library, spec.core_type, arch)


def export_tasks(
    tasks,
    *,
    target,
    export_dir: Path | str | None = None,
    op_compile_options: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[int, ExportedTaskCall]:
    """Export standalone TA device objects for all supported task types in ``tasks``.

    Returns a mapping ``task_type_id -> ExportedTaskCall``.  Tasks that share a
    ``task_type_id`` must agree on their export specialization; differing
    specializations within one ``task_type_id`` raise ``ValueError``.
    """
    arch, _ = _target_arch_and_warp(target)
    resolved_dir = Path(export_dir).resolve() if export_dir is not None else default_export_dir(arch)
    calls: dict[int, ExportedTaskCall] = {}
    specs_by_tid: dict[int, TaskExportSpec] = {}

    for task in tasks:
        spec = build_task_export_spec(task, op_compile_options=op_compile_options)
        if spec is None:
            continue
        tid = int(type(task).get_task_type_id())
        prev_spec = specs_by_tid.get(tid)
        if prev_spec is not None:
            if prev_spec.symbol != spec.symbol:
                raise ValueError(
                    f"conflicting export specializations for {type(task).__name__} "
                    f"(task_type_id={tid}): {prev_spec.symbol} vs {spec.symbol}"
                )
            continue
        specs_by_tid[tid] = spec

    for tid, spec in specs_by_tid.items():
        cache_key = (spec.symbol, arch, str(resolved_dir))
        with _EXPORTED_OP_LOCK:
            fn = _EXPORTED_OP_CACHE.get(cache_key)
            cache_hit = fn is not None
            if fn is None:
                fn = _compile_spec(spec, resolved_dir, target=target)
                _EXPORTED_OP_CACHE[cache_key] = fn
        _LOGGER.debug(
            "exported task op: tid=%d op=%s core=%s symbol=%s cache_hit=%s hash=%s",
            tid,
            spec.op_name,
            spec.core_type,
            fn.symbol,
            cache_hit,
            fn.content_hash[:12],
        )
        calls[tid] = ExportedTaskCall(spec=spec, function=fn, bind_sub_block=-1, cache_hit=cache_hit)
    return calls


__all__ = [
    "EXPORT_SIGNATURE",
    "ExportedTaskCall",
    "TaskExportSpec",
    "build_task_export_spec",
    "clear_exported_op_cache",
    "default_export_dir",
    "export_tasks",
]
