# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L1-B explicit-symbol megakernel linker, cross-process flock compile lock, and image cache.

Eliminates wildcard `from ...kernels import *` from generated dispatch sources:
every required compute symbol is imported explicitly from `LaunchSpec.linked_artifacts`
and invoked inside a real `@triton.jit` dispatch body with exact constexpr kwargs.
Never imports L1-A operators, L2 ir/planning, or L3/L4.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Callable, Mapping, Optional

from ..scheduling.contracts import LaunchSpec, LinkedArtifactSpec
from .native_backend import (
    MEGA_BACKEND,
    AsyncCompletionHandle,
    aicore_profile_enabled,
    aligned_profile_enabled,
    ensure_mega_backend_registered,
    mega_target,
    pre_dispatch_enabled,
)

TASK_SYNC_DEP_COUNT_SHIFT = 4
TASK_SYNC_DEP_COUNT_MASK = 0x3FF
TASK_SYNC_NEXT_SKIP_MASK = 1 << 15


def collect_compile_options(launch_spec: LaunchSpec) -> dict[str, Any]:
    """Merge mandatory Ascend worker compile options, per-artifact options (rejecting conflicts), and exported objects."""
    merged: dict[str, Any] = {
        "disable_auto_inject_block_sync": True,
        "multibuffer": True,
    }
    if launch_spec.backend == "decentralized":
        merged["enable_auto_bind_sub_block"] = False
    artifact_opts: dict[str, Any] = {}
    exported_objs: list[str] = []
    for art in launch_spec.linked_artifacts:
        if art.source_kind not in ("inline_triton", "exported_symbol"):
            for key, value in art.compiler_options.items():
                if key in artifact_opts and artifact_opts[key] != value:
                    raise ValueError(
                        f"conflicting compiler option {key!r} across linked artifacts: "
                        f"{artifact_opts[key]!r} vs {value!r} ({art.variant_id!r})"
                    )
                artifact_opts[key] = value
                merged[key] = value
        if art.source_kind == "exported_symbol" and art.library_path:
            if art.library_path not in exported_objs:
                exported_objs.append(art.library_path)
    if exported_objs:
        existing = tuple(merged.get("extern_device_objects", ()))
        merged["extern_device_objects"] = existing + tuple(
            p for p in exported_objs if p not in existing
        )
    return merged


def _tla_export_dir(artifact_path: Optional[str], image_identity: str) -> Path:
    """Resolve the per-op DeviceObject export directory, falling back to system tempdir when cache_dir=None."""
    return (
        Path(artifact_path).parent / "tla_exports"
        if artifact_path
        else Path(tempfile.gettempdir()) / f"mk_tla_exports_{image_identity[:16]}"
    )


def _device_bitcode_supports_symbol(arch: str, symbol: bytes) -> bool:
    """Inspect installed megakernel AIV device bitcode for an optional runtime intrinsic."""
    try:
        from triton.backends.ascend.compiler import get_libdevice

        bc_dir = Path(get_libdevice(arch)).parent
        aiv_bc = bc_dir / "megakernel_op.aiv.c310.bc"
        if aiv_bc.is_file():
            return symbol in aiv_bc.read_bytes()
    except Exception:
        return True
    return True


def _eval_tla_constexprs(constexprs: Mapping[str, Any]) -> dict[str, Any]:
    import triton.language as tl

    out: dict[str, Any] = {}
    for k, v in constexprs.items():
        if isinstance(v, str) and v.startswith("tl."):
            out[k] = getattr(tl, v[3:])
        else:
            out[k] = v
    return out


def build_compile_ast_source(
    launch_spec: LaunchSpec,
    entry_fn: Any,
    *,
    enable_task_preload_override: Optional[bool] = None,
) -> tuple[Any, dict[str, Any]]:
    """Build the exact Triton ASTSource signature/constexprs and merged compile options for both backends.

    - AICPU: ``ctxData`` MUST be ``"i64"`` (raw byte base address), NEVER ``"*i64"``, because
      ``driver.cpp`` writes byte offsets into ``ring.args_offset()`` and ``ring.tiling_offset()``.
    - Decentralized: exact 10- or 11-parameter signature matching ``decentralized_worker_kernel``
      with ``SLOT_STRIDE``, ``USE_DCCI``, and ``ENABLE_TASK_PRELOAD`` bound as constexprs.
    """
    from triton.compiler import ASTSource

    opts = collect_compile_options(launch_spec)
    if launch_spec.backend == "aicpu":
        return ASTSource(fn=entry_fn, signature={"ctxData": "i64"}), opts
    if launch_spec.backend == "decentralized":
        meta = launch_spec.schedule.control_metadata
        slot_stride = int(meta.get("slot_stride", 16))
        use_dcci = bool(meta.get("use_dcci", True))
        enable_preload = (
            bool(enable_task_preload_override)
            if enable_task_preload_override is not None
            else bool(meta.get("enable_task_preload", True))
        )
        sig: dict[str, str] = {
            "worker_queue_offsets_ptr": "*i32",
            "worker_queue_counts_ptr": "*i32",
            "task_table_ptr": "*i64",
            "dep_slots_ptr": "*i32",
            "completion_ptr": "*i32",
            "completion_addr": "i64",
        }
        if enable_preload:
            sig["task_table_addr"] = "i64"
        sig["expected_gen"] = "i32"
        constexprs = {
            "SLOT_STRIDE": slot_stride,
            "USE_DCCI": use_dcci,
            "ENABLE_TASK_PRELOAD": enable_preload,
        }
        return ASTSource(fn=entry_fn, signature=sig, constexprs=constexprs), opts
    raise ValueError(f"unsupported backend: {launch_spec.backend!r}")


class NativeAscendLauncher:
    """Real L1-B executable Ascend 950 launcher binding exported symbols and native backends.

    - ``bind_exported_symbols(arch)`` loads the materialized worker source and binds every
      ``exported_symbol`` artifact as ``_export_<symbol> = DeviceFunction(lib_path, mode, arch)``
      in the worker module namespace (verifiable on Host without NPU).
    - ``__call__(payload, stream_id)`` invokes the real Ascend 950 native compilation and launch
      path (``decentralized_worker_kernel`` via ``compile_dispatch``, or AICPU ``MegaKernelLauncher``
      with exact ``driver.cpp`` per-Op tables and ``inactive_expert_groups`` triples).
    """

    def __init__(
        self,
        *,
        launch_spec: LaunchSpec,
        worker_source: str,
        entry_symbol: str,
        artifact_path: Optional[str],
        exported_libraries: tuple[str, ...],
    ) -> None:
        self.launch_spec = launch_spec
        self.worker_source = worker_source
        self.entry_symbol = entry_symbol
        self.artifact_path = artifact_path
        self.exported_libraries = exported_libraries
        self._bound_namespace: Optional[dict[str, Any]] = None
        self._compiled_object_path: Optional[str] = None
        self._compiled_decentralized_kernel: Any = None
        self._compiled_artifact: Any = None
        self._compiled_kernel_type: Optional[int] = None
        self._native_compile_count: int = 0
        self._native_enable_task_preload: Optional[bool] = None
        self._compile_lock = threading.RLock()

    def bind_exported_symbols(self, *, arch: str = "Ascend950DT") -> dict[str, Any]:
        """Materialize and bind ``_export_<symbol>`` DeviceFunctions into the worker namespace."""
        exported_arts = [a for a in self.launch_spec.linked_artifacts if a.source_kind == "exported_symbol"]
        bindings: dict[str, Any] = {}
        if exported_arts:
            from triton.backends.ascend.device_object import describe_object
            from triton_dist.language.extra.ascend.device_export import DeviceFunction

            mk_sig = ("u64", "u64", "i32", "i32")
            for art in exported_arts:
                if not art.library_path:
                    raise ValueError(f"exported_symbol artifact {art.variant_id!r} missing library_path")
                dev_obj = describe_object(art.symbol, mk_sig, Path(art.library_path), art.core_mode)
                bindings[f"_export_{art.symbol}"] = DeviceFunction(dev_obj, art.core_mode, arch)
        return bindings

    def load_worker_module(self, *, arch: str = "Ascend950DT") -> dict[str, Any]:
        """Compile and exec the generated worker Python source with bound exported symbols."""
        if self._bound_namespace is not None:
            return self._bound_namespace
        import triton.language as tl

        namespace: dict[str, Any] = {"__name__": f"_mk_target_{self.launch_spec.image_identity}"}
        for k, v in self.bind_exported_symbols(arch=arch).items():
            namespace[k] = tl.constexpr(v)
        filename = self.artifact_path or f"<mk_target_{self.launch_spec.image_identity}>"
        code = compile(self.worker_source, filename, "exec")
        exec(code, namespace)
        if self.entry_symbol not in namespace:
            raise RuntimeError(f"linked worker module missing entry symbol {self.entry_symbol!r}")
        self._bound_namespace = namespace
        return namespace

    def build_decentralized_launch_args(
        self,
        payload: Any,
        *,
        worker_queue_offsets: Any,
        worker_queue_counts: Any,
        task_table: Any,
        dep_slots: Any,
        completion_buf: Any,
        expected_gen: int,
    ) -> tuple[Any, ...]:
        """Construct the exact 10- or 11-argument ABI tuple matching generated decentralized_worker_kernel."""
        slot_stride = int(getattr(payload, "slot_stride", 16))
        use_dcci = bool(getattr(payload, "use_dcci", True))
        enable_preload = (
            bool(self._native_enable_task_preload)
            if self._native_enable_task_preload is not None
            else bool(getattr(payload, "enable_task_preload", True))
        )
        min_comp_elems = max(1, int(payload.num_completion_slots)) * slot_stride
        if int(completion_buf.numel()) < min_comp_elems:
            raise ValueError(
                f"completion_buf has {completion_buf.numel()} elements < required {min_comp_elems} "
                f"(num_completion_slots={payload.num_completion_slots}, SLOT_STRIDE={slot_stride})"
            )
        if int(expected_gen) <= 0:
            raise ValueError(f"expected_gen must be positive, got {expected_gen!r}")
        comp_addr = int(completion_buf.data_ptr())
        args: list[Any] = [
            worker_queue_offsets,
            worker_queue_counts,
            task_table,
            dep_slots,
            completion_buf,
            comp_addr,
        ]
        if enable_preload:
            args.append(int(task_table.data_ptr()))
        args.extend([
            int(expected_gen),
            slot_stride,
            use_dcci,
            enable_preload,
        ])
        return tuple(args)

    def _resolve_aicpu_kernel_type(self) -> int:
        """Resolve exact driver.cpp kernel_type (0=aic, 1=aiv, 2=mix) matching compiled ELF magic."""
        if self._compiled_kernel_type is not None:
            return int(self._compiled_kernel_type)
        modes = {a.core_mode for a in self.launch_spec.linked_artifacts}
        if modes == {"aiv"}:
            return 1
        if modes == {"aic"}:
            return 0
        return 2

    def build_aicpu_driver_kwargs(
        self,
        payload: Any,
        device_id: int,
        *,
        object_path: str,
        graph_path: str,
        tilegraph_path: str = "",
    ) -> dict[str, Any]:
        """Construct the exact keyword arguments for ``driver.MegaKernelLauncher.build()``."""
        cb_name = str(getattr(payload, "callback_name", "") or (
            "libskip_inactive_callback.so" if payload.expert_skip_groups else "libdefault_callback.so"
        ))
        return {
            "device_id": int(device_id),
            "block_dim": int(payload.block_dim),
            "aicpu_block_dim": int(payload.aicpu_block_dim),
            "object_path": str(object_path),
            "graph_path": str(graph_path),
            "tilegraph_path": str(tilegraph_path),
            "callback_path": cb_name,
            "kernel_type": self._resolve_aicpu_kernel_type(),
            "tiling_data": tuple(payload.op_tiling_payloads),
            "op_kernel_types": tuple(payload.op_kernel_types),
            "dispatch_types": tuple(payload.dispatch_types),
            "num_experts": int(payload.num_experts),
            "skip_steps": int(payload.skip_steps),
            "moe_experts_per_tile": int(payload.moe_experts_per_tile),
            "inactive_expert_groups": tuple(payload.expert_skip_groups),
            "skip_pre_dispatch_ops": tuple(payload.dynamic_expert_skip_ops),
        }

    def prepare_native_binary(
        self,
        *,
        arch: str = "Ascend950DT",
        compile_fn: Optional[Callable[[Any, Any, dict[str, Any]], Any]] = None,
    ) -> Any:
        """Compile the shared backend device artifact ahead of freeze() for BOTH AICPU and decentralized.

        - Explicitly registers ``npu-mega`` in a clean process (zero legacy package side effects).
        - Uses exact ``ctxData: "i64"`` byte-address ABI for AICPU and full constexpr-bound
          ``ASTSource`` for decentralized.
        - Merges all L1-A ``compiler_options`` and retrieves the real ``.npubin`` from
          ``compiled.metadata_group`` (never assumes a hardcoded ``.o`` path).
        """
        with self._compile_lock:
            if self.launch_spec.backend == "aicpu":
                if self._compiled_object_path is not None and Path(self._compiled_object_path).is_file():
                    return self._compiled_object_path
            elif self.launch_spec.backend == "decentralized":
                if self._compiled_decentralized_kernel is not None:
                    return self._compiled_decentralized_kernel

            if compile_fn is None:
                from triton.runtime.driver import driver as _active_driver

                active_arch = getattr(_active_driver.active.get_current_target(), "arch", None)
                if active_arch:
                    arch = str(active_arch)
            target = mega_target(arch=arch)

            if compile_fn is not None:
                ns = self.load_worker_module(arch=arch)
                entry_fn = ns[self.entry_symbol]
                ast_src, compile_options = build_compile_ast_source(self.launch_spec, entry_fn)
                compiled = compile_fn(ast_src, target, dict(compile_options))
            else:
                if not ensure_mega_backend_registered():
                    raise RuntimeError(
                        f"cannot compile backend={self.launch_spec.backend!r}: "
                        f"Triton backend {MEGA_BACKEND!r} could not be registered"
                    )
                import triton
                from dataclasses import replace as _dc_replace

                # Load worker module namespace to inspect imported inline_triton callables.
                # Compile every @tla.jit and @triton.jit operator as an isolated per-op DeviceObject
                # via emit="obj" + DeviceFunction (matching exports.py) so each op compiles with its
                # own compiler_options and never pollutes the outer worker kernel's sync/sub-block flags.
                base_ns = self.load_worker_module(arch=arch)
                native_spec = self.launch_spec
                tla_bindings: dict[str, Any] = {}
                rewritten_arts = list(self.launch_spec.linked_artifacts)
                tla_rewritten = False
                export_dir = _tla_export_dir(self.artifact_path, self.launch_spec.image_identity)
                from triton.runtime.driver import driver as _triton_driver

                op_target = _triton_driver.active.get_current_target()
                for idx, art in enumerate(rewritten_arts):
                    if art.source_kind != "inline_triton":
                        continue
                    op_fn = base_ns.get(art.symbol)
                    if op_fn is None:
                        continue
                    from triton_dist.language.extra.ascend.device_export import DeviceFunction

                    export_dir.mkdir(parents=True, exist_ok=True)
                    sym_seed = (
                        f"{getattr(op_fn, '__module__', '')}:{art.symbol}"
                        f"|{sorted((k, repr(v)) for k, v in art.constexprs.items())}"
                        f"|{sorted((k, repr(v)) for k, v in art.compiler_options.items())}|{art.core_mode}"
                    )
                    sym_hash = hashlib.sha256(sym_seed.encode("utf-8")).hexdigest()[:12]
                    export_sym = f"{art.symbol}_{sym_hash}"
                    mk_sig = {"ios": "u64", "args": "u64", "tileid": "i32", "tilecnt": "i32"}
                    op_flags = {"disable_auto_inject_block_sync": True, **dict(art.compiler_options)}
                    source_type = getattr(type(op_fn), "ASTSource", None)
                    if source_type is not None:
                        consts = _eval_tla_constexprs(art.constexprs)
                        op_ast = source_type(
                            op_fn,
                            {**mk_sig, **dict.fromkeys(consts, "constexpr")},
                            consts,
                        )
                        lib = triton.compile(
                            op_ast,
                            target=op_target,
                            options=dict(op_flags, emit="obj", output_file=str(export_dir), export_symbol=export_sym),
                        )
                    else:
                        import triton.language as tl
                        from triton.compiler import ASTSource as _TritonASTSource

                        kwargs = ", ".join(
                            f"{k}={_format_constexpr_value(v)}" for k, v in sorted(art.constexprs.items())
                        )
                        call = (
                            f"{art.symbol}(ios, args, tileid, tilecnt, {kwargs})"
                            if kwargs
                            else f"{art.symbol}(ios, args, tileid, tilecnt)"
                        )
                        wrap_code = (
                            f"@triton.jit\n"
                            f"def {export_sym}(ios, args, tileid, tilecnt):\n"
                            f"    {call}\n"
                        )
                        wrap_path = export_dir / f"{export_sym}_wrap.py"
                        wrap_path.write_text(wrap_code, encoding="utf-8")
                        wrap_ns: dict[str, Any] = {
                            "__name__": f"_mk_op_{export_sym}",
                            "triton": triton,
                            "tl": tl,
                            art.symbol: op_fn,
                        }
                        exec(compile(wrap_code, str(wrap_path), "exec"), wrap_ns)
                        op_ast = _TritonASTSource(wrap_ns[export_sym], mk_sig)
                        lib = triton.compile(
                            op_ast,
                            target=op_target,
                            options=dict(op_flags, emit="obj", output_file=str(export_dir), export_symbol=export_sym),
                        )
                    dev_fn = DeviceFunction(lib, art.core_mode, op_target.arch)
                    tla_bindings[f"_export_{export_sym}"] = dev_fn
                    rewritten_arts[idx] = _dc_replace(
                        art,
                        source_kind="exported_symbol",
                        symbol=export_sym,
                        library_path=str(dev_fn.library.object_file),
                        compiler_options={},
                    )
                    tla_rewritten = True

                # Check whether installed megakernel device bitcode exports dtile_dc_preload.
                eff_preload: Optional[bool] = None
                if self.launch_spec.backend == "decentralized":
                    want_preload = bool(self.launch_spec.schedule.control_metadata.get("enable_task_preload", True))
                    if want_preload and not _device_bitcode_supports_symbol(arch, b"dtile_dc_preload"):
                        eff_preload = False
                        self._native_enable_task_preload = False
                    else:
                        eff_preload = want_preload
                        self._native_enable_task_preload = want_preload

                if tla_rewritten or (eff_preload is False):
                    native_spec = _dc_replace(self.launch_spec, linked_artifacts=tuple(rewritten_arts))
                    native_source = (
                        generate_decentralized_worker_source(native_spec, enable_task_preload=eff_preload)
                        if native_spec.backend == "decentralized"
                        else generate_aicpu_dispatch_source(native_spec)
                    )
                    import triton.language as tl

                    ns: dict[str, Any] = {"__name__": f"_mk_target_{native_spec.image_identity}"}
                    for k, v in self.bind_exported_symbols(arch=arch).items():
                        ns[k] = tl.constexpr(v)
                    for k, v in tla_bindings.items():
                        ns[k] = tl.constexpr(v)
                    native_path = (
                        str(Path(self.artifact_path).with_suffix(".native.py"))
                        if self.artifact_path
                        else f"<mk_target_native_{native_spec.image_identity}>"
                    )
                    if self.artifact_path:
                        Path(native_path).write_text(native_source, encoding="utf-8")
                    exec(compile(native_source, native_path, "exec"), ns)
                    entry_fn = ns[self.entry_symbol]
                else:
                    entry_fn = base_ns[self.entry_symbol]

                ast_src, compile_options = build_compile_ast_source(
                    native_spec, entry_fn, enable_task_preload_override=eff_preload
                )
                # Triton's AscendBackend device_object.get_objects() expects SHA-256 hex digests
                # registered by DeviceFunction.__post_init__ (cache_import), not raw filesystem paths.
                if "extern_device_objects" in compile_options:
                    all_dev_fns = {
                        **self.bind_exported_symbols(arch=arch),
                        **tla_bindings,
                    }
                    path_to_digest = {
                        str(df.library.object_file): str(df.content_hash)
                        for df in all_dev_fns.values()
                        if hasattr(df, "content_hash") and hasattr(df, "library")
                    }
                    sym_to_digest = {
                        str(df.symbol): str(df.content_hash)
                        for df in all_dev_fns.values()
                        if hasattr(df, "content_hash")
                    }
                    raw_objs = compile_options["extern_device_objects"]
                    resolved_digests: list[str] = []
                    for obj in raw_objs:
                        d = path_to_digest.get(str(obj))
                        if d is None:
                            # Match by stem/symbol or pass through if already a 64-char hex digest.
                            s = str(obj)
                            if len(s) == 64 and all(c in "0123456789abcdefABCDEF" for c in s):
                                d = s
                            else:
                                d = sym_to_digest.get(Path(s).stem)
                        if d is not None and d not in resolved_digests:
                            resolved_digests.append(d)
                    if resolved_digests:
                        compile_options["extern_device_objects"] = tuple(resolved_digests)
                    else:
                        compile_options.pop("extern_device_objects", None)
                compiled = triton.compile(ast_src, target=target, options=compile_options)

            self._native_compile_count += 1
            self._compiled_artifact = compiled

            if self.launch_spec.backend == "aicpu":
                mix_mode = getattr(getattr(compiled, "metadata", None), "mix_mode", None)
                if mix_mode in ("aic", "aiv", "mix"):
                    self._compiled_kernel_type = {"aic": 0, "aiv": 1, "mix": 2}[str(mix_mode)]
                meta_group = getattr(compiled, "metadata_group", None)
                if isinstance(meta_group, Mapping):
                    npubin_path = next(
                        (str(p) for k, p in meta_group.items() if str(k).endswith(".npubin")),
                        None,
                    )
                    if not npubin_path:
                        raise RuntimeError(
                            f"AICPU native compile produced no .npubin in metadata_group: {sorted(meta_group)}"
                        )
                    self._compiled_object_path = npubin_path
                elif isinstance(compiled, (str, os.PathLike)):
                    self._compiled_object_path = os.fspath(compiled)
                else:
                    raise RuntimeError(
                        f"AICPU native compile returned unexpected artifact type {type(compiled).__name__}"
                    )
                return self._compiled_object_path

            if self.launch_spec.backend == "decentralized":
                self._compiled_decentralized_kernel = compiled
                return compiled

            raise ValueError(f"unsupported backend: {self.launch_spec.backend!r}")

    def prepare_instance(
        self,
        payload: Any,
        stream_id: int,
        *,
        instance_state: dict[str, Any],
        arch: str = "Ascend950DT",
        launcher_factory: Optional[Callable[[], Any]] = None,
        compile_fn: Optional[Callable[[Any, Any, dict[str, Any]], Any]] = None,
    ) -> dict[str, Any]:
        """Precompile device binary and build/seed stable per-instance native identity BEFORE freeze()."""
        import torch

        dev_id = int(torch.npu.current_device()) if (launcher_factory is None and compile_fn is None and hasattr(torch, "npu")) else 0
        self.prepare_native_binary(arch=arch, compile_fn=compile_fn)

        if self.launch_spec.backend == "decentralized":
            report = {
                "backend": "decentralized",
                "device_id": dev_id,
                "grid_dim": int(payload.grid_dim),
                "expected_gen": int(instance_state.get("expected_gen", 0)),
                "aic_context": None,
                "aic_stream": int(stream_id),
            }
            instance_state["prepared_report"] = report
            return report

        if self.launch_spec.backend == "aicpu":
            obj_path = self._compiled_object_path
            assert obj_path is not None
            native_sess = instance_state.get("native_session")
            if native_sess is None:
                graph_path, tilegraph_path = self.write_instance_graphs(payload, instance_state)
                if launcher_factory is not None:
                    launcher = launcher_factory()
                else:
                    ensure_mega_backend_registered()
                    from triton.backends import backends as triton_backends

                    mega_backend = triton_backends.get(MEGA_BACKEND)
                    if mega_backend is None:
                        raise RuntimeError(
                            "AICPU native launch requires the 'npu-mega' Triton backend driver to be registered"
                        )
                    launcher = mega_backend.driver().launcher_cls()
                build_kw = self.build_aicpu_driver_kwargs(
                    payload,
                    dev_id,
                    object_path=obj_path,
                    graph_path=graph_path,
                    tilegraph_path=tilegraph_path,
                )
                native_sess = launcher.build(**build_kw)
                instance_state["native_session"] = native_sess
                instance_state["build_count"] = int(instance_state.get("build_count", 0)) + 1
                instance_state["bound_generation"] = int(instance_state.get("generation", 0))
                instance_state["bound_external_ptrs"] = dict(getattr(payload, "external_slot_pointers", {}))
                instance_state["graph_path"] = graph_path
                instance_state["tilegraph_path"] = tilegraph_path
            sess_rep = native_sess.runtime_report() if hasattr(native_sess, "runtime_report") else {}
            report = {
                "backend": "aicpu",
                "device_id": int(sess_rep.get("device_id", dev_id)),
                "block_dim": int(payload.block_dim),
                "aic_context": sess_rep.get("aic_context", getattr(native_sess, "aic_context", None)),
                "aic_stream": sess_rep.get("aic_stream", int(stream_id)),
                "host_staging": sess_rep.get("host_staging"),
                "profile_metadata": None,
            }
            instance_state["prepared_report"] = report
            return report

        raise ValueError(f"unsupported backend: {self.launch_spec.backend!r}")

    def write_instance_graphs(self, payload: Any, instance_state: dict[str, Any]) -> tuple[str, str]:
        """Atomically write per-instance binary OPGRAPH\\0 and TILEGRPH v2 files (single path per instance, zero accumulation)."""
        raw_og = getattr(payload, "opgraph_bytes", b"")
        raw_tg = getattr(payload, "tilegraph_bytes", b"")
        if not raw_og or not raw_og.startswith(b"OPGRAPH\x00"):
            raise ValueError("AICPU payload missing valid binary OPGRAPH\\0 bytes")
        if not raw_tg or not raw_tg.startswith(b"TILEGRPH"):
            raise ValueError("AICPU payload missing valid binary TILEGRPH bytes")
        inst_tag = instance_state.get("instance_id", id(instance_state))
        out_dir = Path(self.artifact_path).parent if self.artifact_path else Path(os.path.join("/tmp", "mk_target_opgraph"))
        out_dir.mkdir(parents=True, exist_ok=True)
        graph_path = out_dir / f"{self.launch_spec.image_identity}.inst_{inst_tag}.opgraph"
        tile_path = out_dir / f"{self.launch_spec.image_identity}.inst_{inst_tag}.tilegraph"
        for dst, blob in ((graph_path, raw_og), (tile_path, raw_tg)):
            tmp_path = out_dir / f"{dst.name}.{os.getpid()}.tmp"
            tmp_path.write_bytes(blob)
            os.replace(tmp_path, dst)
        return str(graph_path), str(tile_path)

    def __call__(
        self,
        payload: Any,
        stream_id: int,
        *,
        instance_state: Optional[dict[str, Any]] = None,
        profile_metadata: Optional[dict[str, Any]] = None,
        launcher_factory: Optional[Callable[[], Any]] = None,
        compile_fn: Optional[Callable[[Any, Any, dict[str, Any]], Any]] = None,
    ) -> tuple[AsyncCompletionHandle, dict[str, Any]]:
        """Launch on Ascend 950 NPU with real async completion handles, exact stream selection, and in-place rebind."""
        import torch

        state = instance_state if instance_state is not None else {}
        is_host_injected = launcher_factory is not None or compile_fn is not None
        has_ascendc = any(a.source_kind == "ascendc_extern" for a in self.launch_spec.linked_artifacts)
        if has_ascendc and not is_host_injected:
            from triton_dist.mega_kernel_ascend.kernels.ascendc.device import ensure_device_helpers_registered

            ensure_device_helpers_registered()

        if not is_host_injected:
            from triton.runtime.driver import driver as triton_driver

            active_target = triton_driver.active.get_current_target()
            arch = getattr(active_target, "arch", "Ascend950DT")
        else:
            arch = "Ascend950DT"

        dev_id = int(torch.npu.current_device()) if (not is_host_injected and hasattr(torch, "npu")) else 0

        if self.launch_spec.backend == "decentralized":
            compiled_kernel = self._compiled_decentralized_kernel
            if compiled_kernel is None:
                if state.get("frozen"):
                    raise DispatchNotPreparedError(
                        f"decentralized device kernel for {self.launch_spec.image_identity!r} was not prepared before freeze"
                    )
                compiled_kernel = self.prepare_native_binary(arch=arch, compile_fn=compile_fn)

            dev = torch.device(f"npu:{dev_id}") if not is_host_injected else torch.device("cpu")
            if payload.control_ios_buf is not None and getattr(payload.control_ios_buf, "device", None) != dev:
                raise RuntimeError(
                    f"decentralized control_ios_buf resides on {payload.control_ios_buf.device}, expected {dev}"
                )
            if payload.control_args_buf is not None and getattr(payload.control_args_buf, "device", None) != dev:
                raise RuntimeError(
                    f"decentralized control_args_buf resides on {payload.control_args_buf.device}, expected {dev}"
                )
            if not is_host_injected and hasattr(torch, "npu"):
                ext_stream = state.pop("_resolved_ext_stream", None)
                eff_sid = state.pop("_resolved_eff_stream_id", None)
                if ext_stream is None:
                    if int(stream_id) != 0 and hasattr(torch.npu, "ExternalStream"):
                        ext_stream = torch.npu.ExternalStream(int(stream_id))
                        eff_sid = int(stream_id)
                    else:
                        ext_stream = torch.npu.current_stream(dev_id)
                        eff_sid = int(ext_stream.npu_stream)
                    prev_ev = state.get("last_stream_event")
                    prev_eff_sid = state.get("last_eff_stream_id")
                    if prev_ev is not None and prev_eff_sid != eff_sid:
                        ext_stream.wait_event(prev_ev)
                with torch.npu.stream(ext_stream):
                    q_off = torch.tensor(payload.worker_queue_offsets, dtype=torch.int32, device=dev)
                    q_cnt = torch.tensor(payload.worker_queue_counts, dtype=torch.int32, device=dev)
                    flat_rows = [w for row in payload.task_table_rows for w in row]
                    t_rows = torch.tensor(flat_rows, dtype=torch.int64, device=dev)
                    deps = torch.tensor(payload.dep_slots, dtype=torch.int32, device=dev)
                    slot_stride = int(getattr(payload, "slot_stride", 16))
                    comp_elems = max(1, int(payload.num_completion_slots)) * slot_stride
                    comp = state.get("completion_buf")
                    if comp is None or int(comp.numel()) != comp_elems:
                        comp = torch.zeros((comp_elems,), dtype=torch.int32, device=dev)
                        state["completion_buf"] = comp
                    expected_gen = int(state.get("expected_gen", 0)) + 1
                    state["expected_gen"] = expected_gen
                    launch_args = self.build_decentralized_launch_args(
                        payload,
                        worker_queue_offsets=q_off,
                        worker_queue_counts=q_cnt,
                        task_table=t_rows,
                        dep_slots=deps,
                        completion_buf=comp,
                        expected_gen=expected_gen,
                    )
                    runtime_args = launch_args[:-3]
                    grid = (int(payload.grid_dim), 1, 1)
                    compiled_kernel[grid](*runtime_args)
                    ev = torch.npu.Event()
                    ev.record(ext_stream)
                state["last_stream_event"] = ev
                state["last_stream_id"] = int(stream_id)
                state["last_eff_stream_id"] = int(eff_sid)
                async_handle = AsyncCompletionHandle(query_fn=ev.query, sync_fn=ev.synchronize)
            else:
                eff_sid = state.pop("_resolved_eff_stream_id", int(stream_id))
                state.pop("_resolved_ext_stream", None)
                already_synced = bool(state.pop("_cross_stream_synced", False))
                # Same-instance cross-stream ordering on host/injected path (if not already handled by executor):
                prev_handle = state.get("last_async_handle")
                prev_eff_sid = state.get("last_eff_stream_id")
                if not already_synced and prev_handle is not None and not prev_handle.is_complete:
                    if prev_eff_sid != eff_sid and hasattr(compiled_kernel, "wait_previous"):
                        compiled_kernel.wait_previous(int(eff_sid), prev_handle)
                    elif prev_eff_sid != eff_sid:
                        prev_handle.wait()
                q_off = torch.tensor(payload.worker_queue_offsets, dtype=torch.int32, device=dev)
                q_cnt = torch.tensor(payload.worker_queue_counts, dtype=torch.int32, device=dev)
                flat_rows = [w for row in payload.task_table_rows for w in row]
                t_rows = torch.tensor(flat_rows, dtype=torch.int64, device=dev)
                deps = torch.tensor(payload.dep_slots, dtype=torch.int32, device=dev)
                slot_stride = int(getattr(payload, "slot_stride", 16))
                comp_elems = max(1, int(payload.num_completion_slots)) * slot_stride
                comp = state.get("completion_buf")
                if comp is None or int(comp.numel()) != comp_elems:
                    comp = torch.zeros((comp_elems,), dtype=torch.int32, device=dev)
                    state["completion_buf"] = comp
                expected_gen = int(state.get("expected_gen", 0)) + 1
                state["expected_gen"] = expected_gen
                launch_args = self.build_decentralized_launch_args(
                    payload,
                    worker_queue_offsets=q_off,
                    worker_queue_counts=q_cnt,
                    task_table=t_rows,
                    dep_slots=deps,
                    completion_buf=comp,
                    expected_gen=expected_gen,
                )
                runtime_args = launch_args[:-3]
                grid = (int(payload.grid_dim),)
                if hasattr(compiled_kernel, "launch_async"):
                    ret = compiled_kernel.launch_async(grid, int(stream_id), *runtime_args)
                elif callable(getattr(compiled_kernel, "__getitem__", None)):
                    ret = compiled_kernel[grid](*runtime_args)
                else:
                    ret = compiled_kernel(grid, int(stream_id), *runtime_args)
                if isinstance(ret, AsyncCompletionHandle):
                    async_handle = ret
                elif hasattr(ret, "query") and hasattr(ret, "synchronize"):
                    async_handle = AsyncCompletionHandle(query_fn=ret.query, sync_fn=ret.synchronize)
                else:
                    async_handle = AsyncCompletionHandle()
                state["last_async_handle"] = async_handle
                state["last_stream_id"] = int(stream_id)
                state["last_eff_stream_id"] = int(eff_sid)
            report = {
                "backend": "decentralized",
                "device_id": dev_id,
                "grid_dim": int(payload.grid_dim),
                "expected_gen": expected_gen,
                "aic_context": None,
                "aic_stream": int(stream_id),
                "control_tables": (q_off, q_cnt, t_rows, deps, comp),
            }
            return async_handle, report

        if self.launch_spec.backend == "aicpu":
            obj_path = self._compiled_object_path
            if obj_path is None:
                if state.get("frozen"):
                    raise DispatchNotPreparedError(
                        f"AICPU device object for {self.launch_spec.image_identity!r} was not prepared before freeze"
                    )
                obj_path = self.prepare_native_binary(arch=arch, compile_fn=compile_fn)
            assert obj_path is not None

            cur_gen = int(state.get("generation", 0))
            native_sess = state.get("native_session")
            if native_sess is None:
                if state.get("frozen"):
                    raise DispatchNotPreparedError(
                        f"AICPU native Session for {self.launch_spec.image_identity!r} was not prepared before freeze"
                    )
                self.prepare_instance(
                    payload,
                    int(stream_id),
                    instance_state=state,
                    arch=arch,
                    launcher_factory=launcher_factory,
                    compile_fn=compile_fn,
                )
                native_sess = state["native_session"]
            elif state.get("bound_generation") != cur_gen:
                prev_ptrs = state.get("bound_external_ptrs", {})
                cur_ptrs = getattr(payload, "external_slot_pointers", {})
                cur_owners = getattr(payload, "external_slot_owners", {})
                changed_updates: dict[int, int] = {}
                changed_owners: dict[int, Any] = {}
                for ltid, ptr in cur_ptrs.items():
                    if prev_ptrs.get(ltid) != ptr:
                        changed_updates[int(ltid)] = int(ptr)
                        if ltid in cur_owners:
                            changed_owners[int(ltid)] = cur_owners[ltid]
                if changed_updates:
                    native_sess.update_external_addrs(changed_updates, changed_owners)
                    state["bound_external_ptrs"] = dict(cur_ptrs)
                state["bound_generation"] = cur_gen

            meta_out: Optional[dict[str, Any]] = {} if profile_metadata is None else profile_metadata
            eff_stream_addr = int(stream_id)
            if not is_host_injected and hasattr(torch, "npu") and eff_stream_addr == 0:
                eff_stream_addr = int(torch.npu.current_stream(dev_id).npu_stream)
            # Exact fixed pybind11 ABI: Session::run(stream_address, profile_metadata).
            run_ret = native_sess.run(eff_stream_addr, meta_out)
            if isinstance(run_ret, AsyncCompletionHandle):
                async_handle = run_ret
            elif hasattr(run_ret, "query") and hasattr(run_ret, "synchronize"):
                async_handle = AsyncCompletionHandle(query_fn=run_ret.query, sync_fn=run_ret.synchronize)
            elif not is_host_injected and hasattr(torch, "npu"):
                ext_stream = (
                    torch.npu.ExternalStream(eff_stream_addr)
                    if int(stream_id) != 0 and hasattr(torch.npu, "ExternalStream")
                    else torch.npu.current_stream(dev_id)
                )
                ev = torch.npu.Event()
                ev.record(ext_stream)
                async_handle = AsyncCompletionHandle(
                    query_fn=ev.query,
                    sync_fn=lambda _ev=ev, _sess=native_sess: (_ev.synchronize(), _sess.synchronize()),
                )
            elif hasattr(native_sess, "record_completion_handle"):
                async_handle = native_sess.record_completion_handle(int(stream_id))
            elif hasattr(native_sess, "synchronize"):
                async_handle = AsyncCompletionHandle(
                    query_fn=(native_sess.is_complete if hasattr(native_sess, "is_complete") else None),
                    sync_fn=native_sess.synchronize,
                )
            else:
                async_handle = AsyncCompletionHandle()

            sess_rep = native_sess.runtime_report() if hasattr(native_sess, "runtime_report") else {}
            report = {
                "backend": "aicpu",
                "device_id": int(sess_rep.get("device_id", dev_id)),
                "block_dim": int(payload.block_dim),
                "aic_context": sess_rep.get("aic_context", getattr(native_sess, "aic_context", None)),
                "aic_stream": sess_rep.get("aic_stream", int(stream_id)),
                "host_staging": sess_rep.get("host_staging"),
                "profile_metadata": meta_out if meta_out else None,
            }
            return async_handle, report
        raise ValueError(f"unsupported backend: {self.launch_spec.backend!r}")


@dataclass(frozen=True)
class CompiledImage:
    """First-class L1-B linked/compiled device image produced by CompiledImageCache."""

    image_identity: str
    backend: str
    entry_symbol: str
    worker_source: str
    exported_libraries: tuple[str, ...]
    artifact_path: Optional[str] = None
    callable_handle: Optional[Callable[..., Any]] = None
    num_ops: int = 0
    block_dim: int = 0

    @property
    def is_executable(self) -> bool:
        return callable(self.callable_handle)

    def runtime_report(self) -> dict[str, Any]:
        return {
            "graph_id": self.image_identity,
            "image_identity": self.image_identity,
            "backend": self.backend,
            "entry_symbol": self.entry_symbol,
            "op_len": self.num_ops,
            "block_dim": self.block_dim,
            "device_graphs": 1,
            "exported_libraries": list(self.exported_libraries),
            "artifact_path": self.artifact_path,
            "executable": self.is_executable,
        }

    def compilation_report(self) -> dict[str, Any]:
        return {
            "image_identity": self.image_identity,
            "backend": self.backend,
            "entry_symbol": self.entry_symbol,
            "artifact_path": self.artifact_path,
            "exported_libraries": list(self.exported_libraries),
            "executable": self.is_executable,
        }


def compile_launch_spec_image(
    launch_spec: LaunchSpec,
    source: str,
    *,
    cache_root: Optional[Path] = None,
) -> CompiledImage:
    """Link, syntax-verify, materialize, and construct an executable NativeAscendLauncher."""
    ast.parse(source)
    exported_libs = tuple(
        sorted({a.library_path for a in launch_spec.linked_artifacts if a.library_path})
    )
    for art in launch_spec.linked_artifacts:
        if art.source_kind == "exported_symbol":
            if not art.library_path:
                raise ValueError(
                    f"exported_symbol artifact {art.variant_id!r} ({art.symbol!r}) missing library_path"
                )
            if f"_export_{art.symbol}" not in source:
                raise ValueError(
                    f"linked worker source missing exported symbol arm _export_{art.symbol}"
                )
    entry_sym = (
        "kernel"
        if launch_spec.backend == "aicpu"
        else "decentralized_worker_kernel"
    )
    meta = launch_spec.schedule.control_metadata
    all_entries = (
        launch_spec.schedule.aicpu_tasks
        if launch_spec.backend == "aicpu"
        else tuple(e for q in launch_spec.schedule.worker_queues.values() for e in q)
    )
    num_ops = len({e.op_id for e in all_entries})
    if launch_spec.backend == "aicpu":
        block_dim = int(meta["num_core_groups"])
    else:
        launch_mode = str(meta.get("launch_mode", "mix"))
        block_dim = int(
            meta["num_core_groups"] if launch_mode == "mix" else meta.get("num_workers", len(launch_spec.schedule.worker_queues))
        )
    artifact_path: Optional[str] = None
    if cache_root is not None:
        out_dir = Path(cache_root) / launch_spec.backend
        out_dir.mkdir(parents=True, exist_ok=True)
        src_file = out_dir / f"{launch_spec.image_identity}.py"
        tmp_file = out_dir / f"{launch_spec.image_identity}.{os.getpid()}.tmp"
        tmp_file.write_text(source, encoding="utf-8")
        os.replace(tmp_file, src_file)
        manifest = {
            "image_identity": launch_spec.image_identity,
            "backend": launch_spec.backend,
            "entry_symbol": entry_sym,
            "num_ops": num_ops,
            "block_dim": block_dim,
            "exported_libraries": list(exported_libs),
            "expert_skip_groups": [list(g) for g in launch_spec.expert_skip_groups],
        }
        man_file = out_dir / f"{launch_spec.image_identity}.json"
        man_tmp = out_dir / f"{launch_spec.image_identity}.{os.getpid()}.json.tmp"
        man_tmp.write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")
        os.replace(man_tmp, man_file)
        artifact_path = str(src_file)
    launcher = NativeAscendLauncher(
        launch_spec=launch_spec,
        worker_source=source,
        entry_symbol=entry_sym,
        artifact_path=artifact_path,
        exported_libraries=exported_libs,
    )
    return CompiledImage(
        image_identity=launch_spec.image_identity,
        backend=launch_spec.backend,
        entry_symbol=entry_sym,
        worker_source=source,
        exported_libraries=exported_libs,
        artifact_path=artifact_path,
        callable_handle=launcher,
        num_ops=num_ops,
        block_dim=block_dim,
    )


class DispatchNotPreparedError(RuntimeError):
    """Raised when frozen/hot-path execution misses the compiled image cache."""


def _format_constexpr_value(val: Any) -> str:
    """Format a constexpr argument for generated Triton Python source.

    Strings prefixed with ``tl.`` are emitted as Triton dtype expressions;
    other strings are emitted as string literals.
    """
    if isinstance(val, str) and val.startswith("tl."):
        return val
    return repr(val)


def _format_worker_arm_lines(
    art: LinkedArtifactSpec,
    *,
    launch_mode: str,
    emit_mix_sync: bool,
    backend: str = "decentralized",
) -> list[str]:
    """Format one dispatch arm body for decentralized/AICPU megakernel entry points."""
    if art.source_kind == "exported_symbol":
        core_lines = [
            f"dl.ascend.mk_dispatch_arm_call(_export_{art.symbol}, [ios, args, tileid, tilecnt], bind_sub_block=-1)"
        ]
    elif art.source_kind == "ascendc_extern":
        raw_call = f"ascendc_device.call({art.symbol!r}, [ios, args, tileid, tilecnt])"
        if launch_mode == "mix" and art.core_mode == "aiv":
            core_lines = ['with al.scope(core_mode="vector"):', f"    {raw_call}"]
        elif launch_mode == "mix" and art.core_mode == "aic":
            core_lines = ['with al.scope(core_mode="cube"):', f"    {raw_call}"]
        else:
            core_lines = [raw_call]
    else:
        kwargs = ", ".join(
            f"{k}={_format_constexpr_value(v)}" for k, v in sorted(art.constexprs.items())
        )
        call = (
            f"{art.symbol}(ios, args, tileid, tilecnt, {kwargs})"
            if kwargs
            else f"{art.symbol}(ios, args, tileid, tilecnt)"
        )
        core_lines = [call]

    if backend == "aicpu":
        if art.core_mode == "mix":
            return ["mix_task_sync()", *core_lines]
        return core_lines

    if art.core_mode != "mix" or not emit_mix_sync or launch_mode != "mix":
        return core_lines
    return [
        "tl.debug_barrier()",
        "_mix_entry_sync()",
        "tl.debug_barrier()",
        *core_lines,
        "tl.debug_barrier()",
        "if USE_DCCI:",
        "    al.dcci(completion_ptr, 1, 0)",
        "    tl.debug_barrier()",
        "_mix_exit_sync()",
    ]


def _emit_worker_dispatch_tree(
    arts: list[tuple[int, LinkedArtifactSpec]],
    indent: str,
    lines: list[str],
    *,
    launch_mode: str,
    emit_mix_sync: bool,
    dispatch_var: str = "variant_idx",
    backend: str = "decentralized",
) -> None:
    """Emit a balanced binary-tree dispatch over ``dispatch_var`` inside the device worker loop."""
    if not arts:
        lines.append(f"{indent}pass")
        return
    if len(arts) <= 4:
        for idx, (op_idx, art) in enumerate(arts):
            kw = "if" if idx == 0 else "elif"
            lines.append(f"{indent}{kw} {dispatch_var} == {op_idx}:")
            for stmt in _format_worker_arm_lines(
                art, launch_mode=launch_mode, emit_mix_sync=emit_mix_sync, backend=backend
            ):
                lines.append(f"{indent}    {stmt}")
        return
    mid = len(arts) // 2
    pivot = arts[mid][0]
    lines.append(f"{indent}if {dispatch_var} < {pivot}:")
    _emit_worker_dispatch_tree(
        arts[:mid],
        indent + "    ",
        lines,
        launch_mode=launch_mode,
        emit_mix_sync=emit_mix_sync,
        dispatch_var=dispatch_var,
        backend=backend,
    )
    lines.append(f"{indent}else:")
    _emit_worker_dispatch_tree(
        arts[mid:],
        indent + "    ",
        lines,
        launch_mode=launch_mode,
        emit_mix_sync=emit_mix_sync,
        dispatch_var=dispatch_var,
        backend=backend,
    )


def generate_decentralized_worker_source(
    launch_spec: LaunchSpec,
    *,
    emit_mix_sync: bool = True,
    enable_task_preload: Optional[bool] = None,
) -> str:
    """Generate the complete self-contained AICPU-free resident-worker `@triton_dist.jit` kernel.

    Matches the Ascend 950 8-word ``task_table`` + ``dep_slots`` + ``completion_buf`` ABI
    with explicit symbol imports only (zero wildcard imports).
    """
    if launch_spec.backend != "decentralized":
        raise ValueError(
            f"generate_decentralized_worker_source requires backend='decentralized', got {launch_spec.backend!r}"
        )
    if enable_task_preload is None:
        enable_task_preload = bool(launch_spec.schedule.control_metadata.get("enable_task_preload", True))
    explicit_imports: dict[str, set[str]] = {}
    indexed_arts: list[tuple[int, LinkedArtifactSpec]] = []
    for idx, art in enumerate(launch_spec.linked_artifacts):
        if art.source_kind not in ("inline_triton", "ascendc_extern", "exported_symbol"):
            raise ValueError(f"unsupported source_kind: {art.source_kind!r}")
        for req in art.required_symbols:
            if ":" not in req:
                raise ValueError(f"required_symbol must be 'module:symbol', got {req!r}")
            mod, sym = req.split(":", 1)
            if art.source_kind == "inline_triton":
                explicit_imports.setdefault(mod, set()).add(sym)
        indexed_arts.append((idx, art))

    launch_mode = str(launch_spec.schedule.control_metadata.get("launch_mode", "mix"))
    has_mix = any(art.core_mode == "mix" for _, art in indexed_arts)

    lines: list[str] = [
        f"# Auto-generated L1-B decentralized resident-worker kernel (image={launch_spec.image_identity}, mode={launch_mode})",
        "import triton",
        "import triton_dist",
        "import triton.language as tl",
        "import triton_dist.language as dl",
        "import triton.language.extra.cann.extension as al",
        "from triton_dist.mega_kernel_ascend.kernels.ascendc import device as ascendc_device",
    ]
    for mod in sorted(explicit_imports):
        syms = ", ".join(sorted(explicit_imports[mod]))
        lines.append(f"from {mod} import {syms}")

    lines.extend([
        "",
        f"BACKEND = {launch_spec.backend!r}",
        f"LAUNCH_MODE = {launch_mode!r}",
        f"IMAGE_IDENTITY = {launch_spec.image_identity!r}",
        "",
    ])

    if launch_mode == "mix" and (has_mix or emit_mix_sync):
        lines.extend([
            "@triton_dist.jit",
            "def _mix_entry_sync():",
            '    with al.scope(core_mode="vector"):',
            '        al.sync_block_set("vector", "cube", 13, al.PIPE.PIPE_S, al.PIPE.PIPE_S)',
            '        al.sync_block_wait("cube", "vector", 12, al.PIPE.PIPE_S, al.PIPE.PIPE_S)',
            '    with al.scope(core_mode="cube"):',
            '        al.sync_block_wait("vector", "cube", 13, al.PIPE.PIPE_S, al.PIPE.PIPE_S)',
            '        al.sync_block_set("cube", "vector", 12, al.PIPE.PIPE_S, al.PIPE.PIPE_S)',
            "",
            "@triton_dist.jit",
            "def _mix_exit_sync():",
            '    with al.scope(core_mode="vector"):',
            '        al.sync_block_set("vector", "cube", 15, al.PIPE.PIPE_S, al.PIPE.PIPE_S)',
            '        al.sync_block_wait("cube", "vector", 14, al.PIPE.PIPE_S, al.PIPE.PIPE_S)',
            '    with al.scope(core_mode="cube"):',
            '        al.sync_block_wait("vector", "cube", 15, al.PIPE.PIPE_S, al.PIPE.PIPE_S)',
            '        al.sync_block_set("cube", "vector", 14, al.PIPE.PIPE_S, al.PIPE.PIPE_S)',
            "",
        ])

    lines.extend([
        "@triton_dist.jit",
        "def decentralized_worker_kernel(",
        "    worker_queue_offsets_ptr,",
        "    worker_queue_counts_ptr,",
        "    task_table_ptr,",
        "    dep_slots_ptr,",
        "    completion_ptr,",
        "    completion_addr,",
    ])
    if enable_task_preload:
        lines.append("    task_table_addr,")
    lines.extend([
        "    expected_gen,",
        "    SLOT_STRIDE: tl.constexpr,",
        "    USE_DCCI: tl.constexpr,",
        "    ENABLE_TASK_PRELOAD: tl.constexpr,",
        "):",
        "    worker_id = dl.ascend.global_block_idx_mix()" if launch_mode == "mix" else "    worker_id = tl.program_id(0)",
    ])
    if launch_mode == "mix":
        lines.extend([
            '    with al.scope(core_mode="vector"):',
            "        _sub_vec_guard = al.sub_vec_id().to(tl.int32)",
            '        al.compile_hint(_sub_vec_guard, "DO_NOT_DCE")',
        ])
    lines.extend([
        "    q_start = tl.load(worker_queue_offsets_ptr + worker_id)",
        "    q_count = tl.load(worker_queue_counts_ptr + worker_id)",
        "    i = tl.cast(0, tl.int32)",
        "    while i < q_count:",
        "        entry_base = task_table_ptr + (q_start + i) * 8",
        "        variant_idx = tl.load(entry_base + 0).to(tl.int32)",
        "        ios = tl.load(entry_base + 1).to(tl.uint64)",
        "        args = tl.load(entry_base + 2).to(tl.uint64)",
        "        tileid = tl.load(entry_base + 3).to(tl.int32)",
        "        tilecnt = tl.load(entry_base + 4).to(tl.int32)",
        "        dep_start = tl.load(entry_base + 5).to(tl.int32)",
        "        dep_end = tl.load(entry_base + 6).to(tl.int32)",
        "        pub_slot = tl.load(entry_base + 7).to(tl.int32)",
        "        if dep_start < dep_end:",
        "            d = dep_start",
        "            while d < dep_end:",
        "                slot_idx = tl.load(dep_slots_ptr + d)",
        "                slot_addr = completion_addr.to(tl.uint64) + slot_idx.to(tl.uint64) * (SLOT_STRIDE * 4)",
        '                val = ascendc_device.call("dtile_ld_dev_u32", [slot_addr], ret_dtype=tl.int32)',
        "                while val != expected_gen:",
        '                    val = ascendc_device.call("dtile_ld_dev_u32", [slot_addr], ret_dtype=tl.int32)',
        '                    al.compile_hint(val, "DO_NOT_DCE")',
        "                d = d + 1",
        "            tl.debug_barrier()",
        "            if USE_DCCI:",
        "                al.dcci(completion_ptr, 1, 0)",
        "                tl.debug_barrier()",
    ])
    if enable_task_preload:
        lines.extend([
            "        if ENABLE_TASK_PRELOAD:",
            "            if i + 1 < q_count:",
            "                _next_entry_addr = task_table_addr.to(tl.uint64) + (q_start + i + 1).to(tl.uint64) * 64",
            "                dl.ascend.dc_preload(_next_entry_addr, 0)",
        ])
    _emit_worker_dispatch_tree(
        indexed_arts,
        "        ",
        lines,
        launch_mode=launch_mode,
        emit_mix_sync=emit_mix_sync and launch_mode == "mix",
    )
    lines.extend([
        "        if pub_slot >= 0:",
        "            tl.debug_barrier()",
        "            if USE_DCCI:",
        "                al.dcci(completion_ptr, 1, 0)",
        "                tl.debug_barrier()",
        "            pub_addr = completion_addr.to(tl.uint64) + pub_slot.to(tl.uint64) * (SLOT_STRIDE * 4)",
        '            ascendc_device.call("dtile_st_dev_u32", [pub_addr, expected_gen])',
        "        i = i + 1",
    ])
    return "\n".join(lines) + "\n"


def generate_aicpu_dispatch_source(
    launch_spec: LaunchSpec,
    *,
    pre_dispatch: Optional[bool] = None,
    profile_aicore: Optional[bool] = None,
    aligned_profile: Optional[bool] = None,
) -> str:
    """Generate the AICPU megakernel device worker matching the Ascend ctxData ring, pre-dispatch, and Metrics ABI."""
    if launch_spec.backend != "aicpu":
        raise ValueError(
            f"generate_aicpu_dispatch_source requires backend='aicpu', got {launch_spec.backend!r}"
        )
    eff_pre = pre_dispatch_enabled() if pre_dispatch is None else bool(pre_dispatch)
    eff_prof = aicore_profile_enabled() if profile_aicore is None else bool(profile_aicore)
    eff_aligned = (aligned_profile_enabled() if aligned_profile is None else bool(aligned_profile)) and eff_prof

    explicit_imports: dict[str, set[str]] = {}
    indexed_arts: list[tuple[int, LinkedArtifactSpec]] = []
    has_ascendc = False
    has_mix = False
    exported_libs: list[tuple[str, str]] = []
    for idx, art in enumerate(launch_spec.linked_artifacts):
        if art.source_kind not in ("inline_triton", "ascendc_extern", "exported_symbol"):
            raise ValueError(f"unsupported source_kind: {art.source_kind!r}")
        if art.source_kind == "ascendc_extern":
            has_ascendc = True
        if art.source_kind == "exported_symbol":
            exported_libs.append((art.symbol, art.library_path or ""))
        if art.core_mode == "mix":
            has_mix = True
        for req in art.required_symbols:
            if ":" not in req:
                raise ValueError(f"required_symbol must be 'module:symbol', got {req!r}")
            mod, sym = req.split(":", 1)
            if art.source_kind == "inline_triton":
                explicit_imports.setdefault(mod, set()).add(sym)
        indexed_arts.append((idx, art))

    device_helper_imports: list[str] = []
    if eff_pre:
        device_helper_imports.extend(("mk_sync_wait", "notify_downstream"))
    if eff_aligned:
        device_helper_imports.extend(("profile_clock", "profile_record", "profile_finish"))
    elif eff_prof:
        device_helper_imports.extend(("profile_begin", "profile_end", "profile_finish"))

    lines: list[str] = [
        f"# Auto-generated L1-B AICPU device worker kernel (image={launch_spec.image_identity})",
        "import triton",
        "import triton_dist",
        "import triton.language as tl",
        "import triton_dist.language as dl",
        "import triton.language.extra.cann.extension as al",
        "from triton_dist.mega_kernel_ascend.kernels.task_context_blade import (",
        "    COND_STEP_COMPLETION_ONLY,",
        "    COND_STEP_PRE_NOTIFY_AND_COMPLETION,",
        "    Context,",
        "    QUIT_OPCODE,",
        "    STAGE_READY,",
        "    STAGE_START,",
        "    STAGE_START_LOOP,",
        "    TASK_RING_SIZE,",
        "    global_block_idx,",
        "    global_block_idx_mix,",
        "    query_ts_condition,",
        "    wait_ts_ready,",
        ")",
    ]
    if device_helper_imports:
        lines.append(
            "from triton_dist.mega_kernel_ascend.kernels.ascendc.device import ("
            + ", ".join(device_helper_imports)
            + ")"
        )
    if has_ascendc:
        lines.append("from triton_dist.mega_kernel_ascend.kernels.ascendc import device as ascendc_device")
    for mod in sorted(explicit_imports):
        syms = ", ".join(sorted(explicit_imports[mod]))
        lines.append(f"from {mod} import {syms}")
    lines.extend([
        "",
        f"BACKEND = {launch_spec.backend!r}",
        f"IMAGE_IDENTITY = {launch_spec.image_identity!r}",
        f"PRE_DISPATCH = {eff_pre!r}",
        f"PROFILE_AICORE = {eff_prof!r}",
        f"ALIGNED_PROFILE = {eff_aligned!r}",
    ])
    if exported_libs:
        lines.append(f"EXPORTED_LIBRARIES = {tuple(exported_libs)!r}")
    lines.append("")
    if has_mix:
        lines.extend([
            "@triton_dist.jit",
            "def mix_task_sync():",
            "    tl.debug_barrier()",
            '    with al.scope(core_mode="vector"):',
            '        al.sync_block_set("vector", "cube", 15, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_S)',
            '        al.sync_block_wait("cube", "vector", 14, al.PIPE.PIPE_S, al.PIPE.PIPE_S)',
            '    with al.scope(core_mode="cube"):',
            '        al.sync_block_wait("vector", "cube", 15, al.PIPE.PIPE_S, al.PIPE.PIPE_S)',
            '        al.sync_block_set("cube", "vector", 14, al.PIPE.PIPE_FIX, al.PIPE.PIPE_S)',
            "    tl.debug_barrier()",
            "",
        ])
    lines.extend([
        "@triton_dist.jit",
        "def kernel(ctxData):",
        "    ctx = Context(ctxData)",
        "    block_idx = global_block_idx_mix()",
        "    lctx = ctx.scoreboard_ref(block_idx)",
        "    lctx.set_core_id(al.physical_core_id())",
        "    lctx.set_block_id(global_block_idx())",
        "    lctx.set_sub_block_id(al.sub_vec_id())",
        "    lctx.set_global_block_id(block_idx)",
        "    lctx.reset()",
    ])
    if eff_prof:
        lines.extend([
            "    profile_metrics = ctx.profile_metrics_ref(block_idx)",
            "    profile_count = tl.full((), 0, tl.int32)",
        ])
        if eff_aligned:
            lines.append("    profile_capture = ctx.profile_capture_enabled()")
    lines.extend([
        "    lctx.set_status(STAGE_START)",
        "    lctx.wait()",
        "    lctx.set_status(STAGE_READY)",
        "    lctx.set_status(STAGE_START_LOOP)",
        "    wait_ts_ready()",
        "    cond_addr = tl.load((lctx.v_ref.to(tl.uint64) + lctx.COND_ADDR_OFFSET).to(tl.pointer_type(tl.uint64)))",
        "    ring_idx = tl.cast(0, tl.uint64)",
        "    running = True",
    ])
    if eff_pre:
        lines.append("    counters = ctx.counters_base()")
    lines.extend([
        "    dmb_low = tl.cast(0, tl.int32)",
        "    while running:",
        "        if ring_idx == dmb_low:",
        "            dmb = query_ts_condition()",
        "            dmb_low = (dmb & 0xFFFFFFFF).to(tl.int32)",
        "        if ring_idx != dmb_low:",
        "            idx = ring_idx % TASK_RING_SIZE",
        "            ring = lctx.fetch_task(idx)",
        "            header = ring.get_dispatch_header()",
        "            op_id = (header >> 48).to(tl.int32)",
        "            ring_idx = ring_idx + 1",
        "            if op_id == QUIT_OPCODE:",
        "                running = False",
        "            else:",
        "                tileid = ((header >> 32) & 0xFFFF).to(tl.int32)",
        "                tilecnt = ((header >> 16) & 0xFFFF).to(tl.int32)",
        "                dispatch_type = ring.get_dispatch_type()",
        "                ios = ctxData + ring.args_offset()",
        "                data = ring.get_data()",
        "                if data != 0:",
        "                    args = data",
        "                else:",
        "                    args = (ctxData + ring.tiling_offset()).to(tl.uint64)",
    ])
    if eff_pre:
        lines.extend([
            "                depend_info = ring.depend_info()",
            "                launch_meta = ring.launch_meta()",
            "                sync_meta = (launch_meta >> 32).to(tl.uint32)",
            f"                pre_notify = (depend_info != 0) & ((sync_meta & {TASK_SYNC_NEXT_SKIP_MASK}) == 0)",
            "                mk_sync_wait(counters, depend_info, sync_meta)",
            "                if pre_notify:",
            "                    lctx.notify_cond(COND_STEP_COMPLETION_ONLY, cond_addr)",
        ])
    lines.append("                dl.ascend.dcci(lctx.v_ref, 1, 0)")
    if eff_aligned:
        lines.extend([
            "                profile_start = tl.full((), 0, tl.int64)",
            "                if profile_capture:",
            "                    profile_start = profile_clock()",
        ])
    elif eff_prof:
        lines.append("                profile_begin(profile_metrics, profile_count, op_id, tileid)")
    _emit_worker_dispatch_tree(
        indexed_arts,
        "                ",
        lines,
        launch_mode="mix",
        emit_mix_sync=False,
        dispatch_var="dispatch_type",
        backend="aicpu",
    )
    lines.append("                tl.debug_barrier()")
    if eff_aligned:
        lines.extend([
            "                profile_stop = tl.full((), 0, tl.int64)",
            "                if profile_capture:",
            "                    profile_stop = profile_clock()",
        ])
    elif eff_prof:
        lines.extend([
            "                profile_end(profile_metrics, profile_count)",
            "                profile_count += 1",
        ])
    if eff_pre:
        lines.extend([
            "                if pre_notify:",
            "                    lctx.notify_cond(COND_STEP_COMPLETION_ONLY, cond_addr)",
            "                else:",
            "                    lctx.notify_cond(COND_STEP_PRE_NOTIFY_AND_COMPLETION, cond_addr)",
            f"                dep_count = (sync_meta >> {TASK_SYNC_DEP_COUNT_SHIFT}) & {TASK_SYNC_DEP_COUNT_MASK}",
            "                notify_downstream(depend_info, dep_count, counters)",
        ])
    else:
        lines.append("                lctx.notify_cond(COND_STEP_COMPLETION_ONLY, cond_addr)")
    if eff_aligned:
        lines.extend([
            "                if profile_capture:",
            "                    profile_record(profile_metrics, profile_count, op_id, tileid, profile_start, profile_stop)",
            "                    profile_count += 1",
        ])
    lines.append("    lctx.set_lastInfo(ctx.opcontext_ref(0).addr())")
    if eff_aligned:
        lines.extend([
            "    if profile_capture:",
            "        profile_finish(profile_metrics, profile_count)",
        ])
    elif eff_prof:
        lines.append("    profile_finish(profile_metrics, profile_count)")
    lines.append("    lctx.quit()")
    return "\n".join(lines) + "\n"


def generate_backend_kernel_source(launch_spec: LaunchSpec) -> str:
    """Emit the complete backend-specific kernel source for decentralized or AICPU execution."""
    if launch_spec.backend == "decentralized":
        return generate_decentralized_worker_source(launch_spec)
    if launch_spec.backend == "aicpu":
        return generate_aicpu_dispatch_source(launch_spec)
    raise ValueError(f"unsupported backend: {launch_spec.backend!r}")


def dispatch_image_key(
    launch_spec: LaunchSpec,
    source: str,
    *,
    toolchain_identity: str,
    extra_options: Mapping[str, Any] = (),
) -> str:
    """Compute deterministic cache identity covering source, artifact content digests, toolchain, and options."""
    opts_repr = repr(sorted(dict(extra_options).items())) if isinstance(extra_options, Mapping) else "[]"

    def _lib_digest(lib_path: Optional[str]) -> str:
        if not lib_path:
            return ""
        p = Path(lib_path)
        if p.is_file():
            return hashlib.sha256(p.read_bytes()).hexdigest()
        return str(lib_path)

    arts_repr = repr(
        tuple(
            (
                a.variant_id,
                a.symbol,
                a.core_mode,
                a.source_kind,
                a.required_symbols,
                _lib_digest(a.library_path),
                sorted(a.compiler_options.items()),
            )
            for a in launch_spec.linked_artifacts
        )
    )
    payload = "\0".join((launch_spec.backend, launch_spec.image_identity, toolchain_identity, opts_repr, arts_repr, source))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@contextmanager
def cross_process_compile_lock(cache_root: Path, artifact_key: str):
    """Serialize identical cold compilations across processes sharing ``cache_root`` via flock."""
    digest = hashlib.sha256(artifact_key.encode("utf-8")).hexdigest()
    lock_dir = Path(os.path.realpath(str(cache_root))) / ".td_compile_locks"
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


class CompiledImageCache:
    """Thread-safe + cross-process locked compiled image cache with freeze-mode support."""

    def __init__(self, cache_root: Optional[Path] = None) -> None:
        self._cache_root = Path(cache_root) if cache_root is not None else None
        self._lock = threading.RLock()
        self._entries: dict[str, Any] = {}

    def get_or_compile(
        self,
        key: str,
        compile_fn: Callable[[], Any],
        *,
        require_cached: bool = False,
    ) -> tuple[Any, bool]:
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None:
                return hit, True
            if require_cached:
                raise DispatchNotPreparedError(
                    f"dispatch image {key!r} was not prepared before freeze; hot-path compilation is disabled"
                )
        if self._cache_root is not None:
            with cross_process_compile_lock(self._cache_root, key):
                with self._lock:
                    hit = self._entries.get(key)
                    if hit is not None:
                        return hit, True
                compiled = compile_fn()
                with self._lock:
                    self._entries[key] = compiled
        else:
            compiled = compile_fn()
            with self._lock:
                self._entries[key] = compiled
        return compiled, False

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
