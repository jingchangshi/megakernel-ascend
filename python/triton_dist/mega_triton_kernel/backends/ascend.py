# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Ascend NPU backend implementation for decentralized ``mega_triton_kernel``.

Uses core-affine AIC/AIV scheduling (``enque_tasks_ascend``), Ascend MIX code
generation (``make_mega_kernel_src_ascend``), backend-scoped registry overrides
(never mutating GPU defaults), and the shared ``MegaKernelBackend`` /
``compile_dispatch`` compilation pipeline from ``mega_kernel_ascend.models_blade.compiler``.
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import logging
import os
import sys
import tempfile
from types import ModuleType
from typing import Iterator, List

import torch
import triton
from triton.compiler import ASTSource

from ..core.registry import registry
from ..core.scheduler import enque_tasks_ascend, resolve_core_type
from ..core.task_base import DeviceProp, TaskBase
from .base import DeviceBackend

_LOGGER = logging.getLogger(__name__)

# Runtime ABI of Ascend MEGA_TRITON_KERNEL (6 device pointers + 2 runtime i32
# scalars: INT_PER_TASK and num_active_blocks). Protocol/hardware constants
# (SCOREBOARD_DEP_STRIDE, ASCEND_SCOREBOARD_SLOT_STRIDE) and host-precomputed
# task_sb_base remove MAX_TASK_ID / MAX_NUM_TILES_PER_OP from the signature so
# dynamic shapes/batches/tile counts hit compile_dispatch with zero recompiles.
_SCOREBOARD_KERNEL_SIGNATURE = {
    "aic_wq": "*u32",
    "aiv_wq": "*u32",
    "aic_counts": "*i32",
    "aiv_counts": "*i32",
    "scoreboard_ptr": "*i32",
    "task_deps_ptr": "*i32",
    "INT_PER_TASK": "i32",
    "num_active_blocks": "i32",
}

_ASCEND_OVERRIDES_REGISTERED = False
_TRITON_DIST_JIT_COMPAT_APPLIED = False


def _ascend_linear_config_factory(**kwargs):
    from ..tasks.linear import LinearConfig

    default = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 128,
        "NUM_STAGES": 1,
    }
    default.update(kwargs)
    return LinearConfig(**default)


def _ascend_mlp_fc1_config_factory(**kwargs):
    from ..tasks.linear import MLPFC1Config

    default = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 256,
        "BLOCK_SIZE_K": 256,
        "NUM_STAGES": 1,
    }
    default.update(kwargs)
    return MLPFC1Config(**default)


def _ascend_mlp_fc2_config_factory(**kwargs):
    from ..tasks.linear import MLPFC2Config

    default = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 256,
        "BLOCK_SIZE_K": 256,
        "NUM_STAGES": 1,
    }
    default.update(kwargs)
    return MLPFC2Config(**default)


def _ascend_codegen_mlp_fc2(task) -> str:
    config = task.config
    return f"""
fc2_task_compute(task_base_info, scoreboard, BLOCK_SIZE_M={config.BLOCK_SIZE_M}, BLOCK_SIZE_N={config.BLOCK_SIZE_N},
                BLOCK_SIZE_K={config.BLOCK_SIZE_K}, NUM_STAGES={config.NUM_STAGES})
"""


def register_ascend_task_overrides() -> None:
    """Register Ascend-only config/codegen overrides in ``registry`` (idempotent).

    Uses ``registry.register_backend_override("npu", ...)`` so CUDA defaults in
    ``registry._config_factories`` / ``registry._codegens`` remain untouched.
    """
    global _ASCEND_OVERRIDES_REGISTERED
    if _ASCEND_OVERRIDES_REGISTERED:
        return

    from ..tasks.linear import LinearTask, MLPFC1Task, MLPFC2Task

    registry.register_backend_override("npu", LinearTask, config_factory=_ascend_linear_config_factory)
    registry.register_backend_override("npu", MLPFC1Task, config_factory=_ascend_mlp_fc1_config_factory)
    registry.register_backend_override(
        "npu",
        MLPFC2Task,
        config_factory=_ascend_mlp_fc2_config_factory,
        codegen_func=_ascend_codegen_mlp_fc2,
    )
    _ASCEND_OVERRIDES_REGISTERED = True
    _LOGGER.debug("Registered backend-scoped Ascend ('npu') task overrides")


def _ensure_triton_dist_jit_ascend_compat() -> None:
    """Disable triton_dist.jit's CUDA shmem post-compile hook on Ascend (idempotent)."""
    global _TRITON_DIST_JIT_COMPAT_APPLIED
    if _TRITON_DIST_JIT_COMPAT_APPLIED:
        return

    from triton_dist.utils import is_ascend

    if not is_ascend():
        return

    import triton_dist  # noqa: F401
    import triton_dist.jit  # noqa: F401

    tdist_jit_mod = sys.modules["triton_dist.jit"]
    tdist_jit_mod._install_triton_dist_hook = lambda: None
    orig_get_shmem = tdist_jit_mod.get_shmem_extern_lib

    def _ascend_get_shmem_extern_lib():
        if is_ascend():
            return {}
        return orig_get_shmem()

    tdist_jit_mod.get_shmem_extern_lib = _ascend_get_shmem_extern_lib
    _TRITON_DIST_JIT_COMPAT_APPLIED = True


def _format_tensor_values(tensor, max_rows=8, max_cols=12, max_slices=3, indent="    "):
    """Render a tensor as compact aligned rows for the launch preview."""
    if tensor is None:
        return f"{indent}(None)"
    arr = tensor.detach().cpu()

    def cell(v):
        return "PAD" if int(v) == 0xFFFFFFFF else str(int(v))

    def fmt_rows(rows, total_rows, show_index=True, row_offset=0):
        if not rows:
            return [f"{indent}(empty)"]
        ncols = min(max(len(r) for r in rows), max_cols)
        widths = [0] * ncols
        for r in rows:
            for c in range(min(len(r), ncols)):
                widths[c] = max(widths[c], len(cell(r[c])))
        lines = []
        for idx, r in enumerate(rows):
            cells = [cell(v) for v in r[:ncols]]
            if len(r) > ncols:
                half = ncols // 2
                cells = cells[:half] + ["..."] + [cell(v) for v in r[-(ncols - half - 1):]]
            rendered = "  ".join(c.ljust(widths[i]) for i, c in enumerate(cells))
            if show_index:
                lines.append(f"{indent}[{row_offset + idx}] {rendered}")
            elif row_offset == 0 and idx == 0:
                lines.append(f"{indent}{rendered}")
            else:
                lines.append(f"{indent}  {rendered}")
        if total_rows > len(rows):
            lines.append(f"{indent}... ({total_rows - len(rows)} more rows)")
        return lines

    if arr.ndim == 0:
        return f"{indent}scalar = {cell(arr.item())}"
    if arr.ndim == 1:
        return "\n".join(fmt_rows([arr.tolist()], total_rows=1, show_index=False))
    if arr.ndim == 2:
        return "\n".join(fmt_rows(arr[:max_rows].tolist(), total_rows=arr.shape[0]))
    if arr.ndim == 3:
        if arr.shape[0] == 0:
            return f"{indent}(empty)"
        out = []
        for i, block in enumerate(arr[:max_slices]):
            out.append(f"{indent}slice [:, :, {i}]:")
            out += fmt_rows(block[:max_rows].tolist(), total_rows=block.shape[0])
        if arr.shape[0] > max_slices:
            out.append(f"{indent}... ({arr.shape[0] - max_slices} more slices)")
        return "\n".join(out)
    return f"{indent}{arr.tolist()}"


class AscendBackend(DeviceBackend):
    """Ascend NPU decentralized megakernel backend using ``MegaKernelBackend``."""

    name = "npu"

    def validate_options(
        self,
        *,
        enable_profiling: bool,
        enable_runtime_scheduler: bool,
        world_size: int,
    ) -> None:
        if enable_runtime_scheduler:
            raise NotImplementedError(
                "Ascend decentralized ModelBuilder does not support enable_runtime_scheduler=True: "
                "the core-affine scheduler balances work statically per worker queue."
            )
        if enable_profiling:
            raise NotImplementedError(
                "Ascend decentralized ModelBuilder does not support enable_profiling=True: "
                "the generated AIC/AIV MIX template has no profiler_buf instrumentation."
            )
        if world_size > 1:
            raise NotImplementedError(
                "Ascend decentralized ModelBuilder currently supports single-process (world_size=1) only."
            )

    def register_task_overrides(self) -> None:
        register_ascend_task_overrides()

    def get_device_prop(self) -> DeviceProp:
        props = torch.npu.get_device_properties(torch.npu.current_device())
        num_sms = getattr(props, "cube_core_num", 28)
        return DeviceProp(NUM_SMS=num_sms, backend=self.name)

    def create_symm_tensor(self, builder, shape, dtype) -> torch.Tensor:
        raise NotImplementedError("symmetric nvshmem tensors are not supported on Ascend NPU")

    @contextmanager
    def _load_kernel_module(self, source: str, exported_calls=None) -> Iterator[ModuleType]:
        """Materialize generated DSL source only for the duration of compilation."""
        with tempfile.NamedTemporaryFile(suffix=".py", delete=False) as tmp:
            tmp.write(source.encode("utf-8"))
            tmp_path = tmp.name

        try:
            module_name = os.path.basename(tmp_path)[:-3]
            spec = importlib.util.spec_from_file_location(module_name, tmp_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if exported_calls:
                module.__dict__.update({
                    f"_export_{call.function.symbol}": module.tl.constexpr(call.function)
                    for call in exported_calls.values()
                })
            yield module
        finally:
            if os.environ.get("BLADE_KEEP_GENERATED_SRC") == "1":
                _LOGGER.debug("generated megakernel source kept at %s", tmp_path)
            else:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _dump_dsl_src(self, src: str) -> None:
        if os.environ.get("TRITON_DIST_DEBUG") != "1":
            return
        filename = "ascend_megakernel_dsl.py"
        try:
            from triton import knobs

            cache_dir = knobs.cache.dir
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
                cache_path = os.path.join(cache_dir, filename)
                with open(cache_path, "w", encoding="utf-8") as f:
                    f.write(src)
                _LOGGER.debug("DSL source saved to %s", cache_path)
        except Exception as exc:
            _LOGGER.debug("could not resolve triton cache dir, skipped: %s", exc)

    def _launch_config(self, builder, *, all_exported: bool = False):
        runtime_scalars = {
            "INT_PER_TASK": int(builder.aic_wq_tensor.shape[2]),
            "num_active_blocks": int(builder.num_logical_blocks),
        }
        # Bitcode linking (libdevice + megakernel_op.*.c310.bc) is handled by
        # MegaKernelBackend.parse_options, shared with models_blade.
        # When all tasks use standalone exported TA device objects, outer
        # MEGA_TRITON_KERNEL only runs queue control + mk_dispatch_arm_call and
        # no longer needs global inject_barrier_all=True.
        options = {
            "disable_auto_inject_block_sync": True,
            "enable_auto_bind_sub_block": False,
            "multibuffer": True,
            "num_warps": builder.num_warps,
        }
        if not all_exported:
            options["inject_barrier_all"] = True
        return runtime_scalars, options

    def _print_wq_descriptors(self, name, wq_tensor, num_workers, task_deps_tensor,
                              int_per_task, int_per_tensor, max_tensor_dims) -> None:
        if not _LOGGER.isEnabledFor(logging.DEBUG):
            return
        lines = [
            f"  {name} descriptor decode (INT_PER_TASK={int_per_task}, "
            f"INT_PER_TENSOR={int_per_tensor})"
        ]
        deps_len = len(task_deps_tensor)
        for worker in range(num_workers):
            row = wq_tensor[0, worker, :].tolist()
            if all(v == 0xFFFFFFFF for v in row):
                lines.append(f"    worker {worker:>2}: PAD (no task)")
                continue
            task_type, task_sb_base, task_id, tile_id, dep_l, dep_r = row[0:6]
            dep_rows = []
            for t in range(dep_l, min(dep_r, deps_len)):
                lo, hi = task_deps_tensor[t].tolist()
                dep_rows.append(f"[{lo},{hi})")
            lines.append(
                f"    worker {worker:>2}: task_type={task_type} task_sb_base={task_sb_base} "
                f"task_id={task_id} tile_id={tile_id} deps={dep_rows or '[]'}"
            )
            num_tensors = (int_per_task - 6) // int_per_tensor
            for t in range(num_tensors):
                base = 6 + t * int_per_tensor
                low, high = row[base], row[base + 1]
                shape = tuple(row[base + 2: base + 2 + max_tensor_dims])
                if low == 0xFFFFFFFF and high == 0xFFFFFFFF:
                    lines.append(f"      tensor {t}: PAD")
                    continue
                addr = (high << 32) | low
                lines.append(
                    f"      tensor {t}: ptr_low={low}  ptr_high={high}  "
                    f"-> 0x{addr:012x}  shape(padded)={shape}"
                )
        _LOGGER.debug("\n%s", "\n".join(lines))

    def _print_launch_preview(self, builder, constexprs, options) -> None:
        if not _LOGGER.isEnabledFor(logging.DEBUG):
            return
        num_sub_vectors = getattr(getattr(builder, "_codegen_options", None), "num_sub_vectors", 2)
        lines = [
            "=" * 72,
            "MEGAKERNEL LAUNCH PREVIEW",
            "=" * 72,
            "",
            "-- grid --",
            f"  ({builder.num_logical_blocks}, 1, 1)   # {builder.num_logical_blocks} AIC/AIV MIX block(s)",
            "",
            "-- kernel arguments (device tensors) --",
        ]
        kernel_args = (
            ("aic_wq",     "AIC work-queue [task][sm][field] (uint32, PAD=0xFFFFFFFF)", builder.aic_wq_tensor),
            ("aiv_wq",     "AIV work-queue [task][sm][field] (uint32, PAD=0xFFFFFFFF)", builder.aiv_wq_tensor),
            ("aic_counts", "tasks per AIC queue [sm]", builder.num_aic_tasks_tensor),
            ("aiv_counts", "tasks per AIV queue [sm]", builder.num_aiv_tasks_tensor),
            ("scoreboard", "1D compact tile scoreboard [total_logical_slots]", builder.scoreboard),
            ("task_deps",  "dependency flat ranges [dep][start, end)", builder.task_deps_tensor),
        )
        for name, desc, value in kernel_args:
            lines.append(f"  {name}: {desc}")
            lines.append(
                f"    ptr=0x{value.data_ptr():x}  shape={tuple(value.shape)}  "
                f"dtype={value.dtype}  device={value.device}"
            )
            if name in ("aic_wq", "aiv_wq"):
                lines.append(
                    "    fields: [0]task_type [1]task_sb_base [2]task_id [3]tile_id "
                    "[4]dep_l [5]dep_r | per io-tensor (INT_PER_TENSOR=6): "
                    "[ptr_low, ptr_high, shape0..3]"
                )
                lines.append(_format_tensor_values(value, max_cols=value.shape[2]))
            else:
                lines.append(_format_tensor_values(value))

        for title, table in (("kernel runtime scalars (passed at launch)", constexprs),
                             ("kernel options (compile flags)", options)):
            width = max(len(k) for k in table)
            lines.append(f"\n-- {title} --")
            for k, v in table.items():
                lines.append(f"  {k:<{width}} = {v}")

        exported_calls = getattr(builder, "_exported_calls", None) or {}
        if exported_calls:
            lines.append("\n-- exported device objects (TA .o) --")
            seen = set()
            for call in exported_calls.values():
                fn = call.function
                if fn.symbol in seen:
                    continue
                seen.add(fn.symbol)
                obj_path = getattr(getattr(fn, "library", None), "object_file", None)
                lines.append(
                    f"  {fn.symbol} (mode={fn.mode}, hash={fn.content_hash[:12]}, obj={obj_path})"
                )

        _LOGGER.debug("\n%s", "\n".join(lines))

        int_per_tensor = builder._max_tensor_dim + 2
        for name, wq, num_workers in (
            ("aic_wq", builder.aic_wq_tensor, builder.num_logical_blocks),
            ("aiv_wq", builder.aiv_wq_tensor, builder.num_logical_blocks * num_sub_vectors),
        ):
            self._print_wq_descriptors(
                name, wq, num_workers, builder.task_deps_tensor,
                wq.shape[2], int_per_tensor, builder._max_tensor_dim,
            )

    def compile(self, builder, megakernel_tasks: List[TaskBase]) -> str:
        from triton_dist.mega_kernel_ascend.models_blade.compiler import (
            compile_dispatch,
            ensure_mega_backend_registered,
            mega_target,
            observe_compile,
        )
        from .ascend_op_exports import export_tasks

        _ensure_triton_dist_jit_ascend_compat()
        self.register_task_overrides()

        num_sub_vectors = builder._codegen_options.num_sub_vectors
        num_aic_tasks = sum(1 for task in megakernel_tasks if resolve_core_type(task) == "aic")
        num_aiv_tasks = sum(1 for task in megakernel_tasks if resolve_core_type(task) == "aiv")
        num_blocks = max(
            num_aic_tasks,
            (num_aiv_tasks + num_sub_vectors - 1) // num_sub_vectors,
        )
        num_sms = min(builder.device_prop.NUM_SMS, max(1, num_blocks))
        builder.num_logical_blocks = num_sms

        schedule = enque_tasks_ascend(
            num_sms,
            megakernel_tasks,
            enable_dependency_opt=builder._enable_dep_opt,
            num_sub_vectors=num_sub_vectors,
        )
        (
            builder.aic_wq_tensor,
            builder.aiv_wq_tensor,
            builder.num_aic_tasks_tensor,
            builder.num_aiv_tasks_tensor,
            builder.scoreboard,
            builder.task_deps_tensor,
        ) = schedule
        builder.scoreboard_slot_stride = schedule.slot_stride
        builder.scoreboard_op_sb_base = schedule.op_sb_base

        ensure_mega_backend_registered()
        target = mega_target()

        use_exported_ops = bool(getattr(builder._codegen_options, "use_exported_ops", True))
        if use_exported_ops:
            exported_calls = export_tasks(
                megakernel_tasks,
                target=target,
                export_dir=getattr(builder, "_export_dir", None),
                op_compile_options=getattr(builder, "_op_compile_options", None),
            )
        else:
            exported_calls = {}

        all_exported = bool(megakernel_tasks) and all(
            int(type(t).get_task_type_id()) in exported_calls for t in megakernel_tasks
        )
        builder._exported_calls = exported_calls
        builder._all_ops_exported = all_exported

        src, task_types_to_str = builder._code_generator.generate_code(
            megakernel_tasks,
            builder._codegen_options,
            backend=self.name,
            exported_calls=exported_calls,
        )
        builder.task_types_to_str = task_types_to_str
        builder._dsl_src = src
        self._dump_dsl_src(src)

        _, compile_options = self._launch_config(builder, all_exported=all_exported)
        libraries = tuple({call.function.symbol: call.function for call in exported_calls.values()}.values())
        observation = {"compiled": False}

        with self._load_kernel_module(builder._dsl_src, exported_calls=exported_calls) as module:
            def compile_one():
                with observe_compile() as observed:
                    compiled = triton.compile(
                        ASTSource(
                            fn=module.MEGA_TRITON_KERNEL,
                            signature=_SCOREBOARD_KERNEL_SIGNATURE,
                        ),
                        target=target,
                        options=compile_options,
                    )
                    observation.update(observed)
                    return compiled

            compiled, dispatch_cache_hit = compile_dispatch(
                builder._dsl_src,
                target,
                compile_options,
                compile_one,
                libraries=libraries,
                require_cached=getattr(builder, "_require_cached_dispatch", False),
            )

        builder._compiled_kernel = compiled
        metadata_group = getattr(compiled, "metadata_group", {}) or {}
        o_path = next((p for k, p in metadata_group.items() if k.endswith(".npubin")), None)
        builder._megakernel_o_path = o_path
        builder._compiled_mix_mode = getattr(getattr(compiled, "metadata", None), "mix_mode", None)
        _LOGGER.debug(
            "megakernel .o: %s (mix_mode=%s, dispatch_cache_hit=%s, exported_ops=%d)",
            o_path,
            builder._compiled_mix_mode,
            dispatch_cache_hit,
            len(libraries),
        )
        builder._compilation_report = {
            "exported_ops": {
                call.function.symbol: {
                    "op_name": call.spec.op_name,
                    "core_type": call.function.mode,
                    "cache_hit": call.cache_hit,
                    "content_hash": call.function.content_hash,
                    "object_file": str(getattr(getattr(call.function, "library", None), "object_file", "")),
                }
                for call in exported_calls.values()
            },
            "whole_graph": {
                "cache_hit": dispatch_cache_hit or not observation["compiled"],
                "dispatch_cache_hit": dispatch_cache_hit,
                "object_file": o_path,
                "use_exported_ops": all_exported,
            },
        }
        return builder._dsl_src

    def run(self, builder) -> None:
        if getattr(builder, "_compiled_kernel", None) is None:
            raise RuntimeError("call compile() before run()")
        runtime_scalars, options = self._launch_config(
            builder, all_exported=bool(getattr(builder, "_all_ops_exported", False))
        )
        self._print_launch_preview(builder, runtime_scalars, options)
        builder._compiled_kernel[(builder.num_logical_blocks, 1, 1)](
            builder.aic_wq_tensor,
            builder.aiv_wq_tensor,
            builder.num_aic_tasks_tensor,
            builder.num_aiv_tasks_tensor,
            builder.scoreboard,
            builder.task_deps_tensor,
            runtime_scalars["INT_PER_TASK"],
            runtime_scalars["num_active_blocks"],
        )
        # Clear all tile tokens after launch so the next invocation cannot
        # observe stale ready signals.
        builder.scoreboard.zero_()
        if _LOGGER.isEnabledFor(logging.DEBUG):
            _LOGGER.debug(
                "After kernel run, scoreboard=%s size=%s stride=%s",
                builder.scoreboard,
                builder.scoreboard.size(),
                builder.scoreboard.stride(),
            )

    def finalize(self, builder) -> None:
        builder.all_symm_tensors.clear()
        builder.barrier_all_intra_node_buf = None
        builder._compiled_kernel = None
        builder.reset()


__all__ = ["AscendBackend", "register_ascend_task_overrides"]
