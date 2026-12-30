# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compiled session builder and execution policy for planned-memory graphs."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import io
import json
import logging
import os
from pathlib import Path
import sys
import time

import torch

from ..compile_utils import compile_exported
from ..inactive_experts import (
    execution_groups,
    has_independent_moe_tiles,
    validate_callback_tilegraph,
    validate_inactive_expert_ops,
)
from ..memory import canonical_tensor, storage_key, storage_offset
from ..profile_metadata import run_profiled_session
from ..providers.routed_builder import RuntimeProviderBuilder
from ..tiling import HardwareProfile, TilingOptions
from .visualize import tiling_report_json

logger = logging.getLogger(__name__)


def _trace_replay_enabled() -> bool:
    raw = os.environ.get("MK_TRACE_REPLAY")
    if raw is None:
        raw = os.environ.get("GLM52_TRACE_REPLAY")
    return raw == "1"


@dataclass(frozen=True)
class RuntimePlan:
    """Execution policy shared by target and MTP graph captures.

    By default each captured graph selects its callback from its registered
    expert groups. Independent token/column workers require full-tile dispatch.
    Expert counts, lane counts and producer mappings come from that same graph.
    Static launch-plan fusion remains separate from a fused compute kernel
    inside an expert lane.
    """

    callback: str | None = None
    static_fusion: bool = False
    num_experts: int = 0
    skip_steps: int = 0
    moe_experts_per_tile: int = 1
    fusion_groups: tuple = ()
    execution_backend: str = "aicpu"

    def __post_init__(self):
        if self.static_fusion and self.fusion_groups:
            raise ValueError("manual fusion_groups require static_fusion=False")
        if self.execution_backend not in ("aicpu", "decentralized"):
            raise ValueError(
                f"execution_backend must be 'aicpu' or 'decentralized', got {self.execution_backend!r}"
            )

    def cache_key(self):
        return (
            self.callback,
            bool(self.static_fusion),
            int(self.num_experts),
            int(self.skip_steps),
            int(self.moe_experts_per_tile),
            tuple(self.fusion_groups),
            self.execution_backend,
            os.environ.get("MK_DEC_MOE_AFFINITY", "1"),
        )

    def for_graph(self, *, has_moe, independent_moe_tiles=False):
        """Fix the callback ABI before configuring graph dependencies/storage."""
        if independent_moe_tiles:
            # Match BlockRT session assembly before TD plans the tile graph.
            # An independent worker in any layer overrides the graph-wide request.
            return replace(self, callback="libdefault_callback.so", num_experts=0,
                           skip_steps=0, moe_experts_per_tile=1)
        if self.callback is not None:
            return self
        callback = ("libskip_inactive_callback.so" if has_moe
                    else "libdefault_callback.so")
        return replace(self, callback=callback)

    def resolve_callback(self, callback=None):
        """Return the explicit callback file expected by the driver ABI."""
        if self.callback is None:
            raise RuntimeError("select the callback from the captured graph before launch")
        configured = Path(self.callback)
        path = Path(self.callback if callback is None else callback)
        if not configured.is_absolute():
            home = os.environ.get("MEGA_KERNEL_HOME")
            if not home:
                raise RuntimeError(
                    "MEGA_KERNEL_HOME is required to resolve the TD callback "
                    f"{self.callback!r}"
                )
            configured = Path(home) / configured
        if not path.is_absolute():
            home = os.environ.get("MEGA_KERNEL_HOME")
            if not home:
                raise RuntimeError(
                    "MEGA_KERNEL_HOME is required to resolve the callback override "
                    f"{callback!r}"
                )
            path = Path(home) / path
        configured, path = configured.resolve(), path.resolve()
        if callback is not None and path != configured:
            raise ValueError(
                "callback_path differs from the TD callback configured for "
                f"this captured graph: {path} != {configured}"
            )
        if not configured.is_file():
            raise FileNotFoundError(
                f"TD callback is missing: {configured}; build/install "
                f"{self.callback} in MEGA_KERNEL_HOME"
            )
        return str(configured)


def _emit_atomic_stdout(line: str) -> None:
    record = line if line.endswith("\n") else line + "\n"
    try:
        sys.stdout.flush()
        os.write(sys.stdout.fileno(), record.encode("utf-8"))
    except (AttributeError, OSError, io.UnsupportedOperation):
        sys.stdout.write(record)
        sys.stdout.flush()


@contextmanager
def _trace_pipeline_stage(rank: int, stage: str, *, backend: str = ""):
    if os.environ.get("MK_STAGE_TIMING") != "1":
        yield
        return
    tag = f" backend={backend}" if backend else ""
    _emit_atomic_stdout(f"[rank{rank}] [TD_STAGE_BEGIN] stage={stage}{tag}")
    started = time.monotonic()
    try:
        yield
    except BaseException as exc:
        elapsed = time.monotonic() - started
        _emit_atomic_stdout(
            f"[rank{rank}] [TD_STAGE_ERROR] stage={stage}{tag} elapsed_s={elapsed:.3f} "
            f"error={type(exc).__name__}"
        )
        raise
    elapsed = time.monotonic() - started
    _emit_atomic_stdout(f"[rank{rank}] [TD_STAGE_END] stage={stage}{tag} elapsed_s={elapsed:.3f}")


class CompiledSessionBuilder(RuntimeProviderBuilder):
    """One captured graph, including provider-supplied communication nodes."""

    def __init__(self, *, context, communication, hardware="950", prune=True,
                 op_backends=None, world_size=1, rank=0, runtime_plan=None,
                 plan_cache=None, export_root=None, export_options=None,
                 disable_communication=False):
        self.runtime_plan = runtime_plan or RuntimePlan()
        device_hardware = HardwareProfile.detect(context.device.index or 0) or HardwareProfile.pinned(hardware)
        super().__init__(memory_policy="planned", auto_declare=True, hardware=device_hardware,
                         tiling_options=TilingOptions(prune=prune), op_backends=op_backends,
                         world_size=world_size, rank=rank, plan_cache=plan_cache,
                         enable_static_fusion=self.runtime_plan.static_fusion,
                         disable_communication=disable_communication,
                         execution_backend=self.runtime_plan.execution_backend)
        self.context, self.communication = context, communication
        self.runtime_plan = runtime_plan or RuntimePlan()
        self.export_root = Path(export_root).resolve() if export_root is not None else None
        self.export_options = dict(export_options or {})
        self._compiled = False
        self._prepared_launch = None
        self._descriptors_verified = False

    def _sync_device(self):
        torch.npu.synchronize(self.context.device)

    def _run_session(self, session, stream):
        run_profiled_session(session, stream)

    def _register_op(self, op_type, io_tensors, **kwargs):
        self._retain_reinterpreted_outputs(io_tensors)
        op_id = super()._register_op(op_type, io_tensors, **kwargs)
        if self.context.dump:
            # Boundary diagnostics inspect internal node outputs after replay.
            # Retain them now, before a consumer can release their storage.
            node = self._graph._nodes[-1]
            workspaces = getattr(node.io_policy, "workspace_output_indices", ())
            for index, tensor in enumerate(io_tensors[1]):
                if index not in workspaces:
                    self._retain_captured_output(tensor)
        for group in io_tensors:
            for tensor in group:
                if storage_key(tensor) in self.context._capture_no_reuse:
                    self._retain_captured_output(tensor)
        self._retain_reinterpreted_outputs(io_tensors)
        return op_id

    def _retain_captured_output(self, tensor):
        # Semantic boundaries can be detached/dtype/reshape views which have
        # no descriptor of their own. Retain their recorded storage writers.
        for writer in self._graph._overlapping_writers(tensor):
            if writer[1] >= 0:
                self.retain_output(self._graph._write_tensor(writer))

    def _retain_reinterpreted_outputs(self, groups):
        # Raw-word zeroing and packed quantization scales use dtype aliases.
        # Keep those allocations through TD's existing retain contract, before
        # an input consumer could release the original eager storage.
        for tensor in (t for group in groups for t in group):
            base = canonical_tensor(tensor)
            original_dtype = self.context._capture_dtypes.get(storage_key(tensor), base.dtype)
            if (tensor.dtype == original_dtype == base.dtype and
                    storage_offset(tensor) == storage_offset(base)):
                continue
            if self._graph.is_released(tensor):
                continue
            writers = self._graph._overlapping_writers(tensor)
            if writers and writers[-1][1] >= 0:
                self.retain_output(self._graph._write_tensor(writers[-1]))

    def _configure_dispatch(self, *, fused_extend=False):
        if self.runtime_plan.execution_backend == "decentralized":
            self._callback_metadata = self.configure_inactive_expert_dispatch(False)
            return
        plan = self.runtime_plan
        has_groups = bool(self._inactive_expert_groups)
        # The TD driver needs a callback even for a statically fused program.
        # Keep its ordinary scheduler in that case unless explicitly overridden.
        self.runtime_plan = plan.for_graph(
            has_moe=has_groups and not (fused_extend and plan.static_fusion),
            independent_moe_tiles=has_independent_moe_tiles(self._graph))
        auto_skip = (
            fused_extend and plan.callback is None and self.runtime_plan.callback == "libskip_inactive_callback.so"
            and plan.num_experts == 0 and plan.skip_steps == 0 and plan.moe_experts_per_tile == 1
        )
        if auto_skip:
            try:
                self._configure_callback()
                lanes = self._callback_metadata["moe_experts_per_tile"]
                if not 0 < lanes <= self._callback_metadata["num_experts"]:
                    raise ValueError("skip callback lane count exceeds the expert range")
                # Also check that the final tile graph can express the callback's
                # matching-lane dependencies before compiling or binding memory.
                validate_callback_tilegraph(self._tilegraph(), execution_groups(self))
            except ValueError as exc:
                logger.info("TD fused extend uses default MoE dispatch: %s", exc)
                self.runtime_plan = plan.for_graph(has_moe=False)
            else:
                return
        self._configure_callback()

    def _configure_callback(self):
        self._callback_metadata = self.configure_inactive_expert_dispatch(
            Path(self.runtime_plan.callback).name == "libskip_inactive_callback.so")
        if self._inactive_experts_enabled:
            validate_inactive_expert_ops(self, self._callback_metadata)
            for name in ("num_experts", "skip_steps", "moe_experts_per_tile"):
                configured = getattr(self.runtime_plan, name)
                default = getattr(RuntimePlan(), name)
                if configured != default and configured != self._callback_metadata[name]:
                    raise ValueError(f"RuntimePlan.{name} differs from the captured expert graph")
        elif (self.runtime_plan.num_experts or self.runtime_plan.skip_steps or
              self.runtime_plan.moe_experts_per_tile != 1):
            raise ValueError("expert callback metadata requires libskip_inactive_callback.so")

    def compile_dispatch(self):
        """Compile a capture without materializing planned pools or a native Session.

        Use a disposable builder; execution prepares planned pools separately.
        """
        if self._prepared_memory is not None or self._runtime_session is not None:
            raise RuntimeError("dispatch preparation requires an unmaterialized builder")
        self._configure_dispatch()
        self._apply_fusion_groups()
        self._compile_exported()
        return self.compilation_report()

    def _apply_fusion_groups(self):
        for group in self.runtime_plan.fusion_groups:
            self.fuse_ops(group, num_cores=self._intended_block_dim)

    def _compile_exported(self):
        return compile_exported(self, options=self.export_options, directory=self.export_root)

    def compile_pipeline(self, dump_dir=None, *, outputs=(), fused_extend=False):
        if self._compiled:
            return
        backend = self.runtime_plan.execution_backend
        if not fused_extend:
            self._configure_dispatch()
        try:
            for output in (*outputs, *self.context.retained_outputs):
                self._retain_captured_output(output)
            self._apply_fusion_groups()
            if fused_extend:
                self._configure_dispatch(fused_extend=True)
            with _trace_pipeline_stage(self._rank, "compile_exported", backend=backend):
                self._compile_exported()
            with _trace_pipeline_stage(self._rank, "prepare_plan", backend=backend):
                report = self.prepare(plan_only=True)
            if report["pools"]["ShmemPersistent"] or report["pools"]["ShmemRecyclable"]:
                with _trace_pipeline_stage(self._rank, "shmem_bind", backend=backend):
                    self.communication.bind(self)
            with _trace_pipeline_stage(self._rank, "prepare_device", backend=backend):
                self.prepare(device_id=self.context.device.index or 0)
            with _trace_pipeline_stage(self._rank, "prepare_session", backend=backend):
                self._prepare_session()
            # Golden finishes capture/Session construction before the first
            # submission. Replay itself stays asynchronous on the caller stream.
            with _trace_pipeline_stage(self._rank, "sync", backend=backend):
                self._sync_device()
            self._compiled = True
            if dump_dir:
                root = Path(dump_dir)
                root.mkdir(parents=True, exist_ok=True)
                self.save_opgraph(str(root / "opgraph.bin"))
                self.save_tilegraph(str(root / "tilegraph.bin"))
                (root / "tiling.json").write_text(json.dumps(tiling_report_json(self), indent=2), encoding="utf-8")
                (root / "memory.json").write_text(json.dumps(self.memory_report(), indent=2), encoding="utf-8")
        except Exception:
            self.close()
            raise

    def resolve(self, tensor):
        if not self._compiled:
            raise RuntimeError("graph has not been prepared")
        if self._graph.is_released(tensor):
            raise ValueError("retain public outputs before their first consumer")
        return tensor

    def _verify_ready_descriptors_once(self):
        if self._world_size <= 1 or self._descriptors_verified:
            return
        descriptors = ()
        if self.runtime_plan.execution_backend == "decentralized":
            descriptors = tuple(
                self._runtime_session.runtime_report().get("collective_descriptors", ())
            )
        self.communication.verify_ready_descriptors(descriptors)
        self._descriptors_verified = True

    def _prepare_session(self):
        """Create and validate the immutable native Session at capture time."""
        device_id = self.context.device.index or 0
        is_dec = self.runtime_plan.execution_backend == "decentralized"
        callback = None if is_dec else self.runtime_plan.resolve_callback()
        if not is_dec:
            # Host extension compilation/loading is part of rank readiness too.
            # Finish it before the rendezvous, not after peers start collectives.
            from ..driver import MegaKernelDriver
            if self._runtime_session is None:
                MegaKernelDriver()
        metadata = dict(num_experts=0, skip_steps=0, moe_experts_per_tile=1, inactive_expert_groups=())
        metadata.update(self._callback_metadata)
        self._prepare_runtime(callback, None, 2, device_id, **metadata)
        self._verify_ready_descriptors_once()
        self._freeze_runtime()
        self._prepared_launch = (device_id, callback)

    def run_pipeline(self, *, device_id=0, callback_path=None, synchronize=False):
        """Submit the capture-time Session; storage/configuration stay fixed."""
        if self._session_closed or self._memory_closed:
            raise RuntimeError("builder is closed")
        if self._session_quarantined:
            raise RuntimeError("session completion unknown; storage retained, restart this process")
        if not self._compiled:
            raise RuntimeError("compile the captured graph before running it")
        if self._prepared_launch is None or self._runtime_session is None:
            raise RuntimeError("prepare the native Session before replay")
        self._check_pre_dispatch_mode()
        device, callback = self._prepared_launch
        if device_id != device:
            raise ValueError("device_id differs from the prepared session")
        if (self.runtime_plan.execution_backend != "decentralized" and
                callback_path is not None and
                self.runtime_plan.resolve_callback(callback_path) != callback):
            raise ValueError("callback_path differs from the prepared session")
        self._verify_ready_descriptors_once()
        from torch_npu._C import _npu_getCurrentRawStream
        trace = _trace_replay_enabled()
        if trace:
            if synchronize:
                _emit_atomic_stdout(f"[rank{self._rank}] [TD_REPLAY_BEGIN]")
            else:
                _emit_atomic_stdout(f"[rank{self._rank}] [TD_REPLAY_SUBMIT]")
        self._run_session(self._runtime_session, int(_npu_getCurrentRawStream(device_id)))
        if synchronize:
            self.synchronize()
            if trace:
                _emit_atomic_stdout(f"[rank{self._rank}] [TD_REPLAY_END]")

    def close(self):
        try:
            self.finalize()
        except Exception:
            # Native quarantine retains planned storage and its borrowed owners.
            if self.communication is not None:
                self.communication.quarantine()
            self._session_quarantined = True
            raise
        self._compiled = False
        self._prepared_launch = None
        self._descriptors_verified = False


__all__ = [
    "RuntimePlan",
    "CompiledSessionBuilder",
    "_emit_atomic_stdout",
    "_trace_pipeline_stage",
]
