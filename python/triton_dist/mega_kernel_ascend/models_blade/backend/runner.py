# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Model-agnostic execution runtime for compiled StageGraphIR graphs."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import torch

from ..engine.cache import (
    GraphEntry,
    ModelCache,
    _ReplayPlan,
    _cache_binding_pairs,
    _cache_binding_signature,
    _replay_input,
    graph_cache_key,
)
from ..engine.distributed_shmem import SymmetricMemory
from ..engine.session import CompiledSessionBuilder, RuntimePlan
from ..graph_cache import GraphCache
from ..ir.graph import StageGraphIR
from ..passes.provider_selection import normalize_op_backends
from ..weights.binding_context import RuntimeContext
from .emitter import BladeIREmitter


class GraphIRRuntime:
    """Model-agnostic capture, compilation, and replay manager for StageGraphIR.

    Directly reuses ``models_blade/engine`` (``CompiledSessionBuilder``,
    ``RuntimePlan``, ``ModelCache``, ``_ReplayPlan``, ``SymmetricMemory``) and
    supports both ``execution_backend="aicpu"`` and ``"decentralized"``.
    """

    def __init__(
        self,
        *,
        graph_factory: Optional[Callable[..., StageGraphIR]] = None,
        symbolic_graph_factory: Optional[Callable[[], StageGraphIR]] = None,
        input_binder: Callable[[torch.Tensor, Any, StageGraphIR], dict[str, Any]],
        weights: Mapping[str, torch.Tensor],
        device: str | torch.device = "npu:0",
        hardware: str = "950",
        prune: bool = True,
        cache_entries: int = 16,
        workspace_bytes: Optional[Mapping[str, int]] = None,
        tp_group: Any = None,
        op_backends: Optional[Mapping[str, str]] = None,
        runtime_plan: Optional[RuntimePlan] = None,
        export_root: Optional[str | Path] = None,
        export_options: Optional[Mapping[str, Any]] = None,
        shmem_bytes: Optional[int] = None,
        world_size: int = 1,
        rank: int = 0,
        ep_size: int = 1,
        disable_communication: bool = False,
        store_namespace: str = "mk",
        kv_state: Any = None,
    ) -> None:
        if graph_factory is None and symbolic_graph_factory is None:
            raise ValueError("provide either graph_factory or symbolic_graph_factory")
        self.graph_factory = graph_factory
        self.symbolic_graph_factory = symbolic_graph_factory
        self.input_binder = input_binder
        self.hardware = hardware
        self.prune = bool(prune)
        self.tp_group = tp_group
        self.op_backends = normalize_op_backends(op_backends)
        self.runtime_plan = runtime_plan or RuntimePlan()
        self.export_root = Path(export_root).resolve() if export_root is not None else None
        self.export_options = dict(export_options or {})
        self.ep_size = int(ep_size)
        self._disable_communication = bool(disable_communication)
        self._dispatch_frozen = False
        self.fx_trace_count: int = 0
        self._symbolic_tier_l: Optional[StageGraphIR] = None

        comm_world = 1 if self._disable_communication else int(world_size)
        comm_rank = 0 if self._disable_communication else int(rank)
        self.communication = SymmetricMemory(
            comm_rank,
            comm_world,
            device,
            group=tp_group,
            heap_bytes=shmem_bytes,
            store_namespace=store_namespace,
        )
        try:
            if comm_world > 1 and not self._disable_communication:
                self.communication.initialize()
            self.context = RuntimeContext(
                dict(weights),
                device=device,
                workspace_bytes=workspace_bytes,
            )
            self.plan_cache = GraphCache()
            self.cache = ModelCache(cache_entries)
            self.emitter = BladeIREmitter()
            self._ir_cache: dict[tuple, StageGraphIR] = {}
            self.state = kv_state
            self.last_outputs: dict[str, Any] = {}
            self.last_builder: Optional[CompiledSessionBuilder] = None
            self.last_ir: Optional[StageGraphIR] = None
            if self.symbolic_graph_factory is not None:
                self._symbolic_tier_l = self.symbolic_graph_factory()
                self.fx_trace_count += 1
        except BaseException:
            self.communication.close()
            raise

    def _builder(self) -> CompiledSessionBuilder:
        builder = CompiledSessionBuilder(
            context=self.context,
            communication=self.communication,
            hardware=self.hardware,
            prune=self.prune,
            op_backends=self.op_backends,
            world_size=self.communication.world_size,
            rank=self.communication.rank,
            runtime_plan=self.runtime_plan,
            plan_cache=self.plan_cache,
            export_root=self.export_root,
            export_options=self.export_options,
            disable_communication=self._disable_communication,
        )
        builder._require_cached_dispatch = self._dispatch_frozen
        return builder

    @staticmethod
    def _infer_capacity_blocks(info: Any, active_blocks: int) -> int:
        k_cache = getattr(info, "k_cache", None)
        if isinstance(k_cache, (list, tuple)):
            for buf in k_cache:
                if buf is not None and getattr(buf, "ndim", 0) >= 1:
                    return int(buf.shape[0])
        elif k_cache is not None and getattr(k_cache, "ndim", 0) >= 1:
            return int(k_cache.shape[0])
        return max(1, int(active_blocks))

    def _get_ir(
        self,
        num_tokens: int,
        active_blocks: int,
        capacity_blocks: int,
        *,
        stage: str,
    ) -> StageGraphIR:
        ir_key = (stage, int(num_tokens), int(active_blocks), int(capacity_blocks))
        ir_graph = self._ir_cache.get(ir_key)
        if ir_graph is None:
            if self._symbolic_tier_l is not None:
                ir_graph = self._symbolic_tier_l.specialize_shapes(
                    {
                        "num_tokens": int(num_tokens),
                        "active_blocks": max(1, int(active_blocks)),
                        "capacity_blocks": max(1, int(capacity_blocks)),
                    },
                    stage=stage,
                    prune_unused_inputs=True,
                )
            else:
                assert self.graph_factory is not None
                ir_graph = self.graph_factory(
                    stage=stage,
                    num_tokens=int(num_tokens),
                    num_blocks=int(active_blocks),
                )
                self.fx_trace_count += 1
            self._ir_cache[ir_key] = ir_graph
        return ir_graph

    @contextmanager
    def _dispatch_preparation(self):
        if self._dispatch_frozen:
            raise RuntimeError("dispatch preparation is closed")
        if self.context.capturing:
            raise RuntimeError("cannot prepare dispatch during model capture")
        saved = (self.context.outputs, self.context.retained_outputs, self.context.dump)
        builder = self._builder()
        try:
            yield builder
        finally:
            try:
                builder.close()
            finally:
                (
                    self.context.outputs,
                    self.context.retained_outputs,
                    self.context.dump,
                ) = saved

    def freeze_dispatch(self) -> None:
        if self.runtime_plan.execution_backend != "decentralized":
            from ..driver import MegaKernelDriver
            MegaKernelDriver()
        self._dispatch_frozen = True

    def _validate_inputs(self, input_ids: torch.Tensor, positions: torch.Tensor) -> None:
        if input_ids.ndim != 1 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must be an integer vector")
        if positions.shape != input_ids.shape or positions.dtype not in (torch.int32, torch.int64):
            raise ValueError("positions must match input_ids")
        if input_ids.device != self.context.device or positions.device != self.context.device:
            raise ValueError("external inputs must already reside on the runtime device")

    def _capture(
        self,
        builder: CompiledSessionBuilder,
        input_ids: torch.Tensor,
        info: Any,
        *,
        dump: bool = False,
    ) -> tuple[StageGraphIR, dict[str, Any]]:
        num_tokens = int(input_ids.numel())
        active_blocks = max(1, int(getattr(info, "num_blocks", 0) or 0))
        capacity_blocks = self._infer_capacity_blocks(info, active_blocks)
        stage = "decode" if num_tokens == 1 else "prefill"
        ir_graph = self._get_ir(num_tokens, active_blocks, capacity_blocks, stage=stage)
        bound_inputs = self.input_binder(input_ids, info, ir_graph)
        with self.context.capture(builder, dump=dump):
            emitted_outputs = self.emitter.emit(
                ir_graph,
                builder,
                self.context,
                bound_inputs=bound_inputs,
            )
        return ir_graph, emitted_outputs

    def prepare_forward(self, input_ids: torch.Tensor, positions: torch.Tensor, *, info: Any):
        """Precompile dispatch for this layout without allocating planned storage."""
        self._validate_inputs(input_ids, positions)
        if info is None:
            raise ValueError("dispatch preparation requires explicit batch metadata")
        with self._dispatch_preparation() as builder:
            self._capture(builder, input_ids, info, dump=False)
            return builder.compile_dispatch()

    def prepare_forward_graph(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        info: Any,
        dump_dir: Optional[str | Path] = None,
    ):
        """Capture, plan memory, and build the Session without launching it."""
        if info is None:
            raise ValueError("graph preparation requires explicit batch metadata")
        return self.forward(
            input_ids,
            positions,
            info=info,
            dump_dir=dump_dir,
            _prepare_only=True,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        info: Any = None,
        dump_dir: Optional[str | Path] = None,
        callback_path: Optional[str] = None,
        _prepare_only: bool = False,
    ):
        """Capture on cache miss and replay on cache hit."""
        automatic = info is None
        self._validate_inputs(input_ids, positions)
        if automatic:
            if self.state is None:
                raise ValueError("info is required when no automatic KV state is attached")
            info = self.state.batch(positions)
        key = graph_cache_key(input_ids, info)
        if automatic:
            key = ("automatic", key)
        ep = self.ep_size > 1
        if ep:
            binding = _cache_binding_signature(info)
            key = self.communication.local_graph_cache_key(("target", self.ep_size, key))

        entry = self.cache.get(key)
        if entry is None:
            builder = self._builder()
            try:
                ir_graph, emitted_outputs = self._capture(
                    builder,
                    input_ids,
                    info,
                    dump=bool(dump_dir),
                )
                builder.compile_pipeline(dump_dir, outputs=tuple(emitted_outputs.values()))
                outputs = {
                    name: builder.resolve(value)
                    for name, value in self.context.outputs.items()
                }
                for out_name, out_val in emitted_outputs.items():
                    outputs.setdefault(out_name, builder.resolve(out_val))
                entry = GraphEntry(
                    builder,
                    outputs,
                    model=ir_graph,
                    owners=(input_ids, positions, info),
                )
                if ep:
                    entry.replay = _ReplayPlan(entry.owners)
                    entry.replay_binding = binding
                self.cache.put(key, entry)
            except Exception:
                builder.close()
                raise
        elif ep:
            _, _, fixed_info = entry.replay.apply((input_ids, positions, info))
            if entry.replay_binding != binding:
                entry.builder.update_external_addrs(
                    _cache_binding_pairs(fixed_info, info),
                    allow_unused=True,
                )
                entry.replay_binding = binding
        elif automatic:
            fixed_ids, fixed_positions, _ = entry.owners
            _replay_input(fixed_ids, input_ids)
            _replay_input(fixed_positions, positions)

        if _prepare_only:
            return entry.builder.compilation_report()

        try:
            entry.builder.run_pipeline(
                device_id=self.context.device.index or 0,
                callback_path=callback_path,
            )
        except Exception:
            self.cache.discard(key)
            self.last_outputs, self.last_builder, self.last_ir = {}, None, None
            raise

        if automatic:
            self.state.length += input_ids.numel()
        self.last_outputs = entry.outputs
        self.last_builder = entry.builder
        self.last_ir = entry.model
        return entry.outputs.get("logits", next(iter(entry.outputs.values())))

    def clear_graph_cache(self) -> None:
        self.cache.clear()
        self.plan_cache.clear()
        self._ir_cache.clear()
        self.last_outputs, self.last_builder, self.last_ir = {}, None, None

    def close(self) -> None:
        self.cache.close()
        self.clear_graph_cache()
        self.context.outputs.clear()
        self.context.retained_outputs.clear()
        self.context.scratch.clear()
        self.communication.close()
        self.context.bound.clear()
        self.context.weights.clear()


__all__ = ["GraphIRRuntime"]
