# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade ModelBuilder: make_* → compile() → run() without scoreboard tasks.
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace as _dataclass_replace
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Literal, Mapping, Optional, Sequence, Set, Tuple
import logging
import math
import os
import shutil
import time

import torch
import triton
import tempfile
import importlib.util
from triton.compiler import ASTSource

from .driver import MegaKernelDriver, MegaKernelUtils
from .profile_metadata import run_profiled_session
from .memory import (
    LogicalGraph, PreparedMemory, TensorRef, plan_memory, signature,
    storage_key, storage_offset, tensors_overlap, ExternalRebind, planning_graph_bytes,
)
from .graph_cache import GraphCache
from .input_shapes import InputShapeView, input_view, normalize_input_shapes, resolve_input_tensors
from .shmem import ShmemHeap
from .runtime_artifacts import launch_plan_identity, resolve_callback
from .op_builders import OperatorBuildersMixin, _checks

from triton_dist.mega_kernel_ascend.core.code_generator import CodeGenerator, aicore_profile_enabled
from triton_dist.mega_kernel_ascend.models_blade.op_registry import (
    OpSpec,
    get_op_spec,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    OpTilingSpec,
    ResolvedTiling,
    TilingProblem,
    TilingRequest,
    TilingSelection,
    coerce_tiling,
    get_tiling_spec,
    validate_resolved_assertions,
    validate_user_tiling_fields,
    validate_resolved_tiling,
    validate_spec,
)
from triton_dist.mega_kernel_ascend.core.registry import registry
from triton_dist.mega_kernel_ascend.core.task_base import OpTask
from triton_dist.mega_triton_kernel.core.graph import Graph
from triton_dist.mega_triton_kernel.core.op_graph import MemoryPool, _tensor_key
from .compiler import mega_target, compile_fusion_groups, fusion_device_objects, inline_fusion_options, observe_compile, compile_dispatch
from .tiling.plan import (
    PlanEntry, PlanError, PlanSelectionSource,
    build_plan, check_plan_hardware,
    dump_plan, load_plan, model_structure_signature, profile_from_snapshot,
    profile_to_json, EXPORTABLE_ORIGINS,
    tensor_shape_key,
)
from .tiling.selector import (
    HardwareProfile, SelectionSourceChain, TilingDecision, TilingOptions,
    candidate_key, candidate_score, estimate_resources, fits_hardware,
    CANDIDATE_SPACE_VERSION, RESOURCE_MODEL_VERSION,
    default_intended_block_dim, generate_candidates, normalize_configs,
    resolve_request, resolve_selection,
)

if TYPE_CHECKING:
    from .exports import PrebuiltCall


_LOGGER = logging.getLogger(__name__)


def _same_tensor_view(source, target) -> bool:
    """Require matching coordinates before intersecting footprints of aliased tensors."""
    if source is target:
        return True
    if tuple(source.shape) != tuple(target.shape) or source.dtype != target.dtype:
        return False
    source_stride = getattr(source, "stride", None)
    target_stride = getattr(target, "stride", None)
    if callable(source_stride):
        source_stride = source_stride()
    if callable(target_stride):
        target_stride = target_stride()
    return (source_stride is not None and target_stride is not None
            and tuple(source_stride) == tuple(target_stride)
            and storage_offset(source) == storage_offset(target))


def _pins_every_dimension(user_tiling: TilingRequest, contract) -> bool:
    """Whether every runtime geometry dimension is pinned."""
    return (bool(contract.tile_geometry_fields) and
            contract.tile_geometry_fields <= user_tiling.pinned_names())


def _apply_fixed_dims(pairs, user_tiling: TilingRequest):
    """Overlay explicit pins and deduplicate while preserving order."""
    # Explicit user constraints override generated values in their own role.
    fixed_inner = dict(user_tiling.inner_block or {})
    fixed_geometry = dict(user_tiling.tile_geometry or {})
    if not fixed_inner and not fixed_geometry:
        return pairs
    out, seen = [], set()
    for tiling, label in pairs:
        merged = tiling.with_inner_block(**fixed_inner).with_tile_geometry(**fixed_geometry)
        key = candidate_key(merged)
        if key in seen:
            continue
        seen.add(key)
        out.append((merged, label))
    return out


TRITON_FLAG = 0x100

_BLADE_KERNEL_TYPE = {"aiv": 1, "mix": 2, "aic": 0}


def _op_kernel_type(op_type):
    return _BLADE_KERNEL_TYPE[get_op_spec(op_type).device_core]


def _registered_kernel_types():
    return {kind: _op_kernel_type(kind) for kind in registry.supported_ops()}


class _DispatchTypeRegistry:
    """Dense sequential IDs keyed by codegen body hash.

    The hash marks variant uniqueness (kernel + constexpr + codegen
    template). The sequential ID is what goes into opCtx.addr and what
    the kernel bisects on. Adding instances of the same variant keeps
    the same ID; changing constexpr or the codegen template yields a
    different body hash, a new ID, and a new dispatch branch.
    """

    def __init__(self):
        import hashlib
        self._hash = hashlib.md5
        self._body_to_id: Dict[str, int] = {}
        self._id_to_body: Dict[int, str] = {}

    def assign(self, codegen_body: str) -> int:
        h = self._hash(codegen_body.encode()).hexdigest()[:16]
        if h not in self._body_to_id:
            tid = len(self._body_to_id)
            self._body_to_id[h] = tid
            self._id_to_body[tid] = codegen_body
        return self._body_to_id[h]

    def branches(self) -> Dict[int, str]:
        """(type_id, body) pairs — input for dispatch codegen and cache."""
        return dict(self._id_to_body)


class ModelBuilder(OperatorBuildersMixin):
    """Registers ops via make_*; compile() builds op_id -> compute dispatch.

    Constructor accepts the same keyword args as the scoreboard builder; blade
    ignores scheduling/profiling flags that do not apply here.  ``tensor_allocator``
    is an optional graph-capture hook for private ABI tensors created by a
    make_* method; it is intentionally unset for standalone NPU tests.
    """

    def __init__(
        self,
        rank: int = 0,
        world_size: int = 1,
        local_world_size: int = 1,
        num_warps: int = 4,
        enable_profiling: bool = False,
        enable_dep_opt: bool = True,
        enable_runtime_scheduler: bool = False,
        auto_declare: bool = True,
        platform: Optional[str] = None,
        autotune: Optional[bool] = None,
        prune: Optional[bool] = None,
        tiling_options: Optional[TilingOptions] = None,
        hardware: Optional[HardwareProfile] = None,
        intended_block_dim: Optional[int] = None,
        mix_mode: Optional[str] = None,
        tiling_plan: Optional[str] = None,
        memory_policy: str = "external",
        optimize_tile_graph: Optional[bool] = None,
        plan_cache: Optional[GraphCache] = None,
        enable_static_fusion: bool = False,
        tensor_allocator: Optional[Callable[..., torch.Tensor]] = None,
        execution_backend: Literal["aicpu", "decentralized"] = "aicpu",
    ):
        if memory_policy not in ("external", "planned"):
            raise ValueError("memory_policy must be 'external' or 'planned'")
        if execution_backend not in ("aicpu", "decentralized"):
            raise ValueError(
                f"execution_backend must be 'aicpu' or 'decentralized', got {execution_backend!r}"
            )
        if memory_policy == "planned" and not auto_declare:
            raise ValueError("planned memory requires auto_declare=True")
        if type(enable_static_fusion) is not bool:
            raise TypeError("enable_static_fusion must be bool")
        if enable_static_fusion and memory_policy != "planned":
            raise ValueError("automatic static fusion requires memory_policy='planned'")
        if not 0 <= rank < world_size:
            raise ValueError("requires 0 <= rank < world_size")
        from . import tasks as _blade_tasks  # noqa: F401
        self._memory_policy = memory_policy
        self._execution_backend = execution_backend
        self._decentralized_catalog = None
        self._decentralized_kernel = None
        # Capture this once: an existing graph must never change its kernel ABI.
        self._ascendc_collective_impl = os.environ.get("MK_ASCENDC_COLLECTIVE_IMPL", "source")
        if self._ascendc_collective_impl not in ("planned", "source"):
            raise ValueError("MK_ASCENDC_COLLECTIVE_IMPL must be 'planned' or 'source'")
        self._optimize_tile_graph = (memory_policy == "planned" if optimize_tile_graph is None
                                     else bool(optimize_tile_graph))
        self._prepared_memory = None
        self._prepared_structure = None
        self._runtime_session = None
        self._runtime_signature = None
        self._memory_report = None
        self._memory_closed = False
        self._shmem_heap = None
        self._last_collective = None
        self._runtime_frozen = False
        self._prepared_run = None
        self._runtime_tensor_ids = None
        self._runtime_bound_addrs = {}
        self._session_closed = False
        self._dispatch_type_registry = _DispatchTypeRegistry()
        # Sticky when native cleanup cannot confirm completion.
        # External graph storage must then remain owned until the process is
        # restarted; freeing it could leave the device with dangling inputs.
        self._session_quarantined = False
        self._graph_plan_cache = plan_cache
        self._plan_entry = None
        self._session_closed = False
        self._session_quarantined = False
        del local_world_size
        del enable_profiling, enable_dep_opt, enable_runtime_scheduler
        # rank/world_size are kept: allreduce/all_gather codegen bake them into
        # the kernel and the megakernel pulls from every rank's symmetric buffer.
        self._rank = int(rank)
        self._world_size = int(world_size)
        self.num_warps = num_warps
        self._auto_declare = auto_declare
        # Optional graph-time allocator.  The default preserves standalone
        # operator behavior; model builders can provide ``tensor``/a context
        # allocator so hidden ABI workspaces remain metadata-only.
        self._tensor_allocator = tensor_allocator
        self._platform = platform
        hardware = self._configure_tiling(
            autotune=autotune, prune=prune,
            tiling_options=tiling_options,
            tiling_plan=tiling_plan, hardware=hardware)
        # Candidate exploration requires a complete hardware profile.
        self._intended_block_dim_explicit = intended_block_dim is not None
        self._mix_mode = mix_mode
        self._hardware = hardware
        if hardware is None and self._tiling_options.selection_path() != "builtin":
            self._hardware = hardware = self._acquire_hardware()
        if self._tiling_options.explores_candidates():
            if hardware is None:
                raise RuntimeError(
                    "candidate selection needs a HardwareProfile: the device query "
                    "and the model table both came up empty. Pass "
                    "HardwareProfile.pinned(<arch>), or drop prune=/autotune= "
                    "to use each tiling spec's built-in selection."
                )
            self._require_complete_hardware(hardware)
        # Derive launch width from the profile, retaining the 24-core fallback.
        if intended_block_dim is None:
            intended_block_dim = default_intended_block_dim(hardware, mix_mode)
        self._intended_block_dim = 24 if intended_block_dim is None else int(intended_block_dim)
        if self._intended_block_dim <= 0:
            raise ValueError("intended_block_dim must be positive")
        self._compiled_mix_mode = None
        self._compiled_ops = None
        self._compiled_ops_graph = None
        self._tiling_decisions: Dict[int, TilingDecision] = {}
        self._code_generator = CodeGenerator()
        self._op_table: Dict[int, OpTask] = {}
        self._tiling: Dict[int, ResolvedTiling] = {}
        self._tiling_specs: Dict[int, Any] = {}
        self._tiling_spec_overrides: Dict[str, OpTilingSpec] = {}
        self._dsl_src: Optional[str] = None
        # Check the actual native build before capture can release any storage.
        self._graph = (LogicalGraph(tensor_dump_enabled=MegaKernelUtils().tensor_dump_enabled)
                       if memory_policy == "planned" else Graph())
        # id(tensor) -> declaration metadata.
        self._declared: Dict[int, Tuple[str, int, int]] = {}
        self._compiled_tiling: Optional[Dict[int, tuple]] = None
        self._compiled_intended_block_dim: Optional[int] = None
        self._dump_dir: Optional[str] = None
        # peer_mem is written in-place; the graph only tracks output producers.
        self._all_gather_peer_keys: Set[int] = set()
        # Symmetric comm workspaces: same no-ordering story as peer_mem.
        self._comm_workspace_ranges: List[Tuple[Any, int, int]] = []
        self._inactive_experts_enabled: bool = False
        self._inactive_expert_groups: List[Tuple[int, int, int]] = []
        self._fusion_groups = []
        self._enable_static_fusion = enable_static_fusion
        self._fusion_applied = False
        self._execution_cache = None
        # TileGraph construction is immutable after capture. Keep the first
        # result for the planning, validation, serialization and launch-key
        # consumers that inspect the same Builder graph.
        self._tilegraph_cache = None
        self._tilegraph_serialized = None
        self._tilegraph_fingerprint = None
        self._launch_plan_identity = None

    # ------------------------------------------------------------------ helpers
    def _execution_program(self):
        if (getattr(self, "_is_execution_program", False) or
                not (getattr(self, "_fusion_groups", ()) or getattr(self, "_enable_static_fusion", False))):
            return self
        return self._apply_static_fusions()

    def _invalidate_execution_program(self):
        # Prepared native storage still owns its execution graph. A changed
        # source is rejected by its identity check until the builder is closed.
        if getattr(self, "_prepared_memory", None) is None and getattr(self, "_runtime_session", None) is None:
            self._execution_cache = None
            self._memory_report = None
            self._plan_entry = None
            self._tilegraph_cache = None
            self._tilegraph_serialized = None
            self._tilegraph_fingerprint = None
            self._launch_plan_identity = None

    def retain_output(self, tensor):
        """Keep a captured output's public storage, before its first consumer."""
        if self._memory_policy != "planned" or self._memory_closed or self._prepared_memory is not None:
            raise RuntimeError("retain_output() requires an unprepared planned builder")
        result = self._graph.retain_output(tensor)
        self._invalidate_execution_program()
        return result

    def capture_memory_stats(self):
        """Bytes of eager storage actually released during planned capture."""
        if self._memory_policy != "planned":
            raise RuntimeError("capture_memory_stats() requires planned memory")
        return dict(self._graph.capture.stats(), tensor_dump_enabled=self._graph.capture.tensor_dump_enabled)

    def intermediate(self, name, *, shape=None, dtype=None, device=None, like=None, layout=0, strides=None,
                     pool_hint=MemoryPool.Recyclable, init_data=None):
        """Declare GM or SHMEM storage with the source five-pool layout.

        Recyclable is the default. Init data uploads once during prepare();
        replay preserves subsequent writes. Kernel dtype/layout limits still apply.
        Use managed_input() for a producerless GM input filled by the caller.
        """
        if self._memory_policy != "planned" or self._memory_closed or self._prepared_memory is not None:
            raise RuntimeError("intermediate() requires an unprepared planned builder")
        if like is not None:
            if any(value is not None for value in (shape, dtype, device)):
                raise ValueError("use either like= or explicit shape/dtype/device")
            shape, dtype, device = tuple(like.shape), like.dtype, like.device
        if shape is None or dtype is None or device is None:
            raise ValueError("intermediate requires like= or shape, dtype and device")
        tensor = self._graph.intermediate(name, shape, dtype, torch.device(device), layout=layout, strides=strides,
                                         pool_hint=pool_hint, init_data=init_data)
        self._invalidate_execution_program()
        return tensor

    def managed_input(self, name, *, shape=None, dtype=None, device=None, like=None, layout=0, strides=None,
                      pool_hint=MemoryPool.Recyclable, init_data=None):
        """Declare a producerless GM input, allocated by prepare().

        Fill it with copy_to() after prepare() and before run(), or provide
        init_data for the initial upload. None and empty init_data are both
        legal; neither initializes unread bytes. Recyclable inputs follow the
        source lifetime rules and may share storage with later values: refill
        them before replay when needed. Persistent inputs keep their own slot.
        prepare() rejects source reuse plans that would overwrite a prefilled
        input before its consumers; use Persistent or reuse=False in that case.
        """
        if int(pool_hint) not in (int(MemoryPool.Persistent), int(MemoryPool.Recyclable)):
            raise ValueError("managed input requires Persistent or Recyclable GM")
        tensor = self.intermediate(name, shape=shape, dtype=dtype, device=device, like=like, layout=layout,
                                   strides=strides, pool_hint=pool_hint, init_data=init_data)
        self._graph.declare_input(tensor)
        self._declared[id(tensor)] = (tensor.name, int(tensor.pool_hint), 0)
        return tensor

    def bind_shmem(self, heap: ShmemHeap):
        """Borrow an initialized heap; share this object across cached builders."""
        if self._memory_policy != "planned" or self._memory_closed or self._prepared_memory is not None:
            raise RuntimeError("bind_shmem() requires an unprepared planned builder")
        if not isinstance(heap, ShmemHeap) or (heap.rank, heap.world_size) != (self._rank, self._world_size):
            raise ValueError("ShmemHeap rank/world_size must match the builder")
        heap._validate()
        self._graph.capture._borrowed_stores.add(storage_key(heap.tensor))
        self._shmem_heap = heap

    def _comm_tensor(self, tensor, name, pool, *, shape, dtype, device):
        if tensor is None:
            # Provisional descriptor: a failed tiling/validation must not
            # reserve an intermediate name and prevent retrying make_*().
            tensor = TensorRef(f"{name}_{len(self._graph._nodes)}", shape, dtype, torch.device(device),
                               self._graph.token, pool_hint=pool)
        if not isinstance(tensor, TensorRef) or int(tensor.pool_hint) != int(pool):
            raise ValueError(f"planned {name} requires a {MemoryPool(pool).name} TensorRef")
        return tensor


    def _allocate_tensor(
        self, shape, dtype: torch.dtype, device=None, *, name: str = ""
    ) -> torch.Tensor:
        """Allocate an internal ABI tensor through the active graph policy.

        Operators use this for private workspace and placeholder tensors.  A
        model graph passes a ShapeTensor allocator, while standalone tests
        leave the hook unset and receive the historical real NPU allocation.
        """
        if self._tensor_allocator is not None:
            return self._tensor_allocator(tuple(shape), dtype, name=name)
        return torch.empty(tuple(shape), dtype=dtype, device=device)

    def declare_tensor(
        self,
        tensor: torch.Tensor,
        name: str,
        pool_hint: int = 0,
        external_addr: int = 0,
    ) -> None:
        """Pin wire metadata; declare a planned name before the first make_* call.

        A name identifies its original descriptor. Borrowed alias writes get
        separate, automatically named SSA descriptors at the same address.
        Repeating the same declaration is harmless; renaming is rejected.
        """
        self._require_mutable_runtime()
        if self._runtime_session is not None or self._memory_closed:
            raise RuntimeError("prepared/closed graph is immutable")
        if self._memory_policy == "planned":
            if self._prepared_memory is not None:
                raise RuntimeError("prepared/closed graph is immutable")
            if not isinstance(name, str):
                raise ValueError("tensor name must be a string")
            expected = tensor.pool_hint if isinstance(tensor, TensorRef) else MemoryPool.External
            address = 0 if isinstance(tensor, TensorRef) or self._graph.is_released(tensor) else int(tensor.data_ptr())
            if int(pool_hint) != int(expected) or external_addr != address:
                raise ValueError("planned ownership is determined by managed TensorRef vs caller Tensor")
            previous = self._declared.get(id(tensor))
            if previous is not None:
                if previous[0] != name:
                    raise ValueError(f"tensor already named {previous[0]!r}; declare its name before the first make_* call")
                return
        self._graph.declare_tensor(
            tensor, name, pool_hint=pool_hint, external_addr=external_addr
        )
        self._declared[id(tensor)] = (name, int(pool_hint), int(external_addr))
        self._invalidate_execution_program()

    def _plan_io_declarations(
        self,
        op_type: str,
        inputs: List[torch.Tensor],
        outputs: List[torch.Tensor],
        *,
        weight_input_indices: Optional[Set[int]] = None,
        external: Optional[bool] = None,
    ) -> List[Tuple[torch.Tensor, Optional[str], int, int]]:
        """Compute the tensor declarations this op needs, mutating nothing.

        Kept separate from the commit so a tiling failure cannot leave stray
        declarations behind (see _register_op).

        ``external`` marks the op's io as caller-owned NPU memory: the wire keeps
        MemoryPool.External and the real address, because build_opgraph_from_graph()
        prefers declared metadata over data_ptr() and zeroes the address of every
        other pool.  Without it the runtime would treat the caller's buffers as
        recyclable and never bind them.
        """
        if not self._auto_declare:
            return []
        if self._memory_policy == "planned":
            return [(t, None,
                     int(t.pool_hint if isinstance(t, TensorRef) else MemoryPool.External),
                     0 if isinstance(t, TensorRef) or self._graph.is_released(t) else int(t.data_ptr()))
                    for t in (*inputs, *outputs) if id(t) not in self._declared]
        weight_input_indices = weight_input_indices or set()
        candidates: List[Tuple[torch.Tensor, str, int, int]] = []
        for i, t in enumerate(inputs):
            # Produced intermediates remain pool-managed.
            if external and self._graph.find_producer(t) is None:
                candidates.append((t, f"{op_type}.in{i}",
                                   int(MemoryPool.External), int(t.data_ptr())))
                continue
            pool = (
                int(MemoryPool.Persistent)
                if i in weight_input_indices
                else int(MemoryPool.Recyclable)
            )
            candidates.append((t, f"{op_type}.in{i}", pool, 0))
        for i, t in enumerate(outputs):
            if external:
                candidates.append((t, f"{op_type}.out{i}",
                                   int(MemoryPool.External), int(t.data_ptr())))
            else:
                candidates.append((t, f"{op_type}.out{i}",
                                   int(MemoryPool.Recyclable), 0))
        plan: List[Tuple[torch.Tensor, str, int, int]] = []
        pending: Set[int] = set()
        for tensor, name, pool, addr in candidates:
            key = id(tensor)
            if key in pending:
                continue
            existing = self._declared.get(key)
            if existing is not None:
                self._check_declaration_agrees(existing, (name, pool, addr))
                continue
            pending.add(key)
            plan.append((tensor, name, pool, addr))
        return plan

    @staticmethod
    def _check_declaration_agrees(existing, wanted) -> None:
        """An already-declared tensor keeps its metadata; losing an address is fatal.

        The name is cosmetic -- the first op to touch a shared tensor gets to
        name it.  The direction of a pool difference is not symmetric:

        - the existing declaration already carries a real address and the new
          one would not: keeping the existing loses nothing, because a bound
          buffer stays bindable;
        - the existing declaration has no address and the new one does: keeping
          the existing throws the caller's device address away, and the runtime
          can no longer bind that buffer.  That is the failure, and it is
          silent, so it is refused.
        """
        _, pool, addr = existing
        name, want_pool, want_addr = wanted
        if (pool, addr) == (want_pool, want_addr) or want_addr == 0:
            return
        raise ValueError(
            f"tensor already declared as pool={MemoryPool(pool).name} "
            f"addr={addr:#x}, but {name!r} needs "
            f"pool={MemoryPool(want_pool).name} addr={want_addr:#x}. "
            "Declare it once with declare_tensor() before the make_* calls, "
            "so the wire metadata does not depend on op order."
        )

    def _commit_io_declarations(
        self, plan: Sequence[Tuple[torch.Tensor, Optional[str], int, int]]
    ) -> None:
        for tensor, name, pool, addr in plan:
            if self._memory_policy == "planned":
                self._graph.declare_tensor(tensor, name, pool_hint=pool, external_addr=addr)
                name = self._graph._tensor_names[self._graph.ids[id(tensor)]]
                self._declared[id(tensor)] = (name, pool, addr)
            else:
                self.declare_tensor(tensor, name, pool_hint=pool, external_addr=addr)


    def _register_op(
        self,
        op_type: str,
        io_tensors,
        *,
        wire_op_name: Optional[str] = None,
        weight_input_indices: Optional[Set[int]] = None,
        tiling: Optional[TilingRequest] = None,
        # Explicit contract fields collected by make_*.
        tiling_fields: Optional[Dict[str, Optional[int]]] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
        extra_params: Optional[Dict[str, Any]] = None,
        external: Optional[bool] = None,
        input_shape_overrides=None,
    ) -> int:
        """Resolve tiling, then append the graph node and OpTask."""
        self._require_mutable_runtime()
        if getattr(self, "_is_execution_program", False):
            raise RuntimeError("register operators on the source builder")
        if self._runtime_session is not None or self._memory_closed:
            raise RuntimeError("prepared/closed graph is immutable; create a new builder")
        spec = get_op_spec(op_type)
        io_policy = spec.io_policy
        if io_policy.workspace_output_start is not None:
            start = io_policy.workspace_output_start(extra_params or {})
            if type(start) is not int or not 0 <= start <= len(io_tensors[1]):
                raise ValueError("invalid workspace output boundary")
            io_policy = _dataclass_replace(io_policy, workspace_output_indices=frozenset(range(start, len(io_tensors[1]))))
        if self._memory_policy == "planned":
            if self._prepared_memory is not None:
                raise RuntimeError("prepared/closed graph is immutable; create a new builder")
            self._graph.validate_op(op_type, *io_tensors, policy=io_policy)
            if any(int((extra_params or {}).get(key, 1)) > 1 for key in ("world_size", "rank_size")):
                if op_type not in ("all_gather", "ascendc_all_gather",
                                   "ascendc_all_reduce", "allreduce",
                                   "ascendc_moe_metadata_exchange",
                                   "ascendc_moe_dispatch",
                                   "ascendc_moe_combine"):
                    raise ValueError(
                        f"{op_type} (rank={self._rank}, world_size={self._world_size}) "
                        "does not support the planned SHMEM layout")
        graph_op_type = wire_op_name or spec.wire_op_name or op_type
        inputs, outputs = io_tensors
        input_shapes = normalize_input_shapes(inputs, input_shape_overrides)
        if (not input_shapes and self._memory_policy == "planned" and any(
                tuple(t.shape) != tuple(self._graph._descriptor_tensor(t).shape) for t in inputs)):
            # Capture views have per-use shapes even without an explicit
            # override; their canonical allocation descriptor stays physical.
            input_shapes = tuple(tuple(int(dim) for dim in t.shape) for t in inputs)
        registered_tiling_spec = get_tiling_spec(spec.tiling_spec_key)
        contract = registered_tiling_spec.contract
        user_tiling = coerce_tiling(contract, tiling, **(tiling_fields or {}))
        tiling_spec = self._tiling_spec_for(
            op_type, user_tiling, spec, registered_tiling_spec)
        validate_spec(
            op_type, tiling_spec, contract,
            expected_key=registered_tiling_spec.key)
        validate_user_tiling_fields(op_type, user_tiling, contract)
        resolve_tiling = user_tiling
        options = self._effective_options(tiling_options, configs=configs)
        path = options.selection_path()
        op_configs = options.configs
        op_ignore = tuple(options.ignore_config_keys)
        if op_configs is None:
            registered = self._op_configs.get(op_type)
            if registered is not None:
                op_configs, registered_ignore = registered
                op_ignore = op_ignore or registered_ignore
        if op_configs is not None and path == "builtin":
            raise ValueError(
                f"configs= for op_type={op_type!r} needs an explicit switch: "
                "pass prune=True to order them by the cost model, or "
                "autotune=False to take the first one that fits the hardware"
            )
        # Default configs are used only by autotune=False, not as a search space.
        configs_from_caller = op_configs is not None
        if (
            op_configs is None
            and path == "default_config"
            and tiling_spec.default_configs
        ):
            op_configs = tiling_spec.default_configs
        decision = None
        fallback_decision = None
        # Occurrence is stable across graph ids and spec compatibility is
        # validated separately through key, policy version and packed fields.
        occurrence = self._op_occurrences.get(op_type, 0)
        locator = (op_type, occurrence)
        if (
            self._hardware is None
            and (self._selection_source is not None or options.explores_candidates())
        ):
            self._acquire_hardware()
        selection_problem = self._tiling_problem(
            op_type, inputs, outputs, extra_params=extra_params, input_shapes=input_shapes)
        selection_record = (
            self._selection_source.lookup(
                locator,
                selection_problem,
                tiling_spec,
            )
            if self._selection_source is not None
            else None
        )
        if selection_record is not None:
            decision = self._decide_from_selection_source(
                op_type, tiling_spec, contract, user_tiling, locator,
                selection_record, selection_problem)
        if decision is None and options.explores_candidates():
            decision, fallback_decision = self._select_candidate_decision(
                op_type, tiling_spec, contract, user_tiling, resolve_tiling, options,
                op_configs, op_ignore, path, selection_problem,
                configs_from_caller)
        if decision is None:
            # No plan or candidate search: use the same spec resolve path
            # with the caller's structured constraints.
            resolved = resolve_request(tiling_spec, selection_problem, resolve_tiling)
            resolved = validate_resolved_tiling(op_type, tiling_spec, resolved, contract)
        else:
            resolved = decision.resolved
        try:
            validate_resolved_assertions(op_type, tiling_spec.key, user_tiling,
                                         resolved, contract)
        except ValueError as exc:
            if fallback_decision is None:
                raise
            raise ValueError(
                f"{exc}; pruning had already fallen back: "
                f"{fallback_decision['fallback_reason']}"
            ) from exc

        collective = self._memory_policy == "planned" and bool((extra_params or {}).get("planned_collective"))
        source_collective = (self._memory_policy == "planned"
                             and op_type in ("ascendc_all_reduce", "ascendc_all_gather",
                                             "ascendc_moe_metadata_exchange",
                                             "ascendc_moe_dispatch",
                                             "ascendc_moe_combine"))
        if collective or source_collective:
            ranks = int((extra_params or {}).get("world_size", (extra_params or {}).get("rank_size", 1)))
            if ranks != self._world_size or int((extra_params or {}).get("rank", self._rank)) != self._rank:
                raise ValueError("planned collective rank/world_size must match the builder")
            if not 1 <= ranks <= 8:
                raise ValueError("planned collective supports 1..8 ranks")
            if resolved.tilecnt > self._intended_block_dim:
                raise ValueError("collective waits require tilecnt <= intended_block_dim; increase tile size or launch width")
            if not 0 < inputs[0].numel() * inputs[0].element_size() <= 2**31 - 1:
                raise ValueError("planned collective requires a nonempty input within the signed copy capacity")
        # Commit declarations, graph node, dispatch entry, and tiling together.
        if weight_input_indices is None:
            weight_input_indices = set(io_policy.weight_input_indices)
        if external is None:
            external = io_policy.external
        declarations = self._plan_io_declarations(
            op_type,
            list(inputs),
            list(outputs),
            weight_input_indices=weight_input_indices,
            external=bool(external),
        )
        self._commit_io_declarations(declarations)
        node_extra_params: Dict[str, Any] = {
            "opgraph_op_name": graph_op_type,
            "opgraph_omit_attrs": spec.opgraph_omit_attrs,
            "opgraph_omit_deps": spec.opgraph_omit_deps,
        }
        node_extra_params.update(extra_params or {})
        node_extra_params["opgraph_input_shapes"] = input_shapes
        self._graph.new_node(
            tasks=[],
            op_type=graph_op_type,
            io_tensors=io_tensors,
            extra_params=node_extra_params,
            **({"policy": io_policy} if self._memory_policy == "planned" else {}),
        )
        op_id = len(self._graph._nodes) - 1
        # Assign the dense dispatch-type ID from the codegen body: ops
        # sharing (kernel, constexpr, template) share one branch; adding
        # instances keeps the same ID set (cache hit on the dispatch
        # source) while changing any constexpr yields a new body hash
        # (new ID, new branch, cache miss).
        codegen_body = registry.get_codegen(op_type)(
            OpTask(op_id=op_id, op_type=op_type, io_tensors=io_tensors,
                   extra_params=node_extra_params,
                   inner_block=resolved.inner_block)).strip()
        dispatch_type = self._dispatch_type_registry.assign(codegen_body)
        # Flow the dispatch type into the graph node's attrs so the
        # OpGraph → driver → opCtx.addr chain carries it to the kernel.
        self._graph._nodes[op_id].extra_params["dispatch_type"] = dispatch_type
        if collective:
            node = self._graph._nodes[op_id]
            previous = getattr(self, "_last_collective", None)
            if previous is not None:
                # Only collectives share the SHMEM stage. Their completion join
                # is inside the kernel; unrelated compute has no control edge.
                node.order_deps.append(previous)
            self._last_collective = node
        self._op_table[op_id] = OpTask(
            op_id=op_id,
            op_type=op_type,
            io_tensors=io_tensors,
            extra_params=node_extra_params,
            inner_block=resolved.inner_block,
            dispatch_type=dispatch_type,
            is_mix=(spec.device_core == "mix"),
        )
        self._tiling[op_id] = resolved
        self._tiling_specs[op_id] = tiling_spec
        if decision is None:
            hw_key = self._hardware.fingerprint if self._hardware is not None else "builtin"
            decision = TilingDecision(
                resolved, hardware_key=hw_key,
                hardware_source=getattr(self._hardware, "source", None),
                **(fallback_decision or dict(
                    origin="builtin", rationale="built-in spec geometry",
                    rejected_reasons={}, candidate_count=1)))
        self._tiling_decisions[op_id] = decision
        self._op_types[op_id] = op_type
        self._op_occurrences[op_type] = occurrence + 1
        if selection_record is not None and selection_record.origin == "plan":
            self._plan_consumed.add(locator)
        self._tiling_frozen = True
        self._invalidate_execution_program()
        return op_id

    def _model_structure_signature(self) -> str:
        """Signature over the committed ops, in registration order."""
        ops = []
        order, types, specs = self._registration_ordered_ids(), self._op_types, self._tiling_specs
        for op_id in order:
            op_type = types[op_id]
            tiling_spec = specs[op_id]
            ops.append((
                op_type,
                tiling_spec.key,
                tiling_spec.policy_version,
                *tiling_spec.contract.packed_layout.fields,
            ))
        return model_structure_signature(ops)

    def _finalize_plan(self) -> None:
        """compile()-time plan checks: signature first, then leftovers.

        Both are fatal.  A plan that does not describe this model, or describes
        more than this model, cannot be the reproducible input it exists to be.
        """
        if self._plan is None:
            return
        check_plan_hardware(self._plan, self._hardware, self._plan_path)
        actual = self._model_structure_signature()
        if self._plan.model_signature != actual:
            raise PlanError(
                "the loaded tiling plan was exported for a different model: "
                f"plan signature {self._plan.model_signature}, current model "
                f"{actual}. Re-export the plan from the current model."
            )
        leftovers = [entry.locator for entry in self._plan.entries
                     if entry.locator not in self._plan_consumed]
        if leftovers:
            raise PlanError(
                f"the loaded tiling plan has {len(leftovers)} entr(ies) that never "
                f"matched an op: {leftovers}. The plan and the model disagree; no "
                "binary is produced."
            )

    def export_tiling_plan(self, path: str) -> None:
        """Write the committed decisions to a plan file.

        Only caller-owned or measured results are exportable: a ``provisional``
        value is the pre-compile() placeholder (invariant 7), while a builtin
        value has not been selected or measured for the current hardware.
        """
        if not self._tiling:
            raise PlanError("nothing to export: register ops with make_*() first")
        entries, occurrence = [], {}
        order, types, specs, tilings, decisions, tasks = (
            self._registration_ordered_ids(), self._op_types, self._tiling_specs,
            self._tiling, self._tiling_decisions, self._op_table)
        for op_id in order:
            op_type, resolved, tiling_spec, decision = types[op_id], tilings[op_id], specs[op_id], decisions[op_id]
            if decision.origin not in EXPORTABLE_ORIGINS:
                raise PlanError(
                    f"op_id={op_id} ({op_type}) has origin={decision.origin!r}, which "
                    f"a committed plan may not carry ({sorted(EXPORTABLE_ORIGINS)}). "
                    "Build with autotune=False to get default_config values, or fix "
                    "the tiling explicitly with tile_*."
                )
            index = occurrence.get(op_type, 0)
            occurrence[op_type] = index + 1
            entries.append(PlanEntry(
                op_type=op_type, occurrence_index=index, origin=decision.origin,
                shape_key=tensor_shape_key(resolve_input_tensors(tasks[op_id].io_tensors[0],
                    tasks[op_id].extra_params.get("opgraph_input_shapes", ())), tasks[op_id].io_tensors[1]),
                tiling_spec_key=tiling_spec.key,
                policy_version=tiling_spec.policy_version,
                packed_fields=tiling_spec.contract.packed_layout.fields,
                inner_block=dict(resolved.inner_block),
                tile_geometry=dict(resolved.tile_geometry)))
        plan = build_plan(
            entries,
            model_signature=self._model_structure_signature(),
            hardware=profile_to_json(self._hardware),
            tiling_versions={"candidate_space": CANDIDATE_SPACE_VERSION,
                             "resource_model": RESOURCE_MODEL_VERSION})
        dump_plan(plan, path)
        _LOGGER.info("exported tiling plan with %d entries to %s",
                     len(entries), path)

    def _acquire_hardware(self):
        """Explicit profile > runtime query > model table (design section 3).

        Shared by the constructor and per-op ``prune=True`` so both honour the
        same chain; a builder using builtin geometry must not lose device detection just
        because pruning was requested on a single make_*().  Resolving the profile
        also re-derives the launch width, otherwise the same configuration would
        score candidates against 24 when pruning is requested per-op but against
        ``aiv_count`` when it is requested on the builder.
        """
        if self._hardware is not None:
            return self._hardware
        profile = HardwareProfile.detect()
        if profile is None:
            return None
        # A first resolution, not a change: nothing committed so far consulted
        # either value (builtin signatures exclude both), so bypass the freeze.
        object.__setattr__(self, "_hardware", profile)
        if not self._intended_block_dim_explicit:
            derived = default_intended_block_dim(profile, self._mix_mode)
            if derived:
                object.__setattr__(self, "_intended_block_dim", int(derived))
        return profile

    # Tiling decisions bake these in, so a later change would silently
    # invalidate every already-committed op (design section 3).
    _FROZEN_AFTER_FIRST_OP = ("_hardware", "_intended_block_dim", "_mix_mode")

    def _require_mutable_runtime(self):
        if self._runtime_frozen:
            raise RuntimeError("prepared runtime is frozen; capture a new graph instead")

    def _freeze_runtime(self):
        """Opt an owned graph into replay after validated Session preparation.

        The caller owns fixed external bindings. Input contents may change on
        the caller stream; graph configuration and captured storage stay fixed.
        Standalone run() keeps its full validation unless explicitly frozen.
        """
        if self._session_closed or self._session_quarantined or self._prepared_run is None:
            raise RuntimeError("prepare an open session before freezing runtime")
        if not self._runtime_frozen:
            # ResolvedTiling already owns immutable args and selection maps.
            self._tiling = MappingProxyType(dict(self._tiling))
            self._inactive_expert_groups = tuple(self._inactive_expert_groups)
            self._runtime_frozen = True

    def __setattr__(self, name, value):
        if name in self._FROZEN_AFTER_FIRST_OP and getattr(self, "_tiling_frozen", False):
            raise RuntimeError(
                f"{name.lstrip('_')} is frozen after the first make_*(); tiling "
                "decisions already used it. Build a new ModelBuilder instead."
            )
        object.__setattr__(self, name, value)

    # What each engine's constraints actually read.  Demanding the union would
    # reject a legitimate vector-only or cube-only profile.
    _ENGINE_REQUIRED = {
        "aiv": ("ub_bytes", "aiv_count"),
        "aic": ("l1_bytes", "l0a_bytes", "l0b_bytes", "l0c_bytes", "aic_count"),
    }

    @classmethod
    def _require_complete_hardware(cls, hardware) -> None:
        """At construction we do not yet know which engines the model uses, so
        require that at least one is fully described; the per-op check then
        enforces the fields that op's engine really needs."""
        if any(all(getattr(hardware, f) is not None for f in fields)
               for fields in cls._ENGINE_REQUIRED.values()):
            return
        raise ValueError(
            "prune=True requires a HardwareProfile describing at least "
            f"one engine; provide {cls._ENGINE_REQUIRED['aiv']} for vector ops "
            f"or {cls._ENGINE_REQUIRED['aic']} for cube ops"
        )

    def _require_hardware_for(self, engine, op_type) -> None:
        """Missing capacities must fail loudly: fits_hardware() would otherwise
        reject every candidate and the miss would read as a capacity problem."""
        fields = self._ENGINE_REQUIRED.get(engine)
        if fields is None:
            raise ValueError(
                f"op_type={op_type!r} does not declare a usable engine "
                f"(got {engine!r}); tiling pruning cannot size its resources"
            )
        missing = [f for f in fields if getattr(self._hardware, f) is None]
        if missing:
            raise ValueError(
                f"prune=True for op_type={op_type!r} needs {missing} in "
                f"the HardwareProfile (engine={engine!r})"
            )

    def _tiling_spec_for(
        self,
        op_type: str,
        user_tiling: TilingRequest,
        spec: Optional[OpSpec] = None,
        registered_tiling_spec=None,
    ) -> OpTilingSpec:
        """Choose request key, builder override, or the registered default."""
        if user_tiling.tiling_spec_key is not None:
            return get_tiling_spec(user_tiling.tiling_spec_key)
        if op_type in self._tiling_spec_overrides:
            return self._tiling_spec_overrides[op_type]
        spec = spec or get_op_spec(op_type)
        return registered_tiling_spec or get_tiling_spec(spec.tiling_spec_key)

    def _tiling_problem(
        self, op_type, inputs, outputs, *, extra_params=None, input_shapes=()
    ) -> TilingProblem:
        """Build the generic read-only context interpreted by an op plugin."""
        descriptors = ([self._graph._descriptor_tensor(t) for t in inputs]
                       if input_shapes and self._memory_policy == "planned" else None)
        return TilingProblem(
            op_type=op_type,
            inputs=resolve_input_tensors(inputs, input_shapes, descriptors),
            outputs=tuple(outputs),
            hardware=self._hardware,
            intended_block_dim=self._intended_block_dim,
            semantic_attrs=extra_params,
        )

    def _configure_tiling(self, *, autotune, prune, tiling_options,
                          tiling_plan, hardware):
        """Resolve the tiling configuration and load the plan, if any.

        Returns the profile the rest of ``__init__`` should use: an offline build
        adopts the one recorded in the plan (design section 7.2), so a machine
        without a device can still re-validate what it commits.
        """
        flat = {"autotune": autotune, "prune": prune}
        given = {k: v for k, v in flat.items() if v is not None}
        for name in given:
            if (tiling_options is not None
                    and getattr(tiling_options, name) is not None):
                raise ValueError(
                    f"{name}= was given both directly and inside "
                    "tiling_options; keep one of the two")
        if tiling_options is not None:
            self._tiling_options = (
                _dataclass_replace(tiling_options, **given)
                if given else tiling_options)
        elif given:
            self._tiling_options = TilingOptions(**given)
        else:
            self._tiling_options = TilingOptions()
        # Per-op_type candidate spaces registered via set_configs().
        self._op_configs: Dict[str, Tuple[Sequence, Tuple[str, ...]]] = {}
        # Plan handling has three moments (design section 2.1): parse metadata
        # here, match and mark consumed during make_*(), verify the model
        # signature and leftovers in compile().
        self._plan = (
            load_plan(tiling_plan, expect_hardware=hardware)
            if tiling_plan is not None else None)
        sources = (
            (PlanSelectionSource(self._plan),)
            if self._plan is not None else ()
        )
        self._selection_source = (
            SelectionSourceChain(sources) if sources else None)
        self._plan_path = tiling_plan
        self._plan_consumed: Set[Tuple[str, int]] = set()
        self._op_occurrences: Dict[str, int] = {}
        self._op_types: Dict[int, str] = {}
        if self._plan is not None and hardware is None:
            return profile_from_snapshot(self._plan.hardware)
        return hardware

    def _recheck_selection_resources(
        self, op_type, tiling_spec, resolved, locator, problem, origin
    ) -> None:
        """Re-run capacity checks for a selection supplied by an external source."""
        error_type = PlanError if origin == "plan" else ValueError
        if self._hardware is None:
            raise error_type(
                f"cannot re-validate the {origin} selection for {locator}: no "
                "HardwareProfile is available"
            )
        try:
            self._require_hardware_for(getattr(tiling_spec, "engine", None), op_type)
        except ValueError as exc:
            raise error_type(
                f"cannot re-validate the {origin} selection for {locator}: {exc}"
            ) from exc
        ok, why = fits_hardware(
            self._hardware,
            estimate_resources(tiling_spec, problem, resolved.selection))
        if not ok:
            raise error_type(
                f"the {origin} selection for {locator} does not fit the current "
                f"hardware ({why})"
            )

    def tile_dependency_gap(self) -> Optional[str]:
        """Which producer/consumer pairs got no tile edges, and why.

        ``_pair_edges()`` conservatively connects tiles with unknown footprints.
        Row-window intersections always use an interval scan. Actual edge
        counts above TILE_EDGE_WARNING_THRESHOLD warn without dropping edges.

        Rebuilds the tile graph so the answer reflects the current model, and
        returns rather than prints so it can be asserted without a device.
        Legacy unmodelled diagnostics, if supplied by another graph builder,
        are returned as text; core pair construction never returns a partial
        graph because a warning threshold was exceeded.
        """
        program = self._execution_program()
        if program is not self:
            return program.tile_dependency_gap()
        if not self._tiling:
            return None
        self._tilegraph()
        if not self._tile_edge_skipped:
            return None
        rows = "\n".join(f"    {line}" for line in self._tile_edge_skipped)
        return (
            "tile dependencies are incomplete: the pairs below produced no "
            "edges, so nothing distinguishes them from pairs that are genuinely "
            "independent:\n"
            f"{rows}\n"
            "    Check footprint modeling and graph/runtime dependency support.")

    def _decide_from_selection_source(
        self, op_type, tiling_spec, contract, user_tiling, locator,
        selection_record, problem
    ) -> TilingDecision:
        """Validate and resolve a structured selection returned by any source."""
        origin = selection_record.origin
        error_type = PlanError if origin == "plan" else ValueError
        validation_key = selection_record.validation_key
        expected = {
            "tiling_spec_key": tiling_spec.key,
            "policy_version": tiling_spec.policy_version,
            "packed_fields": contract.packed_layout.fields,
        }
        for name, current in expected.items():
            recorded = validation_key.get(name)
            if recorded != current:
                raise error_type(
                    f"the {origin} selection for {locator} uses {name}="
                    f"{recorded!r}, current tiling uses {current!r}")
        current_shape_key = tensor_shape_key(problem.inputs, problem.outputs)
        if validation_key.get("shape_key") != current_shape_key:
            raise error_type(
                f"the {origin} selection for {locator} targets a different exact "
                "tensor shape/dtype/layout")
        selection = selection_record.selection
        resolved = validate_resolved_tiling(
            op_type,
            tiling_spec,
            resolve_selection(tiling_spec, problem, selection),
            contract,
        )
        self._recheck_selection_resources(
            op_type, tiling_spec, resolved, locator, problem, origin)
        # Explicit pins remain assertions against every external source.
        for name, fixed in sorted(user_tiling.all_fields().items()):
            produced = {**dict(resolved.inner_block), **dict(resolved.tile_geometry)}
            if name in produced and int(fixed) != int(produced[name]):
                raise error_type(
                    f"{name}={fixed} conflicts with the {origin} selection for "
                    f"{locator}, which has {name}={produced[name]}. "
                    "Drop one of the two."
                )
        return TilingDecision(
            resolved, origin, f"selection supplied by {origin}",
            {}, 1,
            self._hardware.fingerprint if self._hardware is not None else origin,
            hardware_source=getattr(self._hardware, "source", None))

    def _select_candidate_decision(self, op_type, tiling_spec, contract, user_tiling,
                                   resolve_tiling, options, op_configs, op_ignore,
                                   path, problem, configs_from_caller=True):
        """Generate, filter and rank candidates for one op.

        Returns ``(decision, fallback_decision)``: the second is the dict-shaped
        diagnostic the caller folds into a decision when no candidate survived but
        the tiling spec default did.
        """
        decision = None
        fallback_decision = None
        if self._hardware is None:
            self._acquire_hardware()
        if self._hardware is None:
            raise RuntimeError(
                "candidate selection needs a HardwareProfile: the device query "
                "and the model table both came up empty. Pass "
                "HardwareProfile.pinned(<arch>) or drop prune= to use the "
                "tiling spec's built-in selection."
            )
        self._require_hardware_for(getattr(tiling_spec, "engine", None), op_type)
        # InnerBlock requests remain in the request so a fixed spec can
        # validate them as assertions while it searches TileGeometry.
        candidate_user_tiling = user_tiling
        candidates = []
        rejected = {}
        # Resource legality is a property of InnerBlock. All Geometry
        # candidates sharing an InnerBlock reuse the same check.
        resource_checks = {}
        # Count attempted candidates explicitly.
        attempted = 0
        dropped_fields: Tuple[str, ...] = ()
        if op_configs is not None:
            pairs, dropped_fields = normalize_configs(
                op_configs, contract, ignore=op_ignore,
                limit=options.max_candidates)
            # An explicit tile_* still wins per dimension (design §2.1).
            pairs = _apply_fixed_dims(pairs, candidate_user_tiling)
            candidate_source = "user_config"
            if dropped_fields:
                _LOGGER.warning(
                    "op_type=%r: ignoring %s from the given configs. The "
                    "megakernel launches once with intended_block_dim and "
                    "pipeline depth comes from the tiling spec's buffer_depths, "
                    "so these have no per-op meaning on Ascend.",
                    op_type, ", ".join(dropped_fields))
        else:
            pairs = [(t, None) for t in generate_candidates(
                tiling_spec,
                candidate_user_tiling,
                options.max_candidates,
                problem,
            )]
            candidate_source = "generator"
        # Nothing left to choose: one caller-supplied candidate that already
        # fixes every dimension this contract exposes.  Measuring it would
        # only compare it against itself.
        caller_pinned = _pins_every_dimension(candidate_user_tiling, contract) or (
            configs_from_caller and candidate_source == "user_config"
            and len(pairs) == 1 and _pins_every_dimension(pairs[0][0], contract))
        for candidate_value, label in pairs:
            attempted += 1
            asserted_tiling = (
                candidate_value
                if isinstance(candidate_value, TilingRequest) else None
            )
            key = candidate_key(candidate_value)
            # Diagnostics must name the config the caller actually wrote,
            # not just the converted tile_* key.
            prefix = f"{label} -> " if label else ""
            try:
                if isinstance(candidate_value, TilingSelection):
                    selection = candidate_value
                else:
                    selection = tiling_spec.baseline(
                        problem,
                        candidate_value,
                    )
                candidate_resolved = resolve_selection(
                    tiling_spec, problem, selection)
                candidate_resolved = validate_resolved_tiling(
                    op_type, tiling_spec, candidate_resolved, contract)
                inner_key = tuple(sorted(candidate_resolved.inner_block.items()))
                resource_check = resource_checks.get(inner_key)
                if resource_check is None:
                    estimate = estimate_resources(
                        tiling_spec, problem, candidate_resolved.selection)
                    resource_check = (estimate, *fits_hardware(self._hardware, estimate))
                    resource_checks[inner_key] = resource_check
                estimate, ok, reason = resource_check
            except (NotImplementedError, TypeError, ValueError) as exc:
                rejected[key] = f"{prefix}candidate validation failure: {exc}"
                if candidate_user_tiling.pinned_names():
                    raise ValueError(
                        f"cannot validate user-fixed tiling for {op_type}: {exc}"
                    ) from exc
                continue
            if ok:
                try:
                    if asserted_tiling is not None:
                        validate_resolved_assertions(
                            op_type, tiling_spec.key, asserted_tiling,
                            candidate_resolved, contract)
                except (TypeError, ValueError) as exc:
                    rejected[key] = f"{prefix}{exc}"
                    continue
                score = candidate_score(
                    tiling_spec,
                    problem,
                    candidate_resolved.selection,
                    candidate_resolved.runtime,
                    estimate,
                )
                candidates.append((score, candidate_resolved))
            else:
                rejected[key] = f"{prefix}{reason}"
        if not candidates:
            reason = "no feasible pruning candidates"
            if candidate_source == "user_config":
                # The caller named these configs, so the built-in default is
                # not a substitute for them.  Capacity differences between
                # CUDA/ROCm and Ascend are the usual cause, so say that.
                raise ValueError(
                    f"none of the {attempted} configs given for {op_type} fit "
                    f"{self._hardware.name}: on-chip capacities differ from the "
                    "GPU these configs were tuned on. Per-config reasons: "
                    f"{rejected}"
                )
            # The built-in default is the last tier, so it must clear the same
            # hard resource check. Catalog validation guarantees every plugin
            # provides the estimator used here.
            probe = validate_resolved_tiling(
                op_type,
                tiling_spec,
                resolve_request(tiling_spec, problem, resolve_tiling),
                contract,
            )
            ok, why = fits_hardware(
                self._hardware,
                estimate_resources(tiling_spec, problem, probe.selection),
            )
            if not ok:
                raise ValueError(
                    f"no safe tiling for {op_type}: every candidate and the "
                    f"built-in default exceed hardware limits ({why}); this "
                    "shape needs a new tiling spec. "
                    f"candidates={rejected}"
                )
            if options.fallback == "error":
                raise ValueError(
                    f"no feasible tiling candidates for {op_type}: {reason}; {rejected}")
            _LOGGER.warning("tiling prune fell back to builtin for %s: %s (%s)",
                            op_type, reason, rejected)
            # Reachable when the tiling spec's own default is feasible but was
            # not among the generated candidates.  Keeping the rejection
            # table matters: an ordinary builtin decision would make a prune
            # miss indistinguishable from a build that never explored candidates.
            fallback_decision = dict(
                origin="provisional",
                rationale="analytical pruning used the feasible builtin geometry",
                rejected_reasons=rejected,
                # Everything actually tried, so "all N were rejected" and
                # "there was nothing to try" stay distinguishable.
                candidate_count=attempted,
                fallback_reason=reason)
        else:
            if path == "default_config":
                # Caller order decides, exactly like config_space[0] in the
                # repo's function-level tuner; filtering only removes the
                # ones that cannot run at all.
                _, resolved = candidates[0]
                rationale = "first config that fits the hardware, caller order"
            else:
                _, resolved = min(candidates, key=lambda item: item[0])
                rationale = "bucketed utilization, then tile volume, then padding"
            origin = path
            if caller_pinned:
                # Nothing was selected: the caller left exactly one legal
                # value, so the result is theirs regardless of autotune=.
                origin = "pinned"
                rationale = "every contract dimension fixed by the caller"
            decision = TilingDecision(
                resolved, origin, rationale,
                rejected, attempted, self._hardware.fingerprint,
                hardware_source=self._hardware.source,
                fallback_reason=None,
                ignored_config_fields=dropped_fields)
        return decision, fallback_decision

    def _effective_options(
        self,
        tiling_options: Optional[TilingOptions],
        *,
        configs: Optional[Sequence],
    ) -> TilingOptions:
        """Per-op overrides layered on the builder default.

        ``configs=`` stays flat on make_*() because it is the one knob a caller
        reaches for when migrating an existing config table; everything else
        (prune/autotune and ignored keys) travels inside TilingOptions so
        the make_* signatures do not grow a parameter per knob.
        """
        options = tiling_options or self._tiling_options
        return (_dataclass_replace(options, configs=configs)
                if configs is not None else options)

    def set_configs(
        self,
        op_type: str,
        configs: Sequence,
        *,
        ignore_config_keys: Sequence[str] = (),
    ) -> None:
        """Register a candidate space for ``op_type``, mirroring set_tiling_spec().

        The table is normalised here so a config that does not fit this op's
        contract fails at registration rather than at the first ``make_*()``.
        """
        self._require_mutable_runtime()
        spec = get_op_spec(op_type)
        contract = get_tiling_spec(spec.tiling_spec_key).contract
        configs = list(configs)
        normalize_configs(configs, contract,
                          ignore=ignore_config_keys, limit=max(len(configs), 1))
        self._op_configs[op_type] = (configs, tuple(ignore_config_keys))

    def set_tiling_spec(self, op_type: str, tiling_spec: OpTilingSpec) -> None:
        """Override the default tiling plugin for ``op_type`` on this builder."""
        self._require_mutable_runtime()
        spec = get_op_spec(op_type)
        contract = get_tiling_spec(spec.tiling_spec_key).contract
        validate_spec(
            op_type, tiling_spec, contract,
            expected_key=spec.tiling_spec_key)
        self._tiling_spec_overrides[op_type] = tiling_spec

    def tiling_table(self) -> Dict[int, ResolvedTiling]:
        """Resolved tiling keyed by registration id (the value make_*()
        returned); stable across dispatch-id compaction."""
        order, tilings = self._registration_ordered_ids(), self._tiling
        return {index: tilings[op_id] for index, op_id in enumerate(order)}

    def tiling_report(self) -> Dict[int, TilingDecision]:
        """Per-op decisions keyed by registration id; stable across
        compaction."""
        order, decisions = self._registration_ordered_ids(), self._tiling_decisions
        return {index: decisions[op_id] for index, op_id in enumerate(order)}

    def _default_matmul_wire_name(self, op_name: Optional[str] = None) -> str:
        if op_name is not None:
            return op_name
        if self._platform in ("950", "A5"):
            return "matmulA5"
        return "Matmul"

    # ---------------------------------------------------------------- make_* API
    #
    # Every make_* takes the same tiling parameters, and every one of them is
    # optional -- ``make_add(x, y, out)`` is a complete call.  What they mean:
    #
    #   BLOCK_*=             assert a compiled InnerBlock field
    #   TILE_*=              select a runtime TileGeometry field
    #   tiling=TilingRequest(...) the same constraints as an object, for sharing
    #                        calls; setting a name both ways errors
    #   configs=[...]        your own candidate table (triton.Config / dict /
    #                        TilingRequest). Needs prune=True for model ranking
    #                        whether they are searched or taken in order
    #   tiling_options=      per-op TilingOptions, overriding the builder's
    #
    # Precedence, highest first: an explicit tile_* wins over a config entry,
    # which wins over the built-in candidate table, which wins over the
    # spec's default. A loaded tiling plan that disagrees with an explicit
    # tile_* is an error rather than a silent winner in either direction.

    def _claim_comm_workspace(self, buf: torch.Tensor, what: str) -> None:
        """Reject overlapping views of a collective's symmetric workspace."""
        if isinstance(buf, TensorRef) and self._memory_policy == "planned":
            if int(buf.pool_hint) == 3:
                return  # Source planner deliberately aliases every stage at offset zero.
            if any(buf is t for node in self._graph._nodes for group in node.io_tensors for t in group):
                raise ValueError(f"{what} cannot be reused; every collective requires independent sync flags")
            return  # Claim only on successful registration; failed make_* is retryable.
        start = int(buf.data_ptr())
        end = start + int(buf.numel()) * int(buf.element_size())
        for device, claimed_start, claimed_end in self._comm_workspace_ranges:
            if device == buf.device and max(start, claimed_start) < min(end, claimed_end):
                raise ValueError(
                    f"{what} overlaps a workspace already used by a collective "
                    "in this graph. Pass a distinct, non-overlapping buffer.")
        self._comm_workspace_ranges.append((buf.device, start, end))

    def _ascendc_tiling(
        self, op: str, inputs, outputs, attrs=None, *, input_shape_overrides=None
    ):
        """Call the op's ext tiling func once (vendor geometry + fields).

        Device gate: every tensor reaching the tiling call must sit on
        one NPU -- the ext only reads shape/dtype and the graph later
        serializes data_ptr() as a device address, so a host or
        cross-card tensor would register silently and read the wrong
        memory at run time. Shmem-allocated workspaces never reach this
        call (the comm ops pass only their data tensors here), so the
        gate cannot reject symmetric buffers.
        """
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc import (
            load_op_tiling_ext, make_ctx)
        _checks._assert_same_npu(op, list(inputs) + list(outputs))
        ext = load_op_tiling_ext(op)
        ctx = make_ctx(op, list(inputs), list(outputs), attrs=attrs,
                       input_shape_overrides=input_shape_overrides)
        return getattr(ext, f"{op}_tiling")(ctx)[0]

    def _unsupported(self, name: str):
        supported = ", ".join(registry.supported_ops())
        raise NotImplementedError(
            f"blade backend has no compute for {name!r}; supported: {supported}"
        )

    # ---------------------------------------------------------- compile / run
    def fuse_ops(self, op_ids, *, num_cores=24):
        """Queue source-style static fusion using registration IDs in topological order.

        A planned graph provides the four Persistent scoreboard/CSR buffers.
        All phases must use the same Cube/Vector engine. num_cores cannot
        exceed the intended launch width; MIX and overlapping groups are invalid.
        Graph export and plan_only preparation preserve registration; additional
        ops/groups invalidate the derived program. Actual preparation freezes it.
        """
        if self._memory_policy != "planned":
            raise ValueError("static fusion requires memory_policy='planned' for its native persistent buffers")
        if self._prepared_memory is not None or self._runtime_session is not None or self._memory_closed:
            raise RuntimeError("queue fusion before preparing the graph")
        ids = tuple(op_ids)
        if len(ids) < 2 or len(ids) != len(set(ids)) or any(type(i) is not int or not 0 <= i < len(self._op_table) for i in ids):
            raise ValueError("fusion needs at least two distinct valid registration IDs")
        if type(num_cores) is not int or not 0 < num_cores <= self._intended_block_dim:
            raise ValueError("num_cores must fit the intended launch width")
        groups = getattr(self, "_fusion_groups", [])
        if any(set(ids) & set(group) for group, _ in groups):
            raise ValueError("fusion groups must not overlap")
        if self._inactive_experts_enabled:
            from .inactive_experts import validate_fusion_groups
            order = self._registration_ordered_ids()
            validate_fusion_groups(self, (tuple(order[i] for i in ids),))
        self._fusion_groups = [*groups, (ids, num_cores)]
        self._invalidate_execution_program()

    def fuseOps(self, op_ids, *, numCores=24):
        """Source spelling of fuse_ops."""
        return self.fuse_ops(op_ids, num_cores=numCores)

    def _apply_static_fusions(self):
        from .static_fusion import apply_fusions
        return apply_fusions(self, _registered_kernel_types())

    def build_opgraph(self) -> bytes:
        from triton_dist.mega_triton_kernel.core.op_graph import (
            build_opgraph_from_graph,
            serialize_opgraph,
        )
        program = self._execution_program()
        graph = program._graph.export() if self._memory_policy == "planned" else build_opgraph_from_graph(self._graph)
        return serialize_opgraph(graph)

    def save_opgraph(self, path: str, *, svg: bool = True) -> None:
        """Write the OpGraph blob, and next to it an SVG of the same thing.

        The blob is what the runtime reads and the goldens compare; the SVG is
        for the human looking at why it is wrong.  It is written by default
        because a dump nobody can read gets dumped and then not looked at --
        pass ``svg=False`` where only the bytes matter.
        """
        from triton_dist.mega_triton_kernel.core.op_graph import (
            build_opgraph_from_graph,
            save_opgraph_to_file,
        )
        program = self._execution_program()
        opgraph = program._graph.export() if self._memory_policy == "planned" else build_opgraph_from_graph(self._graph)
        save_opgraph_to_file(opgraph, path)
        if svg:
            from ..dev_tools.graph_svg import (
                render_opgraph_svg, svg_path_for, write_svg)
            write_svg(svg_path_for(path),
                      render_opgraph_svg(opgraph, title=f"OpGraph  {path}"))

    def _tilegraph(self):
        """Tile-level view of this model: one TileNode per tile of every op.

        The OpGraph says which ops exist; this says how each was split, which is
        exactly what tiling decided.  Blade cannot reuse
        ``build_tilegraph_from_tasks()`` -- that reads ``TaskBase``, and blade
        has ``OpTask`` plus a ResolvedTiling -- so the nodes are expanded from
        ``tilecnt`` here, in the same wire format (``TileGraph.h``).

        Known compatible footprints use exact slice intersections. Unknown
        footprints or incompatible alias coordinates retain conservative
        dependencies. Large edge counts warn without dropping dependencies.
        """
        from triton_dist.mega_triton_kernel.core.tile_graph import TileGraph, TileNode
        program = self._execution_program()
        if program is not self:
            return program._tilegraph()
        if self._tilegraph_cache is not None:
            return self._tilegraph_cache
        nodes = []
        node_id: Dict[Tuple[int, int], int] = {}
        for op_id in sorted(self._tiling):
            for tile_id in range(self._tiling[op_id].tilecnt):
                node_id[(op_id, tile_id)] = len(nodes)
                nodes.append(TileNode(id=len(nodes), op_id=op_id, tile_id=tile_id,
                                      output_index=0))
        if self._memory_policy == "planned":
            from .tile_optimizer import PlannedTileGraph
            bindings = []
            edges = self._tile_edges(node_id, coarse_bindings=bindings)
            graph = PlannedTileGraph(nodes=nodes, edges=edges, coarse_bindings=tuple(bindings))
        else:
            graph = TileGraph(nodes=nodes, edges=self._tile_edges(node_id))
        if self._inactive_experts_enabled:
            from .inactive_experts import build_inactive_tilegraph
            graph = build_inactive_tilegraph(self, graph)
        if getattr(self, "_optimize_tile_graph", self._memory_policy == "planned"):
            from .tile_optimizer import PlannedTileGraph, optimize_tile_graph, ordered_coarse_bindings
            from triton_dist.mega_triton_kernel.core.op_graph import build_opgraph_from_graph
            logical = (self._graph.export() if isinstance(self._graph, LogicalGraph)
                       else build_opgraph_from_graph(self._graph))
            if not isinstance(graph, PlannedTileGraph):
                # External builders can opt in to tile optimization as well.
                from collections import Counter
                counts = Counter((nodes[e.src].op_id, nodes[e.dst].op_id)
                                 for e in {(e.src, e.dst): e for e in graph.edges}.values())
                full = {pair for pair, count in counts.items()
                        if count == self._tiling[pair[0]].tilecnt * self._tiling[pair[1]].tilecnt}
                graph = PlannedTileGraph(graph.nodes, graph.edges, ordered_coarse_bindings(logical, full))
            # The compact-active callback consumes init fanout and advances
            # matching lanes itself. Preserve that interface during reduction.
            if self._inactive_experts_enabled:
                from .inactive_experts import execution_groups
                protected = {op for producer, up, down in execution_groups(self)
                             for op in (producer, *range(up, down + 1))}
            else:
                protected = set()
            graph = optimize_tile_graph(logical, graph, protected_ops=protected)
        self._tilegraph_cache = graph
        return graph

    def register_inactive_expert_group(self, producer, up, down):
        """Declare init-routing -> expert chain using stable registration IDs."""
        self._require_mutable_runtime()
        if (getattr(self, "_compiled_intended_block_dim", None) is not None or
                self._prepared_memory is not None or self._runtime_session is not None or self._memory_closed):
            raise RuntimeError("register inactive expert groups before compile()/prepare()")
        self._inactive_expert_groups.append((int(producer), int(up), int(down)))
        self._invalidate_execution_program()

    def configure_inactive_expert_dispatch(self, enabled=True):
        """Select the final callback graph; returned groups keep registration IDs."""
        self._require_mutable_runtime()
        if (getattr(self, "_compiled_intended_block_dim", None) is not None or
                self._prepared_memory is not None or self._runtime_session is not None or self._memory_closed):
            raise RuntimeError("configure inactive expert dispatch before compile()")
        if self._execution_backend == "decentralized":
            # Static decentralized execution delegates dynamic inactive lanes to
            # device kernels instead of AICPU callbacks.
            self._inactive_experts_enabled = False
            self._invalidate_execution_program()
            return {}
        previous = (self._inactive_experts_enabled, self._execution_cache, self._memory_report, self._plan_entry)
        try:
            self._inactive_experts_enabled = bool(enabled)
            self._invalidate_execution_program()
            if not enabled:
                return {}
            from .inactive_experts import callback_metadata
            metadata = callback_metadata(self._execution_program())
            return dict(metadata, inactive_expert_groups=tuple(self._inactive_expert_groups))
        except BaseException:
            (self._inactive_experts_enabled, self._execution_cache,
             self._memory_report, self._plan_entry) = previous
            raise

    # Warn once per op pair when actual edges exceed this count; keep all edges.
    TILE_EDGE_WARNING_THRESHOLD = 40_000_000
    # Source TileGraphBuildOptions::max_full_edges: precise construction falls
    # back to connectFull after this many edges for one shared tensor.
    TILE_PRECISE_EDGE_LIMIT = 1_000_000

    def _tile_footprint(self, op_id, tile_id, tensor, *, role, index):
        """Which slice of ``tensor`` this op's tile touches, or None if unknown.

        None denotes unknown coverage; _pair_edges retains conservative
        producer-consumer edges for it. Specs should return a sound window
        (over-approximation is fine -- overlaps() clamps to the tensor shape)
        or whole-tensor for data-dependent accesses like gather tables.
        Large edge counts only warn; no dependencies are omitted.
        """
        tiling_spec = self._tiling_specs.get(op_id)
        resolved = self._tiling.get(op_id)
        fn = getattr(tiling_spec, "tile_footprint", None)
        if fn is None or resolved is None:
            return None
        if role == "input":
            task = getattr(self, "_op_table", {}).get(op_id)
            shapes = getattr(task, "extra_params", {}).get("opgraph_input_shapes", ())
            descriptor = self._graph._descriptor_tensor(tensor) if shapes and self._memory_policy == "planned" else None
            tensor = input_view(tensor, index, shapes, descriptor)
        try:
            return fn(resolved, tile_id, tensor, role=role, index=index)
        except TypeError:
            # The elementwise/reduce strategies split one axis the same way for
            # every tensor, so they take no role/index.
            return fn(resolved, tile_id, tensor)

    def _tile_edges(self, node_id, *, coarse_bindings=None):
        from triton_dist.mega_triton_kernel.core.tile_graph import EdgeOrigin, TileEdge

        if self._memory_policy == "planned":
            self._tile_edge_skipped = []
            node_ids = {id(n): i for i, n in enumerate(self._graph._nodes)}
            edges = {}
            # Source buildOpEdges emits one pair per (producer, consumer) that
            # shares any tensor. buildTileGraphEdges binds such a pair only
            # when the unioned tile edges cover the full srcCount*dstCount
            # product (precise) or after connectFull made them full
            # (conservative fallback).
            data_pairs = {}
            fallback_pairs = set()
            for dst in self._registration_ordered_ids():
                node = self._graph._nodes[dst]
                workspace_inputs, _ = self._graph._roles(*node.io_tensors, node.io_policy)
                full_deps = {node_ids[id(n)] for n in node.order_deps}
                for index, (producer_node, output_index) in node.input_producers.items():
                    src = node_ids[id(producer_node)]
                    if output_index < 0:
                        full_deps.add(src)
                        continue
                    _, workspace_outputs = self._graph._roles(*producer_node.io_tensors, producer_node.io_policy)
                    semantic = index not in workspace_inputs and output_index not in workspace_outputs
                    if (src, dst) in fallback_pairs:
                        continue
                    pair_edges = self._pair_edges(
                            node_id, src, output_index, dst, index, node.io_tensors[0][index],
                            EdgeOrigin, TileEdge, source_tensor=producer_node.io_tensors[1][output_index])
                    if semantic and any(edge.origin == EdgeOrigin.Conservative for edge in pair_edges):
                        fallback_pairs.add((src, dst))
                    for edge in pair_edges:
                        key = (edge.src, edge.dst)
                        if semantic:
                            data_pairs.setdefault((src, dst), set()).add(key)
                        edges[key] = edge
                # Write-after-read and scratch writes require the complete
                # earlier access to finish, regardless of output footprints.
                for src in full_deps:
                    if self._tiling[src].tilecnt * self._tiling[dst].tilecnt > self.TILE_EDGE_WARNING_THRESHOLD:
                        _LOGGER.warning("tile dependency edge count exceeds %s: op %s -> op %s; "
                                        "continuing without dropping dependencies",
                                        self.TILE_EDGE_WARNING_THRESHOLD, src, dst)
                    for source_tile in range(self._tiling[src].tilecnt):
                        for target_tile in range(self._tiling[dst].tilecnt):
                            edge = TileEdge(src=node_id[(src, source_tile)], dst=node_id[(dst, target_tile)],
                                            origin=EdgeOrigin.Conservative)
                            edges[(edge.src, edge.dst)] = edge
            if coarse_bindings is not None:
                from .tile_optimizer import ordered_coarse_bindings
                # Same full-product test as source buildTileGraphEdges, after
                # unioning shared output/input ports and before tile rewrites.
                # A precise-but-partial intersection keeps its partial edges
                # and is NOT bound: the planner would otherwise treat the whole
                # op pair as ordered while the schedule only orders some tiles,
                # letting a reused address be overwritten early.
                full = {pair for pair, es in data_pairs.items()
                        if len(es) == self._tiling[pair[0]].tilecnt * self._tiling[pair[1]].tilecnt}
                logical = self._graph.export()
                if getattr(self, "_is_execution_program", False):
                    # Dispatch IDs only rename the already-constructed graph.
                    # Preserve source coarse-pair priority before that rename.
                    logical.ops = [logical.ops[i] for i in self._registration_ordered_ids()]
                coarse_bindings.extend(ordered_coarse_bindings(logical, full))
            return list(edges.values())

        producer: Dict[int, Tuple[int, int]] = {}     # tensor key -> (op_id, out index)
        edges = []
        self._tile_edge_skipped = []
        # Scan in registration order: the last-writer-wins producer map
        # below assumes dataflow order, which the (possibly compacted)
        # node list does not preserve.
        for op_id in self._registration_ordered_ids():
            node = self._graph._nodes[op_id]
            inputs, outputs = node.io_tensors
            # A tile completes all its outputs together. Count each producer /
            # consumer tile pair once, even when they share multiple tensors.
            dependencies = {}
            for in_idx, tensor in enumerate(inputs):
                key = _tensor_key(tensor)
                src = producer.get(key)
                if src is None:
                    continue
                src_op, out_idx = src
                for edge in self._pair_edges(
                        node_id, src_op, out_idx, op_id, in_idx, tensor,
                        EdgeOrigin, TileEdge,
                        source_tensor=self._graph._nodes[src_op].io_tensors[1][out_idx]):
                    dependencies.setdefault((edge.src, edge.dst), edge)
            edges.extend(dependencies.values())
            for out_idx, tensor in enumerate(outputs):
                key = _tensor_key(tensor)
                producer[key] = (op_id, out_idx)
        return edges

    def _pair_edges(self, node_id, src_op, out_idx, dst_op, in_idx, tensor,
                    EdgeOrigin, TileEdge, *, source_tensor=None):
        """Intersect compatible view ranges; conservatively order unknown or reshaped accesses."""
        src_tiles = self._tiling[src_op].tilecnt if src_op in self._tiling else 0
        dst_tiles = self._tiling[dst_op].tilecnt if dst_op in self._tiling else 0
        if not src_tiles or not dst_tiles:
            return []
        task = getattr(self, "_op_table", {}).get(dst_op)
        shapes = getattr(task, "extra_params", {}).get("opgraph_input_shapes", ())
        descriptor = (self._graph._descriptor_tensor(tensor) if shapes and self._memory_policy == "planned" else None)
        tensor = input_view(tensor, in_idx, shapes, descriptor)
        shape = tuple(int(s) for s in tensor.shape)
        same_view = source_tensor is None or _same_tensor_view(source_tensor, tensor)
        planned = self._memory_policy == "planned"
        # Source compares reshaped RowMajor tensors in physical coordinates.
        logical_reshape = (isinstance(tensor, InputShapeView) and source_tensor is not None and
                           source_tensor.dtype == tensor.dtype and
                           storage_offset(source_tensor) == storage_offset(tensor) and
                           tuple(source_tensor.shape) != tuple(tensor.shape))
        reshape = (logical_reshape or (planned and not same_view and source_tensor is not None and
                   source_tensor.dtype == tensor.dtype and source_tensor.numel() == tensor.numel() and
                   storage_offset(source_tensor) == storage_offset(tensor) and
                   source_tensor.is_contiguous() and tensor.is_contiguous()))
        # External graph edges match views by data pointer and byte length.
        # Keep each view for footprint calculation so the existing byte-range
        # path can compare producer writes with consumer reads.
        external_alias = (not planned and not same_view and
                           source_tensor.is_contiguous() and tensor.is_contiguous() and
                           _tensor_key(source_tensor) == _tensor_key(tensor))
        source_view = source_tensor if reshape or external_alias else tensor
        if same_view or reshape or external_alias:
            writes = [self._tile_footprint(src_op, t, source_view,
                                           role="output", index=out_idx)
                      for t in range(src_tiles)]
        else:
            writes = [None] * src_tiles
        reads = [self._tile_footprint(dst_op, t, tensor, role="input", index=in_idx)
                 for t in range(dst_tiles)]

        def connect_full():
            # Source connectFull: an unknown footprint orders the entire op
            # pair. Retain upstream's warning-only policy for large edge sets.
            if src_tiles * dst_tiles > self.TILE_EDGE_WARNING_THRESHOLD:
                _LOGGER.warning(
                    "tile dependency edge count exceeds %s: op %s -> op %s; "
                    "continuing without dropping dependencies",
                    self.TILE_EDGE_WARNING_THRESHOLD, src_op, dst_op)
            return [TileEdge(src=node_id[(src_op, src)], dst=node_id[(dst_op, dst)],
                             origin=EdgeOrigin.Conservative)
                    for src in range(src_tiles) for dst in range(dst_tiles)]

        limit = getattr(self, "TILE_PRECISE_EDGE_LIMIT", 1_000_000) if planned or logical_reshape else None
        if (planned or logical_reshape) and any(x is None for x in writes + reads):
            return connect_full()
        if reshape:
            from .tile_optimizer import row_major_runs, runs_overlap
            producer_runs = [row_major_runs(tuple(source_tensor.shape), fp) for fp in writes]
            consumer_runs = [row_major_runs(shape, fp) for fp in reads]
            if any(runs is None for runs in producer_runs + consumer_runs):
                return connect_full()
            edges = []
            for dst, read in enumerate(consumer_runs):
                for src, write in enumerate(producer_runs):
                    if runs_overlap(write, read):
                        edges.append(TileEdge(node_id[src_op, src], node_id[dst_op, dst], EdgeOrigin.Exact))
                        if len(edges) > limit:
                            return connect_full()
            return edges
        if planned and any(len(fp.start_indices) != len(shape) or len(fp.sizes) != len(shape)
                           for fp in writes + reads):
            return connect_full()

        # Always scan compatible row windows, regardless of candidate-pair count.
        # Other layouts retain nested-loop footprint checks below. Both paths count
        # actual edges and warn once without truncating the dependency graph.
        def interval(footprint):
            if not shape or footprint is None or len(footprint.start_indices) != len(shape):
                return None
            for dim in range(1, len(shape)):
                if (footprint.start_indices[dim] != 0 or
                        footprint.sizes[dim] < shape[dim]):
                    return None
            raw_start = int(footprint.start_indices[0])
            start = max(0, raw_start)
            end = min(shape[0], raw_start + max(0, int(footprint.sizes[0])))
            return (start, end) if start < end else None

        source_ranges = [interval(footprint) for footprint in writes]
        target_ranges = [interval(footprint) for footprint in reads]
        if not same_view:
            source_ranges = [None if w is None else
                             w.contiguous_byte_interval(source_tensor)
                             for w in writes]
            target_ranges = [None if r is None else
                             r.contiguous_byte_interval(tensor)
                             for r in reads]
            if not all(value is not None for value in source_ranges + target_ranges):
                # Unknown or non-contiguous aliases still require all producers.
                writes = [None] * src_tiles
        if all(value is not None for value in source_ranges + target_ranges):
            ordered_sources = sorted(enumerate(source_ranges), key=lambda item: item[1][0])
            ordered_targets = sorted(enumerate(target_ranges), key=lambda item: item[1][0])
            edges = []
            first_source = 0
            for dst_tile, (dst_start, dst_end) in ordered_targets:
                while (first_source < len(ordered_sources) and
                       ordered_sources[first_source][1][1] <= dst_start):
                    first_source += 1
                source_index = first_source
                while (source_index < len(ordered_sources) and
                       ordered_sources[source_index][1][0] < dst_end):
                    src_tile, (src_start, src_end) = ordered_sources[source_index]
                    if src_end > dst_start:
                        if len(edges) == self.TILE_EDGE_WARNING_THRESHOLD:
                            _LOGGER.warning(
                                "tile dependency edge count exceeds %s: op %s -> op %s; "
                                "continuing without dropping dependencies",
                                self.TILE_EDGE_WARNING_THRESHOLD, src_op, dst_op)
                        edges.append(TileEdge(
                            src=node_id[(src_op, src_tile)],
                            dst=node_id[(dst_op, dst_tile)],
                            origin=EdgeOrigin.Exact))
                        if planned and len(edges) > limit:
                            return connect_full()
                    source_index += 1
            return edges

        edges = []
        for dst_tile, read in enumerate(reads):
            for src_tile, write in enumerate(writes):
                # None describes an unknown access, not an independent tile.
                # Treat it as the whole shared tensor and retain the ordering.
                # Other tile pairs still use their known ranges for precision.
                unknown = read is None or write is None
                if unknown or read.overlaps(write, shape):
                    if len(edges) == self.TILE_EDGE_WARNING_THRESHOLD:
                        _LOGGER.warning(
                            "tile dependency edge count exceeds %s: op %s -> op %s; "
                            "continuing without dropping dependencies",
                            self.TILE_EDGE_WARNING_THRESHOLD, src_op, dst_op)
                    edges.append(TileEdge(src=node_id[(src_op, src_tile)],
                                          dst=node_id[(dst_op, dst_tile)],
                                          origin=(EdgeOrigin.Conservative if unknown
                                                  else EdgeOrigin.Exact)))
                    if planned and len(edges) > limit:
                        return connect_full()
        return edges

    def _op_labels(self) -> Dict[int, str]:
        """op_id -> "<op_type> BLOCK_X=n", the caption the tile view needs.

        TileGraph carries only ids, so the tiling spec and tile sizes have to
        come from the builder; without them a band of squares says how many
        tiles there are but not why.
        """
        program = self._execution_program()
        if program is not self:
            return program._op_labels()
        labels: Dict[int, str] = {}
        for op_id, task in self._op_table.items():
            resolved = self._tiling.get(op_id)
            sizes = (" ".join(f"{k}={v}" for k, v in sorted(
                              {**dict(resolved.inner_block),
                               **dict(resolved.tile_geometry)}.items()))
                     if resolved is not None else "")
            labels[op_id] = f"{task.op_type} {sizes}".strip()
        return labels

    def build_tilegraph(self) -> bytes:
        """Serialised tile graph, in the same TileGraph.h wire format."""
        return self._serialized_tilegraph()

    def _serialized_tilegraph(self):
        program = self._execution_program()
        if program is not self:
            return program._serialized_tilegraph()
        if self._tilegraph_serialized is None:
            from triton_dist.mega_triton_kernel.core.tile_graph import serialize_tilegraph
            self._tilegraph_serialized = serialize_tilegraph(self._tilegraph())
        return self._tilegraph_serialized

    def save_tilegraph(self, path: str, *, svg: bool = True) -> None:
        """Write the tile graph blob, and next to it an SVG of the same thing.

        The SVG groups tiles by op and captions each band with the op's resolved
        selection fields, so it answers "was this split the way the tiling report
        says" at a glance -- which is the reason to dump a tile graph at all.
        """
        tilegraph = self._tilegraph()
        with open(path, "wb") as handle:
            handle.write(self._serialized_tilegraph())
        if svg:
            from ..dev_tools.graph_svg import (
                render_tilegraph_svg, svg_path_for, write_svg)
            write_svg(svg_path_for(path),
                      render_tilegraph_svg(tilegraph, op_labels=self._op_labels(),
                                           title=f"TileGraph  {path}",
                                           unmodelled=self._execution_program()._tile_edge_skipped))

    def _registration_ordered_ids(self) -> List[int]:
        """Op ids in registration order (compaction removed: ids never relabel)."""
        return sorted(self._tiling)

    def compile_ops(self, directory, *, options=None):
        """Compile the graph's TA operators to directory, reusing cached objects.

        options maps op types to compiler options. The "*" entry applies to
        every operator; per-op entries override it and registered defaults.
        compile() uses the prepared libraries without additional arguments.
        """
        from triton.backends.compiler import GPUTarget
        from .exports import compile_ops, graph_signature

        self._finalize_plan()
        target = mega_target()
        target = GPUTarget("npu", target.arch, target.warp_size)
        program = self._execution_program()
        calls = compile_ops(program._op_table, directory, target=target, options=options)
        self._compiled_ops = calls
        self._compiled_ops_graph = graph_signature(program._op_table)

    def compile(self) -> str:
        """Generate + compile ONE megakernel; returns the generated source.

        Returning the source matches the scoreboard builder's call sites, which
        do ``src = builder.compile()`` and assert on the dispatch table.
        """
        self._require_mutable_runtime()
        if self._memory_closed or self._prepared_memory is not None:
            raise RuntimeError("compile before preparing the graph")
        program = self._execution_program()
        self._finalize_plan()
        exported_calls = {}
        if self._compiled_ops is not None:
            from .exports import graph_signature
            if graph_signature(program._op_table) != self._compiled_ops_graph:
                raise RuntimeError("Graph operators changed; call compile_ops() again before compile()")
            exported_calls = self._compiled_ops

        # Resolve the mode on the execution tasks used by codegen and launch.
        op_kernel_types = []
        for op_id, task in sorted(program._op_table.items()):
            call = exported_calls.get(op_id)
            if task.fusion is not None:
                execution_mode = task.fusion.schedule.kernel_type
            elif call is not None:
                execution_mode = _BLADE_KERNEL_TYPE[call.function.mode]
            else:
                execution_mode = _op_kernel_type(task.op_type)
            if execution_mode not in (0, 1, 2):
                raise ValueError(f"op {op_id} ({task.op_type}) has invalid execution_mode={execution_mode!r}")
            op_kernel_types.append(execution_mode)

        if self._execution_backend == "decentralized":
            from .decentralized_graph import collect_decentralized_ops
            from .decentralized_runner import compile_decentralized_kernel

            catalog = collect_decentralized_ops(program, exported_calls)
            compiled_kernel = compile_decentralized_kernel(
                catalog.ops,
                launch_mode=catalog.launch_mode,
                slot_stride=16,
                use_dcci=True,
                emit_mix_sync=True,
                enable_instrumentation=False,
                target=mega_target(),
                require_cached=getattr(self, "_require_cached_dispatch", False),
            )
            self._dsl_src = compiled_kernel.source
            self._megakernel_o_path = compiled_kernel.npubin_path
            self._compiled_mix_mode = compiled_kernel.mix_mode
            if self._mix_mode is not None and self._mix_mode != self._compiled_mix_mode:
                _LOGGER.warning(
                    "mix_mode hint %r does not match the compiled kernel (%r); the "
                    "launch width was derived from the hint, so it may not match the "
                    "cores this kernel actually uses.",
                    self._mix_mode, self._compiled_mix_mode)
            self._blade_kernel_type = _BLADE_KERNEL_TYPE.get(self._compiled_mix_mode, 1)
            self._compiled_op_kernel_types = tuple(op_kernel_types)
            self._compiled_tiling = program._tiling_signature()
            self._compiled_dispatch = program._dispatch_signature()
            self._compiled_intended_block_dim = self._intended_block_dim
            self._decentralized_catalog = catalog
            self._decentralized_kernel = compiled_kernel
            fusion_report = dict(groups=0, hits=0, compiles=0, inline_groups=0, artifacts=[])
            self._compilation_report = dict(
                fusion=fusion_report,
                whole_graph=dict(
                    cache_hit=compiled_kernel.dispatch_cache_hit,
                    dispatch_cache_hit=compiled_kernel.dispatch_cache_hit,
                    in_process_cache_hit=compiled_kernel.in_process_cache_hit,
                    disk_cache_hit=compiled_kernel.disk_cache_hit,
                    object_file=compiled_kernel.npubin_path,
                ),
            )
            return self._dsl_src

        from ..core.code_generator import pre_dispatch_enabled
        self._compiled_pre_dispatch = pre_dispatch_enabled()
        self._compiled_aicore_profile = aicore_profile_enabled()
        compile_options = {'disable_auto_inject_block_sync': True, 'debug': True}
        target = mega_target()
        fusion_entries, bitcodes, fusion_report = compile_fusion_groups(
            program._op_table, registry, target, compile_options)
        compile_options = inline_fusion_options(program._op_table, registry, fusion_entries, compile_options)
        if bitcodes:
            compile_options["mega_fusion_bitcodes"] = bitcodes
            objects = fusion_device_objects(program._op_table, registry, fusion_entries)
            if objects:
                compile_options["extern_device_objects"] = objects
        if getattr(program, "_is_execution_program", False):
            program.refresh_dispatch_types(fusion_entries, exported_calls)
        self._dsl_src = self._code_generator.generate_code(
            program._op_table, fusion_entries,
            exported_calls=exported_calls)
        observation = {"compiled": False}
        with self._load_kernel_module(self._dsl_src, exported_calls) as module:
            def compile_one():
                with observe_compile() as observed:
                    compiled = triton.compile(ASTSource(fn=module.kernel, signature={"ctxData": "i64"}),
                                              target=target, options=compile_options)
                    observation.update(observed)
                    return compiled

            compiled, dispatch_cache_hit = compile_dispatch(
                self._dsl_src, target, compile_options, compile_one,
                libraries=tuple(call.function for call in exported_calls.values()),
                require_cached=getattr(self, "_require_cached_dispatch", False))

        o_path = next(p for k, p in compiled.metadata_group.items() if k.endswith(".npubin"))
        print(f"[DEBUG] megakernel .o: {o_path}")
        self._megakernel_o_path = o_path
        # The frozen ``_mix_mode`` is the *hint* the caller gave before the first
        # make_*(), which intended_block_dim was derived from; this is what the
        # compiler actually produced.  They are different quantities and must not
        # share a field -- assigning the frozen one here raises, since
        # _register_op has long since set _tiling_frozen.
        self._compiled_mix_mode = compiled.metadata.mix_mode
        # Only native helpers run here, and the compiler confirms that the
        # dispatcher contains no memory-backed block lock. Unknown binaries
        # retain the driver's conservative per-launch reset.
        self._reset_sync_block_lock = not (
            all(task.op_type.startswith("ascendc_") and task.fusion is None
                for task in program._op_table.values())
            and getattr(compiled.metadata, "has_unordered_sync_block_lock", True) is False)
        if self._mix_mode is not None and self._mix_mode != self._compiled_mix_mode:
            _LOGGER.warning(
                "mix_mode hint %r does not match the compiled kernel (%r); the "
                "launch width was derived from the hint, so it may not match the "
                "cores this kernel actually uses.",
                self._mix_mode, self._compiled_mix_mode)
        self._blade_kernel_type = _BLADE_KERNEL_TYPE.get(compiled.metadata.mix_mode, 1)
        # The scheduler indexes core types by execution op ID, including fused groups.
        self._compiled_op_kernel_types = tuple(op_kernel_types)
        self._compiled_tiling = program._tiling_signature()
        self._compiled_dispatch = program._dispatch_signature()
        self._compiled_intended_block_dim = self._intended_block_dim
        self._compilation_report = dict(fusion=fusion_report, whole_graph=dict(
            cache_hit=dispatch_cache_hit or not observation["compiled"],
            dispatch_cache_hit=dispatch_cache_hit,
            in_process_cache_hit=bool(dispatch_cache_hit),
            disk_cache_hit=(not dispatch_cache_hit) and (not observation["compiled"]),
            object_file=o_path))
        return self._dsl_src

    @contextmanager
    def _load_kernel_module(self, source: str,
                            exported_calls: Mapping[int, PrebuiltCall]) -> Iterator[ModuleType]:
        """Load and bind the generated module; keep its source until compilation finishes."""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as tmp:
            tmp.write(source.encode('utf-8'))
            tmp_path = tmp.name

        try:
            module_name = "_td_blade_megakernel"
            spec = importlib.util.spec_from_file_location(module_name, tmp_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.__dict__.update({
                f"_export_{call.function.symbol}": module.tl.constexpr(call.function)
                for call in exported_calls.values()
            })

            # Computes already arrive via ``kernels import *``; bind them again
            # from the registry so a compute registered outside that package
            # still resolves.
            for task in self._execution_program()._op_table.values():
                for child in (task.fusion.tasks if getattr(task, "fusion", None) else (task,)):
                    compute = registry.get_compute(child.op_type)
                    setattr(module, compute.__name__, compute)

            yield module
        finally:
            # The generated DSL is already returned as a string and lives on in
            # ``self._dsl_src``; the file existed only so importlib could load
            # it.  Keeping it means every compile leaves a .py in the temp dir,
            # including the failing ones.  BLADE_KEEP_GENERATED_SRC=1 keeps it
            # when a traceback needs to point at real line numbers.
            if os.environ.get("BLADE_KEEP_GENERATED_SRC") == "1":
                print(f"[DEBUG] generated megakernel source: {tmp_path}")
            else:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def compilation_report(self):
        """Report whole-graph and independent native fusion cache results."""
        import copy
        if getattr(self, "_compilation_report", None) is None:
            raise RuntimeError("call compile() before compilation_report()")
        return copy.deepcopy(self._compilation_report)

    def _tiling_signature(self) -> Dict[int, tuple]:
        """Compile signature: embedded values and the per-input shape contract."""
        program = self._execution_program()
        if program is not self:
            return program._tiling_signature()
        signature = {}
        for op_id, r in self._tiling.items():
            spec = self._tiling_specs[op_id]
            signature[op_id] = (
                spec.key,
                tuple(sorted(r.inner_block.items())),
                self._op_table[op_id].fusion.codegen() if getattr(self._op_table[op_id], "fusion", None) else None,
                self._op_table[op_id].extra_params.get("opgraph_input_shapes", ()),
            )
        return signature


    def _dispatch_signature(self) -> Dict[int, tuple]:
        """Runtime dispatch identity, intentionally separate from compilation."""
        program = self._execution_program()
        if program is not self:
            return program._dispatch_signature()
        return {
            op_id: (
                tuple(sorted(r.tile_geometry.items())),
                tuple((name, int(r.runtime.args[name]))
                      for name in r.contract.packed_layout.names),
                r.tilecnt,
            )
            for op_id, r in self._tiling.items()
        }

    def _check_compiled_tiling_is_current(self) -> None:
        """Reject a binary whose InnerBlock changed."""
        program = self._execution_program()
        if self._compiled_tiling is None:
            raise RuntimeError("call compile() before run()")
        current = program._tiling_signature()
        if self._compiled_tiling != current:
            stale = sorted(
                op_id
                for op_id in set(self._compiled_tiling) | set(current)
                if self._compiled_tiling.get(op_id) != current.get(op_id)
            )
            raise RuntimeError(
                f"InnerBlock changed after compile() for op_id(s) {stale}; it is "
                "baked into the megakernel binary, call compile() again"
            )

    def _pack_tiling_data(self) -> list:
        """Collect per-op payloads for the variable-size tiling table.

        The driver lays each payload out at its own 8-aligned offset in
        the AIC context (no fixed stride), so vendor structs of any size
        are supported.
        """
        if not self._tiling:
            raise RuntimeError("cannot launch without resolved tiling")
        program = self._execution_program()
        if program is not self:
            return program._pack_tiling_data()
        op_ids = sorted(self._tiling)
        expected_ids = sorted(self._op_table)
        if expected_ids != list(range(len(expected_ids))) or op_ids != expected_ids:
            raise ValueError(
                "runtime tiling requires exactly one slot for every dense graph "
                f"op id; graph ids={expected_ids}, tiling ids={op_ids}")
        return [bytes(self._tiling[op_id].packed_args) for op_id in op_ids]

    def _session_structure(self):
        """Check frozen graph/dispatch metadata without rebuilding tile edges."""
        program = self._execution_program()
        if program is not self:
            return program._session_structure()
        nodes = tuple((id(node), node.op_type,
                       tuple(tuple(id(t) for t in group) for group in node.io_tensors),
                       tuple(sorted((index, id(src), output) for index, (src, output)
                                    in node.input_producers.items())),
                       tuple(id(n) for n in getattr(node, "order_deps", ())),
                       tuple(getattr(node, "input_ids", ())), tuple(getattr(node, "output_ids", ())),
                       getattr(node, "io_policy", None),
                       getattr(node, "extra_params", {}).get("opgraph_input_shapes", ()))
                      for node in self._graph._nodes)
        return (nodes, tuple(self._registration_ordered_ids()),
                tuple(sorted(self._dispatch_signature().items())),
                tuple((i, id(spec)) for i, spec in sorted(self._tiling_specs.items())),
                tuple(self._pack_tiling_data()), self._inactive_experts_enabled,
                tuple(self._inactive_expert_groups),
                getattr(self, "_enable_static_fusion", False),
                getattr(self, "_optimize_tile_graph", self._memory_policy == "planned"))
    def _session_owners(self):
        """Return objects whose storage must outlive the native Session."""
        return tuple(
            t for n in self._graph._nodes for group in n.io_tensors for t in group)

    def _prepare_runtime(self, callback_path, block_dim, aicpu_block_dim, device_id,
                         num_experts, skip_steps, moe_experts_per_tile, inactive_expert_groups):
        """Validate the graph and prepare its address-bound native Session."""
        self._check_pre_dispatch_mode()
        program = self._execution_program()
        program._check_compiled_tiling_is_current()
        if self._execution_backend == "decentralized":
            return self._prepare_decentralized_runtime(program, block_dim, device_id)
        if getattr(self, "_compiled_aicore_profile", False) != aicore_profile_enabled():
            raise RuntimeError("ENABLE_PROFILE_AICORE changed after compile(); call compile() again")
        callback = resolve_callback(callback_path)
        inactive_expert_groups = tuple(tuple(group) for group in inactive_expert_groups)
        registered = tuple(self._inactive_expert_groups)
        if self._inactive_experts_enabled:
            if tuple(inactive_expert_groups) != registered:
                raise ValueError("launch expert groups differ from the compiled callback graph")
            if callback.context != 2:
                raise ValueError("compiled skip graph requires the skip-inactive callback context")
            from .inactive_experts import callback_metadata
            metadata = callback_metadata(program)
            if (num_experts, skip_steps, moe_experts_per_tile) != tuple(
                    metadata[key] for key in ("num_experts", "skip_steps", "moe_experts_per_tile")):
                raise ValueError("launch expert metadata differs from the compiled callback graph")
            inactive_expert_groups = metadata["inactive_expert_groups"]
        elif inactive_expert_groups:
            raise ValueError("configure inactive expert dispatch before compile()")
        intended = self._compiled_intended_block_dim
        if intended is None:
            raise RuntimeError("compiled launch metadata is missing intended_block_dim; call compile() again")
        if block_dim is None:
            block_dim = intended
        elif int(block_dim) != intended:
            raise ValueError(f"block_dim={block_dim} differs from compiled intended_block_dim={intended}")
        if self._memory_policy == "planned":
            if self._prepared_memory is None:
                self.prepare(device_id=device_id)
            if getattr(self, "_shmem_heap", None) is not None:
                self._shmem_heap._validate()
            program._graph.validate_unchanged()
            if program._session_structure() != self._prepared_structure or device_id != self._prepared_memory.device_id:
                raise RuntimeError("prepared graph/tiling/device changed; rebuild the builder")
        tensor_metadata = program._runtime_tensor_metadata(device_id)
        object_path = self._megakernel_o_path
        # The native session owns the loaded device copy. Keep its validated
        # artifact identity and wire context stable across replay and templates.
        files = (os.path.realpath(object_path), callback.identity, callback.context)
        op_kernel_types = self._compiled_op_kernel_types
        dispatch_types = tuple(task.dispatch_type for _, task in sorted(program._op_table.items()))
        runtime_signature = (program._session_structure(), device_id, block_dim, aicpu_block_dim,
                             self._blade_kernel_type, op_kernel_types, dispatch_types, files, tuple(tensor_metadata),
                             num_experts, skip_steps, moe_experts_per_tile, inactive_expert_groups)
        if self._runtime_session is not None and runtime_signature != self._runtime_signature:
            raise RuntimeError("prepared session graph/device/kernel/callback changed; rebuild the builder")
        if self._runtime_session is None:
            dep_gap = program.tile_dependency_gap()
            if dep_gap:
                if self._memory_policy == "planned" or os.environ.get("BLADE_TILING_DISPATCH_READY") == "1":
                    raise RuntimeError(dep_gap)
                _LOGGER.warning("%s", dep_gap)
            if self._dump_dir is None:
                self._dump_dir = tempfile.mkdtemp(prefix="blade_megakernel_")
            graph_path = os.path.join(self._dump_dir, "model_opgraph.bin")
            tile_path = os.path.join(self._dump_dir, "model_tilegraph.bin")
            dump_svg = os.environ.get("BLADE_DUMP_GRAPH_SVG") == "1"
            self.save_opgraph(graph_path, svg=dump_svg)
            self.save_tilegraph(tile_path, svg=dump_svg)
            print(f"[DEBUG] opgraph .bin: {graph_path}")
            print(f"[DEBUG] tilegraph .bin: {tile_path}")
            if dump_svg:
                from ..dev_tools.graph_svg import svg_path_for
                print(f"[DEBUG] opgraph .svg: {svg_path_for(graph_path)}")
                print(f"[DEBUG] tilegraph .svg: {svg_path_for(tile_path)}")
            memory = self._prepared_memory
            owners = memory.owners if memory is not None else self._session_owners()
            skip_ops = ()
            if inactive_expert_groups:
                from .inactive_experts import skip_pre_dispatch_ops
                skip_ops = skip_pre_dispatch_ops(self._tilegraph(), inactive_expert_groups)
            launch_key = (self._blade_kernel_type, op_kernel_types, dispatch_types,
                          callback.identity, callback.context,
                          num_experts, skip_steps, moe_experts_per_tile, inactive_expert_groups, tuple(skip_ops))
            cached_plan = None
            plan_cache_key = None
            if self._graph_plan_cache is not None:
                from triton_dist.mega_triton_kernel.core.op_graph import build_opgraph_from_graph
                graph = (program._graph.export() if isinstance(program._graph, LogicalGraph)
                         else build_opgraph_from_graph(program._graph))
                if program._launch_plan_identity is None:
                    program._launch_plan_identity = launch_plan_identity(
                        graph, program._tilegraph(), program._pack_tiling_data())
                plan_cache_key = (program._launch_plan_identity, launch_key)
                cached_plan = self._graph_plan_cache.get(plan_cache_key)
            try:
                self._runtime_session = MegaKernelDriver().launcher_cls().build(
                    device_id=device_id, block_dim=block_dim, aicpu_block_dim=aicpu_block_dim,
                    object_path=object_path, graph_path=graph_path, tilegraph_path=tile_path,
                    callback_path=callback, tiling_data=self._pack_tiling_data(),
                    kernel_type=self._blade_kernel_type, op_kernel_types=op_kernel_types,
                    dispatch_types=dispatch_types, owners=owners, memory_manager=None if memory is None else memory.native,
                    num_experts=num_experts, skip_steps=skip_steps,
                    moe_experts_per_tile=moe_experts_per_tile,
                    inactive_expert_groups=inactive_expert_groups, skip_pre_dispatch_ops=skip_ops,
                    reset_sync_block_lock=self._reset_sync_block_lock,
                    **({"cached_plan": cached_plan} if cached_plan is not None else {}))
            except RuntimeError as error:
                self._session_quarantined = bool(getattr(error, "quarantined", False))
                raise
            if plan_cache_key is not None:
                self._graph_plan_cache.put(plan_cache_key, self._runtime_session.cached_plan())
            self._runtime_signature = runtime_signature
            self._runtime_tensor_ids = self._build_runtime_tensor_ids()
            self._runtime_bound_addrs = dict(self._runtime_tensor_ids["addresses"])
        self._prepared_run = (
            None if callback_path is None else os.fspath(callback_path), callback,
            (device_id, block_dim, aicpu_block_dim, self._blade_kernel_type,
             num_experts, skip_steps, moe_experts_per_tile, inactive_expert_groups))

    def _prepare_decentralized_runtime(self, program, block_dim, device_id):
        """Build static per-worker queues and attach DecentralizedSession without AICPU."""
        from triton_dist.mega_triton_kernel.core.op_graph import build_opgraph_from_graph
        from .decentralized_graph import (
            DecentralizedSession,
            build_collective_descriptors,
            extract_collective_order,
            lower_tilegraph_to_tasks,
        )
        from .decentralized_runner import build_static_schedule, validate_static_schedule_invariants

        catalog = self._decentralized_catalog
        compiled_kernel = self._decentralized_kernel
        if catalog is None or compiled_kernel is None:
            raise RuntimeError("call compile() before running decentralized ModelBuilder")
        intended = self._compiled_intended_block_dim
        if intended is None:
            raise RuntimeError("compiled launch metadata is missing intended_block_dim; call compile() again")
        if block_dim is None:
            num_core_groups = intended
        elif int(block_dim) != intended:
            raise ValueError(f"block_dim={block_dim} differs from compiled intended_block_dim={intended}")
        else:
            num_core_groups = int(block_dim)
        if self._hardware is not None:
            max_groups = (self._hardware.aic_count if catalog.launch_mode == "mix"
                          else self._hardware.aiv_count)
            if max_groups is not None and not (1 <= num_core_groups <= max_groups):
                raise ValueError(
                    f"num_core_groups={num_core_groups} exceeds hardware limit {max_groups} "
                    f"for launch_mode={catalog.launch_mode!r}"
                )
        if self._memory_policy == "planned":
            if self._prepared_memory is None:
                self.prepare(device_id=device_id)
            if getattr(self, "_shmem_heap", None) is not None:
                self._shmem_heap._validate()
            program._graph.validate_unchanged()
            if program._session_structure() != self._prepared_structure or device_id != self._prepared_memory.device_id:
                raise RuntimeError("prepared graph/tiling/device changed; rebuild the builder")
        tensor_metadata = program._runtime_tensor_metadata(device_id)
        runtime_signature = (
            program._session_structure(),
            "decentralized",
            device_id,
            num_core_groups,
            self._blade_kernel_type,
            self._compiled_op_kernel_types,
            tuple(tensor_metadata),
        )
        if self._runtime_session is not None and runtime_signature != self._runtime_signature:
            raise RuntimeError("prepared decentralized session graph/device/kernel changed; rebuild the builder")
        if self._runtime_session is None:
            stage_timing = os.environ.get("MK_STAGE_TIMING") == "1"
            rank_tag = int(getattr(self, "_rank", 0))

            def _log_stage(stage: str, started: float, detail: str = "") -> None:
                if not stage_timing:
                    return
                elapsed = time.monotonic() - started
                suffix = f" {detail}" if detail else ""
                print(
                    f"[rank{rank_tag}] [TD_STAGE_END] stage={stage} backend=decentralized "
                    f"elapsed_s={elapsed:.3f}{suffix}",
                    flush=True,
                )

            dep_gap = program.tile_dependency_gap()
            if dep_gap:
                if self._memory_policy == "planned" or os.environ.get("BLADE_TILING_DISPATCH_READY") == "1":
                    raise RuntimeError(dep_gap)
                _LOGGER.warning("%s", dep_gap)
            t_stage = time.monotonic()
            opgraph = (program._graph.export() if isinstance(program._graph, LogicalGraph)
                       else build_opgraph_from_graph(program._graph))
            tilegraph = program._tilegraph()
            _log_stage(
                "build_tilegraph",
                t_stage,
                f"nodes={len(tilegraph.nodes)} edges={len(tilegraph.edges)}",
            )
            if self._memory_policy == "planned":
                # program._graph.validate_unchanged() already ran above; snapshot
                # tensor addresses once instead of revalidating the entire graph
                # on every op IO reference via self.device_ptr().
                memory = self._prepared_memory
                native_mem = memory.native
                ptr_by_tid = {
                    int(t.id): int(native_mem.device_ptr(int(t.id)))
                    for t in opgraph.tensors
                }
                resolve_ptr = (
                    lambda tid: ptr_by_tid[int(tid)]
                    if int(tid) in ptr_by_tid
                    else int(native_mem.device_ptr(int(tid)))
                )
                owners = memory.owners
                tensor_names = {t.name: int(t.id) for t in opgraph.tensors if t.name}
            else:
                ext_addrs = {int(t.id): int(t.desc.external_addr) for t in opgraph.tensors}
                resolve_ptr = lambda tid: ext_addrs[int(tid)]
                memory = None
                owners = self._session_owners()
                tensor_names = {t.name: int(t.id) for t in opgraph.tensors if t.name}
            t_stage = time.monotonic()
            tasks, tid_to_ios = lower_tilegraph_to_tasks(
                program, opgraph, tilegraph, catalog, resolve_ptr,
                num_core_groups=num_core_groups,
                memory_report=self._memory_report if self._memory_policy == "planned" else None,
                prune_deps=True,
                completion_mode="per_role",
            )
            _log_stage("lower_tilegraph", t_stage, f"tasks={len(tasks)}")
            t_stage = time.monotonic()
            schedule = build_static_schedule(
                tasks, catalog.ops,
                num_core_groups=num_core_groups,
                launch_mode=catalog.launch_mode,
                completion_mode="per_role",
                slot_stride=compiled_kernel.slot_stride,
                device=f"npu:{device_id}",
                include_debug=False,
            )
            _log_stage(
                "build_schedule",
                t_stage,
                f"slots={schedule.num_completion_slots} deps={int(schedule.dep_slots.numel())}",
            )
            if os.environ.get("MK_DEC_VALIDATE_SCHEDULE") == "1":
                t_stage = time.monotonic()
                validate_static_schedule_invariants(schedule, tasks, catalog.ops)
                _log_stage("validate_schedule", t_stage)
            t_stage = time.monotonic()
            coll_order = extract_collective_order(
                program, tasks, catalog, world_size=self._world_size,
            )
            coll_descriptors = build_collective_descriptors(
                program, opgraph, tasks, catalog,
                world_size=self._world_size,
                memory_report=self._memory_report if self._memory_policy == "planned" else None,
            )
            _log_stage("collective_descriptors", t_stage, f"collectives={len(coll_descriptors)}")
            self._runtime_session = DecentralizedSession(
                compiled=compiled_kernel,
                schedule=schedule,
                device_id=device_id,
                prepared_memory=memory,
                tid_to_ios_positions=tid_to_ios,
                owners=owners,
                tensor_names=tensor_names,
                collective_order=coll_order,
                collective_descriptors=coll_descriptors,
                tasks=tasks,
            )
            self._runtime_signature = runtime_signature
            self._runtime_tensor_ids = self._build_runtime_tensor_ids()
            self._runtime_bound_addrs = dict(self._runtime_tensor_ids["addresses"])
        self._prepared_run = (
            "decentralized", None,
            (device_id, num_core_groups, self._blade_kernel_type))

    def _build_runtime_tensor_ids(self):
        """Map captured external tensors to native OpGraph tensor ids.

        ``build_opgraph_from_graph`` returns wire descriptors, not the
        original PyTorch tensors.  Their address lives in
        ``Tensor.desc.external_addr``; calling ``data_ptr``/``nbytes`` on the
        descriptor itself is invalid and breaks the first prepared launch.
        Only externally bound tensors need this map for Session rebinding.
        """
        from triton_dist.mega_triton_kernel.core.op_graph import build_opgraph_from_graph

        if self._memory_policy == "planned":
            graph = self._execution_program()._graph
            opgraph = graph.export()
            external = {t.id: int(t.desc.external_addr) for t in opgraph.tensors
                        if t.desc.pool_hint == MemoryPool.External}
            result = {"objects": {}, "storage": {}, "addresses": external, "layouts": {},
                      "used_storage": set()}
            # Keep capture-time identities across A -> B -> A pool switches;
            # rebind_external updates every SSA/dtype/offset alias atomically.
            for tensor in (*graph._views.values(), *graph.tensors):
                if isinstance(tensor, TensorRef) or graph.is_released(tensor):
                    continue
                storage = (int(tensor.data_ptr()), int(tensor.nbytes))
                result["used_storage"].add(storage)
                tensor_id = graph.tensor_id(tensor)
                if tensor_id not in external:
                    continue
                result["objects"][id(tensor)] = tensor_id
                result["storage"][storage] = tensor_id
                result["layouts"][id(tensor)] = (
                    tuple(tensor.shape), tensor.dtype, tensor.device, tuple(tensor.stride()))
            return result

        opgraph = build_opgraph_from_graph(self._graph)
        external = {int(t.id): int(t.desc.external_addr)
                    for t in opgraph.tensors
                    if t.desc.pool_hint == MemoryPool.External and t.desc.external_addr}
        result = {"objects": {}, "storage": {}, "addresses": external, "layouts": {},
                  "used_storage": set()}
        # Use the actual port -> tensor-id mapping. Distinct dtype/shape views
        # of a shared storage may intentionally share one wire tensor id.
        for node, op in zip(self._graph._nodes, opgraph.ops):
            for group, tensor_ids in zip(node.io_tensors, (op.inputs, op.outputs)):
                for tensor, tensor_id in zip(group, tensor_ids):
                    address = int(tensor.data_ptr())
                    result["used_storage"].add((address, int(tensor.nbytes)))
                    if tensor_id not in external:
                        continue
                    shape = tuple(int(x) for x in tensor.shape)
                    stride = tuple(int(x) for x in tensor.stride())
                    result["objects"][id(tensor)] = tensor_id
                    result["layouts"][id(tensor)] = (shape, tensor.dtype, tensor.device, stride)
                    # Match the wire graph's storage identity as well as
                    # exact port objects: caller pools may use a different
                    # reshape/dtype view of the same buffer than the op port.
                    result["storage"][(address, int(tensor.nbytes))] = tensor_id
        return result

    def update_external_addrs(self, bindings, *, allow_unused=False):
        """Rebind caller-owned External tensors on a prepared Session.

        ``bindings`` is an iterable of ``(captured_tensor, current_tensor)``
        pairs.  Shapes, dtypes, strides and devices must remain identical;
        only the device address may change.  The native Session drains prior
        work and refreshes its IO/context table before returning. The Session
        retains current owners until the next completed rebind or close.
        ``allow_unused`` permits model cache pools absent from all graph ports;
        a graph-used tensor must still be declared External.
        """
        if self._runtime_session is None or self._session_closed:
            raise RuntimeError("update external addresses after Session preparation")
        if self._session_quarantined:
            raise RuntimeError("session completion unknown; storage retained, restart this process")
        if self._runtime_tensor_ids is None:
            self._runtime_tensor_ids = self._build_runtime_tensor_ids()
        bound = getattr(self, "_runtime_bound_addrs", None)
        if not bound:
            bound = dict(self._runtime_tensor_ids["addresses"])
        updates, owners = {}, {}
        for captured, current in bindings:
            if not isinstance(captured, torch.Tensor) or not isinstance(current, torch.Tensor):
                raise TypeError("external address bindings must contain tensors")
            layout = self._runtime_tensor_ids["layouts"].get(id(captured))
            if layout is None:
                layout = (tuple(captured.shape), captured.dtype, captured.device, tuple(captured.stride()))
            if layout != (tuple(current.shape), current.dtype, current.device, tuple(current.stride())):
                raise ValueError("external tensor layout changed; rebuild the graph")
            tensor_id = self._runtime_tensor_ids["objects"].get(id(captured))
            if tensor_id is None:
                tensor_id = self._runtime_tensor_ids["storage"].get(
                    (int(captured.data_ptr()), int(captured.nbytes)))
            if tensor_id is None:
                if (allow_unused and
                        (int(captured.data_ptr()), int(captured.nbytes)) not in
                        self._runtime_tensor_ids["used_storage"]):
                    continue
                raise ValueError("external tensor is not part of the captured graph")
            previous = updates.get(tensor_id)
            address = int(current.data_ptr())
            if previous is not None and previous != address:
                raise ValueError("one graph tensor maps to multiple external addresses")
            updates[tensor_id] = address
            owners[tensor_id] = current
        if updates:
            # Include unchanged aliases in conflict validation above, even
            # when an alias still points at its capture-time storage.
            changed = {tid: address for tid, address in updates.items() if bound.get(tid) != address}
            if changed:
                try:
                    if self._memory_policy == "planned":
                        self.rebind_external({tid: owners[tid] for tid in changed})
                    else:
                        self._runtime_session.update_external_addrs(
                            changed, {tid: owners[tid] for tid in changed})
                except Exception:
                    self._session_quarantined = bool(self._runtime_session.quarantined)
                    raise
                if self._memory_policy == "planned":
                    bound = {t.id: int(t.desc.external_addr)
                             for t in self._execution_program()._graph.export().tensors
                             if t.desc.pool_hint == MemoryPool.External}
                else:
                    bound.update(changed)
                self._runtime_bound_addrs = bound

    def _check_prepared_launch(self, callback_path, block_dim, aicpu_block_dim, device_id,
                               num_experts, skip_steps, moe_experts_per_tile, inactive_expert_groups):
        """Check launch options without walking the frozen graph or its tensors."""
        if self._execution_backend == "decentralized":
            _, _, launch = self._prepared_run
            requested_launch = (
                device_id,
                self._compiled_intended_block_dim if block_dim is None else int(block_dim),
                self._blade_kernel_type,
            )
            if requested_launch != launch:
                raise RuntimeError("prepared decentralized session launch configuration changed; rebuild the builder")
            return
        self._check_pre_dispatch_mode()
        if getattr(self, "_compiled_aicore_profile", False) != aicore_profile_enabled():
            raise RuntimeError("ENABLE_PROFILE_AICORE changed after compile(); call compile() again")
        request, callback, launch = self._prepared_run
        requested = None if callback_path is None else os.fspath(callback_path)
        if requested not in (request, callback.path):
            if resolve_callback(callback_path) != callback:
                raise RuntimeError("prepared session callback changed; rebuild the builder")
        requested_launch = (
            device_id, self._compiled_intended_block_dim if block_dim is None else int(block_dim),
            aicpu_block_dim, self._blade_kernel_type, num_experts, skip_steps,
            moe_experts_per_tile, tuple(tuple(group) for group in inactive_expert_groups))
        if requested_launch != launch:
            raise RuntimeError("prepared session launch configuration changed; rebuild the builder")

    def _check_pre_dispatch_mode(self):
        if getattr(self, "_execution_backend", "aicpu") == "decentralized":
            return
        from ..core.code_generator import pre_dispatch_enabled
        if getattr(self, "_compiled_pre_dispatch", False) != pre_dispatch_enabled():
            raise RuntimeError("ENABLE_PRE_DISPATCH changed after compile(); restart the process")

    def prepare_runtime(self, callback_path=None, block_dim=None, aicpu_block_dim=2, device_id=0,
                        *, num_experts=0, skip_steps=0, moe_experts_per_tile=1,
                        inactive_expert_groups=()):
        """Validate the graph and build its native runtime Session without launching."""
        if self._session_closed or self._memory_closed:
            raise RuntimeError("builder is closed")
        if self._session_quarantined:
            raise RuntimeError("session completion unknown; storage retained, restart this process")
        if not self._runtime_frozen:
            self._prepare_runtime(
                callback_path, block_dim, aicpu_block_dim, device_id,
                num_experts, skip_steps, moe_experts_per_tile, inactive_expert_groups)

    def run(self, callback_path=None, block_dim=None, aicpu_block_dim=2, device_id=0,
            *, stream=None, synchronize=False, num_experts=0, skip_steps=0,
            moe_experts_per_tile=1, inactive_expert_groups=()):
        """Submit on the caller stream after preparation or frozen-launch checks.

        Input work must precede this call on that stream (or be joined by an
        event). Native Session::run retains input-ready/completion events.
        """
        if self._session_closed or self._memory_closed:
            raise RuntimeError("builder is closed")
        if self._session_quarantined:
            raise RuntimeError("session completion unknown; storage retained, restart this process")
        if stream is None:
            stream = torch.npu.current_stream(device_id)
        if stream.device != torch.device(f"npu:{device_id}"):
            raise ValueError("run stream must belong to device_id")
        prepare = self._check_prepared_launch if self._runtime_frozen else self._prepare_runtime
        prepare(callback_path, block_dim, aicpu_block_dim, device_id,
                num_experts, skip_steps, moe_experts_per_tile, inactive_expert_groups)
        stream_arg = (
            stream
            if getattr(self, "_execution_backend", "aicpu") == "decentralized"
            else int(stream.npu_stream)
        )
        run_profiled_session(self._runtime_session, stream_arg)
        if synchronize:
            self._runtime_session.synchronize()

    def run_prepared(self, callback_path=None, device_id=0, *, stream=None,
                     num_experts=0, skip_steps=0, moe_experts_per_tile=1,
                     inactive_expert_groups=()):
        """Submit an already prepared Session without rebuilding launch state.

        The capture path performs graph, tiling, tensor and callback checks in
        ``_prepare_runtime``.  Cache hits only need the immutable launch guard
        and the native stream handoff; calling the generic ``run`` method here
        needlessly re-enters its preparation dispatch.
        """
        if self._session_closed or self._memory_closed:
            raise RuntimeError("builder is closed")
        if self._session_quarantined:
            raise RuntimeError("session completion unknown; storage retained, restart this process")
        if self._prepared_run is None:
            raise RuntimeError("prepared Session is not available")
        if stream is None:
            stream = torch.npu.current_stream(device_id)
        if stream.device != torch.device(f"npu:{device_id}"):
            raise ValueError("run stream must belong to device_id")
        self._check_prepared_launch(
            callback_path, None, self._prepared_run[2][2], device_id, num_experts, skip_steps,
            moe_experts_per_tile, inactive_expert_groups)
        stream_arg = (
            stream
            if getattr(self, "_execution_backend", "aicpu") == "decentralized"
            else int(stream.npu_stream)
        )
        run_profiled_session(self._runtime_session, stream_arg)

    def _runtime_tensor_metadata(self, device_id):
        program = self._execution_program()
        if program is not self:
            return program._runtime_tensor_metadata(device_id)
        result = []
        for node in self._graph._nodes:
            for group in node.io_tensors:
                for tensor in group:
                    if isinstance(tensor, TensorRef) or (self._memory_policy == "planned" and self._graph.is_released(tensor)):
                        continue
                    address = int(tensor.data_ptr())
                    declared = self._declared.get(id(tensor))
                    if declared is not None and declared[2] and declared[2] != address:
                        raise RuntimeError("declared tensor storage changed; rebuild the builder")
                    if tensor.device != torch.device(f"npu:{device_id}"):
                        raise ValueError("run tensors must belong to device_id")
                    result.append((id(tensor), address, str(tensor.dtype), tuple(tensor.shape), tuple(tensor.stride())))
        return result

    def rebind_external(self, bindings):
        """Replace same-spec External tensors by tensor object, descriptor ID or name.

        All views/SSA values of a replaced storage follow the new storage at
        their original byte offsets. Waits for prior work, then updates native
        IO and address-bearing callback data. Shape/config changes need another
        graph. Stable-address replay needs no call to this method.
        """
        if self._memory_closed or self._prepared_memory is None:
            raise RuntimeError("prepare the planned builder before rebinding External tensors")
        self._check_compiled_tiling_is_current()
        if self._session_structure() != self._prepared_structure:
            raise RuntimeError("prepared graph/tiling changed; rebuild the builder")
        if getattr(self, "_shmem_heap", None) is not None:
            self._shmem_heap._validate()
        program = self._execution_program()
        replacements = {}
        exported = program._graph.export()
        for key, tensor in bindings.items():
            tid = self._memory_tensor_key(key)
            if isinstance(tid, str):
                tid = next((t.id for t in exported.tensors if t.name == tid), -1)
            if type(tid) is not int or not 0 <= tid < len(exported.tensors):
                raise ValueError("unknown External tensor ID/name")
            if tid in replacements:
                raise ValueError("duplicate External replacement")
            replacements[tid] = tensor
        if not replacements:
            return
        staged = ExternalRebind(program._graph, replacements, self._prepared_memory.device_id)
        source = staged if program is self else ExternalRebind(self._graph, replacements, self._prepared_memory.device_id)
        declared = {id(source.mapping[key]): (name, pool,
                    int(source.mapping[key].data_ptr()) if address and
                    source.mapping[key] is not self._graph._views[key] else address)
                    for key, (name, pool, address) in self._declared.items()}
        target = self._runtime_session or self._prepared_memory.native
        try:
            target.rebind_external(staged.addresses, staged.owners)
        except RuntimeError:
            # Native rebinding invalidates/quarantines a partially updated graph.
            self._memory_closed = True
            raise
        try:
            staged.commit(program._graph)
            for op_id, io in enumerate(staged.node_io):
                program._op_table[op_id].io_tensors = io
            if program is not self:
                source.commit(self._graph)
                for op_id, io in enumerate(source.node_io):
                    self._op_table[op_id].io_tensors = io
                for task in program._op_table.values():
                    if getattr(task, "fusion", None):
                        for child in task.fusion.tasks:
                            child.io_tensors = [[staged.mapping.get(id(t), t) for t in group] for group in child.io_tensors]
                from .static_fusion import source_identity
                program._source_identity = source_identity(self, _registered_kernel_types())
            self._declared = declared
            self._prepared_memory.owners = staged.owners
            self._prepared_structure = self._session_structure()
            if self._runtime_signature is not None:
                previous = list(self._runtime_signature)
                previous[0] = self._prepared_structure
                meta_idx = -1 if self._execution_backend == "decentralized" else 7
                previous[meta_idx] = tuple(self._runtime_tensor_metadata(self._prepared_memory.device_id))
                self._runtime_signature = tuple(previous)
        except BaseException:
            self._memory_closed = True
            raise

    def runtime_report(self):
        """Report the native device/graph resources after the first run."""
        if self._runtime_session is None:
            raise RuntimeError("run the builder before requesting a runtime report")
        return self._runtime_session.runtime_report()

    def record_consumer(self, stream=None):
        """After queueing consumers, protect their accesses during rebind/close.

        run() joins its caller to graph completion. Work queued afterwards is
        caller-owned: register its completion here (on every consumer stream),
        or finish it before replacing owners/releasing managed graph storage.
        Unrelated work queued after this marker is never waited by close.
        """
        if self._runtime_session is None:
            raise RuntimeError("run the builder before recording consumers")
        device_id = self._runtime_session.runtime_report()["device_id"]
        stream = torch.npu.current_stream(device_id) if stream is None else stream
        if stream.device != torch.device(f"npu:{device_id}"):
            raise ValueError("consumer stream must belong to the graph device")
        stream_arg = (
            stream
            if getattr(self, "_execution_backend", "aicpu") == "decentralized"
            else int(stream.npu_stream)
        )
        self._runtime_session.record_consumer(stream_arg)

    def synchronize(self):
        """Wait for this builder's submitted work without releasing its session."""
        if self._runtime_session is not None:
            self._runtime_session.synchronize()

    def _memory_snapshot(self):
        program = self._execution_program()
        graph, tiles = program._graph.export(), self._tilegraph()
        gap = self.tile_dependency_gap()
        if gap:
            raise RuntimeError(gap)
        if program._tilegraph_fingerprint is None:
            program._tilegraph_fingerprint = signature(
                planning_graph_bytes(graph), program._serialized_tilegraph(),
                program._pack_tiling_data(),
                coarse_bindings=getattr(tiles, "coarse_bindings", None))
        fingerprint = program._tilegraph_fingerprint
        return graph, tiles, fingerprint

    def prepare(self, *, reuse=True, plan_only=False, device_id=0):
        """Plan without device allocation; capture already checked the native build.

        plan_only=True does not freeze the builder. Reuse defaults on, as in
        Blade; MK_DISABLE_MEMORY_REUSE=1 disables it at preparation time.
        The source coarse-tree policy uses existing whole-op tile barriers.
        """
        if self._memory_policy != "planned" or self._memory_closed:
            raise RuntimeError("prepare() requires an open planned builder")
        import time
        started = time.perf_counter()
        graph, tiles, fingerprint = self._memory_snapshot()
        program = self._execution_program()
        if self._prepared_memory is not None:
            if getattr(self, "_shmem_heap", None) is not None:
                self._shmem_heap._validate()
            if (fingerprint != self._prepared_memory.fingerprint or
                    device_id != self._prepared_memory.device_id or
                    bool(reuse) != self._memory_report["reuse_requested"]):
                raise RuntimeError("prepared graph/device/reuse policy changed; rebuild the builder")
            return self.memory_report()
        if not plan_only:
            self._check_compiled_tiling_is_current()
        import copy
        dump_enabled = self._graph.capture.tensor_dump_enabled
        cache = getattr(self, "_graph_plan_cache", None)
        # Stage reuse remains enabled, but the ordinary AscendC/Triton
        # collectives do not join remote readers before returning. A fast rank
        # can overwrite the stage while a slower peer is still reading it.
        reuse_shmem = True
        key = f"{fingerprint}/{bool(reuse)}/{os.environ.get('MK_DISABLE_MEMORY_REUSE') == '1'}/{dump_enabled}/{reuse_shmem}"
        entry = None if cache is None else cache.get(key)
        cache_hit = entry is not None
        if entry is None:
            entry = {"memory": plan_memory(graph, tiles, reuse=reuse, tensor_dump_enabled=dump_enabled,
                                          reuse_shmem=reuse_shmem), "launch": {}}
            if cache is not None:
                cache.put(key, entry)
        report = copy.deepcopy(entry["memory"])
        report["plan_cache_hit"] = cache_hit
        report["reuse_requested"] = bool(reuse)
        report["graph_signature"] = fingerprint
        report["capture"] = self.capture_memory_stats()
        if not plan_only:
            if getattr(program._graph, "_managed_inputs", ()):
                program._graph.validate_input_plan(graph, report)
            heap = getattr(self, "_shmem_heap", None)
            shmem_bytes = report["pools"]["ShmemPersistent"] + report["pools"]["ShmemRecyclable"]
            if shmem_bytes:
                if heap is None:
                    raise ValueError("planned SHMEM requires bind_shmem() before prepare()")
                protocols = []
                tasks = [child for task in program._op_table.values()
                         for child in (task.fusion.tasks if getattr(task, "fusion", None) else (task,))]
                for task in tasks:
                    kind = task.op_type
                    if kind == "allreduce":
                        sync = task.io_tensors[0][2]
                        protocol = ("allreduce_window", self._world_size,
                                    int(program._tiling[task.op_id].tilecnt))
                    elif kind == "all_gather":
                        sync = task.io_tensors[0][2]
                        protocol = ("all_gather_counting", self._world_size,
                                    int(program._tiling[task.op_id].tilecnt))
                    elif kind == "ascendc_all_reduce":
                        sync = task.io_tensors[1][2]
                        protocol = ("ascendc_allreduce_oneshot", self._world_size)
                    else:
                        continue
                    tid = program._graph.tensor_id(sync)
                    address = report["tensors"][tid]
                    protocols.append((address["offset"], address["bytes"], protocol))
                heap.verify(protocols)
            self._prepared_memory = PreparedMemory(program._graph, report, fingerprint, device_id, shmem_heap=heap)
            self._prepared_structure = self._session_structure()
            self._plan_entry = entry if cache is not None else None
        self._memory_report = report
        report["prepare_host_seconds"] = time.perf_counter() - started
        return self.memory_report()

    def memory_report(self):
        """Return pool capacity, baseline, saved bytes, offsets and block members."""
        import copy
        if self._memory_report is None:
            raise RuntimeError("call prepare() before memory_report()")
        report = copy.deepcopy(self._memory_report)
        if getattr(self, "_compilation_report", None) is not None:
            report["compilation"] = self.compilation_report()
        if self._prepared_memory is not None and not self._memory_closed:
            report["native"] = self._prepared_memory.native.memory_report()
        return report

    def _memory_tensor_key(self, tensor):
        if self._memory_closed or self._prepared_memory is None:
            raise RuntimeError("call prepare() before accessing planned memory")
        graph = self._execution_program()._graph
        graph.validate_unchanged()
        if isinstance(tensor, (int, str)):
            return tensor
        if id(tensor) not in graph.ids:
            raise ValueError("tensor does not belong to this prepared graph")
        try:
            return graph.tensor_id(tensor)
        except KeyError:
            raise ValueError("tensor does not belong to this prepared graph") from None

    def device_ptr(self, tensor):
        """Query a prepared tensor by object, name or ID; the address is borrowed."""
        key = self._memory_tensor_key(tensor)
        return self._prepared_memory.native.device_ptr(key)

    def copy_to(self, tensor, data):
        """Upload exactly the planned GM byte count, waiting for this session's work."""
        key = self._memory_tensor_key(tensor)
        target = self._runtime_session or self._prepared_memory.native
        target.copy_to(key, data)

    def copy_from(self, tensor):
        """Download the planned bytes, waiting for this session's work."""
        key = self._memory_tensor_key(tensor)
        target = self._runtime_session or self._prepared_memory.native
        return target.copy_from(key)

    def finalize(self) -> None:
        """Drain the persistent session, then release the pool and graph dumps."""
        self._memory_closed = True
        self._session_closed = True
        if self._session_quarantined:
            raise RuntimeError("session completion unknown; storage retained, restart this process")
        if self._runtime_session is not None:
            try:
                self._runtime_session.close()
            except Exception:
                self._session_quarantined = True
                raise
            self._runtime_session = None
        self._prepared_run = None
        if self._prepared_memory is not None:
            self._prepared_memory.close()
            self._prepared_memory = None
        self._shmem_heap = None
        self._plan_entry = None
        self._execution_cache = None
        self._tilegraph_cache = None
        self._tilegraph_serialized = None
        self._tilegraph_fingerprint = None
        self._launch_plan_identity = None
        if self._dump_dir is None:
            return None
        if os.environ.get("BLADE_KEEP_GRAPH_DUMPS") == "1":
            print(f"[DEBUG] keeping graph dumps in {self._dump_dir}")
            return None
        shutil.rmtree(self._dump_dir, ignore_errors=True)
        self._dump_dir = None
        return None

    def __del__(self):
        # Cleanup belongs to the final owner of this builder.
        try:
            self.finalize()
        except Exception:
            pass  # The native session quarantines unconfirmed completion.
