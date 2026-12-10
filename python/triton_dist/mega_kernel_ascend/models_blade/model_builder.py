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

import torch
import triton
import tempfile
import importlib.util
from triton.compiler import ASTSource

from .driver import MegaKernelDriver, MegaKernelUtils
from .profile_metadata import run_profiled_session
from .memory import (
    LogicalGraph, PreparedMemory, TensorRef, plan_memory, signature,
    canonical_tensor, storage_key, storage_offset, tensors_overlap, ExternalRebind, planning_graph_bytes,
)
from .graph_cache import GraphCache
from .input_shapes import InputShapeView, input_view, normalize_input_shapes, resolve_input_tensors
from .shmem import ShmemHeap, collective_flag_words
from .runtime_artifacts import launch_plan_identity, resolve_callback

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
from .tiling.ops.allreduce import ALLREDUCE_BLOCK_N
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


def _tensor_data_ptr(tensor) -> int:
    phys = getattr(tensor, "_td_physical_tensor", tensor)
    fn = getattr(phys, "data_ptr", None)
    if not callable(fn):
        return 0
    try:
        return int(fn())
    except Exception:
        return 0


def _same_tensor_view(source, target) -> bool:
    """Require matching coordinates before intersecting footprints of aliased tensors."""
    if source is target:
        return True
    if tuple(source.shape) != tuple(target.shape) or source.dtype != target.dtype:
        return False
    src_ptr = _tensor_data_ptr(source)
    dst_ptr = _tensor_data_ptr(target)
    if src_ptr and dst_ptr and src_ptr != dst_ptr:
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


def _ext_tensor_region(tensor):
    """Describe an external operand's device, storage identity, and byte span."""
    phys = getattr(tensor, "_td_physical_tensor", tensor)
    numel = int(phys.numel())
    if numel <= 0:
        return None
    elem_size = int(phys.element_size())
    shape = tuple(int(s) for s in phys.shape)
    strides = getattr(phys, "stride", None)
    if callable(strides):
        strides = strides()
    storage_fn = getattr(phys, "untyped_storage", None)
    has_storage = storage_fn is not None and int(storage_fn().nbytes()) > 0
    skey = storage_key(phys) if storage_fn is not None else ("object", id(canonical_tensor(phys)))
    storage_span = None
    ptr_span = None
    is_dense_span = False
    if strides is not None and len(strides) == len(shape):
        stride_vals = tuple(int(st) for st in strides)
        if all(st >= 0 for st in stride_vals):
            max_elem_off = sum((s - 1) * st for s, st in zip(shape, stride_vals) if s > 0)
            span_bytes = (max_elem_off + 1) * elem_size
            is_dense_span = (span_bytes == numel * elem_size)
            if has_storage:
                s_start = int(storage_offset(phys)) * elem_size
                storage_span = (s_start, s_start + span_bytes)
            ptr_fn = getattr(phys, "data_ptr", None)
            ptr = int(ptr_fn()) if callable(ptr_fn) else 0
            if ptr > 0:
                ptr_span = (ptr, ptr + span_bytes)
    return (phys.device, skey, storage_span, ptr_span, is_dense_span)


def _ext_regions_overlap(lhs, rhs) -> bool:
    """Return True if two non-empty external tensor regions may alias in GM."""
    if lhs is None or rhs is None:
        return False
    l_dev, l_skey, l_sspan, l_pspan, _ = lhs
    r_dev, r_skey, r_sspan, r_pspan, _ = rhs
    if l_dev != r_dev:
        return False
    if l_skey == r_skey:
        if l_sspan is None or r_sspan is None:
            return True
        return l_sspan[0] < r_sspan[1] and r_sspan[0] < l_sspan[1]
    if l_pspan is not None and r_pspan is not None:
        return l_pspan[0] < r_pspan[1] and r_pspan[0] < l_pspan[1]
    return False


def _ext_region_covers(outer, inner) -> bool:
    """Return True only when a dense output span completely overwrites an earlier region."""
    if outer is None or inner is None:
        return False
    o_dev, o_skey, o_sspan, _, o_dense = outer
    i_dev, i_skey, i_sspan, _, _ = inner
    if not o_dense or o_dev != i_dev or o_skey != i_skey:
        return False
    if o_sspan is None or i_sspan is None:
        return False
    return o_sspan[0] <= i_sspan[0] and i_sspan[1] <= o_sspan[1]


def _assert_same_npu(op_name: str, tensors: Sequence[torch.Tensor]) -> None:
    """Reject host pointers and cross-device tensor registration."""
    # Shape-only graph construction uses metadata tensors with synthetic
    # addresses. Vendor host tiling consumes only shape/dtype through
    # OpTilingContext; no device pointer is registered or launched here. A
    # graph may legitimately mix those metadata operands with caller-owned
    # persistent NPU weights, so validate only the real tensors in that case.
    real_tensors = [tensor for tensor in tensors
                    if not getattr(tensor, "_shape_only", False)]
    if not real_tensors:
        return
    devices = tuple(tensor.device for tensor in real_tensors)
    expected = devices[0]
    assert expected.type == "npu", (
        f"{op_name} requires all tensors on one NPU, got {devices}")
    assert all(device == expected for device in devices[1:]), (
        f"{op_name} requires all tensors on the same NPU, got {devices}")


def _assert_no_io_overlap(op_name: str, inputs, outputs) -> None:
    """Reject outputs aliasing inputs or each other. Contiguous tensors
    occupy one byte interval; data_ptr() includes storage offsets, so
    disjoint views of the same allocation stay legal."""
    for i, output in enumerate(outputs):
        if any(tensors_overlap(output, other) for other in (*inputs, *outputs[:i])):
            raise ValueError(
                f"{op_name} outputs must not overlap inputs or other "
                f"outputs")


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


class ModelBuilder:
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
        matmul_max_tiles: Optional[int] = None,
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
        if matmul_max_tiles is not None:
            from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._matmul_budget import (
                validate_matmul_tile_budget,
            )
            matmul_max_tiles = validate_matmul_tile_budget(
                matmul_max_tiles, name="matmul_max_tiles"
            )
        self._matmul_max_tiles = matmul_max_tiles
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
                                   "ascendc_all_reduce", "allreduce"):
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
                             and op_type in ("ascendc_all_reduce", "ascendc_all_gather"))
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
        """Opt an owned graph into replay after its first validated run.

        The caller must keep checking mutable external bindings before run(),
        as the model runtime does. Input contents may change on the caller
        stream; graph configuration and captured storage must stay fixed.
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
    def make_op(
        self,
        op_type: str,
        inputs: Sequence[torch.Tensor],
        outputs: Sequence[torch.Tensor],
        *,
        attrs: Optional[Dict[str, Any]] = None,
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
        input_shape_overrides=None,
    ) -> int:
        """Register any catalog-backed op through the common build path.

        input_shape_overrides maps input positions to logical shapes for this
        use. Physical tensors, allocation sizes, dtype and addresses stay intact.
        The registered kernel's port/dtype/layout contract still applies.
        """
        if op_type == "matmul_rope" and len(inputs) == 4:
            x, weight = inputs[0], inputs[1]
            workspace = self._allocate_tensor(
                (int(x.shape[0]), int(weight.shape[0]) * int(weight.shape[1])),
                torch.bfloat16,
                getattr(x, "device", None),
                name="matmul_rope.qc_workspace",
            )
            inputs = tuple(inputs) + (workspace,)
        return self._register_op(
            op_type,
            [list(inputs), list(outputs)],
            tiling=tiling,
            tiling_options=tiling_options,
            configs=configs,
            extra_params=dict(attrs or {}),
            input_shape_overrides=input_shape_overrides,
        )

    def make_add(
        self,
        lhs: torch.Tensor,
        rhs: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        op_name: str = "add",  # OpGraph wire name for this node
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        del layer_id
        assert lhs.shape == rhs.shape == output.shape
        return self._register_op(
            "add",
            [[lhs, rhs], [output]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_shared_for_add(
        self,
        lhs: torch.Tensor,
        shared: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Add a shared/persistent operand: output = lhs + shared.

        Same BF16 row-tiled math as ``make_add``. ``shared`` is marked Persistent
        and has a whole-tensor tile footprint so every tile depends on the full
        shared buffer (shared-expert or residual).
        """
        del layer_id
        assert lhs.shape == shared.shape == output.shape
        assert lhs.dtype == shared.dtype == output.dtype == torch.bfloat16
        # Kernel addresses lhs/shared/output as rows * N + cols, so all three
        # must be contiguous and on the same device.
        assert (
            lhs.is_contiguous() and shared.is_contiguous() and output.is_contiguous()
        ), "shared_for_add requires contiguous lhs, shared and output"
        assert lhs.device == shared.device == output.device, (
            f"lhs, shared and output must be on the same device, "
            f"got {lhs.device}, {shared.device} and {output.device}"
        )
        return self._register_op(
            "shared_for_add",
            [[lhs, shared], [output]],
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_all_gather(
        self,
        local: torch.Tensor,
        output: torch.Tensor,
        stage_shmem: Optional[torch.Tensor] = None,
        sync_shmem: Optional[torch.Tensor] = None,
        *,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Gather every rank's local[M, N] into output[M, N * WORLD_SIZE].

        ``local`` is a regular tensor -- ``putmem_signal`` pushes each
        tile's rows, so no symmetric placement is required. Rank r's
        shard lands in ``output[:, r * N:(r + 1) * N]``. ``stage_shmem``
        is symmetric of at least ``world_size * M * N`` elements (every
        card holds every rank's copy). ``sync_shmem`` is a symmetric
        int32 flag area of at least
        ``(2 * world_size + 1) * tilecnt * 16`` words in window-major layout
        (default is one tile, so ``(2 * world_size + 1) * 16``): per-(tile,
        rank) ready SET flags, per-tile generation epochs, and per-(tile,
        peer) READ_DONE ACK flags. Multi-rank ``tilecnt`` must fit the
        resident AIV budget so waiting tiles cannot starve peers. Zero
        ``sync_shmem`` before the first launch; serialize rounds with a host
        barrier between ``run()`` calls, as allreduce does.
        world_size=1 is a local copy and does not touch the workspaces.

        Planned mode allocates the Triton kernel's symmetric stage and
        generation/counter workspaces directly.
        """
        from .tiling.ops.all_gather import all_gather_sync_words

        rank = self._rank if rank is None else int(rank)
        world_size = self._world_size if world_size is None else int(world_size)
        if local.ndim != 2:
            raise ValueError(f"all_gather local must be 2D, got {tuple(local.shape)}")
        m, n = map(int, local.shape)
        if TILE_ROWS is not None:
            tile_rows = int(TILE_ROWS)
            if tile_rows <= 0:
                raise ValueError(f"TILE_ROWS must be positive, got {tile_rows}")
        else:
            geom = (
                getattr(tiling, "tile_geometry", None) if tiling is not None else None
            )
            tile_rows = (
                int(geom["TILE_ROWS"]) if geom and geom.get("TILE_ROWS") else None
            )
        if self._memory_policy == "planned":
            stage_shmem = self._comm_tensor(
                stage_shmem, "all_gather_stage", MemoryPool.ShmemRecyclable,
                shape=(world_size * m * n,), dtype=local.dtype,
                device=local.device)
            # Reserve per-(tile, rank) ready + epoch + READ_DONE_ACK slots.
            options = tiling_options or self._tiling_options
            if tile_rows is not None:
                planned_tilecnt = (m + tile_rows - 1) // tile_rows
            elif options.prune:
                planned_tilecnt = min(m, max(1, int(self._intended_block_dim)))
            else:
                planned_tilecnt = 1
            sync_words = max(256, all_gather_sync_words(world_size, planned_tilecnt))
            sync_shmem = self._comm_tensor(
                sync_shmem, "all_gather_sync", MemoryPool.ShmemPersistent,
                shape=(sync_words,), dtype=torch.int32, device=local.device)

        if stage_shmem is None or sync_shmem is None:
            raise ValueError("external all_gather requires caller-allocated stage and sync workspaces")
        # Minimum covers the default one-tile path; resolved tilecnt is
        # checked after register().
        min_tilecnt = 1 if tile_rows is None else (m + tile_rows - 1) // tile_rows
        assert stage_shmem.dtype == local.dtype, (
            f"stage_shmem dtype must match local, got {stage_shmem.dtype} vs "
            f"{local.dtype}"
        )
        assert stage_shmem.numel() >= world_size * m * n, (
            f"stage_shmem needs >= world_size * M * N = {world_size * m * n} "
            f"elements, got {stage_shmem.numel()}"
        )
        assert (
            sync_shmem.dtype == torch.int32
        ), f"sync_shmem must be int32, got {sync_shmem.dtype}"
        need_min = all_gather_sync_words(world_size, min_tilecnt)
        if sync_shmem.numel() < need_min:
            raise ValueError(
                f"sync_shmem needs >= (2 * world_size + 1) * tilecnt * 16 = "
                f"{need_min} words, got {sync_shmem.numel()}"
            )
        assert (
            local.is_contiguous()
            and output.is_contiguous()
            and stage_shmem.is_contiguous()
            and sync_shmem.is_contiguous()
        ), "all_gather requires contiguous local, output, stage_shmem and sync_shmem"
        assert (
            local.device == output.device
            and local.device == stage_shmem.device
            and local.device == sync_shmem.device
        ), (
            f"all_gather tensors must be on the same device, got "
            f"{local.device}, {output.device}, {stage_shmem.device}, "
            f"{sync_shmem.device}"
        )
        self._claim_comm_workspace(stage_shmem, "all_gather stage_shmem", commit=False)
        self._claim_comm_workspace(sync_shmem, "all_gather sync_shmem", commit=False)
        op_id = self._register_op(
            "all_gather",
            [[local, stage_shmem, sync_shmem], [output]],
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"rank": rank, "world_size": world_size},
        )
        tilecnt = self.tiling_table()[op_id].tilecnt
        need = all_gather_sync_words(world_size, tilecnt)
        if sync_shmem.numel() < need:
            raise ValueError(
                f"sync_shmem needs >= (2 * world_size + 1) * tilecnt * 16 = "
                f"{need} words for resolved tilecnt={tilecnt}, got {sync_shmem.numel()}"
            )
        if not (isinstance(stage_shmem, TensorRef) and self._memory_policy == "planned"):
            self._claim_comm_workspace(stage_shmem, "all_gather stage_shmem")
        if not (isinstance(sync_shmem, TensorRef) and self._memory_policy == "planned"):
            self._claim_comm_workspace(sync_shmem, "all_gather sync_shmem")
        return op_id

    def _claim_comm_workspace(self, buf: torch.Tensor, what: str, *, commit: bool = True) -> None:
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
        if commit:
            self._comm_workspace_ranges.append((buf.device, start, end))

    def make_select_v2(
        self,
        cond: torch.Tensor,
        true_val: torch.Tensor,
        false_val: torch.Tensor,
        output: torch.Tensor,
        *,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Select whole rows: output[i, j] = cond[i] ? true_val[i, j] : false_val[i, j].

        Cond[M] is BOOL/UINT8; values and output[M, N] are BF16/INT32.
        """
        return self._register_op(
            "select_v2",
            [[cond, true_val, false_val], [output]],
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_dynamic_quant_v2(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        scale: torch.Tensor,
        offset: torch.Tensor,
        *,
        is_symmetrical: bool = False,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register BF16 [M, N] to FP8 E4M3FN row quantization.

        All three outputs are required, including FP32 offset in symmetric
        mode. y has shape [M, N]; scale and offset have shape [M].
        This call registers an operation and validates its metadata on the CPU;
        it does not run quantization. Blade NPU execution is validated separately
        in milestone 5.
        TILE_ROWS controls how many complete rows are assigned to a Blade tile;
        BLOCK_N controls the column chunk size used within each row.
        """
        if type(is_symmetrical) not in (bool, int) or is_symmetrical not in (0, 1):
            raise ValueError("is_symmetrical must be bool or integer 0/1")
        return self._register_op(
            "dynamic_quant_v2",
            [[x], [y, scale, offset]],
            extra_params={"is_symmetrical": bool(is_symmetrical)},
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_gather_v2(
        self,
        weight: torch.Tensor,
        indices: torch.Tensor,
        output: torch.Tensor,
        *,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Gather weight[V, N] rows into output[M, N] using indices[M].

        Weight/output support BF16, FP16, and FP32; indices support int32 and int64.
        The caller must supply indices in [0, V); values are not bounds-checked.
        """
        return self._register_op(
            "gather_v2",
            [[weight, indices], [output]],
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_zeros_like(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        op_name: str = "zeros_like",  # OpGraph wire name for this node
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register a zero fill shaped like ``input``.

        ``input`` is retained for compatibility with the Ascend C ZerosLike
        ABI, which takes x for shape and dtype only and never reads it.
        """
        del layer_id
        assert input.shape == output.shape
        assert input.ndim == output.ndim == 2
        assert input.dtype == output.dtype and input.dtype in (torch.int32, torch.bfloat16)
        assert output.device.type == "npu", (
            "zeros_like output must be on an NPU, "
            f"got {output.device}")
        # The compute addresses the output as ``rows * N + cols``, so a
        # non-contiguous view of the same shape would be written at the wrong
        # offsets. ``input`` carries shape and dtype only and is never loaded,
        # so its layout does not have to be contiguous.
        assert output.is_contiguous()
        assert output.numel() > 0
        return self._register_op(
            "zeros_like",
            [[input], [output]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_index(
        self,
        x: torch.Tensor,
        indices: torch.Tensor,
        y: torch.Tensor,
        y_before: Optional[torch.Tensor] = None,
        *,
        support_negative: bool = True,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Select x[D, N] rows into y[M, N] using indices[M] (aclnnIndex on dim 0).

        ``y[m, :] = x[indices[m], :]``. x/y are BF16, INT32 or INT64; indices are int32
        or int64. INT32 follows the Ascend C kernel: ``y_before`` (required)
        receives the selected row and ``y`` receives it plus one. BF16 writes y
        only and takes no ``y_before``. INT64 accepts either a raw single
        output or the same original/plus-one pair as INT32. With ``support_negative`` an index in
        [-D, 0) counts from the end. An index outside the accepted range leaves
        its output rows untouched instead of raising. All tensors must be on
        NPU; outputs must not overlap inputs or each other.
        """
        assert x.ndim == 2 and indices.ndim == 1
        assert x.dtype in (
            torch.bfloat16,
            torch.int32,
            torch.int64,
        ), f"unsupported index x dtype: {x.dtype}"
        assert indices.dtype in (
            torch.int32,
            torch.int64,
        ), f"unsupported index indices dtype: {indices.dtype}"
        if x.dtype == torch.int32:
            assert y_before is not None, "INT32 index writes y_before; pass it"
            outputs = [y, y_before]
        elif x.dtype == torch.int64:
            outputs = [y] if y_before is None else [y, y_before]
        else:
            assert y_before is None, "BF16 index writes y only"
            outputs = [y]
        for output in outputs:
            assert output.shape == (indices.numel(), x.shape[1])
            assert output.dtype == x.dtype
        tensors = (x, indices, *outputs)
        assert all(t.device == x.device for t in tensors)
        assert all(t.is_contiguous() for t in tensors)
        if x.device.type != "npu":
            raise ValueError("index tensors must be on NPU")
        _assert_no_io_overlap("index", [x, indices], outputs)
        return self._register_op(
            "index",
            [[x, indices], outputs],
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"support_negative": bool(support_negative)},
        )

    def make_indexer_rope(
        self, position: torch.Tensor, query: torch.Tensor, key: torch.Tensor,
        cos_sin_cache: torch.Tensor, query_out: torch.Tensor, key_out: torch.Tensor,
        *, tiling: Optional[TilingRequest] = None, TILE_ROWS: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Interleaved RoPE on the first 64 lanes of BF16 Q/K[T,H,128].

        INT64 position[T] must lie in [0, P); cache[P,64] is [cos(32),sin(32)].
        Heads are contiguous, token rows may be padded. Outputs have matching
        shapes but may have independent row strides. Separate output storage
        is required; in-place/shared-storage outputs are not supported.
        The final 64 NoPE lanes are copied unchanged.
        """
        tensors = (position, query, key, cos_sin_cache, query_out, key_out)
        if position.dtype != torch.int64:
            raise ValueError("indexer_rope position must be int64")
        if any(t.dtype != torch.bfloat16 for t in tensors[1:]):
            raise ValueError("indexer_rope Q/K/cache/outputs must be bfloat16")
        # Make/graph construction is metadata-only: when every operand is a
        # ShapeTensor, data_ptr() is a synthetic graph identity and no NPU
        # storage is allocated or touched. Runtime capture may instead mix
        # ShapeTensor metadata (newly allocated Q/K and outputs) with real
        # NPU operands (pre-allocated positions or cache); validate only the
        # real tensors because ShapeTensor gets its device storage after
        # graph liveness planning.
        shape_only = all(getattr(t, "_shape_only", False) for t in tensors)
        real = [t for t in tensors if not getattr(t, "_shape_only", False)]
        if real:
            device = real[0].device
            if any(t.device != device for t in real[1:]):
                raise ValueError("indexer_rope tensors must share one device")
            if device.type != "npu":
                raise ValueError("indexer_rope tensors must be on NPU")

        if real and not shape_only:
            # A mixed call is only sound when every ShapeTensor input is a
            # graph-produced intermediate: _plan_io_declarations would turn a
            # producer-less ShapeTensor into an External wire address from its
            # synthetic pointer, which the kernel would then dereference.
            synthetic_inputs = [
                t for t in tensors[:4]
                if getattr(t, "_shape_only", False)
                and self._graph.find_producer(t) is None
            ]
            if synthetic_inputs:
                raise ValueError(
                    "indexer_rope cannot bind a producer-less ShapeTensor as "
                    "an external input; pass a real NPU position/cache")

        if shape_only:
            inputs = {t.data_ptr() for t in tensors[:4]}
            qstore, kstore = query_out.data_ptr(), key_out.data_ptr()
        else:
            def _storage_key(t):
                # ShapeTensor pointers are synthetic and never alias device
                # storage, so the no-alias check stays within one space.
                if getattr(t, "_shape_only", False):
                    return ("shape", t.data_ptr())
                return ("real", storage_key(t))

            inputs = {_storage_key(t) for t in tensors[:4]}
            qstore, kstore = _storage_key(query_out), _storage_key(key_out)
        if qstore in inputs or kstore in inputs or qstore == kstore:
            raise ValueError("indexer_rope requires separate output storage")
        return self._register_op(
            "indexer_rope", [[position, query, key, cos_sin_cache], [query_out, key_out]],
            tiling=tiling, tiling_fields={"TILE_ROWS": TILE_ROWS, "BLOCK_N": BLOCK_N},
            tiling_options=tiling_options, configs=configs,
        )

    def make_index_3d(
        self,
        x: torch.Tensor,
        idx0: torch.Tensor,
        idx1: torch.Tensor,
        output: torch.Tensor,
        *,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Gather x[D0, D1, N] rows into output[M, N] using idx0[M] and idx1[M].

        ``output[m, :] = x[idx0[m], idx1[m], :]``. x/output support BF16, FP16,
        and FP32; indices support int32 and int64. The caller must supply
        idx0 in [0, D0) and idx1 in [0, D1); values are not bounds-checked.
        """
        return self._register_op(
            "index_3d",
            [[x, idx0, idx1], [output]],
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_add_1d(
        self,
        lhs: torch.Tensor,
        rhs: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        TILE_N: Optional[int] = None,  # runtime outer column-tile width
        op_name: str = "add",
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register the elementwise implementation tiled over the last dimension."""
        del layer_id
        assert lhs.shape == rhs.shape == output.shape
        return self._register_op(
            "add_1d",
            [[lhs, rhs], [output]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_N": TILE_N},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_equal_scalar_1d(
        self,
        lhs: torch.Tensor,
        output: torch.Tensor,
        scalar_value: int,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE: Optional[int] = None,  # runtime per-tile contiguous span
        op_name: str = "equal_scalar",
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register scalar equality (aclnnGeScalar "==" branch). ``lhs`` must
        be INT32 or INT64; ``output`` must be torch.int8 holding a 0/1 mask (one byte
        per element). ``scalar_value`` rides the runtime args data path --
        packed by the equal.1d spec (int64 scalarValue, int32 numElement, blockSize,
        numCore) from extra_params -- instead of being inlined by codegen.

        Multi-core split dispatches one tile per contiguous
        blockSize-element block: numCore = min(N, maxCore) with a
        hardware-derived core budget, blockSize = ceil(N / numCore)
        (ragged tails included)."""
        del layer_id
        assert lhs.shape == output.shape
        assert lhs.dtype in (torch.int32, torch.int64)
        assert output.dtype == torch.int8
        assert lhs.is_contiguous() and output.is_contiguous()
        assert lhs.device == output.device, (
            f"lhs and output must be on the same device, "
            f"got {lhs.device} and {output.device}")
        # scalar_value rides the int64 runtime-args data path; reject
        # out-of-range values here instead of at struct.pack time.
        if not -(2**63) <= int(scalar_value) <= 2**63 - 1:
            raise ValueError(
                f"scalar_value {scalar_value} does not fit the int64 runtime "
                "args; expected [-2**63, 2**63 - 1]"
            )
        return self._register_op(
            "equal_scalar_1d",
            [[lhs], [output]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"BLOCK_SIZE": BLOCK_SIZE},
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"scalar_value": int(scalar_value)},
        )

    def make_abs(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
    ) -> int:
        """Register row-tiled abs for contiguous INT32 or FLOAT32 tensors."""
        del layer_id
        assert input.shape == output.shape
        assert input.dtype == output.dtype
        assert input.dtype in (torch.int32, torch.float32)
        assert input.ndim in (1, 2)
        assert input.is_contiguous() and output.is_contiguous()
        if input.ndim == 1:
            input = input.reshape(1, -1)
            output = output.reshape(1, -1)
        return self._register_op(
            "abs",
            [[input], [output]],
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS},
        )

    def make_arg_max_v2(
        self,
        logits: torch.Tensor,
        workspace: torch.Tensor,
        token_ids: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        BLOCK_N: Optional[int] = None,
        TILE_ROWS: Optional[int] = None,
    ) -> int:
        """Register GLM-style logits argmax over the last dimension.

        ``workspace`` is retained for ABI compatibility with the Ascend C
        ArgMaxV2 kernel. The Blade implementation assigns one complete batch
        row to each tile and therefore does not consume workspace contents.
        """
        del layer_id
        assert logits.ndim == 2
        if logits.shape[1] == 0:
            raise ValueError("arg_max_v2 requires a non-empty vocabulary dimension")
        assert logits.dtype in (torch.float16, torch.bfloat16, torch.float32)
        assert workspace.is_contiguous()
        assert token_ids.shape == (logits.shape[0],)
        assert token_ids.dtype == torch.int32
        assert logits.is_contiguous() and token_ids.is_contiguous()
        token_ids_view = token_ids.reshape(-1, 1)
        return self._register_op(
            "arg_max_v2",
            [[logits, workspace], [token_ids_view]],
            wire_op_name="ArgMaxV2",
            tiling=tiling,
            tiling_fields={"BLOCK_N": BLOCK_N, "TILE_ROWS": TILE_ROWS},
        )

    def make_compact_active_experts(
        self,
        counts: torch.Tensor,
        active_experts: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register stable compaction as [count, ascending active expert IDs].

        Counts must be contiguous INT32/INT64 with shape (num_experts,).
        The separate INT32 output has shape (num_experts + 1,); its unused
        suffix is preserved. One tile runs even for an empty input.
        Both tensors must be on the same NPU device.
        BLOCK_N asserts the tiling spec's fixed compiled scan width (128).
        """
        del layer_id
        if counts.ndim != 1 or active_experts.shape != (counts.numel() + 1,):
            raise ValueError("expected counts[N] and active_experts[N + 1]")
        if counts.dtype not in (torch.int32, torch.int64) or active_experts.dtype != torch.int32:
            raise ValueError("counts must be INT32/INT64 and active_experts must be INT32")
        if not counts.is_contiguous() or not active_experts.is_contiguous():
            raise ValueError("counts and active_experts must be contiguous")
        if counts.device.type != "npu" or counts.device != active_experts.device:
            raise ValueError("counts and active_experts must be on the same NPU device")
        _assert_no_io_overlap("compact_active_experts", [counts], [active_experts])
        return self._register_op(
            "compact_active_experts",
            [[counts], [active_experts]],
            tiling=tiling,
            tiling_fields={"BLOCK_N": BLOCK_N},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_cumsum(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        BLOCK_N: Optional[int] = None,
        TILE_ROWS: Optional[int] = None,
        dim: int = -1,
    ) -> int:
        """Register inclusive cumsum along the contiguous last dimension."""
        del layer_id
        assert input.shape == output.shape
        assert input.dtype == output.dtype
        assert input.dtype in (torch.int32, torch.int64)
        assert input.ndim >= 1
        assert dim in (-1, input.ndim - 1), "Blade cumsum supports only dim=-1"
        assert input.is_contiguous() and output.is_contiguous()
        return self._register_op(
            "cumsum",
            [[input], [output]],
            wire_op_name="Cumsum",
            tiling=tiling,
            tiling_fields={"BLOCK_N": BLOCK_N, "TILE_ROWS": TILE_ROWS},
        )

    def make_concat_d(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
    ) -> int:
        """Register BF16 concatenation along the last dimension."""
        del layer_id
        assert x1.ndim == x2.ndim == output.ndim == 2
        assert x1.dtype == x2.dtype == output.dtype == torch.bfloat16
        assert x1.shape[0] == x2.shape[0]
        assert output.shape == (x1.shape[0], x1.shape[1] + x2.shape[1])
        assert x1.is_contiguous() and x2.is_contiguous() and output.is_contiguous()
        return self._register_op(
            "concat_d",
            [[x1, x2], [output]],
            wire_op_name="ConcatD",
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS},
        )

    def make_grouped_matmul_w4a8(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        group_list: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        active_experts: torch.Tensor,
        expert_depend: torch.Tensor,
        output: torch.Tensor,
        expert: torch.Tensor,
        *,
        expert_tile_count: Optional[int] = None,
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """MX W4A8: E4M3 X x Weight4BitnZ E2M1 W -> BF16 Y.

        X is [M,K] or a contiguous 3D buffer flattened into rows. W is a
        raw-byte view [G,K/32,N/16,16,16] or [G,K/64,N/16,16,32].
        Both have logical FP4 shape [G,K/32,N/16,16,32]; even K is the low nibble.
        N is aligned to 16 and K to 32. E8M0 scales are stored as
        [M,ceil(K/64),2] and [G,N,ceil(K/64),2] (flattened pairs also work).
        INT64 group_list[G] holds nondecreasing cumulative endpoints, with
        the final endpoint at most the flattened X row capacity. Active experts
        are INT32 [count, expert_id...] in a [G+1] buffer, without duplicate IDs.
        Y is [flattened_X_rows,N]; inactive/trailing rows stay untouched.
        INT64 expert_depend[G] and expert[G] carry scheduler dependencies.
        Outputs must not overlap other buffers.

        Uses five uint64 args [M,N,K,numGroups,expertTileCount]. Up to 32 lanes
        process strided active-expert ordinals. Whole-buffer dependencies wait
        for all producer tasks.
        """
        return self._register_op(
            "grouped_matmul_w4a8",
            [
                [
                    x,
                    weight,
                    group_list,
                    scale_a,
                    scale_b,
                    active_experts,
                    expert_depend,
                ],
                [output, expert],
            ],
            tiling=tiling,
            tiling_options=tiling_options, configs=configs,
            extra_params=(
                {"expert_tile_count": int(expert_tile_count)}
                if expert_tile_count is not None
                else None
            ),
        )

    def make_quant_lightning_indexer(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        weights: torch.Tensor,
        query_dequant_scale: torch.Tensor,
        key_dequant_scale: torch.Tensor,
        actual_seq_lengths_query: torch.Tensor,
        actual_seq_lengths_key: torch.Tensor,
        block_table: torch.Tensor,
        sparse_indices: torch.Tensor,
        workspace: torch.Tensor,
        *,
        qk_workspace: Optional[torch.Tensor] = None,
        score_workspace: Optional[torch.Tensor] = None,
        sparse_count: int = 2048,
        sparse_mode: int = 3,
        key_layout: str = "BSND",
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register fixed-S1 MIX Quant Lightning Indexer.

        Cube computes per-head QK products; Vector applies scales and TopK.

        ``workspace`` stores one FP32 score for every logical ``(B,S1,S2)``
        position. ``key_layout`` accepts contiguous ``BSND`` or paged
        ``PA_BSND``. ``qk_workspace`` and ``score_workspace`` may be supplied
        by a graph adapter; when omitted, they are allocated for ordinary
        real-NPU calls. A private per-row GM QK buffer is appended to IOS and
        kept alive by the registered task. TopK reads a separate padded FP32
        score buffer. Their shapes come from the tiling spec.
        """
        from .tiling.ops.quant_lightning_indexer import QUANT_LIGHTNING_INDEXER

        if qk_workspace is None:
            qk_workspace = self._allocate_tensor(
                QUANT_LIGHTNING_INDEXER.qk_workspace_shape(query),
                dtype=torch.int32 if query.dtype == torch.int8 else torch.float32,
                device=query.device, name="quant_lightning_indexer.qk_workspace",
            )
        if score_workspace is None:
            score_workspace = self._allocate_tensor(
                QUANT_LIGHTNING_INDEXER.score_workspace_shape(workspace),
                dtype=torch.float32,
                device=query.device, name="quant_lightning_indexer.score_workspace",
            )
        _assert_same_npu("quant_lightning_indexer", (
            query, key, weights, query_dequant_scale, key_dequant_scale,
            actual_seq_lengths_query, actual_seq_lengths_key, block_table,
            sparse_indices, workspace, qk_workspace, score_workspace,
        ))
        # The spec validates both this wrapper and the generic make_op path.
        return self._register_op(
            "quant_lightning_indexer",
            [[
                query, key, weights, query_dequant_scale, key_dequant_scale,
                actual_seq_lengths_query, actual_seq_lengths_key, block_table,
            ], [sparse_indices, workspace, qk_workspace, score_workspace]],
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS},
            tiling_options=tiling_options,
            configs=configs,
            extra_params={
                "sparse_count": sparse_count,
                "sparse_mode": sparse_mode,
                "key_layout": key_layout,
            },
        )

    def make_batchmatmul(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        mx_scale_a: torch.Tensor,
        mx_scale_b: torch.Tensor,
        output: torch.Tensor,
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,
        BLOCK_SIZE_N: Optional[int] = None,
        BLOCK_SIZE_K: Optional[int] = None,
        TILE_M: Optional[int] = None,
        TILE_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register an A8W4 MX batched matmul.

        ``a`` is contiguous E4M3 ``[B,M,K]``. ``b`` is the flattened
        CATLASS Weight4BitnZ byte storage for logical ``[B,K,N]``.  MX scales
        are raw E8M0 bytes (or torch's E8M0 dtype), stored as
        ``[B,M,ceil(K/64)*2]`` and ``[B,N,ceil(K/64)*2]``.

        Vector cores unpack weights and prepare E8M0 scales in shared L1.
        Cube cores perform MX matmul with FP32 accumulation and BF16 output.
        """
        _assert_same_npu(
            "batchmatmul", (a, b, mx_scale_a, mx_scale_b, output))
        op_id = self._register_op(
            "batchmatmul",
            [[a, b, mx_scale_a, mx_scale_b], [output]],
            tiling=tiling,
            tiling_fields={
                "BLOCK_SIZE_M": BLOCK_SIZE_M,
                "BLOCK_SIZE_N": BLOCK_SIZE_N,
                "BLOCK_SIZE_K": BLOCK_SIZE_K,
                "TILE_M": TILE_M,
                "TILE_N": TILE_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )
        return op_id

    def make_ascendc_add(
        self,
        lhs: torch.Tensor,
        rhs: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        op_name: str = "ascendc_add",
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register the AscendC-route add: calls the AscendC add helper
        from dtile_ascendc_add.c310.o.
        """
        del layer_id
        assert lhs.shape == output.shape
        # Missing prebuilt ext raises loudly (see _ext_loader).
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc import (
            load_op_tiling_ext, make_ctx)
        ext = load_op_tiling_ext("add")
        ctx = make_ctx("add", [lhs, rhs], [output])
        tiling_data, _ = ext.add_tiling(ctx)
        tile_rows = int(tiling_data.blockRows)  # vendor geometry
        assert lhs.is_contiguous() and rhs.is_contiguous() and output.is_contiguous()
        return self._register_op(
            "ascendc_add",
            [[lhs, rhs], [output]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": tile_rows},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_ascendc_add_rms_norm(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        gamma: torch.Tensor,
        y: torch.Tensor,
        x: torch.Tensor,
        rstd: torch.Tensor,
        rms_eps: float = 1e-5,
        layer_id: int = 0,
        op_name: str = "ascendc_add_rms_norm",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route fused add + RMSNorm, matching the native route's
        ports: y = rms_norm(x1+x2)*gamma, x = x1+x2, rstd = [M, 1].
        """
        del layer_id
        assert x1.shape == x2.shape == y.shape == x.shape
        assert gamma.ndim == 1 and gamma.shape[0] == x1.shape[-1]
        assert rstd.ndim == 2 and rstd.shape[0] == x1.shape[0] and rstd.shape[1] == 1
        # Missing prebuilt ext raises loudly (see _ext_loader).
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc import (
            load_op_tiling_ext, make_ctx)
        ext = load_op_tiling_ext("add_rms_norm")
        ctx = make_ctx("add_rms_norm", [x1, x2, gamma], [y, x, rstd],
                       attrs={"epsilon": rms_eps})
        tiling_data, _ = ext.add_rms_norm_tiling(ctx)
        tile_rows = int(tiling_data.blockFactor)  # vendor geometry
        assert all(t.is_contiguous() for t in (x1, x2, gamma, y, x, rstd))
        return self._register_op(
            "ascendc_add_rms_norm",
            [[x1, x2, gamma], [y, x, rstd]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": tile_rows},
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"epsilon": rms_eps},
        )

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
        _assert_same_npu(op, list(inputs) + list(outputs))
        ext = load_op_tiling_ext(op)
        ctx = make_ctx(op, list(inputs), list(outputs), attrs=attrs,
                       input_shape_overrides=input_shape_overrides)
        return getattr(ext, f"{op}_tiling")(ctx)[0]

    def make_ascendc_abs(
        self,
        x: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_abs",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route abs: y = |x| (abs_impl device entry)."""
        del layer_id
        assert x.shape == output.shape and x.ndim == 2
        tiling_data = self._ascendc_tiling("abs", [x], [output])
        assert x.is_contiguous() and output.is_contiguous()
        return self._register_op(
            "ascendc_abs", [[x], [output]], wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.blockRows)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_rms_norm(
        self,
        x: torch.Tensor,
        gamma: torch.Tensor,
        y: torch.Tensor,
        rms_eps: float = 1e-5,
        head_dim: Optional[int] = None,
        num_heads: Optional[int] = None,
        stride: Optional[int] = None,
        offset: Optional[int] = None,
        layer_id: int = 0,
        op_name: str = "ascendc_rms_norm",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route RMSNorm: y = rms_norm(x) * gamma (rms_norm_forward
        device entry; per-head mode via head_dim/num_heads)."""
        del layer_id
        assert x.ndim == 2 and gamma.ndim == 1 and gamma.shape[0] == x.shape[1]
        assert y.shape == x.shape
        extra = {"epsilon": rms_eps}
        attrs = dict(extra)
        for key, value in (("head_dim", head_dim), ("num_heads", num_heads),
                           ("stride", stride), ("offset", offset)):
            if value is not None:
                extra[key] = int(value)
                attrs[key] = int(value)
        tiling_data = self._ascendc_tiling("rms_norm", [x, gamma], [y],
                                           attrs=attrs)
        assert x.is_contiguous() and gamma.is_contiguous() and y.is_contiguous()
        return self._register_op(
            "ascendc_rms_norm", [[x, gamma], [y]], wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.blockFactor)},
            tiling_options=tiling_options, configs=configs,
            extra_params=extra)

    def make_ascendc_gather_v2(
        self,
        x: torch.Tensor,
        indices: torch.Tensor,
        y: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_gather_v2",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route gather (embedding lookup): y = x[indices]
        (gather_v2_impl device entry)."""
        del layer_id
        assert x.ndim == 2 and indices.ndim <= 2 and y.ndim == 2
        assert y.shape[1] == x.shape[1]
        assert y.shape[0] == indices.numel()
        tiling_data = self._ascendc_tiling("gather_v2", [x, indices], [y])
        assert x.is_contiguous() and indices.is_contiguous() and y.is_contiguous()
        return self._register_op(
            "ascendc_gather_v2", [[x, indices], [y]], wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.perCoreElements)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_all_gather(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        shmem_buf: Optional[torch.Tensor] = None,
        rank: Optional[int] = None,
        rank_size: Optional[int] = None,
        layer_id: int = 0,
        op_name: str = "ascendc_all_gather",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
        rank_carrier: Optional[torch.Tensor] = None,
        *, sync_shmem: Optional[torch.Tensor] = None,
    ) -> int:
        """AscendC-route all_gather (all_gather_kernel_impl device
        entry): y = concat of every rank's x along dim 1, token-major
        (y[t, r*n + j] = rank r's x[t, j]).

        In planned mode the combined workspace is declared automatically. Both
        planned and external mode use the vendor bitcode ABI, so shmem_buf is
        the symmetric staging workspace.
        The kernel stages x's bytes at the buffer base and keeps its sync
        flags at byte offset 99 MiB (vendor AG_MB_SIZE layout), so the
        buffer must be at least 100 MiB and x itself at most 99 MiB --
        a larger x overruns the flag area and the flag waits can hang.
        shmem_buf's dtype is irrelevant (byte-level staging); x and y must
        share one dtype and, with shmem_buf, be contiguous (the kernel
        counts bytes off x and copies linearly). The same shmem_buf cannot
        be reused by another collective in this graph. One tile
        per rank (tilecnt = rank_size), tile i gathers rank i. The ios
        slot 1 (allgather_ranks) is a vendor ABI shape-carrier the kernel
        never reads; callers may provide it for metadata-only graph capture,
        otherwise it is allocated here for a real NPU call.
        """
        del layer_id
        managed = self._memory_policy == "planned"
        if managed:
            if sync_shmem is not None:
                raise ValueError("AscendC all_gather keeps flags inside shmem_buf, not sync_shmem")
            shmem_buf = self._comm_tensor(
                shmem_buf, "source_all_gather_workspace", MemoryPool.ShmemRecyclable,
                shape=(100 * 1024 * 1024,), dtype=torch.uint8, device=x.device)
        if rank is None:
            rank = self._rank
        if rank_size is None:
            rank_size = self._world_size
        if not 0 <= rank < rank_size or (self._memory_policy == "planned" and (rank, rank_size) != (self._rank, self._world_size)):
            raise ValueError("all_gather rank/world_size must match the planned builder")
        if shmem_buf is None or sync_shmem is not None:
            raise ValueError("external AscendC all_gather requires its legacy combined shmem_buf")
        assert x.ndim == 2 and y.ndim == 2
        assert y.shape[0] == x.shape[0]
        assert y.shape[1] == x.shape[1] * rank_size
        assert x.dtype == y.dtype, (
            f"all_gather requires matching x/y dtypes, got {x.dtype} vs "
            f"{y.dtype}: the kernel computes byte counts off x and copies "
            f"linearly, so a dtype mismatch overruns or scrambles y")
        assert x.is_contiguous() and y.is_contiguous() and \
            shmem_buf.is_contiguous(), (
                "all_gather requires contiguous x, y and shmem_buf: the "
                "kernel copies bytes linearly")
        assert shmem_buf.numel() * shmem_buf.element_size() >= \
            100 * 1024 * 1024, (
                "all_gather shmem_buf needs >= 100 MiB: the kernel stages "
                "one rank's data at the base and keeps sync flags at the "
                "99 MiB offset (vendor AG_MB_SIZE layout)")
        assert x.numel() * x.element_size() <= 99 * 1024 * 1024, (
            "all_gather x must be <= 99 MiB: the kernel stages x at the "
            "shmem_buf base, so a larger x overruns the sync flags at the "
            "99 MiB offset and the flag waits can hang")
        if rank_carrier is None:
            if managed:
                rank_carrier = TensorRef(f"all_gather_rank_carrier_{len(self._graph._nodes)}",
                                        (rank_size,), torch.bfloat16, x.device, self._graph.token)
            else:
                rank_carrier = self._allocate_tensor(
                    (rank_size,), torch.bfloat16, x.device,
                    name="all_gather.rank_carrier")
        elif rank_carrier.shape != (rank_size,) or rank_carrier.dtype != torch.bfloat16:
            raise ValueError(
                "all_gather rank_carrier must be BF16 with shape "
                f"({rank_size},)"
            )
        _assert_same_npu("ascendc_all_gather", [x, y, shmem_buf, rank_carrier])
        self._claim_comm_workspace(shmem_buf, "all_gather shmem_buf")
        allgather_ranks = rank_carrier
        attrs = {"rank": int(rank), "rank_size": int(rank_size)}
        # Make-time ext call for early validation only: the contract has no
        # TILE_ROWS member to pin (the tile axis is the rank index).
        self._ascendc_tiling(
            "all_gather", [x, allgather_ranks], [y], attrs=attrs)
        return self._register_op(
            "ascendc_all_gather", [[x, allgather_ranks], [y, shmem_buf]],
            wire_op_name=op_name, tiling=tiling,
            tiling_options=tiling_options, configs=configs,
            extra_params=attrs)

    def make_ascendc_all_reduce(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        stage_shmem: Optional[torch.Tensor] = None,
        sync_shmem: Optional[torch.Tensor] = None,
        rank: Optional[int] = None,
        rank_size: Optional[int] = None,
        layer_id: int = 0,
        op_name: str = "ascendc_all_reduce",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """BF16 sum through the A5 AscendC route, with one tile per rank.

        Planned mode creates an input-sized ShmemRecyclable stage and 256
        int32 ShmemPersistent flags when omitted. The ordinary AscendC
        all_reduce ABI is used in both planned and external mode. External
        mode keeps the vendor bitcode/tiling, caller stage and >=256-int32
        flag ABI.
        """
        del layer_id
        if rank is None:
            rank = self._rank
        if rank_size is None:
            rank_size = self._world_size
        planned = self._memory_policy == "planned"
        if planned and (rank, rank_size) != (self._rank, self._world_size):
            raise ValueError("all_reduce rank/world_size must match the planned builder")
        if planned:
            stage_shmem = self._comm_tensor(stage_shmem, "all_reduce_stage", MemoryPool.ShmemRecyclable,
                                            shape=x.shape, dtype=x.dtype, device=x.device)
            sync_shmem = self._comm_tensor(sync_shmem, "all_reduce_sync", MemoryPool.ShmemPersistent,
                                           shape=(collective_flag_words(rank_size),), dtype=torch.int32, device=x.device)
            # This route reuses the shared stage across collectives but has no
            # read-done join. A fast rank may therefore overwrite the stage
            # while a slower peer is still reading it. This is a deliberate
            # performance/memory tradeoff, not a formal lifetime guarantee.
        if stage_shmem is None or sync_shmem is None:
            raise ValueError("external all_reduce requires caller-allocated stage and sync workspaces")
        assert x.ndim == 2 and y.shape == x.shape
        assert x.dtype == torch.bfloat16 and y.dtype == torch.bfloat16
        assert stage_shmem.shape == x.shape and \
            stage_shmem.dtype == torch.bfloat16
        assert sync_shmem.dtype == torch.int32 and sync_shmem.numel() >= 256
        assert 1 <= rank_size <= 8, (
            "all_reduce rank_size must be in [1, 8]: the sync flag layout "
            "is sized for the vendor kMaxRank=8")
        assert 0 <= rank < rank_size, (
            f"all_reduce rank {rank} out of range [0, {rank_size})")
        # The vendor one-shot partitioner truncates len/rank_size when the
        # row count is smaller than rank_size. Reject shapes whose tail would
        # be dropped instead of returning a partially reduced output.
        if int(x.shape[0]) < rank_size and x.numel() % rank_size:
            raise ValueError(
                "AscendC all_reduce cannot cover the tail when rows < "
                f"rank_size: shape={tuple(x.shape)}, rank_size={rank_size}, "
                f"numel={x.numel()}; pad the row or use TD all_reduce")
        assert x.is_contiguous() and y.is_contiguous() and \
            stage_shmem.is_contiguous() and sync_shmem.is_contiguous(), (
                "all_reduce requires contiguous x, y, stage_shmem and "
                "sync_shmem: the kernel stages and signals linearly")
        _assert_same_npu(
            "ascendc_all_reduce", [x, y, stage_shmem, sync_shmem])
        self._claim_comm_workspace(stage_shmem, "all_reduce stage_shmem")
        self._claim_comm_workspace(sync_shmem, "all_reduce sync_shmem")
        attrs = {"rank": int(rank), "rank_size": int(rank_size), "planned_collective": planned}
        # Make-time ext call for early validation only: the contract has no
        # TILE_ROWS member to pin (the tile axis is the chunk index).
        if not planned:
            self._ascendc_tiling("all_reduce", [x], [y], attrs=attrs)
        return self._register_op(
            "ascendc_all_reduce", [[x], [y, stage_shmem, sync_shmem]],
            wire_op_name=op_name, tiling=tiling,
            tiling_options=tiling_options, configs=configs,
            extra_params=attrs)

    def make_ascendc_moe_metadata_exchange(
        self,
        local_expert_cumsum: torch.Tensor,
        expert_cumsum_matrix: torch.Tensor,
        comm_shmem: torch.Tensor,
        rank: Optional[int] = None,
        rank_size: Optional[int] = None,
        global_expert_num: Optional[int] = None,
        layer_id: int = 0,
        op_name: str = "ascendc_moe_metadata_exchange",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route EP cumsum all-to-all (moe_metadata_exchange_impl
        bitcode entry): gathers every rank's local expert cumsum into the
        [global_expert_num, rank_size] matrix.

        comm_shmem is the symmetric U8 workspace (>= vendor kSyncBytes =
        4 * 8 * 16 int32 words; EP ops share one stage slot and must not
        overlap any other collective's workspace).
        """
        del layer_id
        if rank is None:
            rank = self._rank
        if rank_size is None:
            rank_size = self._world_size
        if global_expert_num is None:
            global_expert_num = int(local_expert_cumsum.numel())
        assert local_expert_cumsum.ndim == 1
        assert local_expert_cumsum.dtype == torch.int64
        assert expert_cumsum_matrix.dtype == torch.int64
        assert tuple(expert_cumsum_matrix.shape) == (
            int(global_expert_num), int(rank_size)), (
            f"expert_cumsum_matrix must be [{global_expert_num}, "
            f"{rank_size}], got {tuple(expert_cumsum_matrix.shape)}")
        assert comm_shmem.dtype == torch.uint8
        assert 1 <= rank_size <= 8, (
            "moe_metadata_exchange rank_size must be in [1, 8]: the sync "
            "flag layout is sized for the vendor kMaxRankSize=8")
        assert 0 <= rank < rank_size
        assert global_expert_num % rank_size == 0, (
            "global_expert_num must be divisible by rank_size")
        assert local_expert_cumsum.numel() == global_expert_num, (
            "local_expert_cumsum length must equal global_expert_num "
            "(the vendor single-tile exchange fills the whole matrix)")
        assert comm_shmem.numel() >= 2048, (
            "comm_shmem needs >= vendor kSyncBytes = 4 * 8 * 16 int32 "
            "words = 2048 bytes")
        assert all(t.is_contiguous() for t in (
            local_expert_cumsum, expert_cumsum_matrix, comm_shmem))
        _assert_same_npu("ascendc_moe_metadata_exchange",
                        [local_expert_cumsum, expert_cumsum_matrix,
                         comm_shmem])
        # No _claim_comm_workspace: the vendor EP protocol aliases ALL EP
        # ops onto one shared stage slot (moe_ep_workspace.h), carrying
        # epochs across ops/layers; claiming would reject the shared slot.
        attrs = {"rank": int(rank), "rank_size": int(rank_size),
                 "global_expert_num": int(global_expert_num)}
        self._ascendc_tiling("moe_metadata_exchange",
                             [local_expert_cumsum],
                             [expert_cumsum_matrix, comm_shmem], attrs=attrs)
        return self._register_op(
            "ascendc_moe_metadata_exchange",
            [[local_expert_cumsum], [expert_cumsum_matrix, comm_shmem]],
            wire_op_name=op_name, tiling=tiling,
            tiling_options=tiling_options, configs=configs,
            extra_params=attrs)

    def make_ascendc_moe_dispatch(
        self,
        expanded_x: torch.Tensor,
        expanded_scale: torch.Tensor,
        expert_cumsum_matrix: torch.Tensor,
        recv_x: torch.Tensor,
        recv_scale: torch.Tensor,
        local_expert_cumsum: torch.Tensor,
        local_active_experts: torch.Tensor,
        comm_shmem: torch.Tensor,
        rank: Optional[int] = None,
        rank_size: Optional[int] = None,
        global_expert_num: Optional[int] = None,
        layer_id: int = 0,
        op_name: str = "ascendc_moe_dispatch",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route EP dispatch (moe_dispatch_impl bitcode entry):
        exchanges this rank's expanded activations with every peer and
        rewrites them into local-expert row order.

        recv_x/recv_scale are sized for the conservative receive capacity
        (sendRows * rankSize); local_expert_cumsum (I64,
        global_expert_num/rank_size) and local_active_experts (I32, +1)
        mirror the moe_sort outputs for the local expert window.
        comm_shmem is the symmetric U8 workspace: >= kSyncBytes + the
        64-byte-aligned X payload + the scale payload.
        """
        del layer_id
        if rank is None:
            rank = self._rank
        if rank_size is None:
            rank_size = self._world_size
        if global_expert_num is None:
            global_expert_num = int(expert_cumsum_matrix.shape[0])
        send_rows, hidden = int(expanded_x.shape[0]), int(expanded_x.shape[1])
        assert expanded_x.ndim == 2 and expanded_scale.ndim == 3
        assert expanded_x.dtype == torch.float8_e4m3fn
        assert expanded_scale.dtype == torch.float8_e8m0fnu
        assert expert_cumsum_matrix.dtype == torch.int64
        assert tuple(expert_cumsum_matrix.shape) == (
            int(global_expert_num), int(rank_size))
        assert tuple(expanded_scale.shape) == (
            send_rows, hidden // 64, 2), (
            f"expanded_scale must be [{send_rows}, {hidden // 64}, 2], "
            f"got {tuple(expanded_scale.shape)}")
        assert recv_x.dtype == torch.float8_e4m3fn
        assert recv_scale.dtype == torch.float8_e8m0fnu
        assert local_expert_cumsum.dtype == torch.int64
        assert local_active_experts.dtype == torch.int32
        local_experts = int(global_expert_num) // int(rank_size)
        assert recv_x.shape[0] >= send_rows * int(rank_size)
        assert local_expert_cumsum.numel() == local_experts
        assert local_active_experts.numel() == local_experts + 1
        assert comm_shmem.dtype == torch.uint8
        assert 1 <= rank_size <= 8 and 0 <= rank < rank_size
        assert global_expert_num % rank_size == 0
        x_bytes = send_rows * hidden
        aligned_x = (x_bytes + 63) // 64 * 64
        scale_bytes = send_rows * (hidden // 64) * 2
        assert comm_shmem.numel() >= 2048 + aligned_x + scale_bytes, (
            f"comm_shmem needs >= 2048 + {aligned_x} + {scale_bytes} bytes")
        assert all(t.is_contiguous() for t in (
            expanded_x, expanded_scale, expert_cumsum_matrix, recv_x,
            recv_scale, local_expert_cumsum, local_active_experts,
            comm_shmem))
        _assert_same_npu("ascendc_moe_dispatch",
                        [expanded_x, expanded_scale,
                         expert_cumsum_matrix, recv_x, recv_scale,
                         local_expert_cumsum, local_active_experts,
                         comm_shmem])
        # No _claim_comm_workspace: the vendor EP protocol aliases ALL EP
        # ops onto one shared stage slot (moe_ep_workspace.h).
        attrs = {"rank": int(rank), "rank_size": int(rank_size),
                 "global_expert_num": int(global_expert_num)}
        self._ascendc_tiling(
            "moe_dispatch",
            [expanded_x, expanded_scale, expert_cumsum_matrix],
            [recv_x, recv_scale, local_expert_cumsum, local_active_experts,
             comm_shmem], attrs=attrs)
        return self._register_op(
            "ascendc_moe_dispatch",
            [[expanded_x, expanded_scale, expert_cumsum_matrix],
             [recv_x, recv_scale, local_expert_cumsum, local_active_experts,
              comm_shmem]],
            wire_op_name=op_name, tiling=tiling,
            tiling_options=tiling_options, configs=configs,
            extra_params=attrs)

    def make_ascendc_moe_combine(
        self,
        local_expert_output: torch.Tensor,
        expert_cumsum_matrix: torch.Tensor,
        returned_output: torch.Tensor,
        comm_shmem: torch.Tensor,
        rank: Optional[int] = None,
        rank_size: Optional[int] = None,
        global_expert_num: Optional[int] = None,
        layer_id: int = 0,
        op_name: str = "ascendc_moe_combine",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route EP combine (moe_combine_impl bitcode entry):
        returns every rank's local-expert output rows to their home rank
        and rewrites them into token order.

        local_expert_output is the [recvCapacityRows, H] BF16 window the
        dispatch filled; returned_output is [sendRows, H] BF16. One tile
        per peer rank.
        """
        del layer_id
        if rank is None:
            rank = self._rank
        if rank_size is None:
            rank_size = self._world_size
        if global_expert_num is None:
            global_expert_num = int(expert_cumsum_matrix.shape[0])
        capacity_rows, hidden = (int(local_expert_output.shape[0]),
                                 int(local_expert_output.shape[1]))
        assert local_expert_output.ndim == 2
        assert local_expert_output.dtype == torch.bfloat16
        assert expert_cumsum_matrix.dtype == torch.int64
        assert tuple(expert_cumsum_matrix.shape) == (
            int(global_expert_num), int(rank_size))
        assert returned_output.dtype == torch.bfloat16
        assert returned_output.shape[1] == hidden
        assert returned_output.shape[0] * int(rank_size) == capacity_rows, (
            "local_expert_output rows must be sendRows * rank_size")
        assert comm_shmem.dtype == torch.uint8
        assert 1 <= rank_size <= 8 and 0 <= rank < rank_size
        assert global_expert_num % rank_size == 0
        send_rows = capacity_rows // int(rank_size)
        assert comm_shmem.numel() >= 2048 + send_rows * hidden * 2, (
            "comm_shmem needs >= 2048 + sendRows * hidden * sizeof(bf16) "
            "bytes (vendor schema)")
        assert all(t.is_contiguous() for t in (
            local_expert_output, expert_cumsum_matrix, returned_output,
            comm_shmem))
        _assert_same_npu("ascendc_moe_combine",
                        [local_expert_output, expert_cumsum_matrix,
                         returned_output, comm_shmem])
        # No _claim_comm_workspace: the vendor EP protocol aliases ALL EP
        # ops onto one shared stage slot (moe_ep_workspace.h).
        attrs = {"rank": int(rank), "rank_size": int(rank_size),
                 "global_expert_num": int(global_expert_num)}
        self._ascendc_tiling(
            "moe_combine", [local_expert_output, expert_cumsum_matrix],
            [returned_output, comm_shmem], attrs=attrs)
        return self._register_op(
            "ascendc_moe_combine",
            [[local_expert_output, expert_cumsum_matrix],
             [returned_output, comm_shmem]],
            wire_op_name=op_name, tiling=tiling,
            tiling_options=tiling_options, configs=configs,
            extra_params=attrs)

    def make_ascendc_layer_norm_v4_a5(
        self,
        x: torch.Tensor,
        normalized_shape: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        y: torch.Tensor,
        mean: torch.Tensor,
        rstd: torch.Tensor,
        eps: float = 1e-6,
        layer_id: int = 0,
        op_name: str = "ascendc_layer_norm_v4_a5",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route LayerNorm (tiled_layer_norm_v4_a5_impl device
        entry, the A5 two-pass kernel).

        mean/rstd are [M, 1] F32; gamma/beta may be empty (nullptr path).
        """
        del layer_id
        assert y.shape == x.shape
        assert mean.shape == rstd.shape == (x.shape[0], 1)
        tiling_data = self._ascendc_tiling(
            "layer_norm_v4_a5", [x, normalized_shape, gamma, beta],
            [y, mean, rstd], attrs={"epsilon": eps})
        assert all(t.is_contiguous() for t in (x, normalized_shape, gamma, beta, y, mean, rstd))
        return self._register_op(
            "ascendc_layer_norm_v4_a5",
            [[x, normalized_shape, gamma, beta], [y, mean, rstd]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.aBlockFactor)},
            tiling_options=tiling_options, configs=configs,
            extra_params={"epsilon": eps})

    def make_ascendc_dynamic_quant_v2(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        scale: torch.Tensor,
        offset: torch.Tensor,
        is_symmetrical: int = 0,
        layer_id: int = 0,
        op_name: str = "ascendc_dynamic_quant_v2",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route per-token dynamic quant to FP8 (tiled_
        dynamic_quant_v2_impl device entry): y [M,N] FP8, scale/offset
        [M] F32."""
        del layer_id
        assert x.ndim == 2 and y.shape == x.shape
        assert scale.shape == offset.shape == (x.shape[0],)
        tiling_data = self._ascendc_tiling(
            "dynamic_quant_v2", [x], [y, scale, offset],
            attrs={"is_symmetrical": int(is_symmetrical)})
        assert x.is_contiguous() and y.is_contiguous() and scale.is_contiguous() and offset.is_contiguous()
        return self._register_op(
            "ascendc_dynamic_quant_v2", [[x], [y, scale, offset]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.rowPerHeadCore)},
            tiling_options=tiling_options, configs=configs,
            extra_params={"is_symmetrical": int(is_symmetrical)})

    def make_ascendc_scatter_update(
        self,
        data: torch.Tensor,
        indices: torch.Tensor,
        updates: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_scatter_update",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route scatter: data[indices[i]] = updates[i], strictly
        in-place, blockrt calling convention (no update tensor; the output
        is an alias manufactured from data -- the kernel writes through the
        data buffer only, the vendor y ios slot is dead). data is both
        input and output, making this op the tensor's re-producer in the
        graph."""
        del layer_id
        assert data.ndim == 2 and updates.ndim == 2
        assert updates.shape[1] == data.shape[1]
        update_out = data.detach().as_strided(data.shape, data.stride())
        tiling_data = self._ascendc_tiling(
            "scatter_update", [data, indices, updates], [update_out])
        assert data.is_contiguous() and indices.is_contiguous() and updates.is_contiguous() and update_out.is_contiguous()
        return self._register_op(
            "ascendc_scatter_update", [[data, indices, updates], [update_out]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.updateBlockRows)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_swiglu_forward_2d(
        self,
        x: torch.Tensor,
        group_list: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_swiglu_forward_2d",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route SwiGLU on [M, 2N] -> [M, N]
        (swiglu_forward_impl device entry, struct ABI)."""
        del layer_id
        assert x.ndim == 2 and output.ndim == 2
        assert output.shape == (x.shape[0], x.shape[1] // 2)
        tiling_data = self._ascendc_tiling(
            "swiglu_forward_2d", [x, group_list], [output])
        assert x.is_contiguous() and group_list.is_contiguous() and output.is_contiguous()
        return self._register_op(
            "ascendc_swiglu_forward_2d", [[x, group_list], [output]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.rowLenPerTile)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_indexer_rope(
        self,
        position: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        query_out: torch.Tensor,
        key_out: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_indexer_rope",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route DSA indexer RoPE (interleave, 128-dim heads,
        64-dim rope): one tile per token (indexer_rope_impl entry)."""
        del layer_id
        assert position.ndim == 1 and query.ndim == 2 and key.ndim == 2
        assert query.shape[0] == key.shape[0] == position.shape[0]
        assert query_out.shape == query.shape and key_out.shape == key.shape
        self._ascendc_tiling(
            "indexer_rope", [position, query, key, cos_sin_cache],
            [query_out, key_out])
        assert all(t.is_contiguous() for t in (position, query, key, cos_sin_cache, query_out, key_out))
        return self._register_op(
            "ascendc_indexer_rope",
            [[position, query, key, cos_sin_cache], [query_out, key_out]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": 1},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_dynamic_mx_quant(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        scale: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_dynamic_mx_quant",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route MX FP8 quant (tiled_dynamic_mx_quant_impl entry):
        y [M,N] FP8_E4M3, scale [M, ceil(N/32/2), 2] FP8_E8M0."""
        del layer_id
        assert x.ndim == 2 and y.shape == x.shape
        assert scale.ndim == 3 and scale.shape[0] == x.shape[0]
        tiling_data = self._ascendc_tiling("dynamic_mx_quant", [x],
                                           [y, scale], attrs=self._aiv_lane_attrs())
        assert x.is_contiguous() and y.is_contiguous() and scale.is_contiguous()
        return self._register_op(
            "ascendc_dynamic_mx_quant", [[x], [y, scale]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.rowNormalBlockNum)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_swiglu_group_quant(
        self,
        x: torch.Tensor,
        group_list: torch.Tensor,
        expert_depend: torch.Tensor,
        y: torch.Tensor,
        y_scale: torch.Tensor,
        y_origin: torch.Tensor,
        expert: torch.Tensor,
        expert_tile_count: int = 32,
        layer_id: int = 0,
        op_name: str = "ascendc_swiglu_group_quant",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route grouped SwiGLU + MX quant (swiglu_group_quant_impl
        device entry): y FP8, y_scale E8M0, y_origin BF16, per expert lane."""
        del layer_id
        assert x.ndim == 2 and y.ndim == 2
        assert y.shape == (x.shape[0], x.shape[1] // 2)
        assert y_origin.shape == y.shape
        tiling_data = self._ascendc_tiling(
            "swiglu_group_quant", [x, group_list, expert_depend],
            [y, y_scale, y_origin, expert],
            attrs={"expert_tile_count": int(expert_tile_count)})
        assert all(t.is_contiguous() for t in (x, group_list, expert_depend, y, y_scale, y_origin, expert))
        return self._register_op(
            "ascendc_swiglu_group_quant",
            [[x, group_list, expert_depend],
             [y, y_scale, y_origin, expert]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.bs)},
            tiling_options=tiling_options, configs=configs,
            extra_params={"expert_tile_count": int(expert_tile_count)})

    def make_ascendc_moe_gating_topk(
        self,
        x: torch.Tensor,
        bias: torch.Tensor,
        workspace: torch.Tensor,
        y: torch.Tensor,
        expert_idx: torch.Tensor,
        out: torch.Tensor,
        k: int = 8,
        renorm: Optional[int] = None,
        add_bias: Optional[int] = None,
        layer_id: int = 0,
        op_name: str = "ascendc_moe_gating_topk",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route MoE gating topk (moe_gating_topk_impl device
        entry): x [M,E] F32 logits -> y/expert_idx [M,k], out [M,E]."""
        del layer_id
        assert x.ndim == 2 and out.shape == x.shape
        assert y.shape == expert_idx.shape == (x.shape[0], k)
        extra = {"k": int(k)}
        attrs = dict(extra)
        if renorm is not None:
            extra["renorm"] = attrs["renorm"] = int(renorm)
        if add_bias is not None:
            extra["addBias"] = attrs["addBias"] = int(add_bias)
        tiling_data = self._ascendc_tiling(
            "moe_gating_topk", [x, bias, workspace], [y, expert_idx, out],
            attrs=attrs)
        assert all(t.is_contiguous() for t in (x, bias, workspace, y, expert_idx, out))
        return self._register_op(
            "ascendc_moe_gating_topk", [[x, bias, workspace],
                                        [y, expert_idx, out]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.perCoreRowCount)},
            tiling_options=tiling_options, configs=configs,
            extra_params=extra)

    def make_ascendc_moe_sort_expertidx_and_token_count(
        self,
        expert_idx: torch.Tensor,
        sort_expert_and_token_count: torch.Tensor,
        expanded_row_idx: torch.Tensor,
        expert_tokens_count_or_cumsum: torch.Tensor,
        active_experts: torch.Tensor,
        num_experts: Optional[int] = None,
        layer_id: int = 0,
        op_name: str = "ascendc_moe_sort_expertidx_and_token_count",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route MoE sort (single tile, vendor coreNum=1)."""
        del layer_id
        assert expert_idx.ndim == 2
        assert expanded_row_idx.numel() == expert_idx.numel()
        if num_experts is None:
            num_experts = active_experts.numel() - 1
        extra = self._aiv_lane_attrs({"num_experts": int(num_experts)})
        tiling_data = self._ascendc_tiling(
            "moe_sort_expertidx_and_token_count", [expert_idx],
            [sort_expert_and_token_count, expanded_row_idx,
             expert_tokens_count_or_cumsum, active_experts],
            attrs=dict(extra))
        assert all(t.is_contiguous() for t in (expert_idx, sort_expert_and_token_count, expanded_row_idx, expert_tokens_count_or_cumsum, active_experts))
        return self._register_op(
            "ascendc_moe_sort_expertidx_and_token_count",
            [[expert_idx], [sort_expert_and_token_count, expanded_row_idx,
                            expert_tokens_count_or_cumsum, active_experts]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.activeNum)},
            tiling_options=tiling_options, configs=configs,
            extra_params=extra)

    def make_ascendc_moe_init_routing_v3(
        self,
        x: torch.Tensor,
        expert_idx: torch.Tensor,
        expanded_row_idx: torch.Tensor,
        sort_expert_and_token_count: torch.Tensor,
        expanded_x: torch.Tensor,
        expanded_scale: torch.Tensor,
        num_experts: int,
        layer_id: int = 0,
        op_name: str = "ascendc_moe_init_routing_v3",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route MoE gather-out + MX quant (moe_init_routing_v3_impl
        device entry): expanded_x [n*k, cols] FP8, expanded_scale E8M0."""
        del layer_id
        assert x.ndim == 2 and expert_idx.ndim == 2
        assert expanded_x.shape == (expert_idx.numel(), x.shape[1])
        extra = self._aiv_lane_attrs({"num_experts": int(num_experts)})
        tiling_data = self._ascendc_tiling(
            "moe_init_routing_v3",
            [x, expert_idx, expanded_row_idx, sort_expert_and_token_count],
            [expanded_x, expanded_scale],
            attrs=dict(extra))
        assert all(t.is_contiguous() for t in (x, expert_idx, expanded_row_idx, sort_expert_and_token_count, expanded_x, expanded_scale))
        return self._register_op(
            "ascendc_moe_init_routing_v3",
            [[x, expert_idx, expanded_row_idx, sort_expert_and_token_count],
             [expanded_x, expanded_scale]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={
                "TILE_ROWS": int(
                    tiling_data.gor_perCoreIndicesElements)},
            tiling_options=tiling_options, configs=configs,
            extra_params=extra)

    def make_ascendc_rms_norm_dynamic_mxfp8(
        self,
        x: torch.Tensor,
        gamma: torch.Tensor,
        y: torch.Tensor,
        y_scale: torch.Tensor,
        rms_eps: float = 1e-5,
        layer_id: int = 0,
        op_name: str = "ascendc_rms_norm_dynamic_mxfp8",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route fused RMSNorm + MX FP8 quant (rms_norm_
        dynamic_mxfp8_impl device entry): x F32, y FP8_E4M3,
        y_scale FP8_E8M0."""
        del layer_id
        assert x.ndim == 2 and y.shape == x.shape
        assert gamma.ndim == 1 and gamma.shape[0] == x.shape[1]
        tiling_data = self._ascendc_tiling(
            "rms_norm_dynamic_mxfp8", [x, gamma], [y, y_scale],
            attrs={"epsilon": rms_eps})
        assert x.is_contiguous() and gamma.is_contiguous() and y.is_contiguous() and y_scale.is_contiguous()
        return self._register_op(
            "ascendc_rms_norm_dynamic_mxfp8", [[x, gamma], [y, y_scale]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.rowTile)},
            tiling_options=tiling_options, configs=configs,
            extra_params={"epsilon": rms_eps})

    def make_ascendc_rms_norm_rope_scatter(
        self,
        x: torch.Tensor,
        gamma: torch.Tensor,
        sin: torch.Tensor,
        cos: torch.Tensor,
        kv_kr_cache: torch.Tensor,
        cache_index: torch.Tensor,
        rms_eps: float = 1e-5,
        layer_id: int = 0,
        op_name: str = "ascendc_rms_norm_rope_scatter",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route fused RMSNorm+quant scatter / RoPE scatter into the
        packed KV-KR cache, in-place (blockrt calling convention: no separate
        update tensor -- the output is an alias manufactured from the cache.
        The kernel writes only the cache_index-hit slots and never reads the
        old cache, so non-hit slots must carry over by aliasing)."""
        del layer_id
        assert x.ndim == 2 and gamma.ndim == 1
        assert sin.ndim == 2 and cos.ndim == 2
        assert cache_index.ndim == 1 and cache_index.shape[0] == x.shape[0]
        kv_kr_cache_update = kv_kr_cache.detach().as_strided(
            kv_kr_cache.shape, kv_kr_cache.stride())
        tiling_data = self._ascendc_tiling(
            "rms_norm_rope_scatter",
            [x, gamma, sin, cos, kv_kr_cache, cache_index],
            [kv_kr_cache_update], attrs={"epsilon": rms_eps})
        assert all(t.is_contiguous() for t in (x, gamma, sin, cos, kv_kr_cache, cache_index, kv_kr_cache_update))
        return self._register_op(
            "ascendc_rms_norm_rope_scatter",
            [[x, gamma, sin, cos, kv_kr_cache, cache_index],
             [kv_kr_cache_update]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.rowTile)},
            tiling_options=tiling_options, configs=configs,
            extra_params={"epsilon": rms_eps})

    def make_ascendc_moe_finalize_routing_v2(
        self,
        expanded_x: torch.Tensor,
        expanded_row_idx: torch.Tensor,
        skip1: torch.Tensor,
        skip2: torch.Tensor,
        bias: torch.Tensor,
        scales: torch.Tensor,
        expert_idx: torch.Tensor,
        user_ws: torch.Tensor,
        y: torch.Tensor,
        skip2_is_null: int = 1,
        bias_is_null: int = 1,
        round_routed_before_skip: int = 0,
        layer_id: int = 0,
        op_name: str = "ascendc_moe_finalize_routing_v2",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route MoE finalize routing (moe_finalize_routing_v2_impl
        device entry). The tiling ext queries the ACL core count through
        weak fallback stubs (20 cores) unless real symbols are linked."""
        del layer_id
        assert y.ndim == 2 and expanded_row_idx.ndim == 1
        extra = self._aiv_lane_attrs({
            "skip2_is_null": int(skip2_is_null),
            "bias_is_null": int(bias_is_null),
            "round_routed_before_skip": int(round_routed_before_skip),
        })
        tiling_data = self._ascendc_tiling(
            "moe_finalize_routing_v2",
            [expanded_x, expanded_row_idx, skip1, skip2, bias, scales,
             expert_idx, user_ws],
            [y], attrs=extra)
        assert all(t.is_contiguous() for t in (expanded_x, expanded_row_idx, skip1, skip2, bias, scales, expert_idx, user_ws, y))
        return self._register_op(
            "ascendc_moe_finalize_routing_v2",
            [[expanded_x, expanded_row_idx, skip1, skip2, bias, scales,
              expert_idx, user_ws], [y]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.normalCoreHandleNum)},
            tiling_options=tiling_options, configs=configs,
            extra_params=extra)

    # ---- MTP op set ---------------------------------------------------------

    def make_ascendc_equal(
        self,
        x: torch.Tensor,
        scalar: int,
        y: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_equal",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route equal: y = (x == scalar), blockrt calling
        convention (equal_impl device entry). The scalar rides as the
        ``scalar_value`` attr, not a tensor ios slot.

        x is INT32 [N]; y is BOOL/U8 [N] (the position-zero mask in MTP).
        """
        del layer_id
        assert x.ndim == 1 and y.ndim == 1 and y.shape == x.shape
        assert x.dtype == torch.int32 and y.dtype == torch.uint8
        assert -(2 ** 31) <= int(scalar) <= 2 ** 31 - 1, (
            f"equal scalar {scalar} outside int32 range")
        attrs = {"scalar_value": int(scalar)}
        tiling_data = self._ascendc_tiling("equal", [x], [y], attrs=attrs)
        assert x.is_contiguous() and y.is_contiguous()
        return self._register_op(
            "ascendc_equal", [[x], [y]], wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.blockSize)},
            tiling_options=tiling_options, configs=configs,
            extra_params=attrs)

    def make_ascendc_zeros_like(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_zeros_like",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route zeros_like (zeros_like_impl device entry).

        The vendor tiler counts INT32 words, including pairs of BF16 values,
        while the graph keeps the logical row geometry.
        """
        del layer_id
        assert x.ndim == 2 and y.shape == x.shape
        assert x.dtype in (torch.int32, torch.bfloat16) and y.dtype == x.dtype
        if x.dtype == torch.bfloat16 and x.shape[1] % 2:
            raise ValueError("AscendC BF16 zeros_like requires even row width")
        tiling_data = self._ascendc_tiling("zeros_like", [x], [y])
        assert x.is_contiguous() and y.is_contiguous()
        return self._register_op(
            "ascendc_zeros_like", [[x], [y]], wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.blockRows)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_select_v2(
        self,
        cond: torch.Tensor,
        true_val: torch.Tensor,
        false_val: torch.Tensor,
        y: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_select_v2",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route select: y = cond ? true_val : false_val
        (select_v2_impl device entry, row-broadcast).

        cond is 1-D BOOL/U8 [M]; true/false are [M, inner] INT32 or BF16
        (the output dtype follows true_val).
        """
        del layer_id
        assert cond.ndim == 1 and true_val.ndim == 2
        assert cond.shape[0] == true_val.shape[0], (
            f"select_v2 cond rows {cond.shape[0]} != true_val rows "
            f"{true_val.shape[0]}: the kernel tiles by cond's row count")
        assert false_val.shape == true_val.shape and y.shape == true_val.shape
        assert cond.dtype == torch.uint8
        assert true_val.dtype in (torch.int32, torch.bfloat16)
        assert false_val.dtype == true_val.dtype and y.dtype == true_val.dtype
        tiling_data = self._ascendc_tiling(
            "select_v2", [cond, true_val, false_val], [y])
        assert cond.is_contiguous() and true_val.is_contiguous()
        assert false_val.is_contiguous() and y.is_contiguous()
        return self._register_op(
            "ascendc_select_v2",
            [[cond, true_val, false_val], [y]], wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.rowBlock)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_concat_d(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        y: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_concat_d",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route feature-dim concat (concat_D_impl device
        entry, 2-D schema): y = cat([x1, x2], dim=-1).

        The bundle also registers a 3-D schema; the MTP wiring is 2-D
        ([X, H] + [X, H] -> [X, 2H] before eh_proj).
        """
        del layer_id
        assert x1.ndim == 2 and x2.ndim == 2 and y.ndim == 2
        assert x1.shape[0] == x2.shape[0] == y.shape[0]
        assert y.shape[1] == x1.shape[1] + x2.shape[1]
        assert x1.dtype == x2.dtype == y.dtype == torch.bfloat16, (
            f"concat_d is bf16-only (the vendor kernel instantiates "
            f"bfloat16 only), got {x1.dtype}")
        tiling_data = self._ascendc_tiling("concat_d_2d", [x1, x2], [y])
        assert x1.is_contiguous() and x2.is_contiguous() and y.is_contiguous()
        return self._register_op(
            "ascendc_concat_d", [[x1, x2], [y]], wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.blockRows)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_index(
        self,
        x: torch.Tensor,
        indices: torch.Tensor,
        y: torch.Tensor,
        y_before: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_index",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route leading-dim index_select (index_impl device
        entry): yBefore[m] = x[indices[m]]; INT32 x additionally gets
        y = yBefore + 1 (the position+1 convention), BF16 x gets a pure
        copy with y_before left unwritten by the kernel.
        """
        del layer_id
        assert x.ndim == 2 and indices.ndim == 1
        assert y.shape == y_before.shape == (indices.shape[0], x.shape[1])
        assert y.dtype == y_before.dtype == x.dtype
        assert x.dtype in (torch.int32, torch.bfloat16), (
            f"ascendc_index x must be int32 or bfloat16, got {x.dtype}")
        assert indices.dtype in (torch.int32, torch.int64)
        tiling_data = self._ascendc_tiling("index", [x, indices],
                                           [y, y_before])
        assert x.is_contiguous() and indices.is_contiguous()
        assert y.is_contiguous() and y_before.is_contiguous()
        _assert_no_io_overlap(
            "ascendc_index", [x, indices], [y, y_before])
        return self._register_op(
            "ascendc_index", [[x, indices], [y, y_before]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.perCoreElements)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_index_3d(
        self,
        x: torch.Tensor,
        indices: torch.Tensor,
        y: torch.Tensor,
        y_before: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_index_3d",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route 3-D index_select (index_impl device entry,
        index_3d schema): y[m] = x[indices[m]] over [D, H, W] with the
        [H, W] tail flattened to inner = H * W. Same INT32 dual-output
        convention as the 2-D schema."""
        del layer_id
        assert x.ndim == 3 and indices.ndim == 1
        assert y.shape == y_before.shape == (
            indices.shape[0], x.shape[1], x.shape[2])
        assert y.dtype == y_before.dtype == x.dtype
        assert x.dtype in (torch.int32, torch.bfloat16), (
            f"ascendc_index_3d x must be int32 or bfloat16, got {x.dtype}")
        assert indices.dtype in (torch.int32, torch.int64)
        tiling_data = self._ascendc_tiling("index_3d", [x, indices],
                                           [y, y_before])
        assert x.is_contiguous() and indices.is_contiguous()
        assert y.is_contiguous() and y_before.is_contiguous()
        _assert_no_io_overlap(
            "ascendc_index_3d", [x, indices], [y, y_before])
        return self._register_op(
            "ascendc_index_3d", [[x, indices], [y, y_before]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.perCoreElements)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_arg_max_v2(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        dim: int = -1,
        keepdim: int = 0,
        layer_id: int = 0,
        op_name: str = "ascendc_arg_max_v2",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route arg-max over the last dimension
        (tiled_arg_max_v2_impl device entry): logits [batch, vocab] ->
        token_ids [batch] INT32. Only dim=-1 is supported (the kernel is
        hard-wired to the innermost dimension); dim/keepdim ride as
        attrs for op-contract completeness."""
        del layer_id
        assert x.ndim == 2 and y.ndim == 1 and y.shape[0] == x.shape[0]
        assert x.dtype in (torch.float16, torch.bfloat16, torch.float32), (
            f"ascendc_arg_max_v2 x must be fp16/bf16/fp32, got {x.dtype} "
            f"(int32 falls into the kernel's float path)")
        assert y.dtype == torch.int32
        assert dim == -1 and keepdim == 0
        attrs = {"dim": int(dim), "keepdim": int(keepdim)}
        tiling_data = self._ascendc_tiling("arg_max_v2", [x], [y],
                                           attrs=attrs)
        assert x.is_contiguous() and y.is_contiguous()
        return self._register_op(
            "ascendc_arg_max_v2", [[x], [y]], wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.batch)},
            tiling_options=tiling_options, configs=configs,
            extra_params=attrs)

    def make_ascendc_scatter_update_scalar(
        self,
        data: torch.Tensor,
        index: int,
        updates: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_scatter_update_scalar",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route scalar-row scatter (scatter_update_scalar_impl
        device entry): data[index, :] = updates[0, :], strictly in-place
        blockrt calling convention -- the kernel copies every data row to
        y and replaces row ``index``, so the output is an alias
        manufactured from data and data stays the tensor's re-producer in
        the graph. Negative indices wrap (index -> index + totalRows).
        The row index rides as the ``index`` attr, not a tensor slot."""
        del layer_id
        assert data.ndim == 2 and updates.ndim == 2
        assert updates.shape == (1, data.shape[1])
        assert updates.dtype == data.dtype
        index = int(index)
        rows = int(data.shape[0])
        if not -rows <= index < rows:
            raise ValueError(
                f"scatter_update_scalar index {index} is out of range for "
                f"{rows} rows; expected [-{rows}, {rows - 1}]")
        update_out = data.detach().as_strided(data.shape, data.stride())
        attrs = {"index": index}
        tiling_data = self._ascendc_tiling(
            "scatter_update_scalar", [data, updates], [update_out],
            attrs=attrs)
        assert data.is_contiguous() and updates.is_contiguous()
        assert update_out.is_contiguous()
        return self._register_op(
            "ascendc_scatter_update_scalar",
            [[data, updates], [update_out]], wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.totalRows)},
            tiling_options=tiling_options, configs=configs,
            extra_params=attrs)

    # ---- Cube/mix ops: matmul family + fused/attention ---------------------

    def make_ascendc_matmul_mxfp8(
        self, a, b, scale_a, scale_b, c, layer_id=0,
        op_name="ascendc_matmul_mxfp8", tiling=None,
        tiling_options=None, configs=None,
    ):
        """AscendC MX-FP8 matmul (a [M,K] e4m3, b NZ-packed [n/32,k/16,16,32],
        scales e8m0, c [M,N] f32)."""
        del layer_id
        td = self._ascendc_tiling(
            "matmul_mxfp8", [a, b, scale_a, scale_b], [c])
        assert all(t.is_contiguous() for t in (a, b, scale_a, scale_b, c))
        return self._register_op(
            "ascendc_matmul_mxfp8", [[a, b, scale_a, scale_b], [c]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(td.M)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_matmulA5_fp8(
        self, a, b, scale_a, scale_b, c, layer_id=0,
        op_name="ascendc_matmulA5_fp8", **kw
    ):
        """AscendC Catlass MX-FP8 NZ matmul (b [n/32,k/16,16,32], c f32)."""
        del layer_id
        for name, tensor in (
            ("a", a), ("b", b), ("scale_a", scale_a), ("scale_b", scale_b), ("c", c),
        ):
            if not tensor.is_contiguous():
                raise ValueError(f"matmulA5_fp8 {name} must be contiguous")
        if a.ndim != 2 or b.ndim != 4 or c.ndim != 2:
            raise ValueError(
                f"matmulA5_fp8 requires 2D a/c and 4D b, got a={a.ndim}D b={b.ndim}D c={c.ndim}D"
            )
        if scale_a.ndim not in (2, 3) or scale_b.ndim not in (2, 3):
            raise ValueError(
                f"matmulA5_fp8 scales must be 2D/3D, got scale_a={scale_a.ndim}D scale_b={scale_b.ndim}D"
            )
        if a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn:
            raise ValueError("matmulA5_fp8 requires float8_e4m3fn activations and weights")
        scale_dtypes = (torch.uint8, getattr(torch, "float8_e8m0fnu", torch.uint8))
        if scale_a.dtype not in scale_dtypes or scale_b.dtype not in scale_dtypes:
            raise ValueError("matmulA5_fp8 requires uint8/e8m0 scales")
        if c.dtype != torch.float32:
            raise ValueError(f"matmulA5_fp8 requires float32 output, got {c.dtype}")
        if (
            int(b.shape[0]) * int(b.shape[3]) != int(c.shape[1])
            or int(b.shape[1]) * int(b.shape[2]) != int(a.shape[1])
            or int(a.shape[0]) != int(c.shape[0])
        ):
            raise ValueError(
                f"matmulA5_fp8 shape mismatch: a={tuple(a.shape)} b={tuple(b.shape)} c={tuple(c.shape)}"
            )
        reg_kw = dict(kw)
        extra_params = dict(reg_kw.pop("extra_params", None) or {})
        budget_attrs = self._matmul_budget_attrs("matmulA5_fp8", extra_params)
        if budget_attrs is not None:
            extra_params.update(budget_attrs)
        td = self._ascendc_tiling(
            "matmulA5_fp8", [a, b, scale_a, scale_b], [c],
            attrs=budget_attrs,
            input_shape_overrides=reg_kw.get("input_shape_overrides"))
        if extra_params:
            reg_kw["extra_params"] = extra_params
        return self._register_op(
            "ascendc_matmulA5_fp8", [[a, b, scale_a, scale_b], [c]],
            wire_op_name=reg_kw.pop("op_name", op_name),
            tiling=reg_kw.pop("tiling", None),
            tiling_fields={"TILE_ROWS": int(td.TM)}, **reg_kw)

    def _aiv_lane_attrs(self, base: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Include hardware AIV launch width in AscendC routing/quant tiling attrs."""
        attrs = dict(base or {})
        aiv_count = getattr(self._hardware, "aiv_count", None) if self._hardware is not None else None
        if aiv_count is not None and int(aiv_count) > 0:
            attrs["lane_count"] = int(aiv_count)
        return attrs

    def _matmul_budget_attrs(
        self, wire: str, extra_params: Optional[Mapping[str, Any]] = None
    ) -> Optional[Dict[str, int]]:
        if wire not in ("matmulA5_fp8_transB", "matmul_lmheadA5", "matmulA5_fp8"):
            return None
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._matmul_budget import (
            resolve_matmul_tile_budget,
        )
        merged = dict(extra_params or {})
        if "max_tiles" not in merged and self._matmul_max_tiles is not None:
            merged["max_tiles"] = self._matmul_max_tiles
        budget = resolve_matmul_tile_budget(
            self._hardware, self._intended_block_dim, merged
        )
        return None if budget is None else {"max_tiles": budget}

    def _ascendc_mm2(self, op, wire, a, b, c, **kw):
        reg_kw = dict(kw)
        extra_params = dict(reg_kw.pop("extra_params", None) or {})
        budget_attrs = self._matmul_budget_attrs(wire, extra_params)
        if budget_attrs is not None:
            extra_params.update(budget_attrs)
        td = self._ascendc_tiling(
            wire,
            [a, b],
            [c],
            attrs=budget_attrs,
            input_shape_overrides=reg_kw.get("input_shape_overrides"),
        )
        assert a.is_contiguous() and b.is_contiguous() and c.is_contiguous()
        if extra_params:
            reg_kw["extra_params"] = extra_params
        return self._register_op(
            op, [[a, b], [c]], wire_op_name=reg_kw.pop("op_name", wire),
            tiling=reg_kw.pop("tiling", None), tiling_fields={"TILE_ROWS": int(td.TM)},
            **reg_kw)

    def make_ascendc_matmul(self, a, b, c, **kw):
        """AscendC bf16 matmul (a [M,K], b [K,N], c [M,N] bf16)."""
        return self._ascendc_mm2("ascendc_matmulA5", "matmulA5", a, b, c, **kw)

    def make_ascendc_matmul_lmhead(self, a, b, c, **kw):
        """AscendC lm_head matmul (b stored [N,K] column-major)."""
        return self._ascendc_mm2("ascendc_matmul_lmheadA5",
                                 "matmul_lmheadA5", a, b, c, **kw)

    def make_ascendc_matmul_f32_bf16(self, a, b, c, **kw):
        """AscendC bf16 x bf16 -> f32 matmul (b [N,K] column-major)."""
        return self._ascendc_mm2("ascendc_matmulA5_f32_bf16",
                                 "matmulA5_f32_bf16", a, b, c, **kw)

    def make_ascendc_matmul_mxfp8_colmajor(self, a, b, scale_a, scale_b, c,
                                           **kw):
        """AscendC MX-FP8 transB matmul (b [N,K] column-major, c bf16)."""
        reg_kw = dict(kw)
        extra_params = dict(reg_kw.pop("extra_params", None) or {})
        budget_attrs = self._matmul_budget_attrs("matmulA5_fp8_transB", extra_params)
        if budget_attrs is not None:
            extra_params.update(budget_attrs)
        td = self._ascendc_tiling(
            "matmulA5_fp8_transB", [a, b, scale_a, scale_b], [c],
            attrs=budget_attrs,
            input_shape_overrides=reg_kw.get("input_shape_overrides"))
        assert all(t.is_contiguous() for t in (a, b, scale_a, scale_b, c))
        if extra_params:
            reg_kw["extra_params"] = extra_params
        return self._register_op(
            "ascendc_matmulA5_fp8_transB", [[a, b, scale_a, scale_b], [c]],
            wire_op_name=reg_kw.pop("op_name", "matmulA5_fp8_transB"),
            tiling=reg_kw.pop("tiling", None),
            tiling_fields={"TILE_ROWS": int(td.TM)}, **reg_kw)

    def make_ascendc_matmul_transpose(self, a, b, y, layer_id=0,
                                      op_name="ascendc_matmul_transpose",
                                      tiling=None, tiling_options=None,
                                      configs=None):
        """AscendC strided-batched matmul (a [M,B,K], b [B,K,N], y [M,B,N])."""
        del layer_id
        td = self._ascendc_tiling("matmul_transpose", [a, b], [y])
        assert a.is_contiguous() and b.is_contiguous() and y.is_contiguous()
        return self._register_op(
            "ascendc_matmul_transpose", [[a, b], [y]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(td.M)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_grouped_matmul_down(self, x, w, group_list, scale_a,
                                         scale_b, active_experts,
                                         expert_depend, y, expert,
                                         expert_tile_count=32, **kw):
        """AscendC W4A8 grouped matmul (down proj; Mix kernel)."""
        ios = ([x, w, group_list, scale_a, scale_b, active_experts,
                expert_depend], [y, expert])
        assert all(t.is_contiguous() for t in (
            x, w, group_list, scale_a, scale_b, active_experts,
            expert_depend, y, expert))
        attrs = {"expert_tile_count": int(expert_tile_count)}
        td = self._ascendc_tiling("tiled_grouped_matmul_down_w4a8",
                                  ios[0], ios[1], attrs=attrs,
                                  input_shape_overrides=kw.get("input_shape_overrides"))
        return self._register_op(
            "ascendc_grouped_matmul_down", [list(ios[0]), list(ios[1])],
            wire_op_name="tiled_grouped_matmul_down_w4a8",
            tiling=kw.pop("tiling", None),
            tiling_fields={"TILE_ROWS": int(td.M)},
            extra_params=attrs, **kw)

    def make_ascendc_grouped_matmul_down_n_tiles(self, x, w, group_list, scale_a,
                                                 scale_b, active_experts,
                                                 expert_depend, y, expert,
                                                 dispatch_workers, block_n=256,
                                                 num_partitions=1, **kw):
        """AscendC W4A8 grouped matmul down projection over active experts x N tiles."""
        ios = ([x, w, group_list, scale_a, scale_b, active_experts,
                expert_depend], [y, expert])
        for name, tensor in zip(
            ("x", "w", "group_list", "scale_a", "scale_b", "active_experts",
             "expert_depend", "y", "expert"),
            (*ios[0], *ios[1]),
        ):
            if not tensor.is_contiguous():
                raise ValueError(f"grouped_matmul_down_n_tiles {name} must be contiguous")
        dispatch_workers = int(dispatch_workers)
        block_n = int(block_n)
        num_partitions = int(num_partitions)
        if not 1 <= dispatch_workers <= 65535:
            raise ValueError(f"dispatch_workers must be in [1, 65535], got {dispatch_workers}")
        if block_n <= 0 or (block_n % 16) != 0 or block_n > 65535:
            raise ValueError(f"block_n must be a positive multiple of 16 in [16, 65535], got {block_n}")
        if num_partitions <= 0 or num_partitions > dispatch_workers or (dispatch_workers % num_partitions) != 0:
            raise ValueError(f"num_partitions ({num_partitions}) must cleanly divide dispatch_workers ({dispatch_workers})")
        if x.ndim != 2 or x.dtype != torch.float8_e4m3fn:
            raise ValueError(f"grouped_matmul_down_n_tiles x must be 2D float8_e4m3fn, got {tuple(x.shape)} {x.dtype}")
        if w.ndim != 5 or w.dtype != torch.uint8 or tuple(int(d) for d in w.shape[3:]) != (16, 32):
            raise ValueError(f"grouped_matmul_down_n_tiles w must be 5D uint8 [E, K', N', 16, 32], got {tuple(w.shape)} {w.dtype}")
        if group_list.ndim != 1 or group_list.dtype != torch.int64:
            raise ValueError(f"grouped_matmul_down_n_tiles group_list must be 1D int64, got {tuple(group_list.shape)} {group_list.dtype}")
        scale_dtypes = (torch.uint8, getattr(torch, "float8_e8m0fnu", torch.uint8))
        if scale_a.dtype not in scale_dtypes or scale_b.dtype not in scale_dtypes:
            raise ValueError("grouped_matmul_down_n_tiles scale_a and scale_b must be uint8/e8m0")
        if active_experts.ndim != 1 or active_experts.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"grouped_matmul_down_n_tiles active_experts must be 1D int32/int64, got {tuple(active_experts.shape)} {active_experts.dtype}")
        if expert_depend.ndim != 1 or expert_depend.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"grouped_matmul_down_n_tiles expert_depend must be 1D int32/int64, got {tuple(expert_depend.shape)} {expert_depend.dtype}")
        if y.ndim != 2 or y.dtype != torch.bfloat16:
            raise ValueError(f"grouped_matmul_down_n_tiles y must be 2D bfloat16, got {tuple(y.shape)} {y.dtype}")
        if expert.ndim != 1 or expert.dtype != torch.int64:
            raise ValueError(f"grouped_matmul_down_n_tiles expert must be 1D int64, got {tuple(expert.shape)} {expert.dtype}")
        k = int(x.shape[1])
        weight_k = int(w.shape[1]) * int(w.shape[4])
        n = int(w.shape[2]) * int(w.shape[3])
        if (k % 32) != 0 or (weight_k != k and weight_k * 2 != k) or int(y.shape[0]) != int(x.shape[0]) or int(y.shape[1]) != n:
            raise ValueError(
                f"grouped_matmul_down_n_tiles shape mismatch: x={tuple(x.shape)} w={tuple(w.shape)} y={tuple(y.shape)}"
            )
        attrs = {
            "work_domain": "expert_n_tiles",
            "dispatch_workers": dispatch_workers,
            "block_n": block_n,
            "num_partitions": num_partitions,
        }
        td = self._ascendc_tiling("tiled_grouped_matmul_down_w4a8_n_tiles",
                                  ios[0], ios[1], attrs=attrs,
                                  input_shape_overrides=kw.get("input_shape_overrides"))
        return self._register_op(
            "ascendc_grouped_matmul_down_n_tiles", [list(ios[0]), list(ios[1])],
            wire_op_name="tiled_grouped_matmul_down_w4a8_n_tiles",
            tiling=kw.pop("tiling", None),
            tiling_fields={"TILE_ROWS": int(td.M)},
            extra_params=attrs, **kw)

    def make_ascendc_grouped_matmul_gateup_swiglu_quant(
        self, x, w, group_list, scale_a, scale_b, active_experts,
        expert_depend, gate_up, y, y_scale, y_origin, expert,
        expert_tile_count=32, **kw,
    ):
        """AscendC fused W4A8 grouped gate/up matmul + SwiGLU + MX quant."""
        ios = ([x, w, group_list, scale_a, scale_b, active_experts,
                expert_depend], [gate_up, y, y_scale, y_origin, expert])
        assert all(t.is_contiguous() for t in (
            x, w, group_list, scale_a, scale_b, active_experts,
            expert_depend, gate_up, y, y_scale, y_origin, expert))
        attrs = {"expert_tile_count": int(expert_tile_count)}
        td = self._ascendc_tiling("tiled_grouped_matmul_gateup_swiglu_w4a8",
                                  ios[0], ios[1], attrs=attrs,
                                  input_shape_overrides=kw.get("input_shape_overrides"))
        return self._register_op(
            "ascendc_grouped_matmul_gateup_swiglu", [list(ios[0]),
                                                     list(ios[1])],
            wire_op_name="tiled_grouped_matmul_gateup_swiglu_w4a8",
            tiling=kw.pop("tiling", None),
            tiling_fields={"TILE_ROWS": int(td.M)},
            extra_params=attrs, **kw)

    def make_ascendc_grouped_matmul_gateup_swiglu_quant_n_tiles(
        self, x, w, group_list, scale_a, scale_b, active_experts,
        expert_depend, gate_up, y, y_scale, y_origin, expert,
        dispatch_workers, block_n=256, num_partitions=1, **kw,
    ):
        """AscendC fused W4A8 grouped gate/up + SwiGLU + MX quant over active experts x paired N tiles."""
        ios = ([x, w, group_list, scale_a, scale_b, active_experts,
                expert_depend], [gate_up, y, y_scale, y_origin, expert])
        for name, tensor in zip(
            ("x", "w", "group_list", "scale_a", "scale_b", "active_experts",
             "expert_depend", "gate_up", "y", "y_scale", "y_origin", "expert"),
            (*ios[0], *ios[1]),
        ):
            if not tensor.is_contiguous():
                raise ValueError(f"grouped_matmul_gateup_swiglu_n_tiles {name} must be contiguous")
        dispatch_workers = int(dispatch_workers)
        block_n = int(block_n)
        num_partitions = int(num_partitions)
        if not 1 <= dispatch_workers <= 65535:
            raise ValueError(f"dispatch_workers must be in [1, 65535], got {dispatch_workers}")
        if not (block_n == 128 or (256 <= block_n <= 8192 and (block_n % 256) == 0)):
            raise ValueError(f"block_n must be 128 or a positive multiple of 256 in [256, 8192], got {block_n}")
        if num_partitions <= 0 or num_partitions > dispatch_workers or (dispatch_workers % num_partitions) != 0:
            raise ValueError(f"num_partitions ({num_partitions}) must cleanly divide dispatch_workers ({dispatch_workers})")
        if x.ndim != 2 or x.dtype != torch.float8_e4m3fn:
            raise ValueError(f"grouped_matmul_gateup_swiglu_n_tiles x must be 2D float8_e4m3fn, got {tuple(x.shape)} {x.dtype}")
        if w.ndim != 5 or w.dtype != torch.uint8 or tuple(int(d) for d in w.shape[3:]) != (16, 32):
            raise ValueError(f"grouped_matmul_gateup_swiglu_n_tiles w must be 5D uint8 [E, K', N', 16, 32], got {tuple(w.shape)} {w.dtype}")
        if group_list.ndim != 1 or group_list.dtype != torch.int64:
            raise ValueError(f"grouped_matmul_gateup_swiglu_n_tiles group_list must be 1D int64, got {tuple(group_list.shape)} {group_list.dtype}")
        scale_dtypes = (torch.uint8, getattr(torch, "float8_e8m0fnu", torch.uint8))
        if scale_a.dtype not in scale_dtypes or scale_b.dtype not in scale_dtypes:
            raise ValueError("grouped_matmul_gateup_swiglu_n_tiles scale_a and scale_b must be uint8/e8m0")
        if active_experts.ndim != 1 or active_experts.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"grouped_matmul_gateup_swiglu_n_tiles active_experts must be 1D int32/int64, got {tuple(active_experts.shape)} {active_experts.dtype}")
        if expert_depend.ndim != 1 or expert_depend.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"grouped_matmul_gateup_swiglu_n_tiles expert_depend must be 1D int32/int64, got {tuple(expert_depend.shape)} {expert_depend.dtype}")
        if gate_up.ndim != 2 or gate_up.dtype != torch.bfloat16:
            raise ValueError(f"grouped_matmul_gateup_swiglu_n_tiles gate_up must be 2D bfloat16, got {tuple(gate_up.shape)} {gate_up.dtype}")
        if y.ndim != 2 or y.dtype != torch.float8_e4m3fn:
            raise ValueError(f"grouped_matmul_gateup_swiglu_n_tiles y must be 2D float8_e4m3fn, got {tuple(y.shape)} {y.dtype}")
        if y_scale.dtype not in scale_dtypes:
            raise ValueError("grouped_matmul_gateup_swiglu_n_tiles y_scale must be uint8/e8m0")
        if y_origin.ndim != 2 or y_origin.dtype != torch.bfloat16:
            raise ValueError(f"grouped_matmul_gateup_swiglu_n_tiles y_origin must be 2D bfloat16, got {tuple(y_origin.shape)} {y_origin.dtype}")
        if expert.ndim != 1 or expert.dtype != torch.int64:
            raise ValueError(f"grouped_matmul_gateup_swiglu_n_tiles expert must be 1D int64, got {tuple(expert.shape)} {expert.dtype}")
        k = int(x.shape[1])
        weight_k = int(w.shape[1]) * int(w.shape[4])
        gateup_n = int(w.shape[2]) * int(w.shape[3])
        out_n = gateup_n // 2
        req_align = 128 if block_n == 128 else 256
        if (
            (k % 32) != 0
            or (weight_k != k and weight_k * 2 != k)
            or (gateup_n % 2) != 0
            or (out_n % req_align) != 0
            or tuple(int(d) for d in gate_up.shape) != (int(x.shape[0]), gateup_n)
            or tuple(int(d) for d in y.shape) != (int(x.shape[0]), out_n)
            or tuple(int(d) for d in y_origin.shape) != (int(x.shape[0]), out_n)
        ):
            raise ValueError(
                f"grouped_matmul_gateup_swiglu_n_tiles shape mismatch: x={tuple(x.shape)} w={tuple(w.shape)} "
                f"gate_up={tuple(gate_up.shape)} y={tuple(y.shape)} y_origin={tuple(y_origin.shape)}"
            )
        attrs = {
            "work_domain": "expert_n_tiles",
            "dispatch_workers": dispatch_workers,
            "block_n": block_n,
            "num_partitions": num_partitions,
        }
        td = self._ascendc_tiling("tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles",
                                  ios[0], ios[1], attrs=attrs,
                                  input_shape_overrides=kw.get("input_shape_overrides"))
        return self._register_op(
            "ascendc_grouped_matmul_gateup_swiglu_n_tiles", [list(ios[0]),
                                                             list(ios[1])],
            wire_op_name="tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles",
            tiling=kw.pop("tiling", None),
            tiling_fields={"TILE_ROWS": int(td.M)},
            extra_params=attrs, **kw)

    def make_ascendc_matmul_rope(self, x, w, sin, cos, y, workspace,
                                 layer_id=0, op_name="ascendc_matmul_rope",
                                 tiling=None, tiling_options=None,
                                 configs=None):
        """AscendC fused matmul + RoPE (Mix kernel; workspace is the op's
        scratch slot after the output in ios)."""
        del layer_id
        td = self._ascendc_tiling("matmul_rope", [x, w, sin, cos],
                                  [y, workspace])
        assert all(t.is_contiguous() for t in (x, w, sin, cos, y, workspace))
        return self._register_op(
            "ascendc_matmul_rope", [[x, w, sin, cos], [y, workspace]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(td.bs)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_kv_quant_sparse_flash_attention(
        self, query, key, value, sparse_indices, block_table, seq_q, seq_k,
        out, workspace, layer_id=0, op_name="ascendc_kv_quant_sparse_"
        "flash_attention", tiling=None, tiling_options=None, configs=None,
        **attrs,
    ):
        """AscendC MLA-absorb sparse FA decode (Mix kernel). Keyword attrs
        pass through to the vendor tiling (layout_query, layout_kv,
        scale_value, ...)."""
        del layer_id
        td = self._ascendc_tiling(
            "kv_quant_sparse_flash_attention",
            [query, key, value, sparse_indices, block_table, seq_q, seq_k],
            [out, workspace], attrs=attrs or None)
        assert all(t.is_contiguous() for t in (query, key, value, sparse_indices, block_table, seq_q, seq_k, out, workspace))
        return self._register_op(
            "ascendc_kv_quant_sparse_flash_attention",
            [[query, key, value, sparse_indices, block_table, seq_q, seq_k],
             [out, workspace]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(td.mkBatchSize)},
            tiling_options=tiling_options, configs=configs,
            extra_params=dict(attrs) or None)

    def make_ascendc_quant_lightning_indexer(
        self, query, key, weights, q_dequant_scale, k_dequant_scale, seq_q,
        seq_k, block_table, sparse_indices, workspace, layer_id=0,
        op_name="ascendc_quant_lightning_indexer", tiling=None,
        tiling_options=None, configs=None, **attrs,
    ):
        """AscendC DSA lightning indexer (Mix kernel). The 32KB embedded
        seq-length arrays pack as zeros; the ios seq tensors are what the
        device reads. Keyword attrs pass through to the vendor tiling."""
        del layer_id
        td = self._ascendc_tiling(
            "quant_lightning_indexer",
            [query, key, weights, q_dequant_scale, k_dequant_scale, seq_q,
             seq_k, block_table], [sparse_indices],
            attrs=attrs or None)
        assert all(t.is_contiguous() for t in (query, key, weights, q_dequant_scale, k_dequant_scale, seq_q, seq_k, block_table, sparse_indices, workspace))
        return self._register_op(
            "ascendc_quant_lightning_indexer",
            [[query, key, weights, q_dequant_scale, k_dequant_scale, seq_q,
              seq_k, block_table], [sparse_indices, workspace]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(td.bSize)},
            tiling_options=tiling_options, configs=configs,
            extra_params=dict(attrs) or None)

    def make_matmul(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        op_name: Optional[str] = None,
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,   # compiled inner row block assertion
        BLOCK_SIZE_N: Optional[int] = None,   # compiled inner column block assertion
        BLOCK_SIZE_K: Optional[int] = None,   # compiled reduction step assertion
        TILE_M: Optional[int] = None,         # runtime outer row extent
        TILE_N: Optional[int] = None,         # runtime outer column extent
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        del layer_id
        assert a.ndim == 2 and b.ndim == 2 and output.ndim == 2
        assert a.shape[1] == b.shape[0]
        assert output.shape[0] == a.shape[0] and output.shape[1] == b.shape[1]
        wire_op_name = self._default_matmul_wire_name(op_name)
        return self._register_op(
            "matmulA5" if wire_op_name == "matmulA5" else "Matmul",
            [[a, b], [output]],
            wire_op_name=wire_op_name,
            tiling=tiling,
            tiling_fields={"BLOCK_SIZE_M": BLOCK_SIZE_M,
                        "BLOCK_SIZE_N": BLOCK_SIZE_N,
                        "BLOCK_SIZE_K": BLOCK_SIZE_K,
                        "TILE_M": TILE_M, "TILE_N": TILE_N},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_matmul_transpose(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "matmul_transpose",
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,   # compiled inner row block assertion
        BLOCK_SIZE_N: Optional[int] = None,   # compiled inner column block assertion
        BLOCK_SIZE_K: Optional[int] = None,   # compiled reduction step assertion
        TILE_M: Optional[int] = None,         # runtime outer row extent
        TILE_N: Optional[int] = None,         # runtime outer column extent
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register a batched matmul whose batch axis is interleaved.

        ``a`` is [M, BATCH, K] and ``output`` is [M, BATCH, N], the layout the
        Ascend C kernel reaches through strides so no data is transposed. In
        the GLM value projection M is the token count, BATCH the head count,
        K the latent width and N the value head dim.
        """
        del layer_id
        assert a.ndim == b.ndim == output.ndim == 3
        m, batch, k = a.shape
        n = b.shape[2]
        assert b.shape == (batch, k, n), (
            f"A is [M={m}, BATCH={batch}, K={k}] so B must be "
            f"[{batch}, {k}, N], got {tuple(b.shape)}")
        assert output.shape == (m, batch, n), (
            f"output must be [M={m}, BATCH={batch}, N={n}], "
            f"got {tuple(output.shape)}")
        assert a.dtype == b.dtype == output.dtype == torch.bfloat16
        assert a.is_contiguous() and b.is_contiguous() and output.is_contiguous()
        return self._register_op(
            "matmul_transpose",
            [[a, b], [output]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"BLOCK_SIZE_M": BLOCK_SIZE_M,
                           "BLOCK_SIZE_N": BLOCK_SIZE_N,
                           "BLOCK_SIZE_K": BLOCK_SIZE_K,
                           "TILE_M": TILE_M, "TILE_N": TILE_N},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_matmul_f32_bf16(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,
        BLOCK_SIZE_N: Optional[int] = None,
        BLOCK_SIZE_K: Optional[int] = None,
        TILE_M: Optional[int] = None,
        TILE_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register BF16 A[M,K] @ BF16 B[N,K].T -> FP32 C[M,N]."""
        del layer_id
        assert a.ndim == b.ndim == output.ndim == 2
        assert a.dtype == b.dtype == torch.bfloat16
        assert output.dtype == torch.float32
        assert a.shape[1] == b.shape[1]
        assert output.shape == (a.shape[0], b.shape[0])
        assert a.is_contiguous() and b.is_contiguous() and output.is_contiguous()
        _assert_same_npu("matmul_f32_bf16", (a, b, output))
        return self._register_op(
            "matmul_f32_bf16",
            [[a, b], [output]],
            wire_op_name="matmul_f32_bf16",
            tiling=tiling,
            tiling_fields={
                "BLOCK_SIZE_M": BLOCK_SIZE_M,
                "BLOCK_SIZE_N": BLOCK_SIZE_N,
                "BLOCK_SIZE_K": BLOCK_SIZE_K,
                "TILE_M": TILE_M,
                "TILE_N": TILE_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_matmul_mxfp8(
        self,
        a: torch.Tensor,
        weight: torch.Tensor,
        a_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,
        BLOCK_SIZE_N: Optional[int] = None,
        BLOCK_SIZE_K: Optional[int] = None,
        TILE_M: Optional[int] = None,
        TILE_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register A[M,K] times Cube-NZ B[N/32,K/16,16,32] -> FP32."""
        del layer_id
        _assert_same_npu(
            "matmul_mxfp8", (a, weight, a_scale, weight_scale, output))
        return self._register_op(
            "matmul_mxfp8",
            [[a, weight, a_scale, weight_scale], [output]],
            tiling=tiling,
            tiling_fields={
                "BLOCK_SIZE_M": BLOCK_SIZE_M,
                "BLOCK_SIZE_N": BLOCK_SIZE_N,
                "BLOCK_SIZE_K": BLOCK_SIZE_K,
                "TILE_M": TILE_M,
                "TILE_N": TILE_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_matmul_mxfp8_colmajor(
        self,
        a: torch.Tensor,
        weight: torch.Tensor,
        a_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,
        BLOCK_SIZE_N: Optional[int] = None,
        BLOCK_SIZE_K: Optional[int] = None,
        TILE_M: Optional[int] = None,
        TILE_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register A[M,K] times model-side contiguous weight [N,K].T."""
        del layer_id
        _assert_same_npu(
            "matmul_mxfp8_colmajor",
            (a, weight, a_scale, weight_scale, output),
        )
        return self._register_op(
            "matmul_mxfp8_colmajor",
            [[a, weight, a_scale, weight_scale], [output]],
            tiling=tiling,
            tiling_fields={
                "BLOCK_SIZE_M": BLOCK_SIZE_M,
                "BLOCK_SIZE_N": BLOCK_SIZE_N,
                "BLOCK_SIZE_K": BLOCK_SIZE_K,
                "TILE_M": TILE_M,
                "TILE_N": TILE_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_matmul_colmajor(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,   # compiled inner row block assertion
        BLOCK_SIZE_N: Optional[int] = None,   # compiled inner column block assertion
        BLOCK_SIZE_K: Optional[int] = None,   # compiled reduction step assertion
        TILE_M: Optional[int] = None,         # runtime outer row extent
        TILE_N: Optional[int] = None,         # runtime outer column extent
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        del layer_id
        assert input.ndim == 2 and weight.ndim == 2 and output.ndim == 2
        M, K = input.shape
        N, wK = weight.shape
        assert K == wK and output.shape == (M, N)
        return self._register_op(
            "matmul_colmajor",
            [[input, weight], [output]],
            wire_op_name=self._default_matmul_wire_name(),
            tiling=tiling,
            tiling_fields={"BLOCK_SIZE_M": BLOCK_SIZE_M,
                        "BLOCK_SIZE_N": BLOCK_SIZE_N,
                        "BLOCK_SIZE_K": BLOCK_SIZE_K,
                        "TILE_M": TILE_M, "TILE_N": TILE_N},
            tiling_options=tiling_options,
            configs=configs,
        )

    # Keep the old Python convenience method as a source-compatible alias;
    # the registered/operator name and generated compute are matmul_colmajor.
    def make_linear(self, *args, **kwargs) -> int:
        return self.make_matmul_colmajor(*args, **kwargs)

    def _make_fc(
        self,
        op_type: str,
        input: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,   # compiled inner row block assertion
        BLOCK_SIZE_N: Optional[int] = None,   # compiled inner column block assertion
        BLOCK_SIZE_K: Optional[int] = None,   # compiled reduction step assertion
        TILE_M: Optional[int] = None,         # runtime outer row extent
        TILE_N: Optional[int] = None,         # runtime outer column extent
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        del layer_id
        assert input.ndim == 2 and weight.ndim == 2 and output.ndim == 2
        M, K = input.shape
        N, wK = weight.shape
        assert K == wK and output.shape == (M, N)
        return self._register_op(
            op_type,
            [[input, weight], [output]],
            wire_op_name=self._default_matmul_wire_name(),
            tiling=tiling,
            tiling_fields={"BLOCK_SIZE_M": BLOCK_SIZE_M,
                        "BLOCK_SIZE_N": BLOCK_SIZE_N,
                        "BLOCK_SIZE_K": BLOCK_SIZE_K,
                        "TILE_M": TILE_M, "TILE_N": TILE_N},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_fc1(self, input, weight, output, layer_id: int = 0, **tiling_kw) -> int:
        return self._make_fc("mlp_fc1", input, weight, output, layer_id, **tiling_kw)

    def make_fc2(self, input, weight, output, layer_id: int = 0, **tiling_kw) -> int:
        return self._make_fc("mlp_fc2", input, weight, output, layer_id, **tiling_kw)

    def make_qkv_proj(self, input, weight, output, layer_id: int = 0, **tiling_kw) -> int:
        return self._make_fc("qkv_proj", input, weight, output, layer_id, **tiling_kw)

    def make_o_proj(self, input, weight, output, layer_id: int = 0, **tiling_kw) -> int:
        return self._make_fc("o_proj", input, weight, output, layer_id, **tiling_kw)

    def make_silu_mul_up(
        self,
        fc1_out,
        act_out,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        del layer_id
        assert fc1_out.ndim == 2 and act_out.ndim == 2
        M, N = fc1_out.shape
        assert act_out.shape[0] == M and act_out.shape[1] * 2 == N
        return self._register_op(
            "silu_mul_up",
            [[fc1_out], [act_out]],
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_add_rms_norm(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        gamma: torch.Tensor,
        y: torch.Tensor,
        x: torch.Tensor,
        rstd: torch.Tensor,
        rms_eps: float = 1e-6,
        layer_id: int = 0,
        op_name: str = "add_rms_norm",
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_N: Optional[int] = None,  # fixed compiled column block assertion
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Fused add + rms_norm matching Ascend `StaticOpResult<3>`.

        Outputs (must match Ascend `ops::add_rms_norm` port names/shapes):
          [0] `y`    — rms_norm(x1+x2), same shape as x1  `[M, H]`
          [1] `x`    — add result x1+x2, same shape as x1 `[M, H]`
          [2] `rstd` — `[M, 1]` (not `[M]`)
        """
        del layer_id
        assert x1.shape == x2.shape == y.shape == x.shape
        assert gamma.ndim == 1 and gamma.shape[0] == x1.shape[-1]
        assert rstd.ndim == 2 and rstd.shape[0] == x1.shape[0] and rstd.shape[1] == 1
        return self._register_op(
            "add_rms_norm",
            [[x1, x2, gamma], [y, x, rstd]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS, "BLOCK_N": BLOCK_N},
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"rms_eps": rms_eps},
        )

    def make_rms_norm_rope_scatter(
        self,
        x: torch.Tensor,
        gamma: torch.Tensor,
        sin: torch.Tensor,
        cos: torch.Tensor,
        kv_cache: torch.Tensor,
        cache_index: torch.Tensor,
        kv_cache_update: torch.Tensor,
        rms_eps: float = 1e-6,
        layer_id: int = 0,
        op_name: str = "rms_norm_rope_scatter",
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Fused MLA rms_norm + rope scattered into a paged kv cache.

        ``x`` is ``[rows, kv_head + rope_head]`` fp32: the leading ``kv_head``
        columns normalize and quantize to E4M3, the trailing ``rope_head``
        columns rotate to bf16. Both halves land in the cache row that
        ``cache_index`` names, whose byte layout is ``[kv | kr | scales]``.

        The cache is updated in place, so ``kv_cache`` and ``kv_cache_update``
        must describe the same byte span and row pitch (views are allowed).
        Cache storage may be byte, FP8 E4M3, BF16 or FP32, with any leading
        slot dimensions; the last dimension is the packed row. Its regions
        always contain FP8 KV, BF16 RoPE and FP32 scales, independent of the
        storage descriptor. This op writes only the rows it scatters to.
        """
        del layer_id
        # codegen interpolates rms_eps into the generated source as a literal,
        # where a non-finite value becomes a bare nan or inf name that fails to
        # resolve; a negative one makes the norm take the square root of a
        # negative sum whenever a row is all zeros.
        assert math.isfinite(rms_eps) and rms_eps >= 0.0, (
            f"rms_eps must be finite and non-negative, got {rms_eps}")
        assert x.ndim == 2 and x.dtype == torch.float32
        assert gamma.ndim == 1 and gamma.dtype == torch.bfloat16
        rows, width = int(x.shape[0]), int(x.shape[-1])
        kv_head = int(gamma.shape[0])
        rope_head = width - kv_head
        assert rope_head > 0 and rope_head % 2 == 0, (
            f"rope width must be positive and even, got {rope_head}")
        assert sin.shape == cos.shape == (rows, rope_head)
        assert sin.dtype == cos.dtype == torch.bfloat16
        assert cache_index.shape == (rows,) and cache_index.dtype == torch.int64
        assert (
            kv_cache_update.data_ptr() == kv_cache.data_ptr()
        ), "the kv cache is updated in place; pass aliases of the same byte span"
        assert (
            kv_cache_update.numel() * kv_cache_update.element_size()
            == kv_cache.numel() * kv_cache.element_size()
        ), "cache aliases must cover the same byte span"
        assert (
            kv_cache.ndim >= 2
            and kv_cache_update.ndim >= 2
            and kv_cache.shape[-1] * kv_cache.element_size()
            == kv_cache_update.shape[-1] * kv_cache_update.element_size()
        ), "cache aliases must have the same byte row pitch"
        cache_dtypes = (
            torch.uint8,
            torch.int8,
            torch.float8_e4m3fn,
            torch.bfloat16,
            torch.float32,
        )
        assert kv_cache.dtype in cache_dtypes and kv_cache_update.dtype in cache_dtypes
        # The cache row layout is the tiling contract's business; it owns the
        # pitch capacity and alignment rules that produce D_TILE.
        assert kv_cache_update.ndim >= 2
        # The kernel takes each operand's pointer from the io table and walks
        # it as a dense row-major buffer, so a strided view would be read at
        # the wrong addresses and a tensor on another device at a host one.
        operands = (x, gamma, sin, cos, kv_cache, cache_index, kv_cache_update)
        assert all(t.is_contiguous() for t in operands), (
            "every rms_norm_rope_scatter operand must be contiguous")
        _assert_same_npu("rms_norm_rope_scatter", operands)
        assert rows > 0
        return self._register_op(
            "rms_norm_rope_scatter",
            [[x, gamma, sin, cos, kv_cache, cache_index], [kv_cache_update]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS},
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"rms_eps": rms_eps},
        )

    def make_scatter_update_scalar(
        self,
        data: torch.Tensor,
        updates: torch.Tensor,
        y: torch.Tensor,
        index: int,
        layer_id: int = 0,
        op_name: str = "scatter_update_scalar",
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register a row replacement selected by one scalar index."""
        del layer_id
        assert data.ndim == updates.ndim == y.ndim == 2
        assert data.shape == y.shape
        assert updates.shape == (1, data.shape[1])
        assert data.shape[0] > 0 and data.shape[1] > 0
        assert data.dtype == updates.dtype == y.dtype
        assert (
            data.dtype in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
                torch.int8,
                torch.uint8,
                torch.int32,
                torch.int64,
            )
            or "float8_e4m3" in str(data.dtype)
            or "float8_e8m0" in str(data.dtype)
        ), f"unsupported scatter_update_scalar dtype: {data.dtype}"
        assert data.device == updates.device == y.device
        assert data.is_contiguous() and updates.is_contiguous() and y.is_contiguous()

        index = int(index)
        rows = int(data.shape[0])
        if not -rows <= index < rows:
            raise ValueError(
                f"scatter_update_scalar index {index} is out of range for "
                f"{rows} rows; expected [-{rows}, {rows - 1}]"
            )
        return self._register_op(
            "scatter_update_scalar",
            [[data, updates], [y]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS, "BLOCK_N": BLOCK_N},
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"index": index},
        )

    def make_rms_norm_dynamic_mxfp8(
        self,
        x: torch.Tensor,
        gamma: torch.Tensor,
        y: torch.Tensor,
        y_scale: torch.Tensor,
        *,
        epsilon: float = 1e-5,
        layer_id: int = 0,
        op_name: str = "rms_norm_dynamic_mxfp8",
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register FP32 RMSNorm followed by per-block MXFP8 quantization.

        ``x`` is ``[M, N]`` FP32 and ``gamma`` is ``[N]`` BF16. ``y`` is
        ``[M, N]`` FP8 E4M3, while ``y_scale`` stores flat E8M0 bytes as
        uint8 with shape ``[M, ceil(N / 32)]``.
        The tiling policy defaults compatible 2048-wide inputs to BLOCK_M=1,
        BLOCK_N=2048. Caller configs and explicit constraints take precedence.
        Codegen enables row caching only when the selected block supports it;
        no separate caching option or row-scheduling override is required.
        """
        del layer_id
        assert x.ndim == 2
        m, n = (int(extent) for extent in x.shape)
        assert m > 0 and n > 0
        assert x.dtype == torch.float32
        assert gamma.shape == (n,) and gamma.dtype == torch.bfloat16
        assert y.shape == x.shape and y.dtype == torch.float8_e4m3fn
        assert y_scale.shape == (m, (n + 31) // 32)
        assert y_scale.dtype == torch.uint8
        assert x.device == gamma.device == y.device == y_scale.device
        assert all(
            tensor.is_contiguous() for tensor in (x, gamma, y, y_scale)
        ), "rms_norm_dynamic_mxfp8 requires contiguous tensors"
        if not math.isfinite(epsilon) or epsilon < 0.0:
            raise ValueError(
                f"epsilon must be finite and non-negative, got {epsilon!r}"
            )
        if BLOCK_N is not None and BLOCK_N % 32 != 0:
            raise ValueError(
                "BLOCK_N must be a multiple of the 32-element MX block, "
                f"got BLOCK_N={BLOCK_N}"
            )
        return self._register_op(
            "rms_norm_dynamic_mxfp8",
            [[x, gamma], [y, y_scale]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"epsilon": float(epsilon)},
        )

    def make_grouped_matmul_w4a8_swiglu_quant(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        group_list: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        active_experts: torch.Tensor,
        expert_depend: torch.Tensor,
        gate_up: torch.Tensor,
        y: torch.Tensor,
        y_scale: torch.Tensor,
        y_origin: torch.Tensor,
        expert: torch.Tensor,
        *,
        weight_layout: str = "k32",
        expert_tile_count: Optional[int] = None,
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register MX W4A8 SwiGLU quantization with the AscendC tensor ports.

        ``x`` is E4M3 ``[M,K]`` or a contiguous 3D tensor flattened into
        rows. ``w`` is raw Weight4BitnZ bytes
        ``[G,K/32,N/16,16,16]`` or ``[G,K/64,N/16,16,32]``, with even K
        in the low nibble. ``weight_layout="k32"`` (default) reads physical
        16-byte NZ rows, including AscendC's K/64-shaped descriptor over
        K/32 bytes. ``weight_layout="k64"`` selects the original decoder for
        genuine physical K64 fractals. A reshape does not convert
        physical byte order. K and
        the complete matmul width N must be divisible by 32. Input E8M0 scales
        are ``[M,ceil(K/64),2]`` and ``[G,N,ceil(K/64),2]``; flattened
        pairs are also accepted. FP8 and E8M0 tensors may use raw byte views.

        ``gate_up`` is BF16 ``[M,N]``: the first N/2 columns form the SiLU
        gate and the second N/2 columns the up projection. SwiGLU consumes
        these BF16-rounded projections, promoted to FP32 for its arithmetic.
        ``y_origin`` is BF16 ``[M,N/2]`` and stores the SwiGLU result before
        MX32 quantization.
        ``y`` is E4M3 ``[M,N/2]`` and ``y_scale`` is E8M0
        ``[M,ceil((N/2)/64),2]`` (or flattened pairs). Each scale encodes
        the group's maximum BF16 exponent minus 8; zero groups use byte 0
        and nonfinite groups use byte 255. Unused groups in the last pair
        have scale byte 0.

        One general K32 decoder handles all supported dimensions. Tile width
        and scale loading are selected from shape. K32 GLM N512/K6144/G256 uses the
        validated M16/N256/K128 path; other K32 shapes use M16/N64/K128.
        K32 scales load on Cube when K is divisible by64; otherwise Vector
        stages neutral-padded pairs. Physical K64 retains M16/N128/K128 tiles
        with Vector-staged weights and scales. No compiler extension is required.

        INT64 ``group_list[G]`` contains nondecreasing cumulative row ends
        in ``[0,M]``. INT32 ``active_experts[G+1]`` stores the active count
        followed by distinct expert IDs in ``[0,G)``. ``expert_depend`` and
        ``expert`` are INT64 ``[G]`` graph dependency placeholders;
        ``expert_depend`` also accepts the routing INT32 ``[G+1]`` active list.
        The kernel neither reads their values nor writes ``expert``. Rows belonging to
        inactive experts and trailing rows beyond the final row end are untouched.
        All tensors must be contiguous and on the same NPU; outputs must
        not overlap inputs or each other. Tiling validates metadata without
        reading device tensor values or synchronizing. Runtime arguments are
        four uint64 values ``[M,N,K,numGroups]`` with min(M,G,32) expert lanes.
        Lane i owns active-expert ordinals i + k * tilecnt, matching the
        skip-inactive callback and native down matmul.
        """
        _assert_same_npu(
            "grouped_matmul_w4a8_swiglu_quant",
            (x, w, group_list, scale_a, scale_b, active_experts,
             expert_depend, gate_up, y, y_scale, y_origin, expert),
        )
        return self._register_op(
            "grouped_matmul_w4a8_swiglu_quant",
            [[x, w, group_list, scale_a, scale_b, active_experts, expert_depend],
             [gate_up, y, y_scale, y_origin, expert]],
            tiling=tiling,
            tiling_options=tiling_options,
            configs=configs,
            extra_params=(
                {"weight_layout": weight_layout, "expert_tile_count": int(expert_tile_count)}
                if expert_tile_count is not None
                else {"weight_layout": weight_layout}
            ),
        )

    def make_swiglu_group_quant(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        y_scale: torch.Tensor,
        y_origin: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        group_list: Optional[torch.Tensor] = None,
        expert_depend: Optional[torch.Tensor] = None,
        expert: Optional[torch.Tensor] = None,
        clamp_limit: float = 0.0,
        quant_mode: int = 1,
        write_origin: bool = True,
        layer_id: int = 0,
        op_name: str = "swiglu_group_quant",
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_N: Optional[int] = None,  # InnerBlock pin; the spec defaults to 512
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Fused SwiGLU + microscaling group quant matching Ascend
        `ops::swiglu_group_quant` (quant_mode=1).

        Inputs/outputs (must match the Ascend op ports):
          ``x``       — ``[M, 2*N]`` bf16, each row split into ``[gate | up]``
          ``y``       — ``[M, N]``, FP8-E4M3 bytes (any 1-byte dtype)
          ``y_scale`` — FP8-E8M0 scale bits (``torch.float8_e8m0fnu``; any
                        1-byte dtype such as ``uint8`` also works since the
                        kernel writes raw bytes), so a byte ``b`` means the
                        group scale ``2 ** (b - 127)``. Logical layout is
                        ``[M, ceil(N/32)]`` row-major; the Ascend schema
                        spells it ``[M, 4, 2]``. The multi-dim row stride
                        must be exactly ``ceil(N/32)`` elements (a flat
                        buffer must hold exactly ``M * ceil(N/32)`` bytes)
                        because the kernel writes flat with that stride
          ``y_origin``— ``[M, N]`` bf16, the pre-quant SwiGLU result
                        (left untouched when ``write_origin=False``, matching
                        the C++ kernel's ``outputOrigin=false`` instantiation)
          ``weight``  — optional ``[M]`` fp32 per-row (topk) multiplier
                        (dense entry only)
          ``group_list`` — optional int64[G] cumulative expert row
                        boundaries (``[group_list[t-1], group_list[t])``
                        rows for lane ``t``, K-major expanded order).
                        Supplying it selects the GROUPED expert-lane entry
                        the MoE layer uses: one dispatched tile per lane,
                        inputs become ``[x, group_list, expert_depend]``,
                        outputs gain ``expert`` (per-expert ready flags),
                        and ``TILE_ROWS``/``weight`` do not apply.
          ``expert_depend`` — int64[G] producer ready mask (required with
                        ``group_list``). Cross-op ordering is owned by the
                        tile graph, so it never gates the lane compute.
          ``expert``  — int64[G] per-expert completion flags written by
                        the lane (``expert[t] = 1``) for the downstream
                        grouped matmul (AscendC expert-ready handshake;
                        the blockrt model ABI uses int64 here)

        The quantization first rounds the fp32 SwiGLU result (after the
        optional weight) to bf16 -- ``y_origin`` is that value -- and each
        32-element group then quantizes from it: the E8M0 scale byte is the
        group's maximum bf16 exponent field minus 8 (i.e.
        ``floor(log2(amax)) - 8 + 127``), with byte 0 for all-zero/subnormal
        groups and 255 for non-finite groups. The scaled product is rounded
        through bf16 again, saturates at +/-448 (NaN passes through), and
        casts to E4M3.
        """
        del layer_id
        if quant_mode != 1:
            raise NotImplementedError(
                f"swiglu_group_quant blade compute implements quant_mode=1 only, "
                f"got quant_mode={quant_mode}")
        assert x.ndim == 2 and x.shape[1] % 2 == 0
        m, half = int(x.shape[0]), int(x.shape[1]) // 2
        assert x.dtype == torch.bfloat16 and y_origin.dtype == torch.bfloat16
        assert y.shape == (m, half) and y_origin.shape == (m, half)
        # The kernel writes one E8M0 byte per 32-column group with a
        # FIXED flat row stride of ceil(N/32), so the buffer's per-row
        # element count must equal it exactly (a flat buffer must hold
        # exactly m * ceil(N/32)). A looser length bound would let the
        # AscendC pair layout pass when N % 64 is in [1, 32] even though
        # its row stride 2*ceil(N/64) is wider, silently mis-placing every
        # scale row after the first.
        scale_col = (half + 31) // 32
        if y_scale.ndim >= 2:
            assert int(y_scale.shape[0]) == m, (
                f"y_scale must have {m} rows, got {tuple(y_scale.shape)}")
            per_row = 1
            for dim in tuple(y_scale.shape)[1:]:
                per_row *= int(dim)
            if per_row != scale_col:
                raise ValueError(
                    f"y_scale row stride {per_row} != ceil(N/32)="
                    f"{scale_col}; the kernel writes the scale bytes with "
                    f"that fixed flat row stride")
        else:
            assert y_scale.numel() == m * scale_col, (
                f"y_scale needs exactly {m * scale_col} E8M0 bytes, got "
                f"{y_scale.numel()}")
        assert weight is None or (
            weight.shape == (m,) and weight.dtype == torch.float32)
        if BLOCK_N is not None and BLOCK_N % 32 != 0:
            raise ValueError(
                f"BLOCK_N must be a multiple of the 32-element quant group, "
                f"got BLOCK_N={BLOCK_N}")
        if not math.isfinite(clamp_limit):
            raise ValueError(
                f"clamp_limit must be finite, got {clamp_limit!r}")
        if group_list is not None:
            # Grouped (expert-lane) entry mirroring the AscendC route:
            # inputs [x, group_list, expert_depend] -> outputs
            # [y, y_scale, y_origin, expert]; one tile per lane.
            if weight is not None:
                raise ValueError(
                    "swiglu_group_quant grouped entry has no per-row weight")
            if expert_depend is None or expert is None:
                raise ValueError(
                    "swiglu_group_quant grouped entry needs expert_depend "
                    "(producer ready mask) and expert (ready output)")
            if TILE_ROWS is not None:
                raise ValueError(
                    "swiglu_group_quant grouped entry schedules one tile per "
                    "expert lane; TILE_ROWS does not apply")
            if group_list.ndim != 1 or group_list.dtype != torch.int64:
                raise ValueError("group_list must be a 1-D int64 tensor")
            lanes = int(group_list.numel())
            if lanes <= 0:
                raise ValueError("group_list must not be empty")
            for name, flag in (("expert_depend", expert_depend),
                               ("expert", expert)):
                if flag.dtype != torch.int64 or tuple(flag.shape) != (lanes,):
                    raise ValueError(
                        f"{name} must be int64[{lanes}], got "
                        f"{flag.dtype}{tuple(flag.shape)}")
            return self._register_op(
                "swiglu_group_quant_grouped",
                [[x, group_list, expert_depend],
                 [y, y_scale, y_origin, expert]],
                wire_op_name=op_name,
                tiling=tiling,
                tiling_fields={"BLOCK_N": BLOCK_N},
                tiling_options=tiling_options,
                configs=configs,
                extra_params={"clamp_limit": float(clamp_limit),
                              "quant_mode": int(quant_mode),
                              "write_origin": bool(write_origin)},
            )
        inputs = [x] if weight is None else [x, weight]
        return self._register_op(
            "swiglu_group_quant",
            [inputs, [y, y_scale, y_origin]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS, "BLOCK_N": BLOCK_N},
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"clamp_limit": float(clamp_limit),
                          "quant_mode": int(quant_mode),
                          "write_origin": bool(write_origin)},
        )

    def make_layer_norm_v4(
        self,
        x: torch.Tensor,
        normalized_shape: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        y: torch.Tensor,
        mean: torch.Tensor,
        rstd: torch.Tensor,
        *,
        epsilon: float = 1e-5,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register contiguous 2D LayerNormV4 over x's last dimension.

        Inputs are x[M, N], normalized_shape[1] containing N, gamma[N],
        and beta[N]. Shape metadata is an immutable int32/int64 tensor on
        x's device; validation reads it on the host. Outputs are y[M, N]
        with x's dtype and FP32 mean/rstd[M, 1].

        Supported activation/affine pairs are FP32/FP32, BF16/BF16, and BF16/FP32.
        """
        assert x.ndim == 2
        M, N = x.shape
        assert normalized_shape.shape == (1,)
        assert normalized_shape.dtype in (torch.int32, torch.int64)
        assert normalized_shape.item() == N
        assert gamma.shape == beta.shape == (N,)
        assert y.shape == x.shape
        assert mean.shape == rstd.shape == (M, 1)
        assert (x.dtype, gamma.dtype) in (
            (torch.float32, torch.float32),
            (torch.bfloat16, torch.bfloat16),
            (torch.bfloat16, torch.float32),
        )
        assert y.dtype == x.dtype and beta.dtype == gamma.dtype
        assert mean.dtype == rstd.dtype == torch.float32
        return self._register_op(
            "layer_norm_v4",
            [[x, normalized_shape, gamma, beta], [y, mean, rstd]],
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"epsilon": float(epsilon)},
        )

    def make_dynamic_mx_quant(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        scale: torch.Tensor,
        *,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register contiguous 2D dynamic MX quant over x's last dimension.

        Inputs are x[M, N] bf16. Outputs are y[M, N] fp8 e4m3 and the E8M0
        scale[M, S, 2] uint8 with S = ceil(N / 64) (one byte per 32-element
        block, pair-packed to an even-aligned row of 2*S bytes).
        """
        assert x.ndim == 2
        M, N = x.shape
        assert x.dtype == torch.bfloat16
        # Any N (matching the AscendC tiling, any colNum): S = ceil(N/64),
        # an odd 32-block count leaves one 0 pad byte in the 2*S-byte
        # pair-packed scale row, written by the kernel.
        s_dim = (N + 63) // 64
        assert y.shape == x.shape and y.dtype == torch.float8_e4m3fn
        assert scale.dtype == torch.uint8 and scale.shape == (M, s_dim, 2)
        # The kernel addresses x/y with rows * N + cols and scale with
        # rows * 2*S + blk, so all three tensors must be contiguous.
        assert x.is_contiguous() and y.is_contiguous() and scale.is_contiguous(), (
            "dynamic_mx_quant requires contiguous x, y and scale")
        assert x.device == y.device == scale.device, (
            f"x, y and scale must be on the same device, "
            f"got {x.device}, {y.device} and {scale.device}")
        return self._register_op(
            "dynamic_mx_quant",
            [[x], [y, scale]],
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_dynamic_mx_quant_3d(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        scale: torch.Tensor,
        *,
        tiling: Optional[TilingRequest] = None,
        TILE_EXPERTS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register 3D dynamic MX quant over x[E, M, K]'s last dimension.

        Outputs are y[E, M, K] fp8 e4m3 and scale[E, M, S, 2] uint8 E8M0 with
        S = ceil(K / 64); block b of each row writes byte b of the 2*S-byte
        scale row. Default tiling covers one whole expert per tile.
        """
        assert x.ndim == 3
        e, m, k = x.shape
        assert x.dtype == torch.bfloat16
        # Same as the 2D op: any K, S = ceil(K/64); an odd 32-block count
        # leaves one 0 pad byte in the [E, M, S, 2] scale row.
        s = (k + 63) // 64
        assert y.shape == x.shape and y.dtype == torch.float8_e4m3fn
        assert scale.dtype == torch.uint8 and scale.shape == (e, m, s, 2)
        # The kernel addresses x/y with rows * K + cols and scale with
        # rows * 2*S + blk, so all three tensors must be contiguous.
        assert x.is_contiguous() and y.is_contiguous() and scale.is_contiguous(), (
            "dynamic_mx_quant_3d requires contiguous x, y and scale")
        assert x.device == y.device == scale.device, (
            f"x, y and scale must be on the same device, "
            f"got {x.device}, {y.device} and {scale.device}")
        return self._register_op(
            "dynamic_mx_quant_3d",
            [[x], [y, scale]],
            tiling=tiling,
            tiling_fields={
                "TILE_EXPERTS": TILE_EXPERTS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_scatter_update(
        self,
        data: torch.Tensor,
        indices: torch.Tensor,
        updates: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Update unique rows of ``data`` in place from ``updates``."""
        del layer_id
        assert data.ndim == 2 and updates.ndim == 2
        assert indices.ndim == 2 and indices.shape == (updates.shape[0], 1)
        assert updates.shape[1] == data.shape[1]
        assert indices.dtype in (torch.int32, torch.int64)
        assert data.dtype == updates.dtype
        assert data.dtype in (torch.float16, torch.bfloat16, torch.float32,
                              torch.float8_e4m3fn, torch.int8, torch.uint8)
        assert data.is_contiguous() and indices.is_contiguous() and updates.is_contiguous()
        assert data.device == indices.device == updates.device, (
            f"data, indices and updates must be on the same device, "
            f"got {data.device}, {indices.device} and {updates.device}")
        return self._register_op(
            "scatter_update",
            [[data, indices, updates], [data]],
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_moe_finalize_routing_v2(
        self,
        expanded_x: torch.Tensor,
        expanded_src_to_dst_row: torch.Tensor,
        out: torch.Tensor,
        *,
        skip1: Optional[torch.Tensor] = None,
        skip2: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        scales: Optional[torch.Tensor] = None,
        expert_for_source_row: Optional[torch.Tensor] = None,
        drop_pad_mode: int = 0,
        round_routed_before_skip: bool = False,
        moe_scale: float = 2.5,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_H: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
        skip1_placeholder: Optional[torch.Tensor] = None,
        skip2_placeholder: Optional[torch.Tensor] = None,
        bias_placeholder: Optional[torch.Tensor] = None,
        scales_placeholder: Optional[torch.Tensor] = None,
        expert_placeholder: Optional[torch.Tensor] = None,
    ) -> int:
        """Register MoE finalize routing matching Ascend `moe_finalize_routing_v2`.

        Inputs (must match Ascend op port order):
          [0] `expanded_x`            — FN expanded outputs `[expandedLen, H]`
          [1] `expanded_src_to_dst_row` — int32 source-row map `[expandedLen]`;
              `drop_pad_mode=0` reads it column-major `[K, tokens]`
              (entry `k * tokens + n`), `drop_pad_mode=2` row-major
              `[tokens, K]` (the flattened routing Permutation output).
        Optional inputs (`None` keeps the slot and marks it null):
          [2] `skip1`, [3] `skip2`    — `[numTokens, H]` residuals
          [4] `bias`                  — `[numExperts, H]`, needs [6]
          [5] `scales`                — `[numTokens, K]` routing weights
          [6] `expert_for_source_row` — int32 `[numTokens, K]` (with bias)
        Output:
          [0] `out` — `[numTokens, H]`, same dtype as `expanded_x`.

        Supported dtypes are BF16/FP32 activations (skips and bias must
        match, `out` included) with BF16/FP32 `scales`; the row maps are
        int32.  A `src_to_dst` entry of -1 marks a dropped (token, expert)
        slot whose whole routed term is skipped (the AscendC drop_pad_mode
        1/3 kernels add `scale * bias` there and are not supported).
        GLM decode uses BF16 activations with FP32 `scales` and optionally
        `round_routed_before_skip` (no-bias only, as in the AscendC
        registration); the routed accumulation is rounded to the output
        dtype, scaled by `moe_scale`, rounded again and only then added to
        the skips, exactly as the Ascend kernel does.
        """
        assert expanded_x.ndim == 2 and expanded_src_to_dst_row.ndim == 1
        assert out.ndim == 2
        assert expanded_x.dtype in (torch.bfloat16, torch.float32), (
            "moe_finalize_routing_v2 supports BF16/FP32 activations, got "
            f"{expanded_x.dtype}")
        assert out.dtype == expanded_x.dtype
        assert expanded_src_to_dst_row.dtype == torch.int32
        assert drop_pad_mode in (0, 2), (
            f"drop_pad_mode must be 0 or 2, got {drop_pad_mode}")
        num_tokens, hidden = out.shape
        assert expanded_x.shape[1] == hidden
        assert expanded_src_to_dst_row.numel() == expanded_x.shape[0]
        if skip1 is not None:
            assert skip1.shape == (num_tokens, hidden)
            assert skip1.dtype == expanded_x.dtype
        if skip2 is not None:
            assert skip2.shape == (num_tokens, hidden)
            assert skip2.dtype == expanded_x.dtype
        if bias is not None:
            assert bias.ndim == 2 and bias.shape[1] == hidden
            assert bias.dtype == expanded_x.dtype
        if scales is not None:
            assert scales.ndim == 2 and scales.shape[0] == num_tokens
            assert scales.dtype in (torch.bfloat16, torch.float32)
        if expert_for_source_row is not None:
            assert expert_for_source_row.ndim == 2
            assert expert_for_source_row.shape[0] == num_tokens
            assert expert_for_source_row.dtype == torch.int32
            assert bias is not None, "expert_for_source_row needs bias"
            if scales is not None:
                assert scales.shape[1] == expert_for_source_row.shape[1], (
                    "scales and expert_for_source_row must agree on K")
        if bias is not None:
            assert expert_for_source_row is not None, "bias needs expert_for_source_row"
            assert bias.shape[0] > 0
            assert bias.shape[0] >= expert_for_source_row.shape[1]
        if round_routed_before_skip:
            assert bias is None, (
                "round_routed_before_skip follows the AscendC no-bias CutH "
                "path; bias must be None")
            if scales is not None:
                num_k = scales.shape[1]
            elif expert_for_source_row is not None:
                num_k = expert_for_source_row.shape[1]
            else:
                raise AssertionError(
                    "round_routed_before_skip needs scales or "
                    "expert_for_source_row to derive K")
            assert num_k * num_tokens == expanded_x.shape[0]

        # The kernel derives every address from the row stride (``row * H + h``
        # and ``k * M`` / ``rows * K``), so an operand that is a non-contiguous
        # view (transpose, slice, expand) would silently read or write the
        # wrong elements.  Optional slots left as None are never dereferenced
        # (the kernel skips them through the ``*_NULL`` flags), so only the
        # tensors actually handed to the kernel are checked.
        operands = {
            "expanded_x": expanded_x,
            "expanded_src_to_dst_row": expanded_src_to_dst_row,
            "out": out,
        }
        for name, tensor in (
            ("skip1", skip1),
            ("skip2", skip2),
            ("bias", bias),
            ("scales", scales),
            ("expert_for_source_row", expert_for_source_row),
        ):
            if tensor is not None:
                operands[name] = tensor
        noncontiguous = [
            name for name, tensor in operands.items() if not tensor.is_contiguous()
        ]
        assert not noncontiguous, (
            "moe_finalize_routing_v2 addresses every operand assuming a "
            "contiguous layout; call .contiguous() first for: "
            f"{', '.join(noncontiguous)}")
        anchor = operands["expanded_x"]
        for name, tensor in operands.items():
            assert tensor.device == anchor.device, (
                f"moe_finalize_routing_v2 operands must all live on the same "
                f"device, got {name} on {tensor.device} and expanded_x on "
                f"{anchor.device}")

        device = expanded_x.device
        dtype = expanded_x.dtype
        skip1_t = (
            skip1 if skip1 is not None else
            skip1_placeholder if skip1_placeholder is not None else
            self._allocate_tensor((1, hidden), dtype, device,
                                  name="moe_finalize.skip1")
        )
        skip2_t = (
            skip2 if skip2 is not None else
            skip2_placeholder if skip2_placeholder is not None else
            self._allocate_tensor((1, hidden), dtype, device,
                                  name="moe_finalize.skip2")
        )
        bias_t = (
            bias if bias is not None else
            bias_placeholder if bias_placeholder is not None else
            self._allocate_tensor((1, hidden), dtype, device,
                                  name="moe_finalize.bias")
        )
        scales_t = (
            scales
            if scales is not None
            else scales_placeholder
            if scales_placeholder is not None
            else self._allocate_tensor((num_tokens, 1), torch.float32, device,
                                       name="moe_finalize.scales")
        )
        expert_t = (
            expert_for_source_row
            if expert_for_source_row is not None
            else expert_placeholder
            if expert_placeholder is not None
            else self._allocate_tensor((num_tokens, 1), torch.int32, device,
                                       name="moe_finalize.expert")
        )
        return self._register_op(
            "moe_finalize_routing_v2",
            [[expanded_x, expanded_src_to_dst_row, skip1_t, skip2_t,
              bias_t, scales_t, expert_t], [out]],
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_H": BLOCK_H,
            },
            tiling_options=tiling_options,
            configs=configs,
            extra_params={
                "skip1_null": int(skip1 is None),
                "skip2_null": int(skip2 is None),
                "bias_null": int(bias is None),
                "scales_null": int(scales is None),
                "drop_pad_mode": int(drop_pad_mode),
                "round_routed_before_skip": int(round_routed_before_skip),
                "moe_scale": float(moe_scale),
            },
        )

    def make_moe_sort_expertidx_and_token_count(
        self,
        expert_idx: torch.Tensor,
        sort_expert_and_token_count: torch.Tensor,
        source_row_to_dst: torch.Tensor,
        expert_tokens_count: torch.Tensor,
        active_experts: torch.Tensor,
        *,
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register MoE routing sort + token-count metadata (one tile).

        ``expert_idx`` is int32[tokens, top_k] (token-major; the runtime
        args are N = tokens*top_k, TOP_K = top_k and the v1 full-space
        expert shard expertStart=0 / expertEnd=256 -- the AscendC ``n``
        / ``k`` / ``expertStart`` / ``expertEnd`` tiling fields -- plus
        the reserved single-core VBS work split). The
        five-slot ABI mirrors AscendC
        moe_init_routing_v2: ``sort_expert_and_token_count``
        (int32[>= Align8(N)*2 + actualExpertNum + 1]) is both
        the sorted-ids output (segment [0, N)) and the workspace --
        token-major dst->src row map at [Align8(N), 2*Align8(N)),
        expert_total_count = N at Align8(N)*2 + 256, also mirrored at
        Align8(N)*2 + Align(activeCount,4). Align8 rounds int32 counts
        to a 32-byte block. ``source_row_to_dst`` (int32[N]) is the
        K-major map: the sorted slot of element (token, k) at k*tokens +
        token (AscendC sourceRowGm). The expert space is the fixed
        tiling constant expertStart=0 / expertEnd=256 (actualExpertNum =
        expertNum = 256): ``expert_tokens_count``/``active_experts``
        shapes must match the 256-wide space, never define it.
        Downstream consumers of the sorted ids can pass
        ``sort_expert_and_token_count[:N]`` (a contiguous prefix view).
        """
        n = expert_idx.numel()
        e = expert_tokens_count.numel()
        assert expert_idx.ndim == 2, (
            "moe_sort_expertidx_and_token_count requires expert_idx as "
            "int32[tokens, top_k]")
        assert expert_idx.dtype == torch.int32
        assert sort_expert_and_token_count.dtype == torch.int32
        assert source_row_to_dst.dtype == torch.int32
        assert expert_tokens_count.dtype == torch.int64
        assert active_experts.dtype == torch.int32
        assert source_row_to_dst.numel() == n
        # The expert space is the fixed tiling constant expertStart=0 /
        # expertEnd=256 (the AscendC tiling fields), not a shape choice.
        assert e == 256, (
            "moe_sort_expertidx_and_token_count fixes the expert space at "
            f"256 (expertEnd - expertStart), got {e}")
        assert active_experts.numel() == e + 1
        ws_min = ((n + 7) // 8 * 8) * 2 + e + 1
        assert sort_expert_and_token_count.numel() >= ws_min, (
            f"moe_sort_expertidx_and_token_count needs >= {ws_min} int32 "
            f"elements (Align8(N)*2 + actualExpertNum + 1), got "
            f"{sort_expert_and_token_count.numel()}")
        # The sort is a whole-array op: contiguous layout on one NPU.
        assert expert_idx.is_contiguous() \
            and sort_expert_and_token_count.is_contiguous() \
            and source_row_to_dst.is_contiguous() \
            and expert_tokens_count.is_contiguous() \
            and active_experts.is_contiguous(), (
            "moe_sort_expertidx_and_token_count requires contiguous tensors")
        _assert_same_npu(
            "moe_sort_expertidx_and_token_count",
            (expert_idx, sort_expert_and_token_count, source_row_to_dst,
             expert_tokens_count, active_experts))
        return self._register_op(
            "moe_sort_expertidx_and_token_count",
            [[expert_idx],
             [sort_expert_and_token_count, source_row_to_dst,
              expert_tokens_count, active_experts]],
            tiling=tiling,
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_kv_quant_sparse_flash_attention_cube(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sparse_indices: torch.Tensor,
        block_table: torch.Tensor,
        actual_seq_lengths_query: torch.Tensor,
        actual_seq_lengths_kv: torch.Tensor,
        attention_out: torch.Tensor,
        *,
        scale_value: float = 0.041666666666666664,
        sparse_mode: int = 0,
        layout_query: str = "BSND",
        layout_kv: str = "BSND",
        key_dtype: str = "int8",
        tiling_options: Optional[TilingOptions] = None,
    ) -> int:
        """Register the staged AIV/AIC Phase-A attention pipeline.

        The stages are dequantize/gather (AIV), QK matmul (AIC), stable
        softmax (AIV), and PV matmul (AIC).  Intermediate tensors are explicit
        so Blade's OpGraph owns cross-engine ordering; the canonical mixed
        method instead fuses all four stages in one task.
        """
        assert query.ndim == 4 and query.shape[-1] == 576
        batch, q_seq, heads, _ = query.shape
        assert key.ndim == 4 and value.shape == key.shape
        assert key.shape[0] == batch and key.shape[2:] == (1, 656)
        assert sparse_indices.shape[:3] == (batch, q_seq, 1)
        assert sparse_indices.ndim == 4 and sparse_indices.shape[-1] > 0
        assert block_table.ndim == 2 and block_table.shape[0] == batch
        assert actual_seq_lengths_query.shape == (batch,)
        assert actual_seq_lengths_kv.shape == (batch,)
        assert attention_out.shape == (batch, q_seq, heads, 512)
        assert query.dtype == attention_out.dtype
        assert query.dtype in (torch.float16, torch.bfloat16)
        # Packed KV is a mixed-format 656-byte record, represented externally
        # as int8 storage even when its first 512 bytes encode FP8-E4M3FN.
        assert key.dtype == value.dtype == torch.int8
        assert key_dtype in ("int8", "float8_e4m3fn", "hifloat8")
        if key_dtype == "hifloat8":
            assert sparse_indices.shape[-1] == 2048, (
                "HiFloat8 sparse attention requires sparse_count == 2048"
            )
        assert sparse_indices.dtype == torch.int32
        assert block_table.dtype == torch.int32
        assert actual_seq_lengths_query.dtype == torch.int32
        assert actual_seq_lengths_kv.dtype == torch.int32
        assert bool(torch.all(actual_seq_lengths_query == q_seq).item()), (
            "staged KV sparse attention currently requires every query "
            "sequence to have its full padded length"
        )
        assert layout_query == "BSND" and layout_kv == "BSND"
        assert int(sparse_mode) in (0, 3), (
            "staged KV sparse attention supports sparse_mode 0 or 3"
        )
        assert float(scale_value) > 0.0
        tensors = (
            query, key, value, sparse_indices, block_table,
            actual_seq_lengths_query, actual_seq_lengths_kv, attention_out,
        )
        assert all(tensor.is_contiguous() for tensor in tensors)
        assert len({tensor.device for tensor in tensors}) == 1

        sparse_count = int(sparse_indices.shape[-1])
        selected_k = self._allocate_tensor(
            (batch, q_seq, sparse_count, 576),
            query.dtype, query.device, name="kv_sparse.selected_k",
        )
        selected_v = self._allocate_tensor(
            (batch, q_seq, sparse_count, 512),
            query.dtype, query.device, name="kv_sparse.selected_v",
        )
        scores = self._allocate_tensor(
            (batch, q_seq, heads, sparse_count),
            torch.float32, query.device, name="kv_sparse.scores",
        )
        probabilities = self._allocate_tensor(
            (batch, q_seq, heads, sparse_count),
            query.dtype, query.device, name="kv_sparse.probabilities",
        )
        # Graph nodes retain tensor objects; this explicit list also makes the
        # workspace lifetime obvious while the builder exists.
        if not hasattr(self, "_kv_sparse_cube_workspace"):
            self._kv_sparse_cube_workspace = []
        self._kv_sparse_cube_workspace.extend(
            (selected_k, selected_v, scores, probabilities)
        )

        common_extra = {
            "sparse_mode": int(sparse_mode),
            "layout_query": layout_query,
            "layout_kv": layout_kv,
            "query_dtype": (
                "bfloat16" if query.dtype == torch.bfloat16 else "float16"
            ),
            "key_dtype": key_dtype,
        }
        self._register_op(
            "kv_quant_sparse_prepare",
            [[key, sparse_indices], [selected_k, selected_v]],
            tiling_options=tiling_options,
            extra_params=common_extra,
        )
        self._register_op(
            "kv_quant_sparse_qk_cube",
            [[query, selected_k], [scores]],
            tiling_options=tiling_options,
            extra_params=common_extra,
        )
        self._register_op(
            "kv_quant_sparse_softmax",
            [[scores, actual_seq_lengths_kv], [probabilities]],
            tiling_options=tiling_options,
            extra_params={
                **common_extra,
                "scale_value": float(scale_value),
            },
        )
        return self._register_op(
            "kv_quant_sparse_pv_cube",
            [[probabilities, selected_v], [attention_out]],
            tiling_options=tiling_options,
            extra_params=common_extra,
        )

    def make_kv_quant_sparse_flash_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        sparse_indices: torch.Tensor,
        actual_seq_lengths_kv: torch.Tensor,
        selected_k: torch.Tensor,
        selected_v: torch.Tensor,
        scores: torch.Tensor,
        probabilities: torch.Tensor,
        attention_out: torch.Tensor,
        *,
        scale_value: float,
        sparse_mode: int = 0,
        key_dtype: str = "int8",
        block_table: Optional[torch.Tensor] = None,
        layout_kv: str = "BSND",
        block_size: int = 0,
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
    ) -> int:
        """Register one shallow mixed V0/C1/V1/C2 op with caller-owned GM buffers.

        ``BSND`` stores each batch's KV records contiguously. ``PA_BSND``
        translates sparse logical token IDs through ``block_table`` before V0
        reads the packed records.
        """
        assert query.ndim == 4 and query.shape[-1] == 576
        batch, q_seq, heads, _ = query.shape
        assert min(batch, q_seq, heads) > 0
        assert layout_kv in ("BSND", "PA_BSND")
        assert key.ndim == 4 and key.shape[2:] == (1, 656)
        assert key.shape[0] > 0 and key.shape[1] > 0 and key.dtype == torch.int8
        if layout_kv == "BSND":
            assert key.shape[0] == batch
            assert int(block_size) == 0
            if block_table is None:
                # Keep one stable input ABI. The kernel does not read this
                # placeholder unless PA_BSND is selected.
                block_table = actual_seq_lengths_kv
        else:
            assert int(block_size) > 0 and key.shape[1] == int(block_size)
            assert block_table is not None
            assert block_table.ndim == 2 and block_table.shape[0] == batch
            assert block_table.shape[1] > 0
            # PA_BSND callers may retain a capacity-sized physical cache while
            # block_table exposes only the active logical prefix.  Tiling uses
            # block_table for the logical KV capacity; retaining extra physical
            # blocks avoids a cache copy during graph capture.
            assert key.shape[0] >= batch * block_table.shape[1]
        assert block_table is not None and block_table.dtype == torch.int32
        assert key_dtype in ("int8", "float8_e4m3fn", "hifloat8")
        if key_dtype == "hifloat8":
            assert query.dtype == torch.float16, "HIFLOAT8 requires FP16 queries"
        assert sparse_indices.ndim == 4 and sparse_indices.shape[:3] == (batch, q_seq, 1)
        count = int(sparse_indices.shape[-1])
        assert count > 0 and sparse_indices.dtype == torch.int32
        assert actual_seq_lengths_kv.shape == (batch,) and actual_seq_lengths_kv.dtype == torch.int32
        assert query.dtype in (torch.float16, torch.bfloat16)
        assert selected_k.shape == (batch, q_seq, count, 576)
        assert selected_v.shape == (batch, q_seq, count, 512)
        assert scores.shape == probabilities.shape == (batch, q_seq, heads, count)
        assert query.dtype == selected_k.dtype == selected_v.dtype == probabilities.dtype
        assert attention_out.shape == (batch, q_seq, heads, 512)
        assert attention_out.dtype == query.dtype
        assert scores.dtype == torch.float32
        assert int(sparse_mode) in (0, 3)
        assert math.isfinite(float(scale_value)) and float(scale_value) >= 0
        tensors = (key, sparse_indices, query, actual_seq_lengths_kv, block_table,
                   selected_k, selected_v, scores, probabilities, attention_out)
        assert all(t.is_contiguous() for t in tensors)
        assert len({t.device for t in tensors}) == 1
        return self._register_op(
            "kv_quant_sparse_flash_attention",
            [list(tensors[:5]), list(tensors[5:])],
            tiling=tiling, tiling_options=tiling_options,
            extra_params={
                "scale_value": float(scale_value), "sparse_mode": int(sparse_mode),
                "query_dtype": "bfloat16" if query.dtype == torch.bfloat16 else "float16",
                "key_dtype": key_dtype, "layout_kv": layout_kv,
                "block_size": int(block_size),
            },
        )

    def make_matmul_lmhead(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "matmul_lmhead",
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,   # compiled inner row block assertion
        BLOCK_SIZE_N: Optional[int] = None,   # compiled inner column block assertion
        BLOCK_SIZE_K: Optional[int] = None,   # compiled reduction step assertion
        TILE_N: Optional[int] = None,         # runtime outer column extent
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """LM head matmul: ``A[M,K] @ B[N,K].T -> output[M,N]``.

        Matches Ascend ``ops::matmul_lmhead(normOutput, lmHeadWeight)``.
        """
        del layer_id
        assert a.ndim == 2 and b.ndim == 2 and output.ndim == 2
        M = a.shape[0]
        N = b.shape[0]
        K = b.shape[1]
        assert a.shape[1] == K
        assert output.shape == (M, N)
        assert a.dtype == b.dtype == output.dtype == torch.bfloat16
        assert a.is_contiguous() and b.is_contiguous() and output.is_contiguous()
        _assert_same_npu("matmul_lmhead", (a, b, output))
        return self._register_op(
            "matmul_lmhead",
            [[a, b], [output]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"BLOCK_SIZE_M": BLOCK_SIZE_M,
                        "BLOCK_SIZE_N": BLOCK_SIZE_N,
                        "BLOCK_SIZE_K": BLOCK_SIZE_K, "TILE_N": TILE_N},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_matmul_rope(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        sin: torch.Tensor,
        cos: torch.Tensor,
        output: torch.Tensor,
        *,
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,
        BLOCK_SIZE_N: Optional[int] = None,
        BLOCK_SIZE_K: Optional[int] = None,
        BLOCK_ROPE: Optional[int] = None,
        TILE_M: Optional[int] = None,
        TILE_HEADS: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register ``Y = matmul_qc(X_qc, W) || rope(X_qr)``.

        Shapes follow the Ascend-C operator exactly: X is FP32
        ``[M, H*(K+R)]``, W is ``[H, K, N]``, Sin/Cos are ``[M, R]``,
        and Y is ``[M, H, N+R]``. Vector casts Qc into a BF16 workspace
        before Cube reads it.
        The operator tiling spec owns semantic validation so this wrapper and
        the generic :meth:`make_op` entry accept and reject the same tensors.
        """
        workspace = self._allocate_tensor(
            (int(x.shape[0]), int(weight.shape[0]) * int(weight.shape[1])),
            torch.bfloat16,
            x.device,
            name="matmul_rope.qc_workspace",
        )
        return self._register_op(
            "matmul_rope",
            [[x, weight, sin, cos, workspace], [output]],
            wire_op_name="matmul_rope",
            tiling=tiling,
            tiling_fields={
                "BLOCK_SIZE_M": BLOCK_SIZE_M,
                "BLOCK_SIZE_N": BLOCK_SIZE_N,
                "BLOCK_SIZE_K": BLOCK_SIZE_K,
                "BLOCK_ROPE": BLOCK_ROPE,
                "TILE_M": TILE_M,
                "TILE_HEADS": TILE_HEADS,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def build_lm_head(
        self,
        mlp_output: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        y: torch.Tensor,
        x: torch.Tensor,
        rstd: torch.Tensor,
        logits: torch.Tensor,
        *,
        ranks: int = 1,
        rms_eps: float = 1e-6,
    ) -> tuple[int, int]:
        """Register Ascend-shaped final_norm + lm_head subgraph (ranks==1).

        ``add_rms_norm`` exports Ascend ``StaticOpResult<3>`` as ``y``, ``x``,
        ``rstd`` (non-empty shapes). ``matmul_lmhead`` consumes ``y``
        (= ``outputs[0]``). AllGather for ``ranks>1`` stays on Ascend after merge.
        """
        if ranks != 1:
            raise NotImplementedError(
                "blade OpGraph export for lm_head AllGather (ranks>1) is not ready"
            )
        id0 = self.make_add_rms_norm(
            mlp_output, residual, norm_weight, y, x, rstd, rms_eps=rms_eps
        )
        id1 = self.make_matmul_lmhead(y, lm_head_weight, logits)
        return id0, id1

    def make_flash_decode(self, *args, **kwargs):
        return self._unsupported("flash_decode")

    def make_qkv_pack_flash_attn(self, *args, **kwargs):
        return self._unsupported("qkv_pack_flash_attn")

    def make_flash_attn(self, *args, **kwargs):
        return self._unsupported("flash_attn")

    def make_qk_norm_rope_update_kvcache(self, *args, **kwargs):
        return self._unsupported("qk_norm_rope_update_kvcache")

    def make_qkv_pack_qk_norm_rope_split_v(self, *args, **kwargs):
        return self._unsupported("qkv_pack_qk_norm_rope_split_v")

    def make_rms_norm(
        self,
        input: torch.Tensor,
        rms_weight: torch.Tensor,
        output: torch.Tensor,
        rms_eps: float = 1e-06,
        layer_id: int = 0,
        *,
        rstd: Optional[torch.Tensor] = None,
        stride: Optional[int] = None,
        offset: int = 0,
        head_dim: Optional[int] = None,
        num_heads: Optional[int] = None,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """FP16/BF16/FP32 RMSNorm with optional FP32 inverse RMS output.

        Dense mode: gamma matches one or more trailing dimensions of input;
        output has the input shape and rstd keeps reduced dimensions as ones.
        Explicit layout: input is a contiguous [tokens, storage_width] backing
        buffer, gamma is [N], and stride/offset are in elements. Read token t
        at offset + t*stride; stride defaults to storage_width. Output is [tokens,N].
        With positive head_dim and num_heads, read head h at an additional
        h*head_dim offset and normalize each head independently. Output may
        be [tokens,num_heads*head_dim] or [tokens,num_heads,head_dim]; rstd is
        [tokens,num_heads] or [tokens,num_heads,1]. This supports Q/K segments
        inside a fused QKV buffer without materializing a contiguous copy.
        In-place output is permitted only when the read/write address mapping
        is identical. Epsilon remains configurable, defaulting to 1e-6.
        """
        from .tiling.ops.rms_norm import validate_rms_norm

        attrs = validate_rms_norm(
            input, rms_weight, output, rstd, epsilon=rms_eps,
            stride=stride, offset=offset, head_dim=head_dim, num_heads=num_heads,
        )
        outputs = [output] + ([] if rstd is None else [rstd])
        _assert_same_npu("rms_norm", [input, rms_weight, *outputs])
        return self._register_op(
            "rms_norm",
            [[input, rms_weight], outputs],
            extra_params={"layer_id": layer_id, **attrs},
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_swiglu(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        group_list: Optional[torch.Tensor] = None,
        layer_id: int = 0,
        *,
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Dense FP32 SiLU(gate)*up then one output cast.

        Optional int32 group_list is accepted but does not change the rows
        computed, matching the supplied AscendC implementation.
        """
        from .tiling.ops.swiglu import validate_swiglu

        attrs = validate_swiglu(input, group_list, output)
        inputs = [input] + ([] if group_list is None else [group_list])
        _assert_same_npu("swiglu", [*inputs, output])
        return self._register_op(
            "swiglu",
            [inputs, [output]],
            extra_params={"layer_id": layer_id, **attrs},
            tiling=tiling,
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_moe_gating_topk(
        self,
        input: torch.Tensor,
        y: torch.Tensor,
        expert_idx: torch.Tensor,
        *,
        k: int,
        bias: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        prepared: Optional[Sequence[torch.Tensor]] = None,
        group_count: int = 1,
        k_group: int = 1,
        group_select_mode: int = 0,
        norm_type: int = 0,
        renorm: int = 0,
        routed_scaling_factor: float = 2.5,
        eps: float = 1e-20,
        out_mode: str = "all",
        out_flag: Optional[bool] = None,
        hash_flag: bool = False,
        round_bf16_io: bool = False,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Select experts from finite logits; bias changes ranking only.

        norm_type=1 is sigmoid; 0 and 2 use sqrt(log(1+exp(x))). Types 1/2
        always renormalize selected scores; type 0 does so iff renorm=1.
        The activation mapping follows the supplied AscendC ComputeX, not its
        enum names. Softplus is evaluated stably rather than reproducing the
        source implementation's FP32 overflow/cancellation. Group mode 0 uses max,
        mode 1 uses the sum of the top two corrected scores. Ties use smaller
        group/expert IDs. Same-dtype out holds unbiased scores before
        selected-score renormalization/scaling: [T,E] for all, [T,K] for selected.
        out_flag defaults to whether out is supplied; False leaves it untouched.
        Each tile prepares FP32 padded logits and optional bias for its own token
        rows, then performs selection. ``prepared`` may be supplied by a graph
        adapter; otherwise these scratch tensors are allocated on the NPU.
        Scratch buffers are hidden outputs owned by those same rows; no
        cross-tile preparation dependency. round_bf16_io additionally rounds
        logits and selected output weights through BF16, preserving FP32 ports.
        Activation and scaling are selected independently of this rounding option.
        Bias scratch is replicated per
        token to avoid sharing a producer across tiles. Returns one op_id.
        """
        from .tiling.ops.moe_gating_topk import validate_gating

        if not isinstance(round_bf16_io, bool):
            raise TypeError("round_bf16_io must be bool")
        attrs = validate_gating(
            input,
            bias,
            y,
            expert_idx,
            out,
            k=k,
            group_count=group_count,
            k_group=k_group,
            group_select_mode=group_select_mode,
            norm_type=norm_type,
            renorm=renorm,
            routed_scaling_factor=routed_scaling_factor,
            eps=eps,
            out_mode=out_mode,
            out_flag=out_flag,
            hash_flag=hash_flag,
        )
        groups = attrs["group_count"]
        stride = (input.shape[1] // groups + 127) // 128 * 128
        expected_prepared = 1 + (bias is not None)
        if prepared is None:
            prepared = [
                self._allocate_tensor(
                    (input.shape[0], groups, stride),
                    torch.float32, input.device, name="moe_gating_topk.logits",
                )
            ]
            if bias is not None:
                prepared.append(
                    self._allocate_tensor(
                        (input.shape[0], groups, stride), torch.float32,
                        input.device, name="moe_gating_topk.bias")
                )
        else:
            prepared = list(prepared)
            if len(prepared) != expected_prepared:
                raise ValueError(
                    f"moe_gating_topk requires {expected_prepared} prepared workspace tensors"
                )
            expected_shape = (input.shape[0], groups, stride)
            if any(t.shape != expected_shape or t.dtype != torch.float32 for t in prepared):
                raise ValueError(
                    "moe_gating_topk prepared workspace must be FP32 with "
                    f"shape {expected_shape}"
                )
        _assert_same_npu(
            "moe_gating_topk",
            [tensor for tensor in (input, bias, y, expert_idx, out, *prepared) if tensor is not None],
        )
        attrs = dict(layer_id=layer_id, group_stride=stride, round_bf16_io=round_bf16_io, **attrs)
        inputs = [input] + ([] if bias is None else [bias])
        outputs = [y, expert_idx] + ([out] if attrs["out_mode"] else [])
        return self._register_op(
            "moe_gating_topk", [inputs, [*outputs, *prepared]],
            extra_params=attrs, tiling=tiling, tiling_options=tiling_options, configs=configs,
        )

    def make_moe_init_routing(
        self,
        input: torch.Tensor,
        row_idx: torch.Tensor,
        expert_idx: torch.Tensor,
        expanded_x: torch.Tensor,
        expanded_row_idx: torch.Tensor,
        expanded_expert_idx: torch.Tensor,
        *,
        num_experts: int,
        layer_id: int = 0,
        tiling=None,
        tiling_options: Optional[TilingOptions] = None,
        configs=None,
    ) -> int:
        """Stable expert ordering; full expansion, no dropped routes.

        row_idx must permute [0,T*K); expert_idx values must be in [0,E).
        Ties preserve flattened expert_idx order. For source identifier s,
        expanded_row_idx[s] is its sorted destination and the feature is x[s%T].
        Single-tile sorting implementation, limited to 2048 routes. Up to 256
        routes use repeated max reductions; larger inputs use al.sort. Integer
        keys are sorted as FP32 under an exact-representation bound; scratch
        and permutation decoding remain INT32. Small inputs use at least 256
        sort slots, with dummy routes excluded from the T*K public outputs.
        Validates index ranges and the row permutation on-device each replay,
        before public output writes. Blade's debug compilation reports invalid
        values with device assertions. Metadata is written in contiguous
        batches using sort-based permutation inversions; features copy by row.
        Private scratch holds six INT32 sort buffers. One node and one exported compute;
        Python auto tiling selects the feature block, with NUM_WORKERS fixed to 1.
        Returns one op_id. Final-stage tiling/config dictionaries are accepted,
        but BLOCK_R must cover the full sort width and NUM_WORKERS must be 1.
        Dictionaries referring to removed stages are rejected.
        """
        from .tiling.ops.moe_init_routing import validate_routing, routing_sort_width

        attrs = validate_routing(
            input,
            row_idx,
            expert_idx,
            expanded_x,
            expanded_row_idx,
            expanded_expert_idx,
            num_experts=num_experts,
        )
        _assert_same_npu(
            "moe_init_routing",
            [input, row_idx, expert_idx, expanded_x, expanded_row_idx, expanded_expert_idx],
        )
        # Keep the final-stage mapping accepted by the previous interface,
        # and also allow a direct TilingRequest/config list for this single op.
        # Removed stage names are rejected rather than silently ignored.
        from collections.abc import Mapping

        if isinstance(tiling, Mapping):
            if set(tiling) - {"moe_init_routing"}:
                raise ValueError("single-compute routing only accepts moe_init_routing tiling")
            tiling = tiling.get("moe_init_routing")
        if isinstance(configs, Mapping):
            if set(configs) - {"moe_init_routing"}:
                raise ValueError("single-compute routing only accepts moe_init_routing configs")
            configs = configs.get("moe_init_routing")
        width = routing_sort_width(row_idx.numel())
        ordered = self._allocate_tensor(
            (6, width), torch.int32, input.device, name="moe_init_routing.ordered")
        return self._register_op(
            "moe_init_routing",
            [[input, row_idx, expert_idx], [expanded_x, expanded_row_idx, expanded_expert_idx, ordered]],
            extra_params=dict(layer_id=layer_id, **attrs),
            tiling=tiling, tiling_options=tiling_options, configs=configs,
        )

    def make_moe_init_routing_v3(
        self,
        x: torch.Tensor,
        expert_idx: torch.Tensor,
        expanded_row_idx: torch.Tensor,
        sort_expert_and_token_count: torch.Tensor,
        expanded_x: torch.Tensor,
        expanded_scale: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Gather pre-sorted BF16 routes into FP8 E4M3FN with E8M0 scales.

        Ports follow make_ascendc_moe_init_routing_v3. Sort/count owns the
        permutation and fixed 256-expert metadata. This op performs no sort;
        H must be divisible by 64, with MX blocks of 32. Output capacity is
        T*K rows; expertTotalCount in the workspace selects the written prefix.
        Rows beyond that prefix are left untouched.
        """
        from .tiling.ops.moe_init_routing_v3 import validate_quantized_routing

        inputs = [x, expert_idx, expanded_row_idx, sort_expert_and_token_count]
        outputs = [expanded_x, expanded_scale]
        validate_quantized_routing(*inputs, *outputs)
        _assert_same_npu("moe_init_routing_v3", inputs + outputs)
        op_id = self._register_op(
            "moe_init_routing_v3", [inputs, outputs],
            extra_params=dict(layer_id=layer_id),
            tiling=tiling, tiling_options=tiling_options, configs=configs,
        )
        return op_id

    def make_barrier_all_intra_node(self, *args, **kwargs):
        return self._unsupported("barrier_all_intra_node")

    def make_allreduce(self, input, output, stage_shmem=None, sync_shmem=None,
                       layer_id: int = 0, block_size: int | None = None) -> int:
        """BF16 sum with the planned source protocol or external fused windows."""
        planned = self._memory_policy == "planned"
        if block_size is None:
            block_size = ALLREDUCE_BLOCK_N
        if not planned:
            if stage_shmem is None or sync_shmem is None:
                raise ValueError("external allreduce requires caller-allocated stage and sync workspaces")
            return self._make_external_allreduce(input, output, stage_shmem, sync_shmem,
                                                 layer_id=layer_id, block_size=block_size)
        del layer_id
        assert input.shape == output.shape, f"allreduce io shape mismatch: {input.shape} vs {output.shape}"
        assert input.dtype == output.dtype == torch.bfloat16, (
            f"allreduce only supports bf16, got input={input.dtype}, output={output.dtype}")
        assert self._world_size >= 1
        n = input.numel()
        if n <= 0:
            raise ValueError("allreduce requires a nonempty input")
        block_size = int(block_size)
        if block_size <= 0 or block_size % ALLREDUCE_BLOCK_N:
            raise ValueError(
                f"allreduce block_size must be a positive multiple of {ALLREDUCE_BLOCK_N}")
        budget = max(1, int(self._intended_block_dim))
        tilecnt = (n + block_size - 1) // block_size
        if tilecnt > budget:
            block_size = ((n + budget - 1) // budget + ALLREDUCE_BLOCK_N - 1) // ALLREDUCE_BLOCK_N * ALLREDUCE_BLOCK_N
            tilecnt = (n + block_size - 1) // block_size
        if tilecnt > budget:
            raise ValueError(
                f"allreduce needs {tilecnt} co-resident tiles but the block "
                f"budget is {budget}; increase block_size to at most {budget} tiles")
        stage_shmem = self._comm_tensor(stage_shmem, "allreduce_stage", MemoryPool.ShmemRecyclable,
                                       shape=(n,), dtype=input.dtype, device=input.device)
        sync_words = max(256, tilecnt * (2 * self._world_size + 1) * 16)
        sync_shmem = self._comm_tensor(sync_shmem, "allreduce_sync", MemoryPool.ShmemPersistent,
                                      shape=(sync_words,), dtype=torch.int32, device=input.device)
        assert stage_shmem.dtype == torch.bfloat16, f"stage_shmem must be bf16, got {stage_shmem.dtype}"
        assert stage_shmem.numel() >= n, f"stage_shmem needs >= {n} elements, got {stage_shmem.numel()}"
        assert sync_shmem.dtype == torch.int32, f"sync_shmem must be int32, got {sync_shmem.dtype}"
        assert sync_shmem.numel() >= sync_words, (
            f"sync_shmem needs >= {sync_words} words, got {sync_shmem.numel()}")
        assert input.is_contiguous() and output.is_contiguous() and \
            stage_shmem.is_contiguous() and sync_shmem.is_contiguous(), \
            "allreduce requires contiguous input, output, stage_shmem and sync_shmem"
        _assert_same_npu("allreduce", [input, output, stage_shmem, sync_shmem])
        self._claim_comm_workspace(stage_shmem, "allreduce stage_shmem")
        self._claim_comm_workspace(sync_shmem, "allreduce sync_shmem")
        return self._register_op(
            "allreduce", [[input, stage_shmem, sync_shmem], [output]],
            tiling_fields={"TILE_N": block_size},
            extra_params={"world_size": self._world_size},
        )

    def _make_external_allreduce(self, input, output, stage_shmem, sync_shmem,
                       layer_id: int = 0, block_size: int = ALLREDUCE_BLOCK_N) -> int:
        """Fused one-shot allreduce: each tile pushes, waits, then reduces one window.

        One op registers ``tilecnt`` co-resident tiles. Tile j pushes its own
        ``TILE_N`` slice of ``input`` to every card's stage row ``rank``,
        waits only for window j from every peer, then reduces window j. The
        copy of one window overlaps the Add of every other window, so no
        op-level fence is needed.

        ``tilecnt`` is capped at the resident block budget: every tile must
        be co-resident, otherwise a waiting tile can starve its peer's
        publisher and deadlock. Larger tensors therefore grow ``TILE_N``
        instead of oversubscribing the block pool.

        ``input`` is any regular local bf16 tensor. ``stage_shmem`` is a
        symmetric bf16 tensor of at least ``world_size * numel(input)``
        elements: every card ends up holding every rank's copy (the price of
        a remote-free reduce). ``sync_shmem`` is a symmetric int32 area of at
        least ``(2 * world_size + 1) * tilecnt * 16`` words in window-major
        layout: slot ``(window j, source rank r)`` is a monotonic ADD counter
        (after round k it holds k) and the tail holds one generation epoch
        per window. Zero it before the first launch and serialize rounds
        with the caller's host barrier, as the vendor harness does.
        """
        del layer_id
        assert input.shape == output.shape, f"allreduce io shape mismatch: {input.shape} vs {output.shape}"
        assert input.dtype == torch.bfloat16 and output.dtype == torch.bfloat16, (
            f"allreduce expects bf16 io (kernel casts to tl.bfloat16, "
            f"vendor all_reduce uses bfloat16), got input={input.dtype} "
            f"output={output.dtype}")
        assert self._world_size >= 1
        n = input.numel()
        block_size = int(block_size)
        if n <= 0 or block_size <= 0 or block_size % ALLREDUCE_BLOCK_N:
            raise ValueError(
                "allreduce needs nonempty input and block_size a positive "
                f"multiple of {ALLREDUCE_BLOCK_N}")
        budget = max(1, int(self._intended_block_dim))
        tilecnt = (n + block_size - 1) // block_size
        if tilecnt > budget:
            # Keep every tile co-resident: widen the window instead of
            # oversubscribing the block pool (pipelined waits would deadlock).
            block_size = ((n + budget - 1) // budget + ALLREDUCE_BLOCK_N - 1) // ALLREDUCE_BLOCK_N * ALLREDUCE_BLOCK_N
            tilecnt = (n + block_size - 1) // block_size
        if tilecnt > budget:
            raise ValueError(
                f"allreduce needs {tilecnt} co-resident tiles but the block "
                f"budget is {budget}; increase block_size to at most "
                f"{budget} tiles")
        assert stage_shmem.dtype == torch.bfloat16, (
            f"stage_shmem must be bf16, got {stage_shmem.dtype}")
        assert stage_shmem.numel() >= self._world_size * n, (
            f"stage_shmem needs >= world_size * numel = "
            f"{self._world_size * n} elements, got {stage_shmem.numel()}")
        assert sync_shmem.dtype == torch.int32, (
            f"sync_shmem must be int32, got {sync_shmem.dtype}")
        sync_words = (2 * self._world_size + 1) * tilecnt * 16
        assert sync_shmem.numel() >= sync_words, (
            f"sync_shmem needs >= (2 * world_size + 1) * tilecnt * 16 = "
            f"{sync_words} words, got {sync_shmem.numel()}")
        assert input.is_contiguous() and output.is_contiguous() and \
            stage_shmem.is_contiguous() and sync_shmem.is_contiguous(), \
            "allreduce requires contiguous input, output, stage_shmem and sync_shmem"
        _assert_same_npu(
            "allreduce", [input, output, stage_shmem, sync_shmem])
        self._claim_comm_workspace(stage_shmem, "allreduce stage_shmem")
        self._claim_comm_workspace(sync_shmem, "allreduce sync_shmem")
        return self._register_op(
            "allreduce",
            [[input, stage_shmem, sync_shmem], [output]],
            tiling_fields={"TILE_N": block_size},
            extra_params={"world_size": self._world_size},
        )

    def make_prefetch(self, *args, **kwargs):
        return self._unsupported("prefetch")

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
            edges = self._tile_edges(node_id, coarse_bindings=bindings, nodes=nodes)
            graph = PlannedTileGraph(nodes=nodes, edges=edges, coarse_bindings=tuple(bindings))
        else:
            graph = TileGraph(nodes=nodes, edges=self._tile_edges(node_id, nodes=nodes))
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
                        if pair[0] in self._tiling and pair[1] in self._tiling
                        and count == self._tiling[pair[0]].tilecnt * self._tiling[pair[1]].tilecnt}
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
            footprint = fn(resolved, tile_id, tensor, role=role, index=index)
        except TypeError:
            # The elementwise/reduce strategies split one axis the same way for
            # every tensor, so they take no role/index.
            footprint = fn(resolved, tile_id, tensor)
        if (
            footprint is not None
            and footprint.partition_tag is not None
            and footprint.partition_tag[0] == "moe_active_expert_mod"
        ):
            from .tiling.ops.ascendc._moe_partition import moe_partition_edges_enabled
            if not moe_partition_edges_enabled(getattr(self, "_execution_backend", "aicpu")):
                from .tiling.types import TileFootprint
                return TileFootprint.whole(tensor)
        return footprint

    def _tile_edges(self, node_id, *, coarse_bindings=None, nodes=None):
        from triton_dist.mega_triton_kernel.core.tile_graph import EdgeOrigin, TileEdge, TileNode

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

        # Track live writers and active readers by storage identity and byte
        # span so RAW, WAR, and WAW hazards remain ordered across slice views
        # and partial overwrites in external memory mode.
        writers = []  # (op_id, out_idx, tensor, region)
        readers = []  # (op_id, region)
        edges = []
        self._tile_edge_skipped = []
        from collections import Counter
        conservative_hubs = {}
        hub_connected = set()
        direct_connected = set()
        producer_out_count = Counter()
        VIRTUAL_OP_ID = 65535

        def _add_conservative_pair(deps_map, src_op, dst_op):
            src_tiles = self._tiling[src_op].tilecnt if src_op in self._tiling else 0
            dst_tiles = self._tiling[dst_op].tilecnt if dst_op in self._tiling else 0
            if src_tiles <= 0 or dst_tiles <= 0:
                return
            # Route high-fanout conservative hazards through a VIRTUAL_OP_ID star hub
            # scoped per dst_op so neither producer aggregate depCount (>768) nor
            # consumer myCounter (>8) overflows native sync limits.
            use_hub = nodes is not None and (
                dst_op in conservative_hubs
                or (dst_tiles > 64 and src_tiles * dst_tiles > 64)
                or (producer_out_count[src_op] + dst_tiles > 512)
            )
            if use_hub:
                hub_id = conservative_hubs.get(dst_op)
                if hub_id is None:
                    hub_id = len(nodes)
                    nodes.append(TileNode(id=hub_id, op_id=VIRTUAL_OP_ID, tile_id=0, output_index=0))
                    conservative_hubs[dst_op] = hub_id
                    for dt in range(dst_tiles):
                        e_out = TileEdge(src=hub_id, dst=node_id[(dst_op, dt)], origin=EdgeOrigin.Conservative)
                        deps_map.setdefault((e_out.src, e_out.dst), e_out)
                for st in range(src_tiles):
                    e_in = TileEdge(src=node_id[(src_op, st)], dst=hub_id, origin=EdgeOrigin.Conservative)
                    deps_map.setdefault((e_in.src, e_in.dst), e_in)
                if (src_op, dst_op) not in hub_connected:
                    hub_connected.add((src_op, dst_op))
                    producer_out_count[src_op] += 1
                return
            for st in range(src_tiles):
                for dt in range(dst_tiles):
                    e = TileEdge(
                        src=node_id[(src_op, st)],
                        dst=node_id[(dst_op, dt)],
                        origin=EdgeOrigin.Conservative,
                    )
                    deps_map.setdefault((e.src, e.dst), e)
            if (src_op, dst_op) not in direct_connected:
                direct_connected.add((src_op, dst_op))
                producer_out_count[src_op] += dst_tiles

        for op_id in self._registration_ordered_ids():
            node = self._graph._nodes[op_id]
            inputs, outputs = node.io_tensors
            dependencies = {}
            in_regions = [(in_idx, tensor, _ext_tensor_region(tensor))
                          for in_idx, tensor in enumerate(inputs)]
            out_regions = [(out_idx, tensor, _ext_tensor_region(tensor))
                           for out_idx, tensor in enumerate(outputs)]

            # RAW: every prior writer whose span overlaps this input.
            for in_idx, tensor, in_reg in in_regions:
                if in_reg is None:
                    continue
                for w_op, w_out_idx, w_tensor, w_reg in writers:
                    if w_op == op_id or not _ext_regions_overlap(w_reg, in_reg):
                        continue
                    if _same_tensor_view(w_tensor, tensor):
                        for edge in self._pair_edges(
                                node_id, w_op, w_out_idx, op_id, in_idx, tensor,
                                EdgeOrigin, TileEdge, source_tensor=w_tensor):
                            dependencies.setdefault((edge.src, edge.dst), edge)
                    else:
                        _add_conservative_pair(dependencies, w_op, op_id)

            # WAR / WAW: every prior reader or writer whose span overlaps this output.
            for _, _, out_reg in out_regions:
                if out_reg is None:
                    continue
                for r_op, r_reg in readers:
                    if r_op != op_id and _ext_regions_overlap(r_reg, out_reg):
                        _add_conservative_pair(dependencies, r_op, op_id)
                for w_op, _, _, w_reg in writers:
                    if w_op != op_id and _ext_regions_overlap(w_reg, out_reg):
                        _add_conservative_pair(dependencies, w_op, op_id)

            edges.extend(dependencies.values())

            for out_idx, tensor, out_reg in out_regions:
                if out_reg is None:
                    continue
                writers = [w for w in writers if not _ext_region_covers(out_reg, w[3])]
                readers = [r for r in readers if not _ext_region_covers(out_reg, r[1])]
                writers.append((op_id, out_idx, tensor, out_reg))
            for _, _, in_reg in in_regions:
                if in_reg is not None:
                    readers.append((op_id, in_reg))
        return edges

    @staticmethod
    def _ext_tensor_span(t):
        phys = getattr(t, "_td_physical_tensor", t)
        if isinstance(phys, TensorRef):
            return None
        is_contig = getattr(phys, "is_contiguous", None)
        if not callable(is_contig) or not is_contig():
            return None
        data_ptr_fn = getattr(phys, "data_ptr", None)
        if not callable(data_ptr_fn):
            return None
        ptr = int(data_ptr_fn())
        nbytes = int(phys.numel()) * int(phys.element_size())
        return (ptr, ptr + nbytes)

    def _moe_routing_provenance(self, op_id):
        """Return (group_list_sig, active_experts_sig, group_t, active_t, group_span, active_span)."""
        node = self._graph._nodes[op_id]
        inputs = node.io_tensors[0]
        if len(inputs) < 6:
            return None
        planned = self._memory_policy == "planned"

        def _view_sig(t):
            phys = getattr(t, "_td_physical_tensor", t)
            stride_fn = getattr(phys, "stride", None)
            stride = stride_fn() if callable(stride_fn) else getattr(phys, "strides", None)
            return (
                storage_key(phys),
                int(storage_offset(phys)),
                tuple(int(s) for s in phys.shape),
                tuple(int(s) for s in stride) if stride is not None else None,
                str(phys.dtype),
            )

        sigs = []
        spans = []
        for idx in (2, 5):
            t = inputs[idx]
            is_contig = getattr(t, "is_contiguous", None)
            if not callable(is_contig) or not is_contig():
                return None
            if planned:
                if idx in node.input_producers:
                    prod_node, prod_out = node.input_producers[idx]
                    src = ("prod", id(prod_node), int(prod_out))
                else:
                    src = ("plan_ext", storage_key(t))
                sigs.append((src, _view_sig(t)))
                spans.append(None)
            else:
                span = self._ext_tensor_span(t)
                if span is None:
                    return None
                if idx in node.input_producers:
                    prod_node, prod_out = node.input_producers[idx]
                    src = ("prod", id(prod_node), int(prod_out))
                else:
                    src = ("ext", span)
                sigs.append((src, span, tuple(int(s) for s in t.shape), str(t.dtype)))
                spans.append(span)

        return (sigs[0], sigs[1], inputs[2], inputs[5], spans[0], spans[1])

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
        if (
            same_view
            and not reshape
            and writes
            and reads
            and all(getattr(fp, "partition_tag", None) is not None for fp in writes)
            and all(getattr(fp, "partition_tag", None) is not None for fp in reads)
        ):
            w_domains = {(fp.partition_tag[0], fp.partition_tag[1]) for fp in writes}
            r_domains = {(fp.partition_tag[0], fp.partition_tag[1]) for fp in reads}
            if len(w_domains) == 1 and w_domains == r_domains:
                domain_name, _ = next(iter(w_domains))
                can_narrow = True
                if domain_name == "moe_active_expert_mod":
                    src_prov = self._moe_routing_provenance(src_op)
                    dst_prov = self._moe_routing_provenance(dst_op)
                    can_narrow = (
                        src_prov is not None
                        and dst_prov is not None
                        and src_prov[:2] == dst_prov[:2]
                    )
                    if can_narrow:
                        for mid in range(int(src_op) + 1, int(dst_op)):
                            mid_node = self._graph._nodes[mid]
                            mid_inputs, mid_outputs = mid_node.io_tensors
                            policy = getattr(mid_node, "io_policy", None)
                            if policy is None:
                                mid_task = getattr(self, "_op_table", {}).get(mid)
                                mid_op_type = (
                                    mid_task.op_type
                                    if mid_task is not None
                                    else mid_node.op_type
                                )
                                try:
                                    policy = get_op_spec(mid_op_type).io_policy
                                except KeyError:
                                    policy = None
                            written = list(mid_outputs) + [
                                mid_inputs[i]
                                for i in getattr(policy, "workspace_input_indices", ())
                                if 0 <= i < len(mid_inputs)
                            ]
                            if planned:
                                for wt in written:
                                    if (
                                        self._graph._overlaps(wt, src_prov[2])
                                        or self._graph._overlaps(wt, src_prov[3])
                                    ):
                                        can_narrow = False
                                        break
                            else:
                                prot_spans = (src_prov[4], src_prov[5])
                                for wt in written:
                                    w_span = self._ext_tensor_span(wt)
                                    if w_span is None or any(
                                        w_span[0] < pe and ps < w_span[1]
                                        for ps, pe in prot_spans
                                    ):
                                        can_narrow = False
                                        break
                            if not can_narrow:
                                break
                if can_narrow:
                    return [
                        TileEdge(
                            src=node_id[(src_op, src)],
                            dst=node_id[(dst_op, dst)],
                            origin=EdgeOrigin.Exact,
                        )
                        for src, wfp in enumerate(writes)
                        for dst, rfp in enumerate(reads)
                        if wfp.partition_tag[2] == rfp.partition_tag[2]
                    ]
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
            dispatch_cache_hit=dispatch_cache_hit, object_file=o_path))
        return self._dsl_src

    @contextmanager
    def _load_kernel_module(self, source: str,
                            exported_calls: Mapping[int, PrebuiltCall]) -> Iterator[ModuleType]:
        """Load and bind the generated module; keep its source until compilation finishes."""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as tmp:
            tmp.write(source.encode('utf-8'))
            tmp_path = tmp.name

        try:
            module_name = os.path.basename(tmp_path)[:-3]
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
            dep_gap = program.tile_dependency_gap()
            if dep_gap:
                if self._memory_policy == "planned" or os.environ.get("BLADE_TILING_DISPATCH_READY") == "1":
                    raise RuntimeError(dep_gap)
                _LOGGER.warning("%s", dep_gap)
            opgraph = (program._graph.export() if isinstance(program._graph, LogicalGraph)
                       else build_opgraph_from_graph(program._graph))
            tilegraph = program._tilegraph()
            if self._memory_policy == "planned":
                resolve_ptr = lambda tid: int(self.device_ptr(tid))
                memory = self._prepared_memory
                owners = memory.owners
                tensor_names = {t.name: int(t.id) for t in opgraph.tensors if t.name}
            else:
                ext_addrs = {int(t.id): int(t.desc.external_addr) for t in opgraph.tensors}
                resolve_ptr = lambda tid: ext_addrs[int(tid)]
                memory = None
                owners = self._session_owners()
                tensor_names = {t.name: int(t.id) for t in opgraph.tensors if t.name}
            tasks, tid_to_ios = lower_tilegraph_to_tasks(
                program, opgraph, tilegraph, catalog, resolve_ptr,
                num_core_groups=num_core_groups,
                memory_report=self._memory_report if self._memory_policy == "planned" else None,
            )
            schedule = build_static_schedule(
                tasks, catalog.ops,
                num_core_groups=num_core_groups,
                launch_mode=catalog.launch_mode,
                completion_mode="per_role",
                slot_stride=compiled_kernel.slot_stride,
                device=f"npu:{device_id}",
                include_debug=False,
            )
            validate_static_schedule_invariants(schedule, tasks, catalog.ops)
            coll_order = extract_collective_order(
                program, tasks, catalog, world_size=self._world_size,
            )
            coll_descriptors = build_collective_descriptors(
                program, opgraph, tasks, catalog,
                world_size=self._world_size,
                memory_report=self._memory_report if self._memory_policy == "planned" else None,
            )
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
        tasks = [
            child for task in program._op_table.values()
            for child in (task.fusion.tasks if getattr(task, "fusion", None) else (task,))
        ]
        # Disable SHMEM stage reuse whenever a multi-rank graph uses an un-acked
        # AscendC collective, because fast ranks can overwrite stage before slow
        # peers finish reading. TD collectives have explicit READ_DONE_ACK ordering.
        has_unacked_collective = any(
            child.op_type in ("ascendc_all_reduce", "ascendc_all_gather")
            for child in tasks
        )
        reuse_shmem = not (self._world_size > 1 and has_unacked_collective)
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
