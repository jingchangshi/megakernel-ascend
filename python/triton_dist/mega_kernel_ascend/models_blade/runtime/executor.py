# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L1-B real execution backend lowering for decentralized static-queue & AICPU LaunchSpecs.

Converts a frozen ``LaunchSpec`` + concrete ``BufferBinding`` table + managed pool arena bases
into hardware-ABI-exact device tables (8-word decentralized ``task_table`` + physical 3-role
MIX projection + ``dep_slots`` + 64B-aligned ``ios_words`` / ``args_blob``, or AICPU CSR task
graph + flat pointer/args tables) and complete resident-worker/dispatch kernel sources.

Strictly L1-B: imports ONLY L0 target types and L1-B scheduling/runtime modules.
Zero imports of operators, tiling, ir, planning, serving, models, or legacy ModelBuilder.
Zero environment-variable reads and zero device probes on import.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import socket
import struct
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

from ..scheduling.contracts import LaunchSpec
from ..scheduling.static_queue import project_physical_worker_queues
from ..target.spec import MemoryPool, SHMEM_PREFIX_BYTES
from .binding import AsyncCompletionHandle, BufferBinding, Completion, DeviceUnavailableError
from .linker import CompiledImage, NativeAscendLauncher, generate_backend_kernel_source

_TASK_STRIDE_U64 = 8
_CORE_MODE_TO_KERNEL_TYPE: dict[str, int] = {"aic": 0, "aiv": 1, "mix": 2}
_MANAGED_POOLS: tuple[MemoryPool, ...] = (
    MemoryPool.RECYCLABLE_GM,
    MemoryPool.PERSISTENT_GM,
    MemoryPool.SHMEM_RECYCLABLE,
    MemoryPool.SHMEM_PERSISTENT,
)


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _pointer_as_i64(address: int) -> int:
    addr = int(address)
    if not (0 <= addr < (1 << 64)):
        raise ValueError(f"pointer address out of uint64 range: {addr}")
    return addr if addr < (1 << 63) else addr - (1 << 64)


@dataclass(frozen=True)
class PoolArenaLayout:
    """Base device addresses for all managed GM/SHMEM pools and control tables of a LaunchSpec."""

    pool_bases: Mapping[MemoryPool, int]
    pool_sizes: Mapping[MemoryPool, int]
    pool_owners: Mapping[MemoryPool, Any] = field(default_factory=lambda: MappingProxyType({}))
    control_ios_base: Optional[int] = None
    control_args_base: Optional[int] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "pool_bases", MappingProxyType(dict(self.pool_bases)))
        object.__setattr__(self, "pool_sizes", MappingProxyType(dict(self.pool_sizes)))
        object.__setattr__(self, "pool_owners", MappingProxyType(dict(self.pool_owners)))


def allocate_host_arena_layout(
    launch_spec: LaunchSpec,
    *,
    base_addr: int = 0x2000_0000,
    pool_alignment: int = 4096,
) -> PoolArenaLayout:
    """Deterministic disjoint address layout for managed GM and single-heap SHMEM pools."""
    cursor = _align_up(int(base_addr), pool_alignment)
    bases: dict[MemoryPool, int] = {}
    sizes: dict[MemoryPool, int] = {}
    owners: dict[MemoryPool, Any] = {}
    for pool in (MemoryPool.PERSISTENT_GM, MemoryPool.RECYCLABLE_GM):
        req = int(launch_spec.pool_bytes.get(pool, 0))
        if req <= 0:
            continue
        bases[pool] = cursor
        sizes[pool] = req
        owners[pool] = f"host_arena:{pool.name}:{cursor:#x}"
        cursor = _align_up(cursor + req, pool_alignment)

    # Single symmetric heap shared by SHMEM_PERSISTENT [0, prefix) and SHMEM_RECYCLABLE [prefix, cap).
    shmem_pers_req = int(launch_spec.pool_bytes.get(MemoryPool.SHMEM_PERSISTENT, 0))
    shmem_recy_req = int(launch_spec.pool_bytes.get(MemoryPool.SHMEM_RECYCLABLE, 0))
    shmem_total = max(shmem_pers_req, shmem_recy_req)
    if shmem_total > 0:
        shmem_base = cursor
        shmem_owner = f"host_arena:SHMEM_HEAP:{shmem_base:#x}"
        if shmem_pers_req > 0:
            bases[MemoryPool.SHMEM_PERSISTENT] = shmem_base
            sizes[MemoryPool.SHMEM_PERSISTENT] = shmem_pers_req
            owners[MemoryPool.SHMEM_PERSISTENT] = shmem_owner
        if shmem_recy_req > 0:
            bases[MemoryPool.SHMEM_RECYCLABLE] = shmem_base
            sizes[MemoryPool.SHMEM_RECYCLABLE] = shmem_recy_req
            owners[MemoryPool.SHMEM_RECYCLABLE] = shmem_owner
        cursor = _align_up(cursor + shmem_total, pool_alignment)

    control_ios_base = cursor
    cursor = _align_up(cursor + 0x1000_0000, pool_alignment)
    control_args_base = cursor
    return PoolArenaLayout(
        pool_bases=bases,
        pool_sizes=sizes,
        pool_owners=owners,
        control_ios_base=control_ios_base,
        control_args_base=control_args_base,
    )


class SymmetricShmemArena:
    """Explicit L1-B symmetric memory heap contract (wraps real aclshmem/ShmemHeap allocations).

    Enforces collective initialization (zeroed sync/epoch lines + barrier), capacity checks,
    and shared-prefix protocol compatibility across graphs. Ordinary NPU tensors are rejected.
    """

    def __init__(
        self,
        tensor: Any,
        *,
        rank: int = 0,
        world_size: int = 1,
        initialized: bool = False,
        require_npu: bool = False,
    ) -> None:
        if type(rank) is not int or type(world_size) is not int or not (0 <= rank < world_size):
            raise ValueError(f"invalid SHMEM topology: rank={rank}, world_size={world_size}")
        if require_npu and getattr(getattr(tensor, "device", None), "type", None) != "npu":
            raise ValueError("NPU SymmetricShmemArena requires a contiguous symmetric NPU tensor (aclshmem)")
        if not hasattr(tensor, "data_ptr") or not tensor.is_contiguous():
            raise ValueError("SymmetricShmemArena requires a contiguous tensor backing buffer")
        self.tensor = tensor
        self.rank = rank
        self.world_size = world_size
        self.base_ptr = int(tensor.data_ptr())
        self.nbytes = int(tensor.numel() * tensor.element_size())
        if self.base_ptr <= 0 or self.nbytes <= 0:
            raise ValueError("SymmetricShmemArena requires non-empty allocated tensor")
        self._initialized = bool(initialized)
        self._protocols: dict[tuple[int, int], tuple[Any, ...]] = {}
        self._partitions: dict[tuple[tuple[int, int, tuple[Any, ...]], ...], int] = {}
        self._partition_ranges: set[tuple[int, int]] = set()
        self._aclshmem_module: Any = None
        self._owns_aclshmem: bool = False

    @staticmethod
    def build_aclshmem_init_spec(
        rank: int,
        world_size: int,
        device: str,
        *,
        heap_bytes: int = 2 << 30,
        endpoint: Optional[str] = None,
    ) -> dict[str, Any]:
        """Build the exact deployed aclshmem InitAttr / create_tensor configuration."""
        dev_str = str(device)
        dev_id = int(dev_str.split(":", 1)[1]) if ":" in dev_str else 0
        return {
            "my_rank": int(rank),
            "n_ranks": int(world_size),
            "local_mem_size": int(heap_bytes),
            "device_id": dev_id,
            "ip_port": endpoint,
            "engine_type": "MTE",
            "tls_enabled": False,
        }

    @classmethod
    def create_aclshmem(
        cls,
        rank: int,
        world_size: int,
        device: str,
        *,
        heap_bytes: int = 2 << 30,
        endpoint: Optional[str] = None,
        ash_module: Any = None,
    ) -> "SymmetricShmemArena":
        """Initialize aclshmem via deployed InitAttr/MTE/device_id API + collectively zero symmetric NPU heap."""
        import os
        import torch
        import torch.distributed as dist

        ash = ash_module
        if ash is None:
            import shmem as ash  # type: ignore[no-redef]

        eff_endpoint = endpoint
        if eff_endpoint is None:
            if int(rank) == 0:
                raw_host = os.environ.get("ASH_MASTER_ADDR", os.environ.get("MASTER_ADDR", "127.0.0.1"))
                host = socket.gethostbyname(raw_host)
                port = os.environ.get("ASH_MASTER_PORT")
                if not port:
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                        sock.bind(("127.0.0.1", 0))
                        port = sock.getsockname()[1]
                eff_endpoint = f"tcp://{host}:{port}"
            if int(world_size) > 1 and dist.is_initialized():
                c10d = getattr(dist, "distributed_c10d", None)
                get_store = getattr(c10d, "_get_default_store", None) if c10d is not None else None
                store = get_store() if callable(get_store) else None
                if store is not None:
                    store_key = f"_mk_target_shmem_endpoint_{int(world_size)}"
                    if int(rank) == 0:
                        store.set(store_key, str(eff_endpoint).encode("utf-8"))
                    else:
                        eff_endpoint = store.get(store_key).decode("utf-8")
                else:
                    obj = [eff_endpoint]
                    dist.broadcast_object_list(obj, src=0)
                    eff_endpoint = str(obj[0])

        spec = cls.build_aclshmem_init_spec(
            rank, world_size, device, heap_bytes=heap_bytes, endpoint=eff_endpoint
        )
        if ash.set_conf_store_tls(False, "") != 0:
            raise RuntimeError("aclshmem TLS configuration failed")
        attr = ash.InitAttr()
        attr.my_rank = spec["my_rank"]
        attr.n_ranks = spec["n_ranks"]
        attr.local_mem_size = spec["local_mem_size"]
        if spec["ip_port"]:
            attr.ip_port = spec["ip_port"]
        attr.option_attr.data_op_engine_type = ash.OpEngineType.MTE
        if ash.aclshmem_init(attr) != 0:
            raise RuntimeError("aclshmem_init failed")
        tensor = ash.aclshmem_create_tensor(
            [spec["local_mem_size"]], dtype=torch.uint8, device_id=spec["device_id"]
        )
        arena = cls(tensor, rank=rank, world_size=world_size, initialized=False, require_npu=(ash_module is None))
        arena._aclshmem_module = ash
        arena._owns_aclshmem = True
        arena.initialize(
            synchronize=(lambda d: torch.npu.synchronize(d)) if ash_module is None else None,
            barrier=(lambda: dist.barrier()) if (ash_module is None and world_size > 1 and dist.is_initialized()) else None,
        )
        return arena

    def close(self) -> None:
        if self._owns_aclshmem and self._aclshmem_module is not None:
            ash = self._aclshmem_module
            self._owns_aclshmem = False
            self._aclshmem_module = None
            try:
                ash.aclshmem_free_tensor(self.tensor)
            finally:
                ash.aclshmem_finalize()

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def initialize(self, *, synchronize: Optional[Callable[[Any], None]] = None, barrier: Optional[Callable[[], None]] = None) -> None:
        """Zero symmetric sync/epoch prefix once and synchronize all participating ranks."""
        if self._initialized:
            return
        self.tensor.zero_()
        if synchronize is not None:
            synchronize(self.tensor.device)
        if barrier is not None:
            barrier()
        self._initialized = True

    def verify_protocols(self, protocols: Sequence[tuple[int, int, tuple[Any, ...]]]) -> None:
        """Ensure overlapping persistent flag/epoch slots across graphs share identical protocol."""
        for offset, size, proto in protocols:
            for (o_off, o_sz), o_proto in self._protocols.items():
                if offset < o_off + o_sz and o_off < offset + size and ((offset, size, proto) != (o_off, o_sz, o_proto)):
                    raise ValueError(
                        f"incompatible SHMEM flag protocol overlap at [{offset}, {offset + size}): "
                        f"existing={o_proto} vs new={proto}"
                    )
            self._protocols[(offset, size)] = proto

    def bind_for(self, required_bytes: int, protocols: Sequence[tuple[int, int, tuple[Any, ...]]] = ()) -> tuple[int, Any]:
        if not self._initialized:
            raise RuntimeError(
                "SymmetricShmemArena must be initialized collectively (zeroed sync/epoch prefix + barrier) before binding"
            )
        if int(required_bytes) > self.nbytes:
            raise ValueError(f"SHMEM arena capacity {self.nbytes}B < required {required_bytes}B")
        if protocols:
            self.verify_protocols(protocols)
        return self.base_ptr, self

    def bind_persistent_partition(
        self,
        persistent_bytes: int,
        total_bytes: int,
        protocols: Sequence[tuple[int, int, tuple[Any, ...]]] = (),
    ) -> tuple[int, int, Any]:
        """Bind a graph's persistent SHMEM sync/epoch protocol into a non-overlapping prefix slice.

        - Identical protocol geometry (same bucket / collective tile counts & sync layout) reuses
          its exact existing persistent slice so per-tile epochs advance monotonically.
        - Distinct protocol geometries (e.g. TP8 prefill 24-tile all_gather vs decode 8-tile
          all_gather) receive disjoint 64B-aligned persistent prefix slices within
          ``[0, SHMEM_PREFIX_BYTES)``, preventing both ``verify_protocols`` overlap failures and
          per-tile epoch drift when alternating bucket sizes.
        - Manual / foreign conflicting protocol registrations at overlapping ranges still fail
          closed via ``verify_protocols()`` (never relaxed).
        """
        if not self._initialized:
            raise RuntimeError(
                "SymmetricShmemArena must be initialized collectively (zeroed sync/epoch prefix + barrier) before binding"
            )
        if int(total_bytes) > self.nbytes:
            raise ValueError(f"SHMEM arena capacity {self.nbytes}B < required {total_bytes}B")
        canon = tuple((int(off), int(sz), tuple(proto)) for off, sz, proto in protocols)
        if not canon:
            return self.base_ptr, 0, self
        if canon in self._partitions:
            base_off = self._partitions[canon]
            shifted = tuple((off + base_off, sz, proto) for off, sz, proto in canon)
            self.verify_protocols(shifted)
            return self.base_ptr, base_off, self
        # Reject any overlap with unmanaged/external protocol entries at base_off=0 (preserves strict conflict checks).
        for off, sz, proto in canon:
            for (o_off, o_sz), o_proto in self._protocols.items():
                if (o_off, o_sz) not in self._partition_ranges:
                    if off < o_off + o_sz and o_off < off + sz and ((off, sz, proto) != (o_off, o_sz, o_proto)):
                        self.verify_protocols(canon)
        # Allocate disjoint 64B-aligned persistent slice within [0, SHMEM_PREFIX_BYTES).
        has_conflict_at_zero = any(
            off < o_off + o_sz and o_off < off + sz and ((off, sz, proto) != (o_off, o_sz, o_proto))
            for off, sz, proto in canon
            for (o_off, o_sz), o_proto in self._protocols.items()
        )
        if has_conflict_at_zero:
            next_end = max((o_off + o_sz for o_off, o_sz in self._protocols), default=0)
            base_off = _align_up(next_end, 64)
        else:
            base_off = 0
        req_end = base_off + max(int(persistent_bytes), max((off + sz for off, sz, _ in canon), default=0))
        if req_end > SHMEM_PREFIX_BYTES:
            raise ValueError(
                f"SHMEM_PERSISTENT prefix overflow: partitioned end {req_end}B > SHMEM_PREFIX_BYTES ({SHMEM_PREFIX_BYTES}B)"
            )
        shifted = tuple((off + base_off, sz, proto) for off, sz, proto in canon)
        self.verify_protocols(shifted)
        self._partitions[canon] = base_off
        for off, sz, _ in shifted:
            self._partition_ranges.add((off, sz))
        return self.base_ptr, base_off, self


def _extract_shmem_protocols(launch_spec: LaunchSpec) -> tuple[tuple[int, int, tuple[Any, ...]], ...]:
    """Derive formal persistent SHMEM flag/epoch protocol descriptors (with op geometry & tile_count) from LaunchSpec."""
    all_entries = (
        launch_spec.schedule.aicpu_tasks
        if launch_spec.backend == "aicpu"
        else tuple(e for q in launch_spec.schedule.worker_queues.values() for e in q)
    )
    slot_users: dict[int, set[tuple[str, int]]] = {}
    for entry in all_entries:
        vid = str(getattr(entry, "variant_id", ""))
        tcnt = int(getattr(entry, "tile_count", 0))
        for sid in getattr(entry, "io_slots", ()):
            slot_users.setdefault(int(sid), set()).add((vid, tcnt))
    protos: list[tuple[int, int, tuple[Any, ...]]] = []
    for sid, (pool, offset, nbytes) in sorted(launch_spec.slot_offsets.items()):
        if pool is MemoryPool.SHMEM_PERSISTENT and nbytes > 0 and sid not in launch_spec.slot_roots:
            geom = tuple(sorted(slot_users.get(int(sid), ())))
            protos.append((int(offset), int(nbytes), ("v3_shmem_persistent", launch_spec.backend, geom, int(nbytes))))
    return tuple(protos)


def make_torch_arena_allocator(
    device: str = "cpu",
    *,
    shmem_heap: Optional[SymmetricShmemArena] = None,
    allow_host_shmem_staging: bool = False,
) -> Callable[[LaunchSpec], PoolArenaLayout]:
    """Create a real torch.Tensor-backed GM + control allocator with strict symmetric SHMEM enforcement.

    - GM pools (PERSISTENT_GM, RECYCLABLE_GM) and control tables allocate real ``torch.empty`` tensors
      on ``device`` sized to exact 64B per-entry hardware alignment.
    - SHMEM pools (SHMEM_PERSISTENT, SHMEM_RECYCLABLE) NEVER fall back to ordinary ``torch.empty`` on
      NPU and NEVER bridge legacy ShmemHeap wrappers: they require an explicit initialized
      ``SymmetricShmemArena`` and enforce ``verify_protocols()`` on every formal bind.
      On CPU host tests, ordinary staging is permitted only when ``allow_host_shmem_staging=True``.
    """
    dev = str(device)
    is_npu = dev.startswith("npu")

    def _allocate(launch_spec: LaunchSpec) -> PoolArenaLayout:
        import torch

        bases: dict[MemoryPool, int] = {}
        sizes: dict[MemoryPool, int] = {}
        owners: dict[MemoryPool, Any] = {}
        for pool in (MemoryPool.PERSISTENT_GM, MemoryPool.RECYCLABLE_GM):
            req = int(launch_spec.pool_bytes.get(pool, 0))
            if req <= 0:
                continue
            buf = torch.empty((_align_up(req, 64),), dtype=torch.uint8, device=dev)
            bases[pool] = int(buf.data_ptr())
            sizes[pool] = req
            owners[pool] = buf

        # Single symmetric heap layout matching planning/memory.py:
        # SHMEM_PERSISTENT occupies [0, SHMEM_PREFIX_BYTES); SHMEM_RECYCLABLE offsets
        # already start at SHMEM_PREFIX_BYTES relative to shmem_base (never double-offset!).
        shmem_pers_req = int(launch_spec.pool_bytes.get(MemoryPool.SHMEM_PERSISTENT, 0))
        shmem_recy_req = int(launch_spec.pool_bytes.get(MemoryPool.SHMEM_RECYCLABLE, 0))
        if shmem_pers_req > SHMEM_PREFIX_BYTES:
            raise ValueError(
                f"SHMEM_PERSISTENT ({shmem_pers_req}B) exceeds SHMEM_PREFIX_BYTES ({SHMEM_PREFIX_BYTES}B)"
            )
        shmem_total = max(shmem_pers_req, shmem_recy_req)
        if shmem_total > 0:
            pers_base_offset = 0
            if shmem_heap is not None:
                if not isinstance(shmem_heap, SymmetricShmemArena):
                    raise TypeError(
                        f"shmem_heap must be a SymmetricShmemArena (legacy ShmemHeap bridges forbidden), "
                        f"got {type(shmem_heap).__name__}"
                    )
                protocols = _extract_shmem_protocols(launch_spec)
                shmem_base, pers_base_offset, shmem_owner = shmem_heap.bind_persistent_partition(
                    shmem_pers_req, shmem_total, protocols=protocols
                )
            elif not is_npu and allow_host_shmem_staging:
                # Explicit CPU-only dry-run lowering staging with zeroed sync/epoch prefix.
                shmem_buf = torch.zeros((_align_up(shmem_total, 64),), dtype=torch.uint8, device="cpu")
                shmem_base, shmem_owner = int(shmem_buf.data_ptr()), shmem_buf
            else:
                raise RuntimeError(
                    f"SHMEM pools require {shmem_total}B on device={dev!r}; supply an initialized "
                    "SymmetricShmemArena (aclshmem_create_tensor). "
                    "Ordinary torch.empty is forbidden for SHMEM."
                )
            if shmem_pers_req > 0:
                bases[MemoryPool.SHMEM_PERSISTENT] = shmem_base + pers_base_offset
                sizes[MemoryPool.SHMEM_PERSISTENT] = shmem_pers_req
                owners[MemoryPool.SHMEM_PERSISTENT] = shmem_owner
            if shmem_recy_req > 0:
                bases[MemoryPool.SHMEM_RECYCLABLE] = shmem_base
                sizes[MemoryPool.SHMEM_RECYCLABLE] = shmem_recy_req
                owners[MemoryPool.SHMEM_RECYCLABLE] = shmem_owner

        all_entries = (
            launch_spec.schedule.aicpu_tasks
            if launch_spec.backend == "aicpu"
            else tuple(e for q in launch_spec.schedule.worker_queues.values() for e in q)
        )
        # Exact 64B-aligned per-task ios_words and per-unique-blob args_buf matching lower_decentralized_tables().
        ios_words_cap = max(8, sum(((len(t.io_slots) + 7) // 8) * 8 for t in all_entries if t.io_slots))
        ios_bytes = max(64, ios_words_cap * 8)
        unique_args = list(dict.fromkeys(t.args_bytes for t in all_entries if t.args_bytes))
        args_bytes = max(64, sum(_align_up(len(ab), 64) for ab in unique_args))
        control_ios_buf = torch.zeros((_align_up(ios_bytes, 64),), dtype=torch.uint8, device=dev)
        control_args_buf = torch.zeros((_align_up(args_bytes, 64),), dtype=torch.uint8, device=dev)
        owners[MemoryPool.EXTERNAL] = (control_ios_buf, control_args_buf)
        return PoolArenaLayout(
            pool_bases=bases,
            pool_sizes=sizes,
            pool_owners=owners,
            control_ios_base=int(control_ios_buf.data_ptr()),
            control_args_base=int(control_args_buf.data_ptr()),
        )

    return _allocate


def resolve_all_slot_pointers(
    launch_spec: LaunchSpec,
    binding_table: Mapping[int, BufferBinding],
    arena_layout: PoolArenaLayout,
) -> dict[int, int]:
    """Resolve every LaunchSpec slot ID (external roots, bound weights, derived views, managed GM/SHMEM) to uint64 ptr."""
    weight_set = frozenset(launch_spec.weight_slots)
    resolved: dict[int, int] = {}
    for sid, (pool, offset, nbytes) in launch_spec.slot_offsets.items():
        if sid in launch_spec.slot_roots:
            root_sid, byte_off = launch_spec.slot_roots[sid]
            root_pool = launch_spec.slot_offsets[root_sid][0]
            if root_pool is MemoryPool.EXTERNAL or root_sid in weight_set:
                if root_sid not in binding_table:
                    raise ValueError(f"missing bound root for view slot {sid} (root={root_sid})")
                expected_ptr = int(binding_table[root_sid].data_ptr) + int(byte_off)
                if sid in binding_table and binding_table[sid].data_ptr != expected_ptr:
                    raise ValueError(
                        f"derived view slot {sid} pointer {binding_table[sid].data_ptr:#x} != "
                        f"root {root_sid} + {byte_off} ({expected_ptr:#x})"
                    )
                resolved[sid] = expected_ptr
                continue
        if pool is MemoryPool.EXTERNAL or sid in weight_set:
            if sid not in binding_table:
                kind = "weight" if sid in weight_set else "external"
                raise ValueError(f"missing {kind} binding for slot {sid}")
            resolved[sid] = int(binding_table[sid].data_ptr)
        else:
            if pool not in arena_layout.pool_bases:
                raise ValueError(f"missing managed arena base for pool {pool.name} (needed by slot {sid})")
            pool_size = arena_layout.pool_sizes.get(pool, 0)
            if offset < 0 or offset + nbytes > pool_size:
                raise ValueError(
                    f"slot {sid} [{offset}, {offset + nbytes}) exceeds {pool.name} arena size {pool_size}"
                )
            resolved[sid] = int(arena_layout.pool_bases[pool]) + int(offset)

    # Verify view consistency across both bound and managed roots.
    for view_sid, (root_sid, byte_off) in launch_spec.slot_roots.items():
        if view_sid in resolved and root_sid in resolved:
            expected = resolved[root_sid] + byte_off
            if resolved[view_sid] != expected:
                raise ValueError(
                    f"slot {view_sid} ptr {resolved[view_sid]:#x} disagrees with root {root_sid}+{byte_off} ({expected:#x})"
                )

    for sid, ptr in resolved.items():
        if ptr <= 0 or ptr >= (1 << 64):
            raise ValueError(f"resolved invalid pointer {ptr:#x} for slot {sid}")
    return resolved


@dataclass(frozen=True)
class DecentralizedDeviceTables:
    """Packed static-queue GM control tables matching Ascend 950 decentralized_worker_kernel ABI."""

    launch_mode: Literal["mix", "pure_aiv"]
    completion_mode: Literal["per_role", "mix_leader"]
    num_core_groups: int
    num_workers: int
    num_completion_slots: int
    worker_queues: tuple[tuple[int, ...], ...]
    worker_queue_offsets: tuple[int, ...]
    worker_queue_counts: tuple[int, ...]
    task_table_rows: tuple[tuple[int, int, int, int, int, int, int, int], ...]
    dep_slots: tuple[int, ...]
    ios_words: tuple[int, ...]
    args_blob: bytes
    task_slots: Mapping[int, tuple[int, ...]]
    task_ios_offsets: Mapping[int, int]
    task_args_offsets: Mapping[int, int]
    ios_base_addr: int
    args_base_addr: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_slots", MappingProxyType(dict(self.task_slots)))
        object.__setattr__(self, "task_ios_offsets", MappingProxyType(dict(self.task_ios_offsets)))
        object.__setattr__(self, "task_args_offsets", MappingProxyType(dict(self.task_args_offsets)))


def lower_decentralized_tables(
    launch_spec: LaunchSpec,
    slot_pointers: Mapping[int, int],
    *,
    ios_base_addr: int = 0x6000_0000,
    args_base_addr: int = 0x7000_0000,
    prune_redundant_deps: bool = True,
) -> DecentralizedDeviceTables:
    """Lower a decentralized LaunchSpec + concrete slot pointers into hardware-exact 8-word device tables."""
    if launch_spec.backend != "decentralized":
        raise ValueError(f"lower_decentralized_tables requires backend='decentralized', got {launch_spec.backend!r}")

    proj = project_physical_worker_queues(launch_spec.schedule)
    num_variants = len(launch_spec.linked_artifacts)

    # Deduplicate task ios arrays (64B-aligned) and args blobs (64B-aligned) across 3 MIX projections.
    ios_words: list[int] = []
    args_buf = bytearray()
    args_cache: dict[bytes, int] = {}
    task_ios_offset: dict[int, int] = {}
    task_args_offset: dict[int, int] = {}

    entries_by_tid: dict[int, Any] = {}
    for entries in launch_spec.schedule.worker_queues.values():
        for entry in entries:
            entries_by_tid[entry.task_id] = entry

    for tid in launch_spec.schedule.ordered_task_ids:
        entry = entries_by_tid[tid]
        if entry.io_slots:
            pad = (-len(ios_words)) % 8
            if pad:
                ios_words.extend((0,) * pad)
            task_ios_offset[tid] = len(ios_words)
            for sid in entry.io_slots:
                if sid not in slot_pointers:
                    raise ValueError(f"task {tid} references unresolved io_slot {sid}")
                ptr_val = int(slot_pointers[sid])
                if not (0 < ptr_val < (1 << 64)):
                    raise ValueError(f"task {tid} io_slot {sid} has invalid pointer {ptr_val:#x}")
                ios_words.append(ptr_val)
        else:
            task_ios_offset[tid] = -1

        if entry.args_bytes:
            cached_off = args_cache.get(entry.args_bytes)
            if cached_off is None:
                aligned = _align_up(len(args_buf), 64)
                if aligned > len(args_buf):
                    args_buf.extend(b"\x00" * (aligned - len(args_buf)))
                cached_off = len(args_buf)
                args_buf.extend(entry.args_bytes)
                args_cache[entry.args_bytes] = cached_off
            task_args_offset[tid] = cached_off
        else:
            task_args_offset[tid] = -1

    if not ios_words:
        ios_words.append(0)
    if not args_buf:
        args_buf.append(0)

    # Map every completion slot -> (producer_worker_idx, producer_queue_pos).
    slot_producer: dict[int, tuple[int, int]] = {}
    for w_idx, w_list in enumerate(proj.worker_entries):
        for p_q, (_entry, pub_slot, _role_idx) in enumerate(w_list):
            if pub_slot >= 0:
                slot_producer[int(pub_slot)] = (w_idx, p_q)

    worker_offsets: list[int] = []
    worker_counts: list[int] = []
    task_rows: list[tuple[int, int, int, int, int, int, int, int]] = []
    dep_list: list[int] = []
    dep_cache: dict[tuple[int, ...], tuple[int, int]] = {}
    published_slots: set[int] = set()

    for w_idx, w_list in enumerate(proj.worker_entries):
        worker_offsets.append(len(task_rows))
        worker_counts.append(len(w_list))
        observed_frontier: dict[int, int] = {}
        for entry, pub_slot, _role_idx in w_list:
            if not (0 <= entry.variant_idx < num_variants):
                raise ValueError(
                    f"task {entry.task_id} variant_idx={entry.variant_idx} out of [0, {num_variants})"
                )
            if prune_redundant_deps:
                best_by_worker: dict[int, tuple[int, int]] = {}
                for dep_tid in entry.wait_tasks:
                    for raw_s in proj.task_slots[dep_tid]:
                        s = int(raw_s)
                        p_w, p_q = slot_producer[s]
                        if p_w == w_idx:
                            continue
                        if p_q <= observed_frontier.get(p_w, -1):
                            continue
                        cur = best_by_worker.get(p_w)
                        if cur is None or p_q > cur[0]:
                            best_by_worker[p_w] = (p_q, s)
                kept_slots = tuple(sorted(slot for _, slot in best_by_worker.values()))
                for p_w, (p_q, _) in best_by_worker.items():
                    if p_q > observed_frontier.get(p_w, -1):
                        observed_frontier[p_w] = p_q
            else:
                kept_slots = tuple(int(s) for dep_tid in entry.wait_tasks for s in proj.task_slots[dep_tid])

            if not kept_slots:
                dep_start, dep_end = 0, 0
            else:
                cached_dep = dep_cache.get(kept_slots)
                if cached_dep is None:
                    dep_start = len(dep_list)
                    dep_list.extend(kept_slots)
                    dep_end = len(dep_list)
                    dep_cache[kept_slots] = (dep_start, dep_end)
                else:
                    dep_start, dep_end = cached_dep

            ios_off = task_ios_offset[entry.task_id]
            ios_ptr = _pointer_as_i64(ios_base_addr + ios_off * 8) if ios_off >= 0 else 0
            args_off = task_args_offset[entry.task_id]
            args_ptr = _pointer_as_i64(args_base_addr + args_off) if args_off >= 0 else 0

            if pub_slot >= 0:
                if pub_slot >= proj.num_completion_slots:
                    raise ValueError(f"task {entry.task_id} out-of-range pub_slot {pub_slot}")
                if pub_slot in published_slots:
                    raise ValueError(f"duplicate publisher for completion slot {pub_slot}")
                published_slots.add(pub_slot)

            task_rows.append((
                int(entry.variant_idx),
                ios_ptr,
                args_ptr,
                int(entry.tile_id),
                int(entry.tile_count),
                dep_start,
                dep_end,
                int(pub_slot),
            ))

    if len(task_rows) != sum(worker_counts):
        raise ValueError("packed decentralized task_table row count mismatch")
    if proj.num_completion_slots > 0 and len(published_slots) != proj.num_completion_slots:
        raise ValueError(
            f"published {len(published_slots)} completion slots != expected {proj.num_completion_slots}"
        )

    if not task_rows:
        task_rows.append((0,) * _TASK_STRIDE_U64)
    if not dep_list:
        dep_list.append(0)

    tables = DecentralizedDeviceTables(
        launch_mode=proj.launch_mode,
        completion_mode=proj.completion_mode,
        num_core_groups=proj.num_core_groups,
        num_workers=proj.num_workers,
        num_completion_slots=proj.num_completion_slots,
        worker_queues=proj.worker_queues,
        worker_queue_offsets=tuple(worker_offsets),
        worker_queue_counts=tuple(worker_counts),
        task_table_rows=tuple(task_rows),
        dep_slots=tuple(dep_list),
        ios_words=tuple(ios_words),
        args_blob=bytes(args_buf),
        task_slots=proj.task_slots,
        task_ios_offsets=task_ios_offset,
        task_args_offsets=task_args_offset,
        ios_base_addr=int(ios_base_addr),
        args_base_addr=int(args_base_addr),
    )
    validate_decentralized_tables(tables, launch_spec)
    return tables


def validate_decentralized_tables(tables: DecentralizedDeviceTables, launch_spec: LaunchSpec) -> None:
    """Verify structural and ABI invariants on packed DecentralizedDeviceTables."""
    num_variants = len(launch_spec.linked_artifacts)
    entries_by_tid: dict[int, Any] = {}
    for entries in launch_spec.schedule.worker_queues.values():
        for entry in entries:
            entries_by_tid[entry.task_id] = entry

    if len(tables.worker_queue_offsets) != tables.num_workers or len(tables.worker_queue_counts) != tables.num_workers:
        raise ValueError("worker queue header length mismatch")
    if len(tables.worker_queues) != tables.num_workers:
        raise ValueError("worker_queues tuple length mismatch")

    role_counts: dict[int, int] = {}
    published_slots: set[int] = set()
    for w_idx in range(tables.num_workers):
        start = tables.worker_queue_offsets[w_idx]
        cnt = tables.worker_queue_counts[w_idx]
        q_tids = tables.worker_queues[w_idx]
        if len(q_tids) != cnt:
            raise ValueError(f"worker {w_idx} queue length {len(q_tids)} != count {cnt}")
        for pos, tid in enumerate(q_tids):
            entry = entries_by_tid[tid]
            row = tables.task_table_rows[start + pos]
            if len(row) != _TASK_STRIDE_U64:
                raise ValueError(f"task row stride {len(row)} != {_TASK_STRIDE_U64}")
            v_idx, _ios_ptr, _args_ptr, tile_id, tile_cnt, dep_start, dep_end, pub_slot = row
            if not (0 <= v_idx < num_variants) or v_idx != entry.variant_idx:
                raise ValueError(f"task {tid} variant_idx mismatch: {v_idx} != {entry.variant_idx}")
            if tile_id != entry.tile_id or tile_cnt != entry.tile_count:
                raise ValueError(f"task {tid} tile bounds mismatch in packed table")
            if not (0 <= dep_start <= dep_end <= len(tables.dep_slots)):
                raise ValueError(f"task {tid} invalid dep range [{dep_start}, {dep_end})")
            for s in tables.dep_slots[dep_start:dep_end]:
                if not (0 <= s < tables.num_completion_slots):
                    raise ValueError(f"task {tid} out-of-range dep_slot {s}")
            if pub_slot >= 0:
                if pub_slot >= tables.num_completion_slots or pub_slot in published_slots:
                    raise ValueError(f"task {tid} invalid or duplicate pub_slot {pub_slot}")
                published_slots.add(pub_slot)
            role_counts[tid] = role_counts.get(tid, 0) + 1

    for tid, entry in entries_by_tid.items():
        expected_proj = 3 if entry.role == "mix" else 1
        if role_counts.get(tid, 0) != expected_proj:
            raise ValueError(
                f"task {tid} (role={entry.role!r}) projected {role_counts.get(tid, 0)} times, expected {expected_proj}"
            )
    if tables.num_completion_slots > 0 and len(published_slots) != tables.num_completion_slots:
        raise ValueError("completion slot publication coverage mismatch")


@dataclass(frozen=True)
class AicpuDeviceTables:
    """Packed central AICPU scheduler tables matching MegaKernelDriver / driver.cpp ABI.

    ``dispatch_types``, ``op_kernel_types``, ``op_tiling_payloads``, and ``op_io_pointers``
    are strictly dense per-Op tables of length ``num_ops`` (matching driver.cpp:376-394,830-852,1352-1359).
    """

    num_tasks: int
    num_ops: int
    task_ids: tuple[int, ...]
    op_ids: tuple[int, ...]
    variant_indices: tuple[int, ...]
    core_modes: tuple[int, ...]
    tile_ids: tuple[int, ...]
    tile_counts: tuple[int, ...]
    dep_offsets: tuple[int, ...]
    dep_predecessors: tuple[int, ...]
    io_offsets: tuple[int, ...]
    io_pointers: tuple[int, ...]
    args_offsets: tuple[int, ...]
    args_lengths: tuple[int, ...]
    args_blob: bytes
    op_kernel_types: tuple[int, ...]
    dispatch_types: tuple[int, ...]
    op_tiling_payloads: tuple[bytes, ...] = ()
    op_io_pointers: tuple[tuple[int, ...], ...] = ()
    dynamic_expert_skip_ops: tuple[int, ...] = ()
    exported_libraries: tuple[str, ...] = ()


def lower_aicpu_tables(
    launch_spec: LaunchSpec,
    slot_pointers: Mapping[int, int],
) -> AicpuDeviceTables:
    """Lower an AICPU LaunchSpec + concrete slot pointers into driver.cpp-compatible tables."""
    if launch_spec.backend != "aicpu":
        raise ValueError(f"lower_aicpu_tables requires backend='aicpu', got {launch_spec.backend!r}")

    aicpu_tasks = launch_spec.schedule.aicpu_tasks
    num_variants = len(launch_spec.linked_artifacts)
    tid_to_pos = {entry.task_id: idx for idx, entry in enumerate(aicpu_tasks)}

    task_ids: list[int] = []
    op_ids: list[int] = []
    variant_indices: list[int] = []
    core_modes: list[int] = []
    tile_ids: list[int] = []
    tile_counts: list[int] = []
    dep_offsets: list[int] = [0]
    dep_preds: list[int] = []
    io_offsets: list[int] = [0]
    io_ptrs: list[int] = []
    args_offsets: list[int] = []
    args_lengths: list[int] = []
    args_buf = bytearray()
    args_cache: dict[bytes, int] = {}

    # Per-Op driver.cpp tables indexed densely by op_id in [0, num_ops).
    op_dispatch_map: dict[int, int] = {}
    op_kt_map: dict[int, int] = {}
    op_tiling_map: dict[int, bytes] = {}
    op_io_map: dict[int, tuple[int, ...]] = {}

    for idx, entry in enumerate(aicpu_tasks):
        if not (0 <= entry.variant_idx < num_variants):
            raise ValueError(f"task {entry.task_id} variant_idx={entry.variant_idx} out of [0, {num_variants})")
        oid = int(entry.op_id)
        if oid < 0:
            raise ValueError(f"task {entry.task_id} has negative op_id={oid}")
        kt = _CORE_MODE_TO_KERNEL_TYPE[entry.core_mode]
        task_ids.append(int(entry.task_id))
        op_ids.append(oid)
        variant_indices.append(int(entry.variant_idx))
        core_modes.append(kt)
        tile_ids.append(int(entry.tile_id))
        tile_counts.append(int(entry.tile_count))

        for wt in entry.wait_tasks:
            if wt not in tid_to_pos or tid_to_pos[wt] >= idx:
                raise ValueError(f"AICPU task {entry.task_id} waits on non-preceding task {wt}")
            dep_preds.append(tid_to_pos[wt])
        dep_offsets.append(len(dep_preds))

        task_io_ptrs: list[int] = []
        for sid in entry.io_slots:
            if sid not in slot_pointers:
                raise ValueError(f"AICPU task {entry.task_id} references unresolved io_slot {sid}")
            ptr_val = int(slot_pointers[sid])
            io_ptrs.append(ptr_val)
            task_io_ptrs.append(ptr_val)
        io_offsets.append(len(io_ptrs))

        if oid in op_dispatch_map:
            if op_dispatch_map[oid] != int(entry.variant_idx):
                raise ValueError(f"op {oid} has conflicting variant_idx across tiles")
            if op_kt_map[oid] != kt:
                raise ValueError(f"op {oid} has conflicting kernel_type across tiles")
        else:
            op_dispatch_map[oid] = int(entry.variant_idx)
            op_kt_map[oid] = kt
            op_tiling_map[oid] = bytes(entry.args_bytes)
            op_io_map[oid] = tuple(task_io_ptrs)

        if entry.args_bytes:
            cached = args_cache.get(entry.args_bytes)
            if cached is None:
                aligned = _align_up(len(args_buf), 64)
                if aligned > len(args_buf):
                    args_buf.extend(b"\x00" * (aligned - len(args_buf)))
                cached = len(args_buf)
                args_buf.extend(entry.args_bytes)
                args_cache[entry.args_bytes] = cached
            args_offsets.append(cached)
            args_lengths.append(len(entry.args_bytes))
        else:
            args_offsets.append(-1)
            args_lengths.append(0)

    num_ops = (max(op_dispatch_map) + 1) if op_dispatch_map else 0
    if len(op_dispatch_map) != num_ops:
        missing = sorted(set(range(num_ops)) - set(op_dispatch_map))
        raise ValueError(f"AICPU op_ids must be dense [0, {num_ops}), missing {missing}")

    dispatch_types = tuple(op_dispatch_map[i] for i in range(num_ops))
    op_kernel_types = tuple(op_kt_map[i] for i in range(num_ops))
    op_tiling_payloads = tuple(op_tiling_map[i] for i in range(num_ops))
    op_io_pointers = tuple(op_io_map[i] for i in range(num_ops))
    dynamic_expert_skip_ops = tuple(
        i
        for i in range(num_ops)
        if launch_spec.linked_artifacts[dispatch_types[i]].dynamic_expert_skip
    )
    exported_libraries = tuple(
        sorted({a.library_path for a in launch_spec.linked_artifacts if a.library_path})
    )

    tables = AicpuDeviceTables(
        num_tasks=len(aicpu_tasks),
        num_ops=num_ops,
        task_ids=tuple(task_ids),
        op_ids=tuple(op_ids),
        variant_indices=tuple(variant_indices),
        core_modes=tuple(core_modes),
        tile_ids=tuple(tile_ids),
        tile_counts=tuple(tile_counts),
        dep_offsets=tuple(dep_offsets),
        dep_predecessors=tuple(dep_preds),
        io_offsets=tuple(io_offsets),
        io_pointers=tuple(io_ptrs),
        args_offsets=tuple(args_offsets),
        args_lengths=tuple(args_lengths),
        args_blob=bytes(args_buf),
        op_kernel_types=op_kernel_types,
        dispatch_types=dispatch_types,
        op_tiling_payloads=op_tiling_payloads,
        op_io_pointers=op_io_pointers,
        dynamic_expert_skip_ops=dynamic_expert_skip_ops,
        exported_libraries=exported_libraries,
    )
    validate_aicpu_tables(tables, launch_spec)
    return tables


def validate_aicpu_tables(tables: AicpuDeviceTables, launch_spec: LaunchSpec) -> None:
    """Verify CSR acyclicity, dense per-Op driver.cpp ABI, variant bounds, and payload integrity."""
    n = tables.num_tasks
    if n != len(launch_spec.schedule.aicpu_tasks):
        raise ValueError("AICPU task count mismatch")
    if len(tables.dep_offsets) != n + 1 or len(tables.io_offsets) != n + 1:
        raise ValueError("AICPU CSR offset length mismatch")
    num_ops = tables.num_ops
    if len(tables.dispatch_types) != num_ops or len(tables.op_kernel_types) != num_ops:
        raise ValueError("AICPU dispatch_types and op_kernel_types must cover every op [0, num_ops)")
    if len(tables.op_tiling_payloads) != num_ops or len(tables.op_io_pointers) != num_ops:
        raise ValueError("AICPU per-op tiling/IO tables must cover every op [0, num_ops)")
    num_variants = len(launch_spec.linked_artifacts)
    for oid in range(num_ops):
        dt = tables.dispatch_types[oid]
        if not (0 <= dt < num_variants):
            raise ValueError(f"AICPU op {oid} dispatch_type={dt} out of [0, {num_variants})")
        if tables.op_kernel_types[oid] not in (0, 1, 2):
            raise ValueError(f"AICPU op {oid} invalid kernel_type={tables.op_kernel_types[oid]}")
    for i in range(n):
        oid = tables.op_ids[i]
        if not (0 <= oid < num_ops):
            raise ValueError(f"AICPU task index {i} invalid op_id {oid}")
        if tables.variant_indices[i] != tables.dispatch_types[oid]:
            raise ValueError(
                f"AICPU task index {i} variant_idx {tables.variant_indices[i]} != dispatch_types[{oid}]"
            )
        if tables.core_modes[i] != tables.op_kernel_types[oid]:
            raise ValueError(
                f"AICPU task index {i} core_mode {tables.core_modes[i]} != op_kernel_types[{oid}]"
            )
        for pred in tables.dep_predecessors[tables.dep_offsets[i] : tables.dep_offsets[i + 1]]:
            if not (0 <= pred < i):
                raise ValueError(f"AICPU CSR topological inversion: pred={pred} >= task={i}")
        for ptr in tables.io_pointers[tables.io_offsets[i] : tables.io_offsets[i + 1]]:
            if ptr <= 0 or ptr >= (1 << 64):
                raise ValueError(f"AICPU task index {i} invalid io pointer {ptr:#x}")


@dataclass(frozen=True)
class PreparedLaunchImage:
    """Complete lowered execution artifact ready for device launch or Host verification."""

    backend: Literal["aicpu", "decentralized"]
    image_identity: str
    arena_layout: PoolArenaLayout
    slot_pointers: Mapping[int, int]
    worker_source: str
    compiled_image: Any = None
    decentralized_tables: Optional[DecentralizedDeviceTables] = None
    aicpu_tables: Optional[AicpuDeviceTables] = None

    @property
    def op_len(self) -> int:
        if self.aicpu_tables is not None:
            return len(self.aicpu_tables.dispatch_types)
        if self.decentralized_tables is not None:
            return len(self.decentralized_tables.task_table_rows)
        return 0

    @property
    def block_dim(self) -> int:
        if isinstance(self.compiled_image, CompiledImage) and self.compiled_image.block_dim > 0:
            return self.compiled_image.block_dim
        if self.decentralized_tables is not None:
            t = self.decentralized_tables
            return t.num_core_groups if t.launch_mode == "mix" else t.num_workers
        return 0

    def runtime_report(self) -> dict[str, Any]:
        return {
            "graph_id": self.image_identity,
            "image_identity": self.image_identity,
            "backend": self.backend,
            "op_len": self.op_len,
            "block_dim": self.block_dim,
            "device_graphs": 1,
        }

    def compilation_report(self) -> dict[str, Any]:
        if isinstance(self.compiled_image, CompiledImage):
            return self.compiled_image.compilation_report()
        return {
            "image_identity": self.image_identity,
            "backend": self.backend,
            "executable": callable(self.compiled_image),
        }

    def __post_init__(self) -> None:
        object.__setattr__(self, "slot_pointers", MappingProxyType(dict(self.slot_pointers)))


def _materialize_decentralized_control_buffers(
    layout: PoolArenaLayout,
    dec_tables: DecentralizedDeviceTables,
) -> None:
    """Write encoded ios_words and args_blob directly into the allocated control buffers."""
    ext_owner = layout.pool_owners.get(MemoryPool.EXTERNAL)
    if not (isinstance(ext_owner, tuple) and len(ext_owner) == 2):
        return
    ios_buf, args_buf = ext_owner
    if not (hasattr(ios_buf, "data_ptr") and hasattr(args_buf, "data_ptr")):
        return
    import torch

    ios_raw = struct.pack(f"<{len(dec_tables.ios_words)}Q", *dec_tables.ios_words)
    if len(ios_raw) > int(ios_buf.numel()):
        raise ValueError(
            f"control_ios_buf capacity {ios_buf.numel()}B < encoded ios_words {len(ios_raw)}B"
        )
    if len(dec_tables.args_blob) > int(args_buf.numel()):
        raise ValueError(
            f"control_args_buf capacity {args_buf.numel()}B < encoded args_blob {len(dec_tables.args_blob)}B"
        )
    if int(ios_buf.data_ptr()) != int(dec_tables.ios_base_addr):
        raise ValueError(
            f"control_ios_buf ptr {ios_buf.data_ptr():#x} != task_table ios_base_addr {dec_tables.ios_base_addr:#x}"
        )
    if int(args_buf.data_ptr()) != int(dec_tables.args_base_addr):
        raise ValueError(
            f"control_args_buf ptr {args_buf.data_ptr():#x} != task_table args_base_addr {dec_tables.args_base_addr:#x}"
        )
    ios_src = torch.frombuffer(bytearray(ios_raw), dtype=torch.uint8)
    ios_buf[: len(ios_raw)].copy_(ios_src.to(device=ios_buf.device))
    args_src = torch.frombuffer(bytearray(dec_tables.args_blob), dtype=torch.uint8)
    args_buf[: len(dec_tables.args_blob)].copy_(args_src.to(device=args_buf.device))


def _row_major_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= max(1, int(shape[i]))
    return tuple(strides)


def serialize_launch_spec_opgraph(
    launch_spec: LaunchSpec,
    slot_pointers: Mapping[int, int],
) -> bytes:
    """Serialize an AICPU LaunchSpec + resolved slot pointers to native binary OPGRAPH\\0 wire format.

    Matches ``include/TritonDistributed/OpGraph.h`` (preserving real tensor shapes, strides, dtypes,
    and input/output/workspace port roles required by ``driver.cpp::prepareInactiveExperts``).
    """
    if launch_spec.backend != "aicpu":
        raise ValueError(f"serialize_launch_spec_opgraph requires backend='aicpu', got {launch_spec.backend!r}")

    if not launch_spec.logical_tensors or not launch_spec.op_io_roles:
        raise ValueError(
            "serialize_launch_spec_opgraph requires LaunchSpec.logical_tensors and LaunchSpec.op_io_roles"
        )
    tensor_records = list(launch_spec.logical_tensors)

    tasks_by_op: dict[int, list[Any]] = {}
    task_to_op: dict[int, int] = {}
    for entry in launch_spec.schedule.aicpu_tasks:
        tasks_by_op.setdefault(int(entry.op_id), []).append(entry)
        task_to_op[int(entry.task_id)] = int(entry.op_id)
    sorted_op_ids = sorted(tasks_by_op)
    op_to_dense = {oid: idx for idx, oid in enumerate(sorted_op_ids)}
    num_ops = len(sorted_op_ids)

    depends_on: list[set[int]] = [set() for _ in range(num_ops)]
    depended_by: list[set[int]] = [set() for _ in range(num_ops)]
    for dense_idx, oid in enumerate(sorted_op_ids):
        for t in tasks_by_op[oid]:
            for dep_tid in t.wait_tasks:
                src_oid = task_to_op.get(int(dep_tid))
                if src_oid is None or src_oid == oid:
                    continue
                src_dense = op_to_dense[src_oid]
                depends_on[dense_idx].add(src_dense)
                depended_by[src_dense].add(dense_idx)

    # Header: magic(8) + endian(1=LE) + reserved(3) + num_tensors(u32) + num_ops(u32) + num_init_data(u32)
    buf = bytearray()
    buf.extend(b"OPGRAPH\x00")
    buf.extend(struct.pack("<BBBBIII", 0, 0, 0, 0, len(tensor_records), num_ops, 0))

    # Logical tensor records preserving exact shape, row-major stride, OpGraph.h DType, and resolved ptr.
    for tid, (sid, shape, dt_code) in enumerate(tensor_records):
        ptr = int(slot_pointers[sid])
        strides = _row_major_strides(shape)
        name_b = f"t{tid}_s{sid}".encode("utf-8")
        buf.extend(struct.pack("<iH", tid, len(name_b)))
        buf.extend(name_b)
        ndim = len(shape)
        buf.extend(struct.pack("<B", ndim))
        if ndim:
            buf.extend(struct.pack(f"<{ndim}q", *shape))
            buf.extend(struct.pack(f"<{ndim}q", *strides))
        # dtype, layout=RowMajor(0), pool_hint=External(2), external_addr=u64
        buf.extend(struct.pack("<BBBQ", int(dt_code), 0, 2, ptr))

    labels_by_op = {int(lbl["op_id"]): lbl for lbl in launch_spec.op_profile_labels}
    for dense_idx, oid in enumerate(sorted_op_ids):
        rep = tasks_by_op[oid][0]
        lbl = labels_by_op.get(dense_idx, {})
        op_type_b = str(lbl.get("operator") or launch_spec.linked_artifacts[rep.variant_idx].symbol).encode("utf-8")
        op_name_b = f"{op_type_b.decode('utf-8')}_{dense_idx}".encode("utf-8")
        if dense_idx >= len(launch_spec.op_io_roles):
            raise ValueError(
                f"LaunchSpec.op_io_roles length {len(launch_spec.op_io_roles)} missing op index {dense_idx}"
            )
        in_tids, out_tids, ws_tids = launch_spec.op_io_roles[dense_idx]
        buf.extend(struct.pack("<iH", dense_idx, len(op_type_b)))
        buf.extend(op_type_b)
        buf.extend(struct.pack("<H", len(op_name_b)))
        buf.extend(op_name_b)
        buf.extend(struct.pack("<I", len(in_tids)))
        if in_tids:
            buf.extend(struct.pack(f"<{len(in_tids)}i", *in_tids))
        buf.extend(struct.pack("<I", len(out_tids)))
        if out_tids:
            buf.extend(struct.pack(f"<{len(out_tids)}i", *out_tids))
        buf.extend(struct.pack("<I", len(ws_tids)))
        if ws_tids:
            buf.extend(struct.pack(f"<{len(ws_tids)}i", *ws_tids))
        buf.extend(struct.pack("<B", 0))  # coarse=0
        # inputShapes: exact shape for each logical input tensor
        buf.extend(struct.pack("<I", len(in_tids)))
        for lt in in_tids:
            shp = tensor_records[lt][1]
            buf.extend(struct.pack("<B", len(shp)))
            if shp:
                buf.extend(struct.pack(f"<{len(shp)}q", *shp))
        deps_sorted = sorted(depends_on[dense_idx])
        deped_sorted = sorted(depended_by[dense_idx])
        buf.extend(struct.pack("<I", len(deps_sorted)))
        if deps_sorted:
            buf.extend(struct.pack(f"<{len(deps_sorted)}i", *deps_sorted))
        buf.extend(struct.pack("<I", len(deped_sorted)))
        if deped_sorted:
            buf.extend(struct.pack(f"<{len(deped_sorted)}i", *deped_sorted))
        buf.extend(struct.pack("<I", 0))  # num_attrs=0

    return bytes(buf)


def serialize_launch_spec_tilegraph(launch_spec: LaunchSpec) -> bytes:
    """Serialize an AICPU LaunchSpec's exact per-op tile counts & task dependencies to binary TILEGRPH v2.

    Matches ``include/TritonDistributed/TileGraph.h`` byte-for-byte so ``driver.cpp::adoptTileGraph()``
    consumes L2's exact tile counts and task edges without falling back to the default 24-tile path.
    """
    if launch_spec.backend != "aicpu":
        raise ValueError(f"serialize_launch_spec_tilegraph requires backend='aicpu', got {launch_spec.backend!r}")

    tasks_by_op: dict[int, list[Any]] = {}
    for entry in launch_spec.schedule.aicpu_tasks:
        tasks_by_op.setdefault(int(entry.op_id), []).append(entry)
    sorted_op_ids = sorted(tasks_by_op)

    nodes: list[tuple[int, int, int, int]] = []
    tid_to_node_id: dict[int, int] = {}
    for dense_op_idx, oid in enumerate(sorted_op_ids):
        op_tasks = sorted(tasks_by_op[oid], key=lambda e: int(e.tile_id))
        for expected_tile, entry in enumerate(op_tasks):
            if int(entry.tile_id) != expected_tile:
                raise ValueError(
                    f"AICPU op {oid} tiles must be contiguous 0..N-1, got tile_id={entry.tile_id} at {expected_tile}"
                )
            nid = len(nodes)
            tid_to_node_id[int(entry.task_id)] = nid
            nodes.append((nid, dense_op_idx, expected_tile, 0))

    edges: list[tuple[int, int]] = []
    for oid in sorted_op_ids:
        for entry in sorted(tasks_by_op[oid], key=lambda e: int(e.tile_id)):
            dst_nid = tid_to_node_id[int(entry.task_id)]
            for dep_tid in entry.wait_tasks:
                src_nid = tid_to_node_id.get(int(dep_tid))
                if src_nid is not None and src_nid != dst_nid:
                    edges.append((src_nid, dst_nid))

    buf = bytearray()
    # Header (24B): magic="TILEGRPH", endian=0, reserved(3), version=2, num_nodes, num_edges
    buf.extend(b"TILEGRPH")
    buf.extend(struct.pack("<BBBBIII", 0, 0, 0, 0, 2, len(nodes), len(edges)))
    for nid, op_id, tile_id, out_idx in nodes:
        buf.extend(struct.pack("<IIIHH", nid, op_id, tile_id, out_idx, 0))
    for src, dst in edges:
        buf.extend(struct.pack("<IIBBBB", src, dst, 0, 0, 0, 0))
    return bytes(buf)


def lower_launch_spec(
    launch_spec: LaunchSpec,
    binding_table: Mapping[int, BufferBinding],
    *,
    arena_layout: Optional[PoolArenaLayout] = None,
    compiled_image: Any = None,
    ios_base_addr: Optional[int] = None,
    args_base_addr: Optional[int] = None,
    worker_source: Optional[str] = None,
) -> PreparedLaunchImage:
    """Deterministically lower a LaunchSpec + BufferBindings into a complete PreparedLaunchImage."""
    layout = arena_layout if arena_layout is not None else allocate_host_arena_layout(launch_spec)
    slot_ptrs = resolve_all_slot_pointers(launch_spec, binding_table, layout)
    worker_src = (
        worker_source if worker_source is not None else generate_backend_kernel_source(launch_spec)
    )
    if launch_spec.backend == "decentralized":
        eff_ios = (
            int(ios_base_addr)
            if ios_base_addr is not None
            else (layout.control_ios_base if layout.control_ios_base is not None else 0x6000_0000)
        )
        eff_args = (
            int(args_base_addr)
            if args_base_addr is not None
            else (layout.control_args_base if layout.control_args_base is not None else 0x7000_0000)
        )
        dec_tables = lower_decentralized_tables(
            launch_spec,
            slot_ptrs,
            ios_base_addr=eff_ios,
            args_base_addr=eff_args,
        )
        if ios_base_addr is None and args_base_addr is None:
            _materialize_decentralized_control_buffers(layout, dec_tables)
        return PreparedLaunchImage(
            backend="decentralized",
            image_identity=launch_spec.image_identity,
            arena_layout=layout,
            slot_pointers=slot_ptrs,
            worker_source=worker_src,
            compiled_image=compiled_image,
            decentralized_tables=dec_tables,
        )
    if launch_spec.backend == "aicpu":
        ac_tables = lower_aicpu_tables(launch_spec, slot_ptrs)
        return PreparedLaunchImage(
            backend="aicpu",
            image_identity=launch_spec.image_identity,
            arena_layout=layout,
            slot_pointers=slot_ptrs,
            worker_source=worker_src,
            compiled_image=compiled_image,
            aicpu_tables=ac_tables,
        )
    raise ValueError(f"unsupported backend: {launch_spec.backend!r}")


@dataclass(frozen=True)
class AicpuDriverLaunchPayload:
    """Exact driver.cpp / MegaKernelLauncher.build submission payload for AICPU backend."""

    image_identity: str
    block_dim: int
    aicpu_block_dim: int
    op_kernel_types: tuple[int, ...]
    dispatch_types: tuple[int, ...]
    op_tiling_payloads: tuple[bytes, ...]
    op_io_pointers: tuple[tuple[int, ...], ...]
    dep_offsets: tuple[int, ...]
    dep_predecessors: tuple[int, ...]
    dynamic_expert_skip_ops: tuple[int, ...]
    exported_libraries: tuple[str, ...]
    kernel_source: str
    op_callbacks: tuple[str, ...] = ()
    expert_skip_groups: tuple[tuple[int, int, int], ...] = ()
    num_experts: int = 0
    skip_steps: int = 0
    moe_experts_per_tile: int = 1
    opgraph_bytes: bytes = b""
    tilegraph_bytes: bytes = b""
    callback_name: str = "libdefault_callback.so"
    external_slot_pointers: Mapping[int, int] = field(default_factory=lambda: MappingProxyType({}))
    external_slot_owners: Mapping[int, Any] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class DecentralizedLaunchPayload:
    """Exact decentralized_worker_kernel grid & table submission payload for static-queue backend."""

    image_identity: str
    launch_mode: Literal["mix", "pure_aiv"]
    completion_mode: Literal["per_role", "mix_leader"]
    grid_dim: int
    num_workers: int
    worker_queue_offsets: tuple[int, ...]
    worker_queue_counts: tuple[int, ...]
    task_table_rows: tuple[tuple[int, int, int, int, int, int, int, int], ...]
    dep_slots: tuple[int, ...]
    ios_words: tuple[int, ...]
    args_blob: bytes
    num_completion_slots: int
    exported_libraries: tuple[str, ...]
    kernel_source: str
    op_symbols: tuple[str, ...] = ()
    slot_stride: int = 16
    use_dcci: bool = True
    enable_task_preload: bool = False
    ios_base_addr: int = 0
    args_base_addr: int = 0
    control_ios_buf: Any = None
    control_args_buf: Any = None


def build_native_launch_payload(
    prepared: PreparedLaunchImage,
    launch_spec: LaunchSpec,
    *,
    bindings: Optional[Mapping[int, BufferBinding]] = None,
    skip_graph_serialization: bool = False,
) -> AicpuDriverLaunchPayload | DecentralizedLaunchPayload:
    """Project a validated PreparedLaunchImage into the exact native device submission payload."""
    exported_libs = tuple(
        sorted({a.library_path for a in launch_spec.linked_artifacts if a.library_path})
    )
    if prepared.backend == "aicpu":
        if prepared.aicpu_tables is None:
            raise ValueError("AICPU PreparedLaunchImage is missing aicpu_tables")
        t = prepared.aicpu_tables
        raw_groups = launch_spec.schedule.control_metadata.get("num_core_groups")
        if raw_groups is None or int(raw_groups) <= 0:
            raise ValueError(
                f"AICPU schedule control_metadata missing positive 'num_core_groups' (got {raw_groups!r})"
            )
        block_dim = int(raw_groups)
        op_callbacks = tuple(
            launch_spec.linked_artifacts[vidx].symbol for vidx in t.dispatch_types
        )
        # Consume exact per-layer (producer, up, down) triples and complete skip_pre_dispatch_ops
        # (including down's terminal consumers such as moe_finalize_routing_v2) from L2 JointPlanner.
        skip_groups = tuple(launch_spec.expert_skip_groups)
        skip_ops = (
            tuple(launch_spec.dynamic_expert_skip_ops)
            if launch_spec.dynamic_expert_skip_ops
            else tuple(sorted({op_idx for (_prod, up, down) in skip_groups for op_idx in range(up, down + 1)}))
        )
        opgraph_bytes = (
            b""
            if skip_graph_serialization
            else serialize_launch_spec_opgraph(launch_spec, prepared.slot_pointers)
        )
        tilegraph_bytes = (
            b"" if skip_graph_serialization else serialize_launch_spec_tilegraph(launch_spec)
        )
        callback_name = "libskip_inactive_callback.so" if skip_groups else "libdefault_callback.so"
        # Project ONLY logical tensor IDs actually referenced by OpHandle IOs (driver.cpp:1996-2009
        # rejects external address updates targeting unused output-only view tensors).
        # For non-zero offset views referenced by an Op IO, slice the root owner tensor so
        # owner.data_ptr() == external_addr matches driver.cpp:1990-1991 strictly.
        used_ltids: set[int] = {
            int(ltid)
            for ins, outs, wss in launch_spec.op_io_roles
            for ltid in (*ins, *outs, *wss)
        }
        rebind_and_weight = set(launch_spec.rebind_slots) | set(launch_spec.weight_slots)
        ext_ptrs: dict[int, int] = {}
        ext_owners: dict[int, Any] = {}
        for ltid, (sid, _shp, _dt) in enumerate(launch_spec.logical_tensors):
            if ltid not in used_ltids:
                continue
            is_ext_root = sid in rebind_and_weight
            is_ext_view = sid in launch_spec.slot_roots and (
                launch_spec.slot_roots[sid][0] in rebind_and_weight
            )
            if not (is_ext_root or is_ext_view):
                continue
            ptr = int(prepared.slot_pointers[sid])
            ext_ptrs[ltid] = ptr
            if bindings is not None:
                b_entry = bindings.get(sid)
                if b_entry is None and sid in launch_spec.slot_roots:
                    b_entry = bindings.get(launch_spec.slot_roots[sid][0])
                if b_entry is not None and b_entry.owner is not None:
                    own = b_entry.owner
                    if sid in launch_spec.slot_roots:
                        _root_sid, rel_off = launch_spec.slot_roots[sid]
                        if rel_off > 0 and hasattr(own, "view") and hasattr(own, "data_ptr") and int(own.data_ptr()) != ptr:
                            import torch

                            nbytes = int(launch_spec.slot_offsets[sid][2])
                            own = own.view(torch.uint8).reshape(-1)[rel_off : rel_off + nbytes]
                    ext_owners[ltid] = own
        return AicpuDriverLaunchPayload(
            image_identity=prepared.image_identity,
            block_dim=block_dim,
            aicpu_block_dim=1,
            op_kernel_types=t.op_kernel_types,
            dispatch_types=t.dispatch_types,
            op_tiling_payloads=t.op_tiling_payloads,
            op_io_pointers=t.op_io_pointers,
            dep_offsets=t.dep_offsets,
            dep_predecessors=t.dep_predecessors,
            dynamic_expert_skip_ops=skip_ops,
            exported_libraries=t.exported_libraries,
            kernel_source=prepared.worker_source,
            op_callbacks=op_callbacks,
            expert_skip_groups=skip_groups,
            num_experts=int(launch_spec.expert_skip_num_experts),
            skip_steps=int(launch_spec.expert_skip_steps),
            moe_experts_per_tile=int(launch_spec.expert_skip_experts_per_tile),
            opgraph_bytes=opgraph_bytes,
            tilegraph_bytes=tilegraph_bytes,
            callback_name=callback_name,
            external_slot_pointers=MappingProxyType(ext_ptrs),
            external_slot_owners=MappingProxyType(ext_owners),
        )
    if prepared.backend == "decentralized":
        if prepared.decentralized_tables is None:
            raise ValueError("Decentralized PreparedLaunchImage is missing decentralized_tables")
        t = prepared.decentralized_tables
        meta = launch_spec.schedule.control_metadata
        grid_dim = t.num_core_groups if t.launch_mode == "mix" else t.num_workers
        op_symbols = tuple(a.symbol for a in launch_spec.linked_artifacts)
        ext_owner = prepared.arena_layout.pool_owners.get(MemoryPool.EXTERNAL)
        ios_buf, args_buf = ext_owner if (isinstance(ext_owner, tuple) and len(ext_owner) == 2) else (None, None)
        return DecentralizedLaunchPayload(
            image_identity=prepared.image_identity,
            launch_mode=t.launch_mode,
            completion_mode=t.completion_mode,
            grid_dim=grid_dim,
            num_workers=t.num_workers,
            worker_queue_offsets=t.worker_queue_offsets,
            worker_queue_counts=t.worker_queue_counts,
            task_table_rows=t.task_table_rows,
            dep_slots=t.dep_slots,
            ios_words=t.ios_words,
            args_blob=t.args_blob,
            num_completion_slots=t.num_completion_slots,
            exported_libraries=exported_libs,
            kernel_source=prepared.worker_source,
            op_symbols=op_symbols,
            slot_stride=16,
            use_dcci=bool(meta.get("use_dcci", True)),
            enable_task_preload=bool(meta.get("enable_task_preload", True)),
            ios_base_addr=t.ios_base_addr,
            args_base_addr=t.args_base_addr,
            control_ios_buf=ios_buf,
            control_args_buf=args_buf,
        )
    raise ValueError(f"unsupported backend: {prepared.backend!r}")


class DeviceBackendExecutor:
    """Production L1-B executor lowering LaunchSpecs to real device tables before hardware dispatch.

    - Always runs full table lowering, pointer resolution, native payload construction,
      and invariant verification on every submit.
    - When ``launch_hook`` is provided (e.g. Host replay harness or custom launcher),
      delegates device submission to ``launch_hook(prepared_image, stream_id)``.
    - Otherwise invokes ``_submit_native_ascend(prepared, payload, stream_id)``, which
      raises ``DeviceUnavailableError`` at the true hardware dispatch boundary on CPU hosts.
    """

    def __init__(
        self,
        *,
        arena_allocator: Optional[Callable[[LaunchSpec], PoolArenaLayout]] = None,
        launch_hook: Optional[Callable[[PreparedLaunchImage, int], Optional[Completion]]] = None,
        launcher_factory: Optional[Callable[[], Any]] = None,
        compile_fn: Optional[Callable[[Any, Any, dict[str, Any]], Any]] = None,
    ) -> None:
        self._arena_allocator = arena_allocator
        self._launch_hook = launch_hook
        self._launcher_factory = launcher_factory
        self._compile_fn = compile_fn
        self._last_prepared_image: Optional[PreparedLaunchImage] = None
        self._last_native_payload: Optional[AicpuDriverLaunchPayload | DecentralizedLaunchPayload] = None
        self._instance_states: dict[int, dict[str, Any]] = {}

    @property
    def last_prepared_image(self) -> Optional[PreparedLaunchImage]:
        return self._last_prepared_image

    @property
    def last_native_payload(self) -> Optional[AicpuDriverLaunchPayload | DecentralizedLaunchPayload]:
        return self._last_native_payload

    def lower(
        self,
        launch_spec: LaunchSpec,
        bindings: Mapping[int, BufferBinding],
        compiled_image: Any = None,
        *,
        arena_layout: Optional[PoolArenaLayout] = None,
        worker_source: Optional[str] = None,
    ) -> PreparedLaunchImage:
        layout = (
            arena_layout
            if arena_layout is not None
            else (
                self._arena_allocator(launch_spec)
                if self._arena_allocator is not None
                else allocate_host_arena_layout(launch_spec)
            )
        )
        return lower_launch_spec(
            launch_spec,
            bindings,
            arena_layout=layout,
            compiled_image=compiled_image,
            worker_source=worker_source,
        )

    @staticmethod
    def _finalize_submission(
        raw_result: Any,
        *,
        prepared: PreparedLaunchImage,
        launch_spec: LaunchSpec,
        stream_id: int,
    ) -> Optional[Completion]:
        """Unify completion/async-handle/arena-owner retention across native and hook launches."""
        pool_owners = tuple(prepared.arena_layout.pool_owners.values())
        if isinstance(raw_result, Completion):
            return Completion(
                generation=raw_result.generation,
                stream_id=raw_result.stream_id,
                backend=raw_result.backend,
                submitted_tasks=raw_result.submitted_tasks,
                image_identity=raw_result.image_identity,
                profile_record=raw_result.profile_record,
                _handle=raw_result._handle,
                _retained_owners=raw_result._retained_owners + pool_owners,
            )
        if isinstance(raw_result, AsyncCompletionHandle):
            return Completion(
                generation=0,
                stream_id=int(stream_id),
                backend=launch_spec.backend,
                submitted_tasks=len(launch_spec.schedule.ordered_task_ids),
                image_identity=launch_spec.image_identity,
                _handle=raw_result,
                _retained_owners=pool_owners,
            )
        if isinstance(raw_result, tuple) and len(raw_result) == 2 and isinstance(raw_result[0], AsyncCompletionHandle):
            handle, meta = raw_result
            extra_ctrl = ()
            if isinstance(meta, Mapping) and "control_tables" in meta:
                extra_ctrl = tuple(meta["control_tables"])
                meta = {k: v for k, v in meta.items() if k != "control_tables"}
            return Completion(
                generation=0,
                stream_id=int(stream_id),
                backend=launch_spec.backend,
                submitted_tasks=len(launch_spec.schedule.ordered_task_ids),
                image_identity=launch_spec.image_identity,
                profile_record=dict(meta) if isinstance(meta, Mapping) else None,
                _handle=handle,
                _retained_owners=pool_owners + extra_ctrl,
            )
        if raw_result is None:
            return None
        if isinstance(raw_result, Mapping):
            return Completion(
                generation=0,
                stream_id=int(stream_id),
                backend=launch_spec.backend,
                submitted_tasks=len(launch_spec.schedule.ordered_task_ids),
                image_identity=launch_spec.image_identity,
                profile_record=dict(raw_result),
                _retained_owners=pool_owners,
            )
        return Completion(
            generation=0,
            stream_id=int(stream_id),
            backend=launch_spec.backend,
            submitted_tasks=len(launch_spec.schedule.ordered_task_ids),
            image_identity=launch_spec.image_identity,
            _retained_owners=pool_owners,
        )

    def _is_native_runtime_active(self) -> bool:
        if self._launcher_factory is not None or self._compile_fn is not None:
            return True
        import os
        import torch

        if os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0" or os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == "":
            return False
        npu_mod = getattr(torch, "npu", None)
        return npu_mod is not None and callable(getattr(npu_mod, "is_available", None)) and bool(npu_mod.is_available())

    def prepare_instance(
        self,
        instance_id: int,
        launch_spec: LaunchSpec,
        bindings: Mapping[int, BufferBinding],
        compiled_image: Any = None,
        *,
        generation: int = 0,
        stream_id: int = 0,
    ) -> Optional[dict[str, Any]]:
        """Precompile device binary and build/seed native Session identity during Session.prepare()."""
        if not self._is_native_runtime_active():
            return None
        launcher = (
            compiled_image.callable_handle
            if isinstance(compiled_image, CompiledImage)
            else compiled_image
        )
        if not isinstance(launcher, NativeAscendLauncher):
            return None
        state = self._instance_states.setdefault(int(instance_id), {"instance_id": int(instance_id)})
        state["generation"] = int(generation)
        cached_layout = state.get("arena_layout")
        if cached_layout is None:
            cached_layout = (
                self._arena_allocator(launch_spec)
                if self._arena_allocator is not None
                else allocate_host_arena_layout(launch_spec)
            )
            state["arena_layout"] = cached_layout
        prepared = self.lower(
            launch_spec,
            bindings,
            compiled_image=compiled_image,
            arena_layout=cached_layout,
        )
        payload = build_native_launch_payload(prepared, launch_spec, bindings=bindings)
        self._last_prepared_image = prepared
        self._last_native_payload = payload
        rep = launcher.prepare_instance(
            payload,
            int(stream_id),
            instance_state=state,
            launcher_factory=self._launcher_factory,
            compile_fn=self._compile_fn,
        )
        state["worker_source"] = prepared.worker_source
        state["prepared_launch_image"] = prepared
        state["prepared_payload"] = payload
        state["prepared_layout"] = cached_layout
        state["prepared_binding_ptrs"] = {
            sid: (int(b.data_ptr), int(b.nbytes)) for sid, b in bindings.items()
        }
        if (
            launch_spec.backend == "decentralized"
            and self._launch_hook is None
            and self._launcher_factory is None
            and self._compile_fn is None
        ):
            import torch

            if (
                hasattr(torch, "npu")
                and callable(getattr(torch.npu, "is_initialized", None))
                and torch.npu.is_initialized()
            ):
                dev_id = int(torch.npu.current_device())
                cur_s = torch.npu.current_stream(dev_id)
                ev = torch.npu.Event()
                ev.record(cur_s)
                state["last_stream_event"] = ev
                state["last_eff_stream_id"] = int(cur_s.npu_stream)
        return rep

    def _submit_native_ascend(
        self,
        prepared: PreparedLaunchImage,
        launch_spec: LaunchSpec,
        payload: AicpuDriverLaunchPayload | DecentralizedLaunchPayload,
        stream_id: int,
        *,
        instance_state: Optional[dict[str, Any]] = None,
    ) -> Completion:
        """Native Ascend 950 submission boundary (never probes NPU when disabled on CPU host)."""
        if not self._is_native_runtime_active():
            raise DeviceUnavailableError(
                f"Ascend 950 hardware launcher disabled/unavailable on this host for backend={prepared.backend!r} "
                f"(image={prepared.image_identity}, payload={type(payload).__name__}); "
                "PreparedLaunchImage and native payload lowered and validated on Host"
            )
        if prepared.compiled_image is None:
            raise DeviceUnavailableError(
                f"compiled device image required for native Ascend 950 launch "
                f"(backend={prepared.backend!r}, image={prepared.image_identity})"
            )
        launcher = (
            prepared.compiled_image.callable_handle
            if isinstance(prepared.compiled_image, CompiledImage)
            else prepared.compiled_image
        )
        if callable(launcher):
            if isinstance(launcher, NativeAscendLauncher):
                res = launcher(
                    payload,
                    int(stream_id),
                    instance_state=instance_state,
                    launcher_factory=self._launcher_factory,
                    compile_fn=self._compile_fn,
                )
            else:
                res = launcher(payload, int(stream_id))
            finalized = self._finalize_submission(
                res,
                prepared=prepared,
                launch_spec=launch_spec,
                stream_id=stream_id,
            )
            if finalized is None or finalized._handle is None:
                raise RuntimeError(
                    f"native launcher for backend={prepared.backend!r} must return an AsyncCompletionHandle, "
                    f"got {type(res).__name__}"
                )
            return finalized
        raise DeviceUnavailableError(
            f"compiled_image for backend={prepared.backend!r} is not an executable Ascend 950 launcher"
        )

    def close_instance(self, instance_id: int) -> None:
        """Release per-instance arena, native session, and temporary graph files upon close/eviction."""
        state = self._instance_states.pop(int(instance_id), None)
        if state is None:
            return
        native_sess = state.pop("native_session", None)
        if native_sess is not None and hasattr(native_sess, "close"):
            native_sess.close()
        for key in ("graph_path", "tilegraph_path"):
            path_str = state.pop(key, None)
            if path_str:
                try:
                    Path(path_str).unlink(missing_ok=True)
                except OSError:
                    pass
        state.clear()

    def submit_instance(
        self,
        instance_id: int,
        launch_spec: LaunchSpec,
        bindings: Mapping[int, BufferBinding],
        stream_id: int,
        compiled_image: Any = None,
        *,
        generation: int = 0,
        frozen: bool = False,
    ) -> Optional[Completion]:
        state = self._instance_states.setdefault(int(instance_id), {"instance_id": int(instance_id)})
        state["generation"] = int(generation)
        state["frozen"] = bool(frozen)
        cached_layout = state.get("arena_layout")
        if cached_layout is None:
            cached_layout = (
                self._arena_allocator(launch_spec)
                if self._arena_allocator is not None
                else allocate_host_arena_layout(launch_spec)
            )
            state["arena_layout"] = cached_layout

        # Establish cross-stream / prior-generation ordering BEFORE self.lower() writes into
        # shared arena control buffers (ios_buf / args_buf), resolving actual NPU current_stream
        # when stream_id == 0 so switching Torch current streams never misses a cross-stream hazard.
        is_host_injected = (
            self._launch_hook is not None
            or self._launcher_factory is not None
            or self._compile_fn is not None
        )
        eff_stream_id = int(stream_id)
        ext_stream = None
        active_layout = cached_layout
        if launch_spec.backend == "decentralized":
            if not is_host_injected:
                import torch

                if (
                    hasattr(torch, "npu")
                    and callable(getattr(torch.npu, "is_initialized", None))
                    and torch.npu.is_initialized()
                ):
                    dev_id = int(torch.npu.current_device())
                    if int(stream_id) != 0 and hasattr(torch.npu, "ExternalStream"):
                        ext_stream = torch.npu.ExternalStream(int(stream_id))
                        eff_stream_id = int(stream_id)
                    else:
                        ext_stream = torch.npu.current_stream(dev_id)
                        eff_stream_id = int(ext_stream.npu_stream)
                    prev_ev = state.get("last_stream_event")
                    prev_eff_sid = state.get("last_eff_stream_id")
                    if prev_ev is not None and prev_eff_sid != eff_stream_id:
                        ext_stream.wait_event(prev_ev)
            else:
                prev_handle = state.get("last_async_handle")
                prev_eff_sid = state.get("last_eff_stream_id")
                if prev_handle is not None and not prev_handle.is_complete:
                    launcher_obj = (
                        compiled_image.callable_handle
                        if isinstance(compiled_image, CompiledImage)
                        else compiled_image
                    )
                    ck = getattr(launcher_obj, "_compiled_decentralized_kernel", None)
                    if prev_eff_sid != eff_stream_id and hasattr(ck, "wait_previous"):
                        ck.wait_previous(eff_stream_id, prev_handle)
                        state["_cross_stream_synced"] = True
                        # Keep prior in-flight generation's CPU control_ios_buf/control_args_buf intact
                        # by allocating a fresh per-generation control pair (reaped once prior completes).
                        ext_owner = cached_layout.pool_owners.get(MemoryPool.EXTERNAL)
                        if isinstance(ext_owner, tuple) and len(ext_owner) == 2:
                            import torch

                            old_ios, old_args = ext_owner
                            if hasattr(old_ios, "numel") and hasattr(old_args, "numel"):
                                new_ios = torch.zeros_like(old_ios)
                                new_args = torch.zeros_like(old_args)
                                new_owners = dict(cached_layout.pool_owners)
                                new_owners[MemoryPool.EXTERNAL] = (new_ios, new_args)
                                active_layout = PoolArenaLayout(
                                    pool_bases=dict(cached_layout.pool_bases),
                                    pool_sizes=dict(cached_layout.pool_sizes),
                                    pool_owners=new_owners,
                                    control_ios_base=int(new_ios.data_ptr()),
                                    control_args_base=int(new_args.data_ptr()),
                                )
                                retained = [
                                    (h, pair)
                                    for h, pair in state.get("_retained_control_bufs", ())
                                    if not h.is_complete
                                ]
                                retained.append((prev_handle, (old_ios, old_args)))
                                state["_retained_control_bufs"] = retained
                                state["arena_layout"] = active_layout
                    else:
                        prev_handle.wait()
                        state["_cross_stream_synced"] = True

        state["_resolved_eff_stream_id"] = eff_stream_id
        state["_resolved_ext_stream"] = ext_stream
        if self._launch_hook is not None:
            prepared = self.lower(
                launch_spec,
                bindings,
                compiled_image=compiled_image,
                arena_layout=active_layout,
            )
            payload = build_native_launch_payload(prepared, launch_spec, bindings=bindings)
        else:
            cur_binding_ptrs = {
                sid: (int(b.data_ptr), int(b.nbytes)) for sid, b in bindings.items()
            }
            if (
                state.get("prepared_launch_image") is not None
                and state.get("prepared_payload") is not None
                and state.get("prepared_layout") is active_layout
                and state.get("prepared_binding_ptrs") == cur_binding_ptrs
            ):
                prepared = state["prepared_launch_image"]
                payload = state["prepared_payload"]
            else:
                has_native_session = state.get("native_session") is not None
                cached_worker_src = state.get("worker_source")
                if ext_stream is not None:
                    import torch

                    with torch.npu.stream(ext_stream):
                        prepared = self.lower(
                            launch_spec,
                            bindings,
                            compiled_image=compiled_image,
                            arena_layout=active_layout,
                            worker_source=cached_worker_src,
                        )
                else:
                    prepared = self.lower(
                        launch_spec,
                        bindings,
                        compiled_image=compiled_image,
                        arena_layout=active_layout,
                        worker_source=cached_worker_src,
                    )
                payload = build_native_launch_payload(
                    prepared,
                    launch_spec,
                    bindings=bindings,
                    skip_graph_serialization=(has_native_session and launch_spec.backend == "aicpu"),
                )
                state["worker_source"] = prepared.worker_source
                state["prepared_launch_image"] = prepared
                state["prepared_payload"] = payload
                state["prepared_layout"] = active_layout
                state["prepared_binding_ptrs"] = cur_binding_ptrs
        self._last_prepared_image = prepared
        self._last_native_payload = payload
        if self._launch_hook is not None:
            res = self._launch_hook(prepared, stream_id)
            return self._finalize_submission(
                res,
                prepared=prepared,
                launch_spec=launch_spec,
                stream_id=stream_id,
            )
        return self._submit_native_ascend(
            prepared, launch_spec, payload, stream_id, instance_state=state
        )

    def __call__(
        self,
        launch_spec: LaunchSpec,
        bindings: Mapping[int, BufferBinding],
        stream_id: int,
        compiled_image: Any = None,
    ) -> Optional[Completion]:
        return self.submit_instance(
            id(bindings),
            launch_spec,
            bindings,
            stream_id,
            compiled_image=compiled_image,
            generation=0,
        )
