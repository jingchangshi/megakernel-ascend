# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""SHMEM allocation and host rendezvous shared by captured model graphs."""
from __future__ import annotations

import hashlib
import json
import os
import socket

import torch

from ..shmem import ShmemHeap


def _env_int(primary: str, legacy: str, default: int) -> int:
    raw = os.environ.get(primary)
    if raw is None:
        raw = os.environ.get(legacy)
    return int(raw) if raw is not None else int(default)


class SymmetricMemory:
    """Own the shared symmetric heap until every cached graph closes."""

    def __init__(self, rank, world_size, device, group=None, *,
                 heap_bytes=None, store_namespace: str = "mk"):
        self.rank, self.world_size, self.device = rank, world_size, torch.device(device)
        self.group = group
        self.store_namespace = str(store_namespace).strip("/") or "mk"
        self.ash = None
        self._store = None
        self._host_sequence = 0
        self._heap_bytes = None
        self._quarantined = False
        self.heap = None
        self._source_heaps = []
        default_heap = heap_bytes if heap_bytes is not None else 256 * 1024 * 1024
        self.heap_bytes = _env_int(
            "MK_PLANNED_SHMEM_BYTES", "GLM52_PLANNED_SHMEM_BYTES", default_heap,
        )
        if self.heap_bytes <= 0 or self.heap_bytes % 128:
            raise ValueError("planned SHMEM heap size must be a positive multiple of 128 bytes")

    def _host_store(self):
        if self._store is None:
            import torch.distributed as dist
            group = self.group if self.group is not None else dist.group.WORLD
            store = dist.distributed_c10d._get_process_group_store(group)
            ns = getattr(self, "store_namespace", "mk")
            # Runtime instances are collective and constructed in the same
            # order. A per-rank counter isolates recreated models as well as
            # cached target/MTP graphs sharing this process group.
            instance = store.add(f"{ns}/runtime_instance/{self.rank}", 1)
            self._store = dist.PrefixStore(f"{ns}/runtime/{instance}/", store)
        return self._store

    def _exchange(self, kind, payload):
        """Exchange host metadata in call order, without a device collective."""
        store = self._host_store()
        sequence = self._host_sequence
        self._host_sequence += 1
        prefix = f"host/{sequence}/"
        keys = [prefix + str(rank) for rank in range(self.world_size)]
        store.set(keys[self.rank], json.dumps((kind, payload)).encode("utf-8"))
        store.wait(keys)
        try:
            peers = [json.loads(store.get(key)) for key in keys]
        finally:
            # A reader must not remove its value while a peer still needs it.
            # The last reader cleans up, bounding store usage during decoding.
            if store.add(prefix + "readers", 1) == self.world_size:
                for key in (*keys, prefix + "readers"):
                    store.delete_key(key)
        if any(peer[0] != kind for peer in peers):
            raise RuntimeError("TP runtime call order differs across ranks")
        return [peer[1] for peer in peers]

    def local_graph_cache_key(self, layout):
        """Deterministic rank-independent key; no host rendezvous on replay."""
        return "tp/" + hashlib.sha256(
            json.dumps(layout).encode("utf-8")).hexdigest()

    def graph_cache_key(self, layout, binding, cache):
        """Agree on a shared EP graph layout before capture or replay."""
        binding_hash = hashlib.sha256(json.dumps(binding).encode("utf-8")).hexdigest()
        peers = self._exchange("graph", {
            "layout": layout,
            "binding": binding_hash,
            "cached": list(cache.entries), "capacity": cache.capacity,
        })
        if any(peer["layout"] != peers[0]["layout"] or
               peer["capacity"] != peers[0]["capacity"] for peer in peers):
            raise RuntimeError("TP graph layout or cache capacity differs across ranks")
        if any(peer["cached"] != peers[0]["cached"] for peer in peers):
            raise RuntimeError("TP graph caches differ across ranks; clear caches on every rank")
        # Binding hashes are used only for the rank rendezvous.  The cache key
        # itself is layout-only: a pool replacement reuses the graph and asks
        # the native Session to refresh its External IO addresses.
        identity = peers[0]["layout"]
        return "tp/" + hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()

    def barrier(self):
        """Wait for peer host processes without initializing device HCCL."""
        if self.world_size > 1:
            self._exchange("ready", None)

    def verify_ready_descriptors(self, descriptors=()):
        """Barrier at graph readiness and validate decentralized collective descriptors across ranks."""
        if self.world_size <= 1:
            return
        from ..decentralized_graph import verify_cross_rank_collective_descriptors

        peers = self._exchange("ready", list(descriptors))
        non_empty = [peer for peer in peers if peer is not None]
        if len(non_empty) == self.world_size and any(non_empty):
            verify_cross_rank_collective_descriptors(non_empty)

    def initialize(self):
        if self._quarantined:
            raise RuntimeError("SHMEM completion unknown; heap retained, restart this process")
        if self.ash is None:
            import shmem as ash
            # Match BlockRT: exchange bootstrap metadata through the CPU
            # store, then initialize SHMEM's MTE engine directly.
            endpoint = None
            if self.rank == 0:
                host = os.environ.get("ASH_MASTER_ADDR", os.environ.get("MASTER_ADDR", "127.0.0.1"))
                port = os.environ.get("ASH_MASTER_PORT")
                if not port:
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                        sock.bind(("127.0.0.1", 0))
                        port = sock.getsockname()[1]
                endpoint = f"tcp://{host}:{port}"
            if self.world_size > 1:
                store = self._host_store()
                if self.rank == 0:
                    store.set("shmem_endpoint", endpoint.encode("utf-8"))
                endpoint = store.get("shmem_endpoint").decode("utf-8")
            if ash.set_conf_store_tls(False, "") != 0:
                raise RuntimeError("aclshmem TLS configuration failed")
            attr = ash.InitAttr()
            attr.my_rank, attr.n_ranks = self.rank, self.world_size
            # Cached graphs own distinct symmetric workspaces. Eight-step MTP
            # alone retains 8 * 100 MiB of AllGather scratch; target prefill,
            # decode and their per-layer AllReduce buffers exceed a 1 GiB heap.
            attr.local_mem_size = _env_int("MK_SHMEM_BYTES", "GLM52_SHMEM_BYTES", 2 << 30)
            attr.ip_port = endpoint
            attr.option_attr.data_op_engine_type = ash.OpEngineType.MTE
            if ash.aclshmem_init(attr) != 0:
                raise RuntimeError("aclshmem initialization failed")
            self.ash = ash
            self._heap_bytes = attr.local_mem_size
            print(f"[TD_SHMEM] rank={self.rank} heap_bytes={self._heap_bytes}", flush=True)

    def bind(self, builder):
        """Bind a shared planned heap or an isolated source-comparison heap."""
        self.initialize()
        if builder._ascendc_collective_impl == "source":
            # Source flags/epochs are graph-local, and source kernels do not
            # join all remote readers before returning. Keep cached graphs'
            # stages AND flags separate. Misses in this diagnostic mode must
            # be collective; hits still submit the existing Session directly.
            report = builder.memory_report()
            size = report["pools"]["ShmemPersistent"] + report["pools"]["ShmemRecyclable"]
            value = self.ash.aclshmem_create_tensor([size], dtype=torch.uint8,
                                                    device_id=self.device.index or 0)
            try:
                heap = ShmemHeap(value, rank=self.rank, world_size=self.world_size)
                heap.initialize(barrier=self.barrier)
                builder.bind_shmem(heap)
            except BaseException:
                self.ash.aclshmem_free_tensor(value)
                raise
            # A locally closed source Session does not prove remote readers
            # have finished. Retain diagnostic heaps until collective shutdown.
            self._source_heaps.append(heap)
            return
        if self.heap is None:
            value = self.ash.aclshmem_create_tensor([self.heap_bytes], dtype=torch.uint8,
                                                    device_id=self.device.index or 0)
            try:
                heap = ShmemHeap(value, rank=self.rank, world_size=self.world_size)
                heap.initialize(barrier=self.barrier)
            except BaseException:
                self.ash.aclshmem_free_tensor(value)
                raise
            self.heap = heap
        builder.bind_shmem(self.heap)

    def quarantine(self):
        """Keep the heap resident when a graph's completion is unknown."""
        self._quarantined = True

    def close(self):
        if self._quarantined:
            raise RuntimeError("SHMEM completion unknown; heap retained, restart this process")
        if self.ash is not None:
            if self._source_heaps:
                torch.npu.synchronize(self.device)
                self.barrier()
            for heap in self._source_heaps:
                self.ash.aclshmem_free_tensor(heap.tensor)
            self._source_heaps.clear()
            if self.heap is not None:
                self.ash.aclshmem_free_tensor(self.heap.tensor)
                self.heap = None
            self.ash.aclshmem_finalize()
            self.ash = None


__all__ = ["SymmetricMemory"]
