"""SHMEM allocation and host rendezvous shared by captured model graphs."""
import hashlib
import json
import os
import socket

import torch
from ...shmem import ShmemHeap


class SymmetricMemory:
    """Own the shared symmetric heap until every cached graph closes."""
    def __init__(self, rank, world_size, device, group=None, *, heap_bytes=None):
        self.rank, self.world_size, self.device = rank, world_size, torch.device(device)
        self.group = group
        self.ash = None
        self._store = None
        self._host_sequence = 0
        self._heap_bytes = None
        self._quarantined = False
        self._barrier_sequence = 0
        self.heap = None
        self._source_heaps = []
        self.heap_bytes = int(os.environ.get("GLM52_PLANNED_SHMEM_BYTES",
                              heap_bytes if heap_bytes is not None else 256 * 1024 * 1024))
        if self.heap_bytes <= 0 or self.heap_bytes % 128:
            raise ValueError("planned SHMEM heap size must be a positive multiple of 128 bytes")

    def _host_store(self):
        if self._store is None:
            import torch.distributed as dist
            group = self.group if self.group is not None else dist.group.WORLD
            store = dist.distributed_c10d._get_process_group_store(group)
            # Runtime instances are collective and constructed in the same
            # order. A per-rank counter isolates recreated models as well as
            # cached target/MTP graphs sharing this process group.
            instance = store.add(f"glm52/runtime_instance/{self.rank}", 1)
            self._store = dist.PrefixStore(f"glm52/runtime/{instance}/", store)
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

    def seal_graph_cache(self, cache, local_keys, *, expected_count, phase):
        """Collectively seal a fixed graph set for the lifetime of a worker.

        The caller must supervise the worker group and stop all peers on a
        rank-local failure. There is no failure-only rendezvous on replay:
        healthy peers may already have submitted device collectives.
        """
        keys = set(cache.entries) if cache is not None else set()
        ready = (
            cache is not None
            and expected_count > 0
            and len(keys) == expected_count
            and set(local_keys.values()) == keys
            and cache.static_keys is None
            and cache._static_failure is None
        )
        payload = {"phase": phase, "expected": expected_count, "keys": sorted(keys) if ready else None}
        peers = self._exchange("seal_graphs", payload)
        if any(peer["keys"] is None or peer != peers[0] for peer in peers):
            raise RuntimeError(
                f"Cannot seal TP {phase} graphs: expected {expected_count} prepared Sessions "
                "on each rank, but graph sets differ, are incomplete, or are already sealed")
        cache.static_keys = dict(local_keys)

    def graph_cache_key(self, layout, binding, cache):
        """Create a collective graph key for a graph preparation.

        In dynamic mode every TP replay participates, even if the local graph
        hits. This allows rank-local KV address changes. Sealed static replay
        skips this method and requires fixed rank-local KV/index bindings.
        """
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

    def invalidate_graph_cache_keys(self):
        """Compatibility hook for callers clearing captured graph state.

        Collective keys now belong to the model graph entries.  The runtime
        clears those entries at the same lifecycle boundary; there is no
        rank-local key table here that could become inconsistent.
        """

    def barrier(self):
        """Wait for peer host processes without initializing device HCCL."""
        if self.world_size > 1:
            self._exchange("ready", None)

    def sync_recapture(self, needs_recapture: bool, *, error: str | None = None) -> bool:
        """Collectively decide whether any rank must discard and recapture a cached graph."""
        if self.world_size <= 1:
            return bool(needs_recapture)
        payload = {"recapture": bool(needs_recapture), "error": error}
        peers = self._exchange("recapture", payload)
        peer_errors = [
            item["error"] for item in peers
            if isinstance(item, dict) and item.get("error") is not None
        ]
        if error is None and peer_errors:
            raise RuntimeError(f"peer rank failed during graph replay: {peer_errors[0]}")
        return any(
            bool(item["recapture"]) if isinstance(item, dict) else bool(item)
            for item in peers
        )

    def verify_ready_descriptors(self, descriptors=()):
        """Barrier at graph readiness and validate decentralized collective descriptors across ranks."""
        if self.world_size <= 1:
            return
        from ...decentralized_graph import verify_cross_rank_collective_descriptors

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
            attr.local_mem_size = int(os.environ.get("GLM52_SHMEM_BYTES", 2 << 30))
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
