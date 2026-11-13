"""SHMEM allocation and host rendezvous shared by captured model graphs."""
import hashlib
import json
import os
import socket

import torch


class SymmetricMemory:
    """Own the shared symmetric heap until every cached graph closes."""
    def __init__(self, rank, world_size, device, group=None):
        self.rank, self.world_size, self.device = rank, world_size, torch.device(device)
        self.group = group
        self.ash = None
        self._store = None
        self._host_sequence = 0
        self._heap_bytes = None
        self._quarantined = False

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

    def graph_cache_key(self, layout, binding, cache):
        """Create a collective graph key for a graph preparation.

        Pool addresses are rank-local; combine them in rank order rather than
        requiring equality. Cached graphs keep their original pool bindings.

        This method is deliberately collective. Stable replays must use the
        key saved by the captured graph and must not call this method. Keeping
        the local replay fast path here is unsafe: one rank can observe a new
        KV binding while another rank observes a local hit, leaving the first
        rank blocked in ``store.wait`` forever.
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
        identity = (peers[0]["layout"], [peer["binding"] for peer in peers])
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

    def allocate(self, symbol):
        self.initialize()
        try:
            value = self.ash.aclshmem_create_tensor(list(symbol.shape), dtype=symbol.dtype,
                                                   device_id=self.device.index or 0)
            if value is None:
                raise RuntimeError("aclshmem_create_tensor returned no tensor")
        except RuntimeError as error:
            raise RuntimeError(
                f"SHMEM allocation failed: rank={self.rank}, heap_bytes={self._heap_bytes}, "
                f"requested_bytes={symbol.nbytes}, shape={tuple(symbol.shape)}, "
                f"dtype={symbol.dtype}; cached graphs retain independent collective "
                "workspaces. Check GLM52_SHMEM_BYTES and available device memory."
            ) from error
        return value, self.ash.aclshmem_free_tensor

    def quarantine(self):
        """Keep the heap resident when a graph's completion is unknown."""
        self._quarantined = True

    def close(self):
        if self._quarantined:
            raise RuntimeError("SHMEM completion unknown; heap retained, restart this process")
        if self.ash is not None:
            ash, self.ash = self.ash, None
            ash.aclshmem_finalize()
