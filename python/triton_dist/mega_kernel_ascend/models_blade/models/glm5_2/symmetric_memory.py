"""SHMEM allocation and host rendezvous shared by captured model graphs."""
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
        self._barrier_sequence = 0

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

    def barrier(self):
        """Wait for peer host processes without initializing device HCCL."""
        if self.world_size > 1:
            store = self._host_store()
            sequence = self._barrier_sequence
            self._barrier_sequence += 1
            keys = [f"ready/{sequence}/{rank}" for rank in range(self.world_size)]
            store.set(keys[self.rank], b"1")
            store.wait(keys)

    def initialize(self):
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
            attr.local_mem_size = int(os.environ.get("GLM52_SHMEM_BYTES", 1 << 30))
            attr.ip_port = endpoint
            attr.option_attr.data_op_engine_type = ash.OpEngineType.MTE
            if ash.aclshmem_init(attr) != 0:
                raise RuntimeError("aclshmem initialization failed")
            self.ash = ash

    def allocate(self, symbol):
        self.initialize()
        value = self.ash.aclshmem_create_tensor(list(symbol.shape), dtype=symbol.dtype,
                                               device_id=self.device.index or 0)
        return value, self.ash.aclshmem_free_tensor

    def close(self):
        if self.ash is not None:
            ash, self.ash = self.ash, None
            ash.aclshmem_finalize()
