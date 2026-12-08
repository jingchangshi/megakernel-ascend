# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Borrow one aclshmem allocation across planned graphs on a rank.

Allocation and aclshmem initialization/finalization stay with the caller, as in
the source Session. Keep this object (and its tensor) alive until every builder
has been finalized, then free the allocation collectively. Ordinary NPU tensors
are not symmetric allocations: the caller must supply aclshmem_create_tensor().
"""
from __future__ import annotations

import weakref

from .memory import ALIGNMENT, MAX_BYTES, metadata


def collective_flag_words(ranks):
    """Native planned protocol size, in int32 words (collective.h).

    Fixed 256 words / 1024 B, matching source A5 AllReduce capacity.
    Cacheline slots [0, ranks) are ready and [ranks, 2*ranks) read-done.
    Each rank uses word 1 of its own ready line as the local done counter;
    its read-done signal retains the completed epoch. This v3 protocol is
    incompatible with source/vendor or the former v2 interpretation.
    """
    if type(ranks) is not int or not 1 <= ranks <= 8:
        raise ValueError("planned collective supports 1..8 ranks")
    return 256


class ShmemHeap:
    _live_heaps = weakref.WeakValueDictionary()

    def __init__(self, tensor, *, rank=0, world_size=1, process_group=None):
        if type(rank) is not int or type(world_size) is not int or not 0 <= rank < world_size:
            raise ValueError("SHMEM requires 0 <= rank < world_size")
        if tensor.device.type != "npu" or not tensor.is_contiguous():
            raise ValueError("SHMEM heap must be a contiguous NPU tensor")
        self.tensor, self.rank, self.world_size = tensor, rank, world_size
        self.base = int(tensor.data_ptr())
        self.size = tensor.numel() * tensor.element_size()
        if self.base <= 0 or self.base % ALIGNMENT or self.size <= 0 or self.base + self.size > MAX_BYTES:
            raise ValueError("SHMEM heap requires an aligned address and valid capacity")
        self._metadata = metadata(tensor)
        self._process_group = process_group
        self._topology = rank, world_size, id(process_group)
        if process_group is not None:
            self._distributed()
        key = str(tensor.device), self.base
        if any(str(other.tensor.device) == key[0] and self.base < other.base + other.size and
               other.base < self.base + self.size for other in self._live_heaps.values()):
            raise ValueError("reuse the existing ShmemHeap object for this allocation; heap regions must not overlap")
        self._live_heaps[key] = self
        self._initialized = False
        self._protocols = []

    @classmethod
    def from_initialized(cls, tensor, *, rank=0, world_size=1, process_group=None):
        """Borrow a caller-initialized symmetric heap without touching its data.

        The caller guarantees symmetric allocation, compatible v3 protocol state,
        completed device writes and synchronization of all SHMEM ranks before
        this call. Keep sharing the same wrapper across graphs; freeing the
        allocation and finalizing SHMEM remain the caller's responsibility.
        No Torch process group is required unless explicitly supplied.
        """
        heap = cls(tensor, rank=rank, world_size=world_size, process_group=process_group)
        heap._initialized = True
        return heap

    def _validate(self):
        if (metadata(self.tensor) != self._metadata or self.base != self._metadata[-1] or
                self.size != self.tensor.numel() * self.tensor.element_size() or
                (self.rank, self.world_size, id(self._process_group)) != self._topology):
            raise RuntimeError("borrowed SHMEM heap metadata/address changed")

    def _distributed(self):
        import torch.distributed as dist
        kwargs = {} if self._process_group is None else dict(group=self._process_group)
        if (not dist.is_initialized() or dist.get_rank(**kwargs) != self.rank or
                dist.get_world_size(**kwargs) != self.world_size):
            raise ValueError("SHMEM heap rank/world_size must match the initialized process group")
        return dist

    def initialize(self, *, synchronize=None, barrier=None):
        """Zero once, synchronize the NPU, then join all ranks before first use.

        synchronize(device) and barrier() may supply equivalent blocking
        synchronization without Torch distributed. They must cover the same
        SHMEM participants in the declared rank order. Otherwise use NPU sync
        and the selected Torch process group (the default when omitted).
        Repeated calls preserve flags/epochs. Do not construct a second wrapper
        for a heap already used by live graphs; share the same ShmemHeap object.
        """
        self._validate()
        if self._initialized:
            return
        if synchronize is not None and not callable(synchronize):
            raise TypeError("synchronize must be callable")
        if barrier is not None and not callable(barrier):
            raise TypeError("barrier must be callable")
        dist = self._distributed() if self.world_size > 1 and barrier is None else None
        self.tensor.zero_()
        if synchronize is None:
            import torch
            torch.npu.synchronize(self.tensor.device)
        else:
            synchronize(self.tensor.device)
        if barrier is not None:
            barrier()
        elif dist is not None:
            kwargs = {} if self._process_group is None else dict(group=self._process_group)
            dist.barrier(**kwargs)
        self._initialized = True

    def binding(self, report, device_id):
        self._validate()
        needed = report["pools"]["ShmemPersistent"] + report["pools"]["ShmemRecyclable"]
        if not needed:
            return {}
        if not self._initialized:
            raise RuntimeError("call ShmemHeap.initialize() collectively or use ShmemHeap.from_initialized() before prepare()")
        if self.tensor.device.index != device_id:
            raise ValueError("SHMEM heap must be on the selected NPU")
        if needed > self.size:
            raise ValueError(f"SHMEM requires {needed} bytes, borrowed heap has {self.size}")
        return dict(shmem_base=self.base, shmem_size=self.size, shmem_owner=self)

    def verify(self, protocols):
        """Check local protocol reuse across graphs sharing this heap.

        A shared prefix contains persistent protocol state. Overlapping flag
        slots must have the same counter interpretation, including world size
        and tile count where the kernel uses tilecnt in its generation target.
        """
        self._validate()
        for offset, size, protocol in protocols:
            for old_offset, old_size, old_protocol in self._protocols:
                if offset < old_offset + old_size and old_offset < offset + size:
                    if (offset, size, protocol) != (old_offset, old_size, old_protocol):
                        raise ValueError(
                            "shared SHMEM prefix has incompatible flag protocols "
                            f"(existing={old_offset}:{old_size}:{old_protocol}, "
                            f"new={offset}:{size}:{protocol}); use a separate heap")
        for protocol in protocols:
            if protocol not in self._protocols:
                self._protocols.append(protocol)
