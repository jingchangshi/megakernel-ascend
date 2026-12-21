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
        self._recyclable_writes = []
        self._shmem_stage_reuse = None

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

    def verify(self, protocols, *, recyclable_writes=(), shmem_stage_reuse=None):
        """Check cross-graph protocol compatibility and persistent/recyclable disjointness.

        All offsets are heap-absolute byte coordinates in ``[0, self.size)``:
        Pool 4 sync slots live in ``[0, SHMEM_PREFIX_BYTES)``, while Pool 3
        stages and any vendor-embedded persistent flags (such as AscendC
        all_gather's +99 MiB flags) live at ``SHMEM_PREFIX_BYTES + pool3_offset``.
        Overlapping persistent flag slots must have identical protocols, and no
        recyclable data write from any graph may overlap any persistent flag
        region from any graph.
        """
        self._validate()
        if shmem_stage_reuse is not None:
            requested = bool(shmem_stage_reuse)
            if self._shmem_stage_reuse is not None and self._shmem_stage_reuse != requested:
                raise ValueError(
                    "shared SHMEM heap cannot mix shmem_stage_reuse="
                    f"{self._shmem_stage_reuse} and shmem_stage_reuse={requested} graphs; "
                    "use a separate heap"
                )
        new_protocols = [(int(offset), int(size), protocol)
                         for offset, size, protocol in protocols if int(size) > 0]
        new_writes = [(int(offset), int(size))
                      for offset, size in recyclable_writes if int(size) > 0]

        def _overlaps(a_off, a_size, b_off, b_size):
            return a_off < b_off + b_size and b_off < a_off + a_size

        for idx, (offset, size, protocol) in enumerate(new_protocols):
            for old_offset, old_size, old_protocol in self._protocols:
                if _overlaps(offset, size, old_offset, old_size):
                    if (offset, size, protocol) != (old_offset, old_size, old_protocol):
                        raise ValueError(
                            "shared SHMEM persistent flags have incompatible protocols "
                            f"(existing={old_offset}:{old_size}:{old_protocol}, "
                            f"new={offset}:{size}:{protocol}); use a separate heap"
                        )
            for other_offset, other_size, other_protocol in new_protocols[idx + 1:]:
                if _overlaps(offset, size, other_offset, other_size):
                    if (offset, size, protocol) != (other_offset, other_size, other_protocol):
                        raise ValueError(
                            "shared SHMEM persistent flags have incompatible protocols "
                            f"(first={offset}:{size}:{protocol}, "
                            f"second={other_offset}:{other_size}:{other_protocol}); use a separate heap"
                        )

        all_protocols = (*self._protocols, *new_protocols)
        for w_off, w_size in new_writes:
            for p_off, p_size, p_proto in all_protocols:
                if _overlaps(w_off, w_size, p_off, p_size):
                    raise ValueError(
                        "shared SHMEM recyclable stage overlaps persistent flag region "
                        f"(stage={w_off}:{w_size}, flags={p_off}:{p_size}:{p_proto}); "
                        "use a separate heap"
                    )
        for p_off, p_size, p_proto in new_protocols:
            for w_off, w_size in self._recyclable_writes:
                if _overlaps(w_off, w_size, p_off, p_size):
                    raise ValueError(
                        "shared SHMEM persistent flag region overlaps an earlier graph's "
                        f"recyclable stage (stage={w_off}:{w_size}, "
                        f"flags={p_off}:{p_size}:{p_proto}); use a separate heap"
                    )

        if shmem_stage_reuse is not None:
            self._shmem_stage_reuse = bool(shmem_stage_reuse)
        for protocol in new_protocols:
            if protocol not in self._protocols:
                self._protocols.append(protocol)
        for write_span in new_writes:
            if write_span not in self._recyclable_writes:
                self._recyclable_writes.append(write_span)
