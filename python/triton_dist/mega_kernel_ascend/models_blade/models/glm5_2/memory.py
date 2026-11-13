"""Graph-owned storage with reuse constrained by the captured dependency DAG.

The TD driver binds external addresses, unlike blockrt Session's allocator.
Logical tensor identities therefore stay distinct while their declarations
point at lifetime-compatible device storage. No graph edge is inferred from
a reused physical address.
"""
import torch

from .graph_builder import ShapeTensor
from triton_dist.mega_triton_kernel.core.op_graph import MemoryPool


def _completed_ops_before_tiles(tilegraph, op_count):
    """Whole-op completion proved before every tile of each new producer.

    An op-level data dependency may order only matching rows. It cannot prove
    that the old allocation is free: the new tensor may use different row
    strides. Like reference coarse boundaries, reuse needs every old reader
    tile to finish before any tile can overwrite its storage.
    """
    parents = [[] for _ in tilegraph.nodes]
    masks, members = {}, {}
    for tile in tilegraph.nodes:
        masks[tile.op_id] = masks.get(tile.op_id, 0) | (1 << tile.id)
        members.setdefault(tile.op_id, []).append(tile.id)
    for edge in tilegraph.edges:
        if edge.src >= edge.dst:
            raise ValueError("storage planning requires a forward tile dependency DAG")
        parents[edge.dst].append(edge.src)
    ancestors = [0] * len(tilegraph.nodes)
    for tile in tilegraph.nodes:
        for parent in parents[tile.id]:
            ancestors[tile.id] |= ancestors[parent] | (1 << parent)
    completed = [set() for _ in range(op_count)]
    for op, tiles in members.items():
        common = ancestors[tiles[0]]
        for tile in tiles[1:]:
            common &= ancestors[tile]
        completed[op] = {source for source, mask in masks.items()
                         if source < op and common & mask == mask}
    return completed


class GraphStorage:
    def __init__(self, builder, allocations, outputs, *, device, shared=None):
        self.buffers, self.views, self.shared_buffers = [], {}, []
        self.device = torch.device(device)
        self.shared = shared or {}
        self.report = {"logical_bytes": 0, "allocated_bytes": 0, "reused_bytes": 0}
        try:
            self._plan(builder, allocations, outputs)
        except Exception:
            self.close()
            raise

    def _plan(self, builder, allocations, outputs):
        nodes = builder._graph._nodes
        completed = _completed_ops_before_tiles(builder._tilegraph(), len(nodes))
        uses = {}
        tensors = {}
        for i, node in enumerate(nodes):
            for group in node.io_tensors:
                for t in group:
                    tensors[(t.data_ptr(), t.nbytes)] = t
                    if isinstance(t, ShapeTensor):
                        uses.setdefault(t._allocation.data_ptr(), set()).add(i)
        retained = {t._allocation.data_ptr() for t in outputs if isinstance(t, ShapeTensor)}
        slots = []
        for t in allocations:
            key = t.data_ptr()
            if key not in uses and key not in retained:
                continue
            lifetime = uses.get(key, set())
            birth = min(lifetime) if lifetime else len(nodes)
            shared = key in self.shared
            # Local DAG completion does not prove that remote peers have
            # finished reading a communication workspace. Keep each symmetric
            # allocation independent for the lifetime of this graph.
            # MoE routing metadata and expert-chain tensors can be consumed by
            # scalar/vector work after the local DAG edge has completed.  The
            # explicit ShapeTensor marker is the TD equivalent of keeping the
            # corresponding Golden/BlockRT Session allocation distinct; it
            # removes the stale scalar-cache dependency without a global DCCI.
            no_reuse = bool(getattr(t._allocation, "_no_reuse", False))
            pinned = shared or key in retained or t._value is not None or no_reuse
            self.report["logical_bytes"] += t.nbytes
            eligible = [s for s in slots if not pinned and not s["pinned"]
                        and s["shared"] == shared
                        and s["size"] >= t.nbytes
                        and birth < len(completed)
                        and s["users"].issubset(completed[birth])]
            if eligible:
                slot = min(eligible, key=lambda s: s["size"])
                slot["users"] = lifetime
                self.report["reused_bytes"] += t.nbytes
                raw = slot["buffer"]
            else:
                allocator = self.shared.get(key)
                if allocator is None:
                    raw = torch.empty((t.nbytes,), dtype=torch.uint8, device=self.device)
                else:
                    raw, release = allocator(t)
                    self.shared_buffers.append((raw, release))
                    if raw.nbytes < t.nbytes:
                        raise ValueError("symmetric allocation is smaller than logical tensor")
                self.buffers.append(raw)
                slots.append(dict(size=t.nbytes, buffer=raw, users=lifetime,
                                  pinned=pinned, shared=shared))
                self.report["allocated_bytes"] += t.nbytes
            value = raw.view(torch.uint8).reshape(-1)[:t.nbytes].view(t.dtype).reshape(t.shape)
            if t._value is not None:
                value.copy_(torch.as_tensor(t._value, dtype=t.dtype, device=self.device).expand(t.shape))
            self.views[key] = value
        for t in tensors.values():
            actual = self.resolve(t)
            builder.declare_tensor(t, getattr(t, "name", "") or "graph.tensor",
                                   pool_hint=MemoryPool.External,
                                   external_addr=actual.data_ptr())

    def resolve(self, tensor):
        if not isinstance(tensor, ShapeTensor):
            return tensor
        base = self.views[tensor._allocation.data_ptr()]
        return base.view(torch.uint8).reshape(-1)[:tensor.nbytes].view(tensor.dtype).reshape(tensor.shape)

    def close(self):
        releases, self.shared_buffers = self.shared_buffers, []
        self.views.clear()
        self.buffers.clear()
        first_error = None
        for buffer, release in reversed(releases):
            try:
                release(buffer)
            except Exception as error:
                first_error = first_error or error
        if first_error is not None:
            raise first_error
