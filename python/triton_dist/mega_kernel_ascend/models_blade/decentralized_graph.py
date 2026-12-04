# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Lower Blade OpGraph/TileGraph programs to static decentralized worker queues."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import heapq
import re
from typing import Callable, Dict, Mapping, Sequence, Tuple

import torch

from triton_dist.mega_kernel_ascend.core.registry import registry
from triton_dist.mega_triton_kernel.core.tile_graph import EdgeOrigin

from .decentralized_runner import (
    _ASCENDC_PLACEMENT_TO_MODE,
    ASCENDC_CORE_TYPE,
    CompiledDecentralizedKernel,
    CoreMode,
    CoreRole,
    LaunchMode,
    OpSpec,
    StaticSchedule,
    TaskSpec,
)
from .tile_optimizer import VIRTUAL_OP_ID

_IDENT_RE = re.compile(r"[^0-9A-Za-z_]+")


def _safe_op_ident(index: int, raw_name: str) -> str:
    cleaned = _IDENT_RE.sub("_", raw_name).strip("_")
    if not cleaned:
        cleaned = "op"
    return f"op_{index}_{cleaned}"


@dataclass(frozen=True)
class DecentralizedOpCatalog:
    """Deduplicated device dispatch table for one Blade ModelBuilder program."""

    ops: tuple[OpSpec, ...]
    model_op_to_spec_name: Dict[int, str]
    model_op_to_core_mode: Dict[int, CoreMode]
    launch_mode: LaunchMode


def collect_decentralized_ops(
    program,
    exported_calls: Mapping[int, object] | None = None,
) -> DecentralizedOpCatalog:
    """Collect deduplicated OpSpecs from a Blade program without AICPU dispatch."""
    exported = dict(exported_calls or {})
    if not program._op_table:
        raise ValueError("cannot lower an empty ModelBuilder op table")

    spec_by_key: Dict[tuple, OpSpec] = {}
    ops: list[OpSpec] = []
    model_op_to_spec_name: Dict[int, str] = {}
    model_op_to_core_mode: Dict[int, CoreMode] = {}

    for model_op_id, task in sorted(program._op_table.items()):
        if getattr(task, "fusion", None) is not None:
            raise NotImplementedError(
                f"Static fusion group at op_id={model_op_id} is not supported by the "
                "decentralized graph backend yet"
            )
        if model_op_id in exported:
            call = exported[model_op_id]
            fn = call.function
            key: tuple = ("ta", fn.symbol, fn.mode, fn.content_hash)
            core_mode: CoreMode = fn.mode
            spec = spec_by_key.get(key)
            if spec is None:
                dispatch_id = len(ops)
                spec = OpSpec(
                    op_id=dispatch_id,
                    name=_safe_op_ident(dispatch_id, fn.symbol),
                    core_mode=core_mode,
                    device_fn=fn,
                )
                spec_by_key[key] = spec
                ops.append(spec)
        elif str(task.op_type).startswith("ascendc_"):
            mapping = registry.get_op_mapping(task.op_type)
            symbol = mapping.native_fusion_symbol
            if not symbol:
                raise NotImplementedError(
                    f"AscendC op {task.op_type!r} (op_id={model_op_id}) has no native_fusion_symbol"
                )
            placement = ASCENDC_CORE_TYPE.get(symbol)
            if placement not in _ASCENDC_PLACEMENT_TO_MODE:
                raise NotImplementedError(
                    f"AscendC symbol {symbol!r} (op_type={task.op_type!r}) is missing "
                    "from CORE_TYPE placement table"
                )
            core_mode = _ASCENDC_PLACEMENT_TO_MODE[placement]
            key = ("ascendc", symbol)
            spec = spec_by_key.get(key)
            if spec is None:
                dispatch_id = len(ops)
                spec = OpSpec(
                    op_id=dispatch_id,
                    name=_safe_op_ident(dispatch_id, symbol),
                    core_mode=core_mode,
                    ascendc_symbol=symbol,
                )
                spec_by_key[key] = spec
                ops.append(spec)
        else:
            raise NotImplementedError(
                f"Inline Triton op {task.op_type!r} (op_id={model_op_id}) must be exported via "
                "compile_ops() before decentralized compilation"
            )

        model_op_to_spec_name[int(model_op_id)] = spec.name
        model_op_to_core_mode[int(model_op_id)] = spec.core_mode

    launch_mode: LaunchMode = (
        "mix"
        if any(op.core_mode in ("aic", "mix") for op in ops)
        else "pure_aiv"
    )
    return DecentralizedOpCatalog(
        ops=tuple(ops),
        model_op_to_spec_name=model_op_to_spec_name,
        model_op_to_core_mode=model_op_to_core_mode,
        launch_mode=launch_mode,
    )


def _node_io_tids(program, opgraph, model_op_id: int) -> tuple[int, ...]:
    node = program._graph._nodes[model_op_id]
    if hasattr(node, "input_ids") and hasattr(node, "output_ids"):
        return tuple(int(tid) for tid in node.input_ids) + tuple(int(tid) for tid in node.output_ids)
    op = opgraph.ops[model_op_id]
    return tuple(int(tid) for tid in op.inputs) + tuple(int(tid) for tid in op.outputs)


def lower_tilegraph_to_tasks(
    program,
    opgraph,
    tilegraph,
    catalog: DecentralizedOpCatalog,
    resolve_ptr: Callable[[int], int],
    *,
    num_core_groups: int,
) -> tuple[tuple[TaskSpec, ...], Dict[int, list[tuple[int, int]]]]:
    """Convert Blade OpGraph + TileGraph into acyclic static-queue TaskSpecs.

    Returns ``(tasks, tid_to_ios_positions)`` where ``tid_to_ios_positions`` maps
    each graph tensor ID to ``[(task_id, io_slot_index), ...]`` for in-place
    external buffer rebinding.
    """
    if num_core_groups < 1:
        raise ValueError(f"num_core_groups must be >= 1, got {num_core_groups}")

    nodes = tilegraph.nodes
    num_nodes = len(nodes)
    real_node_indices: list[int] = []
    pass_through_nodes: set[int] = set()
    node_tile_counts: Dict[int, int] = {}

    for idx, node in enumerate(nodes):
        op_id = int(node.op_id)
        if op_id == VIRTUAL_OP_ID:
            pass_through_nodes.add(idx)
            continue
        if op_id not in catalog.model_op_to_spec_name:
            raise ValueError(f"TileNode[{idx}] references unknown model op_id={op_id}")
        tile_count = int(program._tiling[op_id].tilecnt)
        tile_id = int(node.tile_id)
        # Filter host-known side-effect-free empty/out-of-range tiles while keeping
        # transitive dependencies intact through pass-through nodes.
        if tile_count <= 0 or tile_id < 0 or tile_id >= tile_count:
            pass_through_nodes.add(idx)
            continue
        real_node_indices.append(idx)
        node_tile_counts[idx] = tile_count

    incoming_raw: list[list[int]] = [[] for _ in range(num_nodes)]
    for edge in tilegraph.edges:
        if int(edge.origin) == int(EdgeOrigin.Hidden):
            continue
        src = int(edge.src)
        dst = int(edge.dst)
        if not (0 <= src < num_nodes and 0 <= dst < num_nodes):
            raise ValueError(f"TileEdge ({src} -> {dst}) out of bounds [0, {num_nodes})")
        if src == dst:
            raise ValueError(f"Self-loop detected on TileNode {src}")
        incoming_raw[dst].append(src)

    # Collapse virtual star-hub nodes and filtered empty nodes into direct real predecessors.
    resolved_preds_memo: Dict[int, frozenset[int]] = {}
    visiting: set[int] = set()

    def resolve_real_preds(node_idx: int) -> frozenset[int]:
        cached = resolved_preds_memo.get(node_idx)
        if cached is not None:
            return cached
        if node_idx in visiting:
            raise ValueError(f"Cycle detected while resolving TileNode {node_idx}")
        visiting.add(node_idx)
        acc: set[int] = set()
        for src in incoming_raw[node_idx]:
            if src in pass_through_nodes:
                acc.update(resolve_real_preds(src))
            else:
                acc.add(src)
        visiting.remove(node_idx)
        frozen = frozenset(acc)
        resolved_preds_memo[node_idx] = frozen
        return frozen

    real_preds: Dict[int, frozenset[int]] = {}
    real_succs: Dict[int, list[int]] = defaultdict(list)
    indeg: Dict[int, int] = {}
    for idx in real_node_indices:
        preds = resolve_real_preds(idx)
        if idx in preds:
            raise ValueError(f"Cycle detected through virtual/empty hub onto TileNode {idx}")
        real_preds[idx] = preds
        indeg[idx] = len(preds)
        for p in preds:
            real_succs[p].append(idx)

    # Deterministic topological sort guarantees every edge goes from lower to higher task_id.
    heap: list[tuple[int, int, int]] = []
    for idx in real_node_indices:
        if indeg[idx] == 0:
            node = nodes[idx]
            heapq.heappush(heap, (int(node.op_id), int(node.tile_id), idx))

    ordered_nodes: list[int] = []
    while heap:
        _, _, cur = heapq.heappop(heap)
        ordered_nodes.append(cur)
        for nxt in real_succs[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                nxt_node = nodes[nxt]
                heapq.heappush(heap, (int(nxt_node.op_id), int(nxt_node.tile_id), nxt))

    if len(ordered_nodes) != len(real_node_indices):
        raise ValueError("Cycle detected in Blade TileGraph real task dependencies")

    node_to_task_id: Dict[int, int] = {node_idx: tid for tid, node_idx in enumerate(ordered_nodes)}

    op_io_tids: Dict[int, tuple[int, ...]] = {}
    op_io_ptrs: Dict[int, tuple[int, ...]] = {}
    op_args_bytes: Dict[int, bytes] = {}
    for model_op_id in catalog.model_op_to_spec_name:
        tids = _node_io_tids(program, opgraph, model_op_id)
        op_io_tids[model_op_id] = tids
        op_io_ptrs[model_op_id] = tuple(int(resolve_ptr(tid)) for tid in tids)
        op_args_bytes[model_op_id] = bytes(program._tiling[model_op_id].packed_args)

    # Assigning workers in topological order makes intra-worker FIFO order monotonic
    # in task_id, which prevents cycles and cross-role MIX rendezvous deadlocks by
    # construction.
    next_aic = 0
    next_aiv = 0
    next_mix = 0
    aiv_slots = 2 * num_core_groups

    tasks: list[TaskSpec] = []
    tid_to_ios_positions: Dict[int, list[tuple[int, int]]] = defaultdict(list)

    for task_id, node_idx in enumerate(ordered_nodes):
        node = nodes[node_idx]
        model_op_id = int(node.op_id)
        core_mode = catalog.model_op_to_core_mode[model_op_id]
        if catalog.launch_mode == "pure_aiv":
            if core_mode != "aiv":
                raise ValueError(
                    f"pure_aiv graph encountered non-aiv op_id={model_op_id} ({core_mode})"
                )
            core_group = next_aiv % num_core_groups
            next_aiv += 1
            role: CoreRole = "pure_aiv"
        elif core_mode == "aic":
            core_group = next_aic % num_core_groups
            next_aic += 1
            role = "aic"
        elif core_mode == "aiv":
            aiv_idx = next_aiv % aiv_slots
            next_aiv += 1
            core_group = aiv_idx // 2
            role = "aiv0" if (aiv_idx & 1) == 0 else "aiv1"
        else:
            core_group = next_mix % num_core_groups
            next_mix += 1
            role = "mix"

        deps = tuple(sorted(node_to_task_id[p] for p in real_preds[node_idx]))
        tasks.append(
            TaskSpec(
                task_id=task_id,
                op_name=catalog.model_op_to_spec_name[model_op_id],
                core_group=core_group,
                role=role,
                ios_ptrs=op_io_ptrs[model_op_id],
                args_bytes=op_args_bytes[model_op_id],
                tile_id=int(node.tile_id),
                tile_count=node_tile_counts[node_idx],
                deps=deps,
            )
        )
        for io_slot, graph_tid in enumerate(op_io_tids[model_op_id]):
            tid_to_ios_positions[graph_tid].append((task_id, io_slot))

    return tuple(tasks), dict(tid_to_ios_positions)


class DecentralizedSession:
    """Native AICPU-free runtime session backing ModelBuilder replay and rebinding."""

    _MAX_GEN = 0x7FFFFFFE

    def __init__(
        self,
        *,
        compiled: CompiledDecentralizedKernel,
        schedule: StaticSchedule,
        device_id: int,
        prepared_memory,
        tid_to_ios_positions: Mapping[int, Sequence[tuple[int, int]]],
        owners: tuple,
        tensor_names: Mapping[str, int] | None = None,
        external_addrs: Mapping[int, int] | None = None,
    ) -> None:
        self.compiled = compiled
        self.schedule = schedule
        self.device_id = int(device_id)
        self._prepared_memory = prepared_memory
        self._tid_to_ios_positions = {int(k): tuple(v) for k, v in tid_to_ios_positions.items()}
        self._owners = owners
        self._tensor_names = dict(tensor_names or {})
        self._ios_words_cpu = schedule.ios_blob.detach().cpu().contiguous()
        self._ext_addrs_snapshot = dict(external_addrs or {})
        self._expected_gen = 0
        self._launch_count = 0
        self._last_stream_address = int(torch.npu.current_stream(self.device_id).npu_stream)
        self.quarantined = False
        self._closed = False

    def run(self, stream_address: int, *, profile_metadata: dict | None = None) -> None:
        if self._closed:
            raise RuntimeError("decentralized session is closed")
        if self.quarantined:
            raise RuntimeError("decentralized session completion unknown; restart this process")
        current = torch.npu.current_stream(self.device_id)
        if self._expected_gen >= self._MAX_GEN:
            self.synchronize()
            self.schedule.completion_buf.zero_()
            self._expected_gen = 1
        else:
            self._expected_gen += 1
        if int(current.npu_stream) == int(stream_address):
            self.compiled.launch(self.schedule, expected_gen=self._expected_gen)
        else:
            ext_stream = torch.npu.ExternalStream(int(stream_address))
            with torch.npu.stream(ext_stream):
                self.compiled.launch(self.schedule, expected_gen=self._expected_gen)
        self._last_stream_address = int(stream_address)
        self._launch_count += 1
        if profile_metadata is not None:
            profile_metadata.update({
                "device_id": self.device_id,
                "execution_backend": "decentralized",
                "launch_count": self._launch_count,
                "expected_gen": self._expected_gen,
            })

    def synchronize(self) -> None:
        if self._closed or self.quarantined:
            return
        try:
            current = torch.npu.current_stream(self.device_id)
            if int(current.npu_stream) == self._last_stream_address:
                current.synchronize()
            else:
                torch.npu.ExternalStream(self._last_stream_address).synchronize()
        except Exception:
            self.quarantined = True
            raise

    def copy_to(self, key, data: bytes) -> None:
        if self._prepared_memory is None:
            raise RuntimeError("copy_to requires planned memory")
        self.synchronize()
        self._prepared_memory.native.copy_to(key, data)

    def copy_from(self, key) -> bytes:
        if self._prepared_memory is None:
            raise RuntimeError("copy_from requires planned memory")
        self.synchronize()
        return self._prepared_memory.native.copy_from(key)

    def _patch_ios_for_addresses(self, addresses: Mapping[object, int]) -> None:
        task_offsets = self.schedule.task_ios_offsets or {}
        patched = False
        for key, new_addr in addresses.items():
            if isinstance(key, str):
                if key not in self._tensor_names:
                    raise ValueError(f"unknown tensor name {key!r}")
                tid = self._tensor_names[key]
            else:
                tid = int(key)
            positions = self._tid_to_ios_positions.get(tid, ())
            for task_id, io_slot in positions:
                word_off = task_offsets.get(task_id, -1)
                if word_off < 0:
                    raise RuntimeError(f"missing ios word offset for task {task_id}")
                self._ios_words_cpu[word_off + io_slot] = int(new_addr)
                patched = True
            self._ext_addrs_snapshot[tid] = int(new_addr)
        if patched:
            self.schedule.ios_blob.copy_(self._ios_words_cpu)
            self.synchronize()

    def rebind_external(self, addresses: Mapping[object, int], owners: tuple) -> None:
        if self._closed:
            raise RuntimeError("decentralized session is closed")
        self.synchronize()
        try:
            if self._prepared_memory is not None:
                self._prepared_memory.native.rebind_external(addresses, owners)
            self._patch_ios_for_addresses(addresses)
            self._owners = owners
        except Exception:
            self.quarantined = True
            raise

    def update_external_addrs(self, changed: Mapping[object, int], owners: Mapping[object, object]) -> None:
        if self._closed:
            raise RuntimeError("decentralized session is closed")
        self.synchronize()
        try:
            self._patch_ios_for_addresses(changed)
            self._owners = (*self._owners, *owners.values())
        except Exception:
            self.quarantined = True
            raise

    def record_consumer(self, stream_address: int) -> None:
        del stream_address
        self.synchronize()

    def runtime_report(self) -> dict:
        return {
            "device_id": self.device_id,
            "execution_backend": "decentralized",
            "graph_id": id(self),
            "aic_context": int(self.schedule.task_table.data_ptr()),
            "aic_stream": 0,
            "host_staging": 0,
            "context_uploads": 1,
            "callback_uploads": 0,
            "device_graphs": 0,
            "num_core_groups": self.schedule.num_core_groups,
            "num_workers": self.schedule.num_workers,
            "num_tasks": len(self.schedule.task_slots),
            "num_completion_slots": self.schedule.num_completion_slots,
            "launch_count": self._launch_count,
            "expected_gen": self._expected_gen,
        }

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.synchronize()
        except Exception:
            self.quarantined = True
            raise
        finally:
            self._closed = True
            self._owners = ()
