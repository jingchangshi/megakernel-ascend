# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Lower Blade OpGraph/TileGraph programs to static decentralized worker queues."""

from __future__ import annotations

from collections import defaultdict, deque
from contextlib import nullcontext
import ctypes
from dataclasses import dataclass
import heapq
import os
import re
import threading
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
_QUARANTINED_SESSIONS: list["DecentralizedSession"] = []


def _synchronize_raw_stream(device_id: int, stream_address: int) -> None:
    """Synchronize an explicit raw ACL stream handle without torch.npu.ExternalStream."""
    for lib_name in (None, "libascendcl.so"):
        try:
            lib = ctypes.CDLL(lib_name)
        except OSError:
            continue
        sync_fn = getattr(lib, "aclrtSynchronizeStream", None)
        if sync_fn is not None:
            sync_fn.argtypes = [ctypes.c_void_p]
            sync_fn.restype = ctypes.c_int
            rc = int(sync_fn(ctypes.c_void_p(int(stream_address))))
            if rc != 0:
                raise RuntimeError(f"aclrtSynchronizeStream failed with code {rc}")
            return
    torch.npu.synchronize(device_id)


def _tensor_geometry(tensors: Sequence[object]) -> tuple[list[list[int]], list[str], list[int]]:
    shapes: list[list[int]] = []
    dtypes: list[str] = []
    byte_sizes: list[int] = []
    for t in tensors:
        shape = [int(dim) for dim in getattr(t, "shape", ())]
        shapes.append(shape)
        dtype = getattr(t, "dtype", None)
        dtypes.append(str(dtype) if dtype is not None else "")
        numel_fn = getattr(t, "numel", None)
        esize_fn = getattr(t, "element_size", None)
        if callable(numel_fn) and callable(esize_fn):
            byte_sizes.append(int(numel_fn()) * int(esize_fn()))
        else:
            nbytes = getattr(t, "nbytes", None)
            byte_sizes.append(int(nbytes) if nbytes is not None else 0)
    return shapes, dtypes, byte_sizes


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
    model_op_to_op_type: Dict[int, str] | None = None
    collective_model_ops: frozenset[int] = frozenset()


_COLLECTIVE_OP_TYPES = frozenset({
    "ascendc_all_reduce",
    "ascendc_all_gather",
    "allreduce",
    "all_gather",
})


def _is_collective_task(task) -> bool:
    op_type = str(getattr(task, "op_type", ""))
    if op_type in _COLLECTIVE_OP_TYPES:
        return True
    extra = getattr(task, "extra_params", None)
    return isinstance(extra, Mapping) and bool(extra.get("planned_collective"))


def _is_planned_collective(op_type: str, task=None) -> bool:
    if op_type in (
        "allreduce",
        "all_gather",
    ):
        return True
    extra = getattr(task, "extra_params", None)
    return isinstance(extra, Mapping) and bool(extra.get("planned_collective"))


def _collective_stage_flag_tids(
    program,
    opgraph,
    model_op_id: int,
    op_type: str,
) -> tuple[int | None, int | None]:
    """Return (stage_tid, flags_tid) for a logical collective op_id."""
    node = getattr(getattr(program, "_graph", None), "_nodes", None)
    if (
        isinstance(node, (list, tuple))
        and 0 <= model_op_id < len(node)
        and hasattr(node[model_op_id], "input_ids")
        and hasattr(node[model_op_id], "output_ids")
    ):
        cur = node[model_op_id]
        inputs = tuple(int(tid) for tid in cur.input_ids)
        outputs = tuple(int(tid) for tid in cur.output_ids)
    elif hasattr(opgraph, "ops") and 0 <= model_op_id < len(opgraph.ops):
        cur = opgraph.ops[model_op_id]
        inputs = tuple(int(tid) for tid in getattr(cur, "inputs", ()))
        outputs = tuple(int(tid) for tid in getattr(cur, "outputs", ()))
    else:
        return None, None

    if op_type == "ascendc_all_reduce":
        stage_tid = outputs[1] if len(outputs) >= 2 else None
        flags_tid = outputs[2] if len(outputs) >= 3 else None
        return stage_tid, flags_tid
    if op_type in ("allreduce", "all_gather"):
        stage_tid = inputs[1] if len(inputs) >= 2 else None
        flags_tid = inputs[2] if len(inputs) >= 3 else None
        return stage_tid, flags_tid
    if op_type == "ascendc_all_gather":
        stage_tid = outputs[1] if len(outputs) >= 2 else None
        return stage_tid, None
    return (outputs[1] if len(outputs) >= 2 else None), (outputs[2] if len(outputs) >= 3 else None)


def _lookup_tensor_mem(memory_report: Mapping | None, tid: int | None) -> tuple[int | None, int | None, int | None]:
    if memory_report is None or tid is None:
        return None, None, None
    tensors = memory_report.get("tensors")
    entry = None
    if isinstance(tensors, Mapping):
        entry = tensors.get(tid)
        if entry is None:
            entry = tensors.get(str(tid))
    elif isinstance(tensors, Sequence) and not isinstance(tensors, (str, bytes)):
        idx = int(tid)
        if 0 <= idx < len(tensors):
            cand = tensors[idx]
            if isinstance(cand, Mapping) and int(cand.get("id", idx)) == idx:
                entry = cand
            else:
                for item in tensors:
                    if isinstance(item, Mapping) and item.get("id") == idx:
                        entry = item
                        break
    if not isinstance(entry, Mapping):
        return None, None, None
    return int(entry["pool"]), int(entry["offset"]), int(entry["bytes"])


def extract_collective_order(
    program,
    tasks: Sequence[TaskSpec],
    catalog: DecentralizedOpCatalog,
    world_size: int = 1,
) -> tuple[tuple[str, int, int], ...]:
    """Return ordered (op_type, tile_count, world_size) descriptors in task_id order."""
    coll_ops = getattr(catalog, "collective_model_ops", frozenset())
    if not coll_ops:
        return ()
    op_types = getattr(catalog, "model_op_to_op_type", None) or {}
    candidates_by_key: Dict[tuple[str, int], list[tuple[int, str]]] = defaultdict(list)
    for mop in sorted(coll_ops):
        spec_name = catalog.model_op_to_spec_name.get(mop)
        if spec_name is None:
            continue
        tcnt = int(program._tiling[mop].tilecnt)
        candidates_by_key[(spec_name, tcnt)].append((mop, op_types.get(mop, spec_name)))
    seen: set[int] = set()
    order: list[tuple[str, int, int]] = []
    for task in tasks:
        if task.tile_id != 0:
            continue
        mop = int(getattr(task, "model_op_id", -1))
        if mop >= 0:
            if mop not in coll_ops or mop in seen:
                continue
            op_type = op_types.get(mop, task.op_name)
        else:
            cand = candidates_by_key.get((task.op_name, int(task.tile_count)))
            if not cand:
                continue
            mop, op_type = cand.pop(0)
            if mop in seen:
                continue
        seen.add(mop)
        order.append((op_type, int(task.tile_count), int(world_size)))
    return tuple(order)


def build_collective_descriptors(
    program,
    opgraph,
    tasks: Sequence[TaskSpec],
    catalog: DecentralizedOpCatalog,
    *,
    world_size: int = 1,
    memory_report: Mapping | None = None,
) -> tuple[dict, ...]:
    """Build rank-invariant logical collective descriptors in lowered execution order."""
    coll_ops = getattr(catalog, "collective_model_ops", frozenset())
    if not coll_ops:
        return ()
    if memory_report is None:
        memory_report = getattr(program, "_memory_report", None)
    op_types = getattr(catalog, "model_op_to_op_type", None) or {}

    tiles_by_op: Dict[int, list[tuple[int, int, str, int]]] = defaultdict(list)
    tile0_order: list[int] = []
    seen_tile0: set[int] = set()
    for task in tasks:
        mop = int(getattr(task, "model_op_id", -1))
        if mop < 0 or mop not in coll_ops:
            continue
        tiles_by_op[mop].append((int(task.tile_id), int(task.core_group), str(task.role), int(task.task_id)))
        if int(task.tile_id) == 0 and mop not in seen_tile0:
            seen_tile0.add(mop)
            tile0_order.append(mop)

    descriptors: list[dict] = []
    for mop in tile0_order:
        op_type = str(op_types.get(mop, catalog.model_op_to_spec_name.get(mop, "")))
        spec_name = str(catalog.model_op_to_spec_name[mop])
        task_obj = program._op_table[mop]
        planned = _is_planned_collective(op_type, task_obj)
        stage_tid, flags_tid = _collective_stage_flag_tids(program, opgraph, mop, op_type)
        stage_pool, stage_offset, stage_bytes = _lookup_tensor_mem(memory_report, stage_tid)
        flags_pool, flags_offset, flags_bytes = _lookup_tensor_mem(memory_report, flags_tid)
        io_tensors = getattr(task_obj, "io_tensors", None)
        if isinstance(io_tensors, Sequence) and len(io_tensors) >= 2:
            input_shapes, input_dtypes, input_bytes = _tensor_geometry(io_tensors[0])
            _, _, output_bytes = _tensor_geometry(io_tensors[1])
        else:
            input_shapes, input_dtypes, input_bytes, output_bytes = [], [], [], []
        raw_geom = getattr(program._tiling.get(mop), "tile_geometry", None) or {}
        tile_geometry = [[str(k), int(v)] for k, v in sorted(raw_geom.items())]
        workers = tuple(
            [tid, cg, role]
            for tid, cg, role, _ in sorted(tiles_by_op[mop], key=lambda item: item[0])
        )
        descriptors.append({
            "model_op_id": int(mop),
            "op_type": op_type,
            "spec_name": spec_name,
            "tile_count": int(program._tiling[mop].tilecnt),
            "tile_geometry": tile_geometry,
            "world_size": int(world_size),
            "planned_collective": bool(planned),
            "workers": [list(w) for w in workers],
            "stage_pool": stage_pool,
            "stage_offset": stage_offset,
            "stage_bytes": stage_bytes,
            "flags_pool": flags_pool,
            "flags_offset": flags_offset,
            "flags_bytes": flags_bytes,
            "input_shapes": input_shapes,
            "input_dtypes": input_dtypes,
            "input_bytes": input_bytes,
            "output_bytes": output_bytes,
        })
    return tuple(descriptors)


def verify_cross_rank_collective_descriptors(peer_descriptors: Sequence[Sequence[Mapping]]) -> None:
    """Verify relative collective identity, order, tiles, workers, and SHMEM offsets across ranks."""
    if not peer_descriptors:
        return
    ref = list(peer_descriptors[0])
    keys = (
        "model_op_id",
        "op_type",
        "spec_name",
        "tile_count",
        "tile_geometry",
        "world_size",
        "planned_collective",
        "workers",
        "stage_pool",
        "stage_offset",
        "stage_bytes",
        "flags_pool",
        "flags_offset",
        "flags_bytes",
        "input_shapes",
        "input_dtypes",
        "input_bytes",
        "output_bytes",
    )
    for rank, cand in enumerate(peer_descriptors[1:], start=1):
        cand_list = list(cand)
        if len(cand_list) != len(ref):
            raise RuntimeError(
                f"TP collective count mismatch across ranks: rank0={len(ref)} vs rank{rank}={len(cand_list)}"
            )
        for idx, (lhs, rhs) in enumerate(zip(ref, cand_list)):
            for field in keys:
                if lhs.get(field) != rhs.get(field):
                    raise RuntimeError(
                        f"TP collective[{idx}] field {field!r} differs across ranks: "
                        f"rank0={lhs.get(field)!r} vs rank{rank}={rhs.get(field)!r}"
                    )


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
    model_op_to_op_type: Dict[int, str] = {}
    collective_model_ops: set[int] = set()

    for model_op_id, task in sorted(program._op_table.items()):
        if getattr(task, "fusion", None) is not None:
            raise NotImplementedError(
                f"Static fusion group at op_id={model_op_id} is not supported by the "
                "decentralized graph backend yet"
            )
        if _is_collective_task(task):
            collective_model_ops.add(int(model_op_id))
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
        model_op_to_op_type[int(model_op_id)] = str(task.op_type)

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
        model_op_to_op_type=model_op_to_op_type,
        collective_model_ops=frozenset(collective_model_ops),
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
    memory_report: Mapping | None = None,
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
    seen_op_tiles: set[tuple[int, int]] = set()

    for idx, node in enumerate(nodes):
        op_id = int(node.op_id)
        tile_id = int(node.tile_id)
        if op_id == VIRTUAL_OP_ID:
            if tile_id not in (0, 1) or int(getattr(node, "output_index", 0)) != 0:
                raise ValueError(
                    f"TileNode[{idx}] invalid VIRTUAL_OP_ID node (tile_id={tile_id}, "
                    f"output_index={getattr(node, 'output_index', 0)})"
                )
            pass_through_nodes.add(idx)
            continue
        if op_id not in catalog.model_op_to_spec_name:
            raise ValueError(f"TileNode[{idx}] references unknown model op_id={op_id}")
        tile_count = int(program._tiling[op_id].tilecnt)
        if tile_count < 0:
            raise ValueError(f"TileNode[{idx}] op_id={op_id} has negative tile_count={tile_count}")
        if tile_count == 0:
            if tile_id != 0:
                raise ValueError(
                    f"TileNode[{idx}] empty op_id={op_id} has out-of-range tile_id={tile_id}"
                )
            # Only side-effect-free host empty ops (tilecnt=0, tile_id=0) fold into
            # pass-throughs so transitive dependencies stay intact.
            pass_through_nodes.add(idx)
            continue
        if not (0 <= tile_id < tile_count):
            raise ValueError(
                f"TileNode[{idx}] op_id={op_id} tile_id={tile_id} out of range [0, {tile_count})"
            )
        op_tile = (op_id, tile_id)
        if op_tile in seen_op_tiles:
            raise ValueError(f"TileNode[{idx}] duplicates (op_id={op_id}, tile_id={tile_id})")
        seen_op_tiles.add(op_tile)
        real_node_indices.append(idx)
        node_tile_counts[idx] = tile_count

    incoming_raw: list[list[int]] = [[] for _ in range(num_nodes)]
    hidden_edges: list[tuple[int, int]] = []
    for edge in tilegraph.edges:
        src = int(edge.src)
        dst = int(edge.dst)
        if not (0 <= src < num_nodes and 0 <= dst < num_nodes):
            raise ValueError(f"TileEdge ({src} -> {dst}) out of bounds [0, {num_nodes})")
        if src == dst:
            raise ValueError(f"Self-loop detected on TileNode {src}")
        if int(edge.origin) == int(EdgeOrigin.Hidden):
            hidden_edges.append((src, dst))
            continue
        incoming_raw[dst].append(src)

    if hidden_edges:
        # Preserve any Hidden barrier edge not already implied by retained
        # Exact/Conservative paths; drop only transitively redundant ones.
        outgoing_raw: list[list[int]] = [[] for _ in range(num_nodes)]
        indeg_raw = [0] * num_nodes
        for dst, preds in enumerate(incoming_raw):
            indeg_raw[dst] = len(preds)
            for src in preds:
                outgoing_raw[src].append(dst)
        ancestors = [0] * num_nodes
        queue = [i for i in range(num_nodes) if indeg_raw[i] == 0]
        q_idx = 0
        while q_idx < len(queue):
            cur = queue[q_idx]
            q_idx += 1
            cur_bits = ancestors[cur] | (1 << cur)
            for nxt in outgoing_raw[cur]:
                ancestors[nxt] |= cur_bits
                indeg_raw[nxt] -= 1
                if indeg_raw[nxt] == 0:
                    queue.append(nxt)
        if q_idx != num_nodes:
            raise ValueError("Cycle detected in non-Hidden TileGraph edges")
        for src, dst in hidden_edges:
            if not ((ancestors[dst] >> src) & 1):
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

    real_preds_mut: Dict[int, set[int]] = {}
    real_succs: Dict[int, list[int]] = defaultdict(list)
    indeg: Dict[int, int] = {}
    for idx in real_node_indices:
        preds = resolve_real_preds(idx)
        if idx in preds:
            raise ValueError(f"Cycle detected through virtual/empty hub onto TileNode {idx}")
        real_preds_mut[idx] = set(preds)
        indeg[idx] = len(preds)
        for p in preds:
            real_succs[p].append(idx)

    if memory_report is None:
        memory_report = getattr(program, "_memory_report", None)
    collective_ops = set(getattr(catalog, "collective_model_ops", ()))
    if not collective_ops and getattr(program, "_op_table", None):
        collective_ops = {
            int(mop) for mop, t in program._op_table.items() if _is_collective_task(t)
        }
    _inject_shared_shmem_stage_edges(
        program=program,
        opgraph=opgraph,
        nodes=nodes,
        real_node_indices=real_node_indices,
        real_preds_mut=real_preds_mut,
        real_succs=real_succs,
        indeg=indeg,
        catalog=catalog,
        collective_ops=collective_ops,
        memory_report=memory_report,
    )
    real_preds: Dict[int, frozenset[int]] = {
        idx: frozenset(preds) for idx, preds in real_preds_mut.items()
    }

    # Iterative reverse-topological longest-path height avoids Python recursion
    # limits on 32L graphs while keeping cross-rank task order deterministic.
    affinity_enabled = os.environ.get("MK_DEC_MOE_AFFINITY", "1") != "0"
    role_weight = {"mix": 6 if affinity_enabled else 4, "aic": 2, "aiv": 1}
    topo_indeg = dict(indeg)
    topo_q = deque(idx for idx in real_node_indices if topo_indeg[idx] == 0)
    topo_seq: list[int] = []
    while topo_q:
        cur_idx = topo_q.popleft()
        topo_seq.append(cur_idx)
        for nxt in real_succs[cur_idx]:
            topo_indeg[nxt] -= 1
            if topo_indeg[nxt] == 0:
                topo_q.append(nxt)
    if len(topo_seq) != len(real_node_indices):
        raise ValueError("Cycle detected in Blade TileGraph real task dependencies")

    coll_nodes_by_mop: Dict[int, list[int]] = defaultdict(list)
    for idx in real_node_indices:
        mop = int(nodes[idx].op_id)
        if mop in collective_ops:
            coll_nodes_by_mop[mop].append(idx)

    crit_height: Dict[int, int] = {idx: 0 for idx in real_node_indices}
    max_rounds = max(1, len(coll_nodes_by_mop) + 1)
    for _ in range(max_rounds):
        changed = False
        for cur_idx in reversed(topo_seq):
            cur_mode = catalog.model_op_to_core_mode[int(nodes[cur_idx].op_id)]
            max_child = 0
            for nxt in real_succs[cur_idx]:
                ch = crit_height[nxt]
                if ch > max_child:
                    max_child = ch
            new_h = max(crit_height[cur_idx], role_weight[cur_mode] + max_child)
            if new_h != crit_height[cur_idx]:
                crit_height[cur_idx] = new_h
                changed = True
        for group_nodes in coll_nodes_by_mop.values():
            group_h = max(crit_height[n] for n in group_nodes)
            for n in group_nodes:
                if crit_height[n] != group_h:
                    crit_height[n] = group_h
                    changed = True
        if not changed:
            break

    # Deterministic critical-path topological sort guarantees every edge goes from lower to higher task_id.
    # Collectives precede non-collectives on equal height so all co-resident tiles start together.
    heap: list[tuple[int, int, int, int, int]] = []
    for idx in real_node_indices:
        if indeg[idx] == 0:
            node = nodes[idx]
            mop = int(node.op_id)
            heapq.heappush(
                heap,
                (-crit_height[idx], 0 if mop in collective_ops else 1, mop, int(node.tile_id), idx),
            )

    ordered_nodes: list[int] = []
    while heap:
        _, _, _, _, cur = heapq.heappop(heap)
        ordered_nodes.append(cur)
        for nxt in real_succs[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                nxt_node = nodes[nxt]
                nxt_mop = int(nxt_node.op_id)
                heapq.heappush(
                    heap,
                    (-crit_height[nxt], 0 if nxt_mop in collective_ops else 1, nxt_mop, int(nxt_node.tile_id), nxt),
                )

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
    # construction. Multi-tile collectives require distinct concurrent AIV workers
    # so internal inter-tile SHMEM barriers never serialize on one worker FIFO.
    avail_aiv = num_core_groups if catalog.launch_mode == "pure_aiv" else 2 * num_core_groups
    collective_tiles_seen: Dict[int, list[int]] = defaultdict(list)
    for node_idx in ordered_nodes:
        node = nodes[node_idx]
        mop = int(node.op_id)
        if mop in collective_ops:
            c_mode = catalog.model_op_to_core_mode[mop]
            if c_mode != "aiv":
                raise ValueError(
                    f"collective op_id={mop} must execute on AIV/vector cores, got {c_mode!r}"
                )
            tcnt = node_tile_counts[node_idx]
            if tcnt > avail_aiv:
                raise ValueError(
                    f"collective op_id={mop} requires {tcnt} concurrent AIV workers, "
                    f"exceeding avail_aiv={avail_aiv} (launch_mode={catalog.launch_mode!r}, "
                    f"num_core_groups={num_core_groups})"
                )
            collective_tiles_seen[mop].append(int(node.tile_id))
    for mop, tids in collective_tiles_seen.items():
        expected_cnt = node_tile_counts[
            next(idx for idx in ordered_nodes if int(nodes[idx].op_id) == mop)
        ]
        if len(tids) != expected_cnt or sorted(tids) != list(range(expected_cnt)):
            raise ValueError(
                f"collective op_id={mop} must preserve all {expected_cnt} tiles 0..{expected_cnt - 1}, got {sorted(tids)}"
            )

    rr_aic = 0
    rr_aiv = 0
    rr_mix = 0
    aiv_slots = 2 * num_core_groups
    num_phys_workers = num_core_groups if catalog.launch_mode == "pure_aiv" else 3 * num_core_groups
    worker_load = [0] * num_phys_workers
    collective_used_workers: Dict[int, set[int]] = defaultdict(set)
    op_tile_to_cg: Dict[tuple[int, int], int] = {}
    mix_op_used_cgs: Dict[int, set[int]] = defaultdict(set)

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
            if model_op_id in collective_ops:
                used = collective_used_workers[model_op_id]
                candidates = [c for c in range(num_core_groups) if c not in used]
                if not candidates:
                    raise ValueError(
                        f"collective op_id={model_op_id} exhausted distinct pure_aiv workers"
                    )
                core_group = min(candidates, key=lambda c: (worker_load[c], (c - rr_aiv) % num_core_groups))
                used.add(core_group)
            else:
                core_group = min(
                    range(num_core_groups),
                    key=lambda c: (worker_load[c], (c - rr_aiv) % num_core_groups),
                )
            worker_load[core_group] += 1
            rr_aiv = (core_group + 1) % num_core_groups
            role: CoreRole = "pure_aiv"
        elif core_mode == "aic":
            core_group = min(
                range(num_core_groups),
                key=lambda c: (worker_load[c], (c - rr_aic) % num_core_groups),
            )
            worker_load[core_group] += 2
            rr_aic = (core_group + 1) % num_core_groups
            role = "aic"
        elif core_mode == "aiv":
            if model_op_id in collective_ops:
                used = collective_used_workers[model_op_id]
                candidates = [c for c in range(aiv_slots) if c not in used]
                if not candidates:
                    raise ValueError(
                        f"collective op_id={model_op_id} exhausted distinct MIX AIV workers"
                    )
                aiv_idx = min(candidates, key=lambda c: (worker_load[num_core_groups + c], (c - rr_aiv) % aiv_slots))
                used.add(aiv_idx)
            else:
                aiv_idx = min(
                    range(aiv_slots),
                    key=lambda c: (worker_load[num_core_groups + c], (c - rr_aiv) % aiv_slots),
                )
            worker_load[num_core_groups + aiv_idx] += 1
            rr_aiv = (aiv_idx + 1) % aiv_slots
            core_group = aiv_idx // 2
            role = "aiv0" if (aiv_idx & 1) == 0 else "aiv1"
        else:
            preferred_cg = None
            if affinity_enabled:
                used_cgs = mix_op_used_cgs[model_op_id]
                mix_preds = [
                    (int(nodes[p].op_id), int(nodes[p].tile_id))
                    for p in real_preds[node_idx]
                    if catalog.model_op_to_core_mode[int(nodes[p].op_id)] == "mix"
                ]
                same_tile_cgs = [
                    op_tile_to_cg[key]
                    for key in mix_preds
                    if key[1] == int(node.tile_id) and key in op_tile_to_cg
                ]
                if same_tile_cgs and same_tile_cgs[0] not in used_cgs:
                    preferred_cg = same_tile_cgs[0]
                elif mix_preds:
                    unique_pred_cgs = {op_tile_to_cg[k] for k in mix_preds if k in op_tile_to_cg}
                    if len(unique_pred_cgs) == 1:
                        cand_cg = next(iter(unique_pred_cgs))
                        if cand_cg not in used_cgs:
                            preferred_cg = cand_cg
            if preferred_cg is not None:
                core_group = preferred_cg
            else:
                core_group = min(
                    range(num_core_groups),
                    key=lambda c: (
                        max(
                            worker_load[c],
                            worker_load[num_core_groups + 2 * c],
                            worker_load[num_core_groups + 2 * c + 1],
                        ),
                        (c - rr_mix) % num_core_groups,
                    ),
                )
            worker_load[core_group] += 4
            worker_load[num_core_groups + 2 * core_group] += 4
            worker_load[num_core_groups + 2 * core_group + 1] += 4
            rr_mix = (core_group + 1) % num_core_groups
            op_tile_to_cg[(model_op_id, int(node.tile_id))] = core_group
            mix_op_used_cgs[model_op_id].add(core_group)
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
                model_op_id=model_op_id,
            )
        )
        for io_slot, graph_tid in enumerate(op_io_tids[model_op_id]):
            tid_to_ios_positions[graph_tid].append((task_id, io_slot))

    if collective_ops:
        _verify_collective_co_schedulable(tasks, ordered_nodes, nodes, collective_ops)

    return tuple(tasks), dict(tid_to_ios_positions)


def _inject_shared_shmem_stage_edges(
    *,
    program,
    opgraph,
    nodes: Sequence[object],
    real_node_indices: Sequence[int],
    real_preds_mut: Dict[int, set[int]],
    real_succs: Dict[int, list[int]],
    indeg: Dict[int, int],
    catalog: DecentralizedOpCatalog,
    collective_ops: set[int],
    memory_report: Mapping | None,
) -> None:
    """Serialize overlapping ShmemRecyclable stages across all collective tiles."""
    if len(collective_ops) < 2 or memory_report is None:
        return
    tensors_map = memory_report.get("tensors")
    if not isinstance(tensors_map, (Mapping, Sequence)) or isinstance(tensors_map, (str, bytes)):
        return

    op_types = getattr(catalog, "model_op_to_op_type", None) or {}
    op_table = getattr(program, "_op_table", {})
    stage_spans: Dict[int, tuple[tuple[int, int], ...]] = {}
    for mop in sorted(collective_ops):
        op_type = str(op_types.get(mop, ""))
        task_obj = op_table.get(mop)
        if _is_planned_collective(op_type, task_obj):
            stage_tid, flags_tid = _collective_stage_flag_tids(program, opgraph, mop, op_type)
            stage_pool, stage_offset, stage_bytes = _lookup_tensor_mem(memory_report, stage_tid)
            flags_pool, flags_offset, flags_bytes = _lookup_tensor_mem(memory_report, flags_tid)
            if stage_pool is None or stage_offset is None or stage_bytes is None:
                raise ValueError(
                    f"planned collective op_id={mop} ({op_type}) missing ShmemRecyclable stage "
                    "entry in memory_report"
                )
            if flags_pool is None or flags_offset is None or flags_bytes is None:
                raise ValueError(
                    f"planned collective op_id={mop} ({op_type}) missing ShmemPersistent flags "
                    "entry in memory_report"
                )
        spans: list[tuple[int, int]] = []
        seen_spans: set[tuple[int, int]] = set()
        for tid in _node_io_tids(program, opgraph, mop):
            pool, off, size = _lookup_tensor_mem(memory_report, tid)
            if pool == 3 and off is not None and size is not None and size > 0:
                span = (int(off), int(off) + int(size))
                if span not in seen_spans:
                    seen_spans.add(span)
                    spans.append(span)
        if spans:
            stage_spans[mop] = tuple(spans)

    if len(stage_spans) < 2:
        return

    coll_nodes: Dict[int, list[int]] = defaultdict(list)
    for idx in real_node_indices:
        mop = int(nodes[idx].op_id)
        if mop in collective_ops:
            coll_nodes[mop].append(idx)

    sorted_staged = sorted(stage_spans)
    staged_bit = {mop: bit for bit, mop in enumerate(sorted_staged)}

    # Propagate reachability bitmasks between ShmemRecyclable collectives in TileGraph order.
    tmp_indeg = dict(indeg)
    q = [idx for idx in real_node_indices if tmp_indeg[idx] == 0]
    qi = 0
    node_anc: Dict[int, int] = defaultdict(int)
    coll_anc: Dict[int, int] = defaultdict(int)
    while qi < len(q):
        cur = q[qi]
        qi += 1
        mask = node_anc[cur]
        cur_mop = int(nodes[cur].op_id)
        if cur_mop in staged_bit:
            coll_anc[cur_mop] |= mask
            mask |= 1 << staged_bit[cur_mop]
        for nxt in real_succs[cur]:
            node_anc[nxt] |= mask
            tmp_indeg[nxt] -= 1
            if tmp_indeg[nxt] == 0:
                q.append(nxt)
    if qi != len(real_node_indices):
        raise ValueError("Cycle detected in Blade TileGraph before SHMEM stage ordering")

    for u in sorted_staged:
        for v in sorted_staged:
            if u < v:
                uv = bool((coll_anc[v] >> staged_bit[u]) & 1)
                vu = bool((coll_anc[u] >> staged_bit[v]) & 1)
                if uv and vu:
                    raise ValueError(
                        f"Existing TileGraph contains mutual reachability between collectives {u} and {v}"
                    )

    # Order overlapping-stage collectives topologically, tie-breaking by logical op_id.
    overlap_succs: Dict[int, list[int]] = defaultdict(list)
    overlap_indeg: Dict[int, int] = {mop: 0 for mop in sorted_staged}
    for i, u in enumerate(sorted_staged):
        u_spans = stage_spans[u]
        for v in sorted_staged[i + 1:]:
            v_spans = stage_spans[v]
            if not any(max(us, vs) < min(ue, ve) for us, ue in u_spans for vs, ve in v_spans):
                continue
            if (coll_anc[v] >> staged_bit[u]) & 1:
                overlap_succs[u].append(v)
                overlap_indeg[v] += 1
            elif (coll_anc[u] >> staged_bit[v]) & 1:
                overlap_succs[v].append(u)
                overlap_indeg[u] += 1

    order_heap = [mop for mop in sorted_staged if overlap_indeg[mop] == 0]
    heapq.heapify(order_heap)
    stage_order: list[int] = []
    while order_heap:
        cur_mop = heapq.heappop(order_heap)
        stage_order.append(cur_mop)
        for nxt_mop in overlap_succs[cur_mop]:
            overlap_indeg[nxt_mop] -= 1
            if overlap_indeg[nxt_mop] == 0:
                heapq.heappush(order_heap, nxt_mop)
    if len(stage_order) != len(sorted_staged):
        raise ValueError("Cycle detected while ordering overlapping ShmemRecyclable stages")

    # Chain all tiles of prev_op -> all tiles of next_op across every uncovered overlapping range
    # so every peer reader completes its READ_DONE_ACK before any tile overwrites the stage.
    for j in range(1, len(stage_order)):
        nxt_mop = stage_order[j]
        uncovered = list(stage_spans[nxt_mop])
        for i in range(j - 1, -1, -1):
            if not uncovered:
                break
            prev_mop = stage_order[i]
            new_uncovered: list[tuple[int, int]] = []
            overlapped = False
            for s, e in uncovered:
                rem = [(s, e)]
                for p_start, p_end in stage_spans[prev_mop]:
                    next_rem: list[tuple[int, int]] = []
                    for rs, re in rem:
                        if max(rs, p_start) >= min(re, p_end):
                            next_rem.append((rs, re))
                        else:
                            overlapped = True
                            if rs < p_start:
                                next_rem.append((rs, p_start))
                            if p_end < re:
                                next_rem.append((p_end, re))
                    rem = next_rem
                new_uncovered.extend(rem)
            uncovered = new_uncovered
            if not overlapped:
                continue
            for src_node in coll_nodes[prev_mop]:
                for dst_node in coll_nodes[nxt_mop]:
                    if src_node not in real_preds_mut[dst_node]:
                        real_preds_mut[dst_node].add(src_node)
                        real_succs[src_node].append(dst_node)
                        indeg[dst_node] += 1


def _verify_collective_co_schedulable(
    tasks: Sequence[TaskSpec],
    ordered_nodes: Sequence[int],
    nodes: Sequence[object],
    collective_ops: set[int],
) -> None:
    """Contract multi-tile collectives into supernodes and verify DAG + FIFO acyclicity."""
    num_tasks = len(tasks)
    task_group: list[int] = [0] * num_tasks
    coll_group_id: Dict[int, int] = {}
    next_group = 0
    for task_id, node_idx in enumerate(ordered_nodes):
        mop = int(nodes[node_idx].op_id)
        if mop in collective_ops:
            gid = coll_group_id.get(mop)
            if gid is None:
                gid = next_group
                coll_group_id[mop] = gid
                next_group += 1
            task_group[task_id] = gid
        else:
            task_group[task_id] = next_group
            next_group += 1

    for task in tasks:
        sg = task_group[task.task_id]
        mop = int(nodes[ordered_nodes[task.task_id]].op_id)
        if mop not in collective_ops:
            continue
        for dep_tid in task.deps:
            if task_group[dep_tid] == sg:
                raise ValueError(
                    f"Collective op_id={mop} has intra-collective tile dependency "
                    f"(task {dep_tid} -> {task.task_id})"
                )

    succs: list[set[int]] = [set() for _ in range(next_group)]
    indeg: list[int] = [0] * next_group

    def add_edge(u: int, v: int) -> None:
        if u == v or v in succs[u]:
            return
        succs[u].add(v)
        indeg[v] += 1

    for task in tasks:
        vg = task_group[task.task_id]
        for dep_tid in task.deps:
            add_edge(task_group[dep_tid], vg)

    last_on_queue: Dict[tuple[str, int], int] = {}
    for task in tasks:
        if task.role == "mix":
            qkeys = (("aic", task.core_group), ("aiv0", task.core_group), ("aiv1", task.core_group))
        elif task.role == "pure_aiv":
            qkeys = (("pure_aiv", task.core_group),)
        else:
            qkeys = ((task.role, task.core_group),)
        cur_g = task_group[task.task_id]
        for qk in qkeys:
            prev_tid = last_on_queue.get(qk)
            if prev_tid is not None:
                prev_g = task_group[prev_tid]
                if prev_g == cur_g:
                    raise ValueError(
                        f"Collective placed two tiles onto the same worker queue {qk}"
                    )
                add_edge(prev_g, cur_g)
            last_on_queue[qk] = task.task_id

    q = [g for g in range(next_group) if indeg[g] == 0]
    qi = 0
    while qi < len(q):
        cur = q[qi]
        qi += 1
        for nxt in succs[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    if qi != next_group:
        raise ValueError("Collective co-scheduling deadlock detected in static worker queues")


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
        collective_order: Sequence[tuple[str, int, int]] = (),
        collective_descriptors: Sequence[Mapping[str, object]] = (),
        tasks: Sequence[TaskSpec] = (),
    ) -> None:
        self.compiled = compiled
        self.schedule = schedule
        self.device_id = int(device_id)
        self._prepared_memory = prepared_memory
        self._tid_to_ios_positions = {int(k): tuple(v) for k, v in tid_to_ios_positions.items()}
        self._base_owners: tuple = tuple(owners)
        self._external_owners: Dict[int, object] = {}
        self._pending_owners: tuple = ()
        self._tensor_names = dict(tensor_names or {})
        self._ios_words_cpu = schedule.ios_blob.detach().cpu().contiguous()
        self._ext_addrs_snapshot = dict(external_addrs or {})
        self._collective_order = tuple(
            (str(op), int(tiles), int(ws)) for op, tiles, ws in collective_order
        )
        self._collective_descriptors = tuple(dict(desc) for desc in collective_descriptors)
        self._tasks: tuple[TaskSpec, ...] = tuple(tasks)
        self._expected_gen = 0
        self._launch_count = 0
        initial_stream = torch.npu.current_stream(self.device_id)
        self._last_stream = initial_stream
        self._last_stream_address = int(initial_stream.npu_stream)
        self._launch_event = None
        self._consumer_events: Dict[int, object] = {}
        self._raw_consumer_streams: set[int] = set()
        self._lock = threading.RLock()
        self.quarantined = False
        self._closed = False

    def _quarantine(self) -> None:
        self.quarantined = True
        if self not in _QUARANTINED_SESSIONS:
            _QUARANTINED_SESSIONS.append(self)

    @property
    def _owners(self) -> tuple:
        return (*self._base_owners, *self._external_owners.values(), *self._pending_owners)

    def _ensure_usable(self) -> None:
        if self._closed:
            raise RuntimeError("decentralized session is closed")
        if self.quarantined:
            raise RuntimeError("decentralized session completion unknown; restart this process")

    def _stream_for(self, stream_or_address):
        current = torch.npu.current_stream(self.device_id)
        if hasattr(stream_or_address, "npu_stream"):
            addr = int(stream_or_address.npu_stream)
            return stream_or_address, (addr == int(current.npu_stream))
        stream_addr = int(stream_or_address)
        if int(current.npu_stream) == stream_addr:
            return current, True
        ext_cls = getattr(torch.npu, "ExternalStream", None)
        if callable(ext_cls):
            return ext_cls(stream_addr), False
        return None, False

    def _wait_launch_and_consumers(self) -> None:
        try:
            if self._launch_event is not None:
                self._launch_event.synchronize()
                self._launch_event = None
            for ev in list(self._consumer_events.values()):
                ev.synchronize()
            self._consumer_events.clear()
            for raw_addr in list(self._raw_consumer_streams):
                _synchronize_raw_stream(self.device_id, raw_addr)
            self._raw_consumer_streams.clear()
        except Exception:
            self._quarantine()
            raise

    def _device_ctx(self):
        dev_fn = getattr(torch.npu, "device", None)
        return dev_fn(self.device_id) if callable(dev_fn) else nullcontext()

    def run(self, stream_address, *, profile_metadata: dict | None = None) -> None:
        with self._lock:
            self._ensure_usable()
            stream_addr = int(stream_address.npu_stream) if hasattr(stream_address, "npu_stream") else int(stream_address)
            target_stream, is_current = self._stream_for(stream_address)
            if target_stream is None:
                raise RuntimeError(
                    "non-current raw stream handle requires a torch.npu.Stream object"
                )
            if self._raw_consumer_streams:
                try:
                    for raw_addr in list(self._raw_consumer_streams):
                        _synchronize_raw_stream(self.device_id, raw_addr)
                    self._raw_consumer_streams.clear()
                except Exception:
                    self._quarantine()
                    raise

            if self._expected_gen >= self._MAX_GEN:
                self._wait_launch_and_consumers()
                try:
                    with self._device_ctx():
                        if is_current:
                            self.schedule.completion_buf.zero_()
                        else:
                            with torch.npu.stream(target_stream):
                                self.schedule.completion_buf.zero_()
                except Exception:
                    self._quarantine()
                    raise
                self._expected_gen = 1
            else:
                if self._launch_event is not None and self._last_stream_address != stream_addr:
                    target_stream.wait_event(self._launch_event)
                for c_stream, c_ev in list(self._consumer_events.items()):
                    if c_stream != stream_addr:
                        target_stream.wait_event(c_ev)
                self._expected_gen += 1

            try:
                with self._device_ctx():
                    if is_current:
                        self.compiled.launch(self.schedule, expected_gen=self._expected_gen)
                    else:
                        with torch.npu.stream(target_stream):
                            self.compiled.launch(self.schedule, expected_gen=self._expected_gen)
                    launch_ev = torch.npu.Event()
                    launch_ev.record(target_stream)
                    self._launch_event = launch_ev
            except Exception:
                self._quarantine()
                raise
            self._last_stream = target_stream
            self._last_stream_address = stream_addr
            self._launch_count += 1
            if profile_metadata is not None:
                profile_metadata.update({
                    "device_id": self.device_id,
                    "execution_backend": "decentralized",
                    "launch_count": self._launch_count,
                    "expected_gen": self._expected_gen,
                })

    def synchronize(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self.quarantined:
                raise RuntimeError("decentralized session completion unknown; restart this process")
            self._wait_launch_and_consumers()

    def copy_to(self, key, data: bytes) -> None:
        with self._lock:
            self._ensure_usable()
            if self._prepared_memory is None:
                raise RuntimeError("copy_to requires planned memory")
            self._wait_launch_and_consumers()
            self._prepared_memory.native.copy_to(key, data)

    def copy_from(self, key) -> bytes:
        with self._lock:
            self._ensure_usable()
            if self._prepared_memory is None:
                raise RuntimeError("copy_from requires planned memory")
            self._wait_launch_and_consumers()
            return self._prepared_memory.native.copy_from(key)

    def _resolve_tid(self, key: object) -> int:
        if isinstance(key, str):
            if key not in self._tensor_names:
                raise ValueError(f"unknown tensor name {key!r}")
            return int(self._tensor_names[key])
        if isinstance(key, bool) or not isinstance(key, int):
            raise TypeError(f"tensor key must be int or str, got {type(key).__name__}")
        return int(key)

    def _patch_ios_for_addresses(self, addresses: Mapping[object, int]) -> list[tuple[int, int]]:
        updates: list[tuple[int, int]] = []
        word_writes: list[tuple[int, int]] = []
        task_offsets = self.schedule.task_ios_offsets or {}
        for key, raw_addr in addresses.items():
            tid = self._resolve_tid(key)
            new_addr = int(raw_addr)
            if new_addr <= 0:
                raise ValueError(f"external address for tensor {key!r} must be non-null, got {new_addr}")
            positions = self._tid_to_ios_positions.get(tid, ())
            for task_id, io_slot in positions:
                word_off = task_offsets.get(task_id, -1)
                if word_off < 0:
                    raise RuntimeError(f"missing ios word offset for task {task_id}")
                word_writes.append((word_off + io_slot, new_addr))
            updates.append((tid, new_addr))

        for pos, new_addr in word_writes:
            self._ios_words_cpu[pos] = new_addr
        for tid, new_addr in updates:
            self._ext_addrs_snapshot[tid] = new_addr

        if word_writes:
            try:
                upload_stream, is_current = self._stream_for(
                    self._last_stream if self._last_stream is not None else self._last_stream_address
                )
                if upload_stream is None:
                    raise RuntimeError("upload stream is unavailable for raw stream handle")
                if is_current:
                    self.schedule.ios_blob.copy_(self._ios_words_cpu)
                else:
                    with torch.npu.stream(upload_stream):
                        self.schedule.ios_blob.copy_(self._ios_words_cpu)
                upload_ev = torch.npu.Event()
                upload_ev.record(upload_stream)
                upload_ev.synchronize()
            except Exception:
                self._quarantine()
                raise
        return updates

    def rebind_external(self, addresses: Mapping[object, int], owners: tuple) -> None:
        with self._lock:
            self._ensure_usable()
            validated: dict[int, int] = {}
            for key, raw_addr in addresses.items():
                tid = self._resolve_tid(key)
                addr = int(raw_addr)
                if addr <= 0:
                    raise ValueError(f"external address for tensor {key!r} must be non-null, got {addr}")
                validated[tid] = addr
            next_owners = tuple(owners)

            self._wait_launch_and_consumers()
            self._pending_owners = next_owners
            try:
                if self._prepared_memory is not None:
                    self._prepared_memory.native.rebind_external(validated, next_owners)
                self._patch_ios_for_addresses(validated)
                self._base_owners = next_owners
                self._pending_owners = ()
            except Exception:
                self._quarantine()
                raise

    def update_external_addrs(self, changed: Mapping[object, int], owners: Mapping[object, object]) -> None:
        with self._lock:
            self._ensure_usable()
            if set(changed.keys()) != set(owners.keys()):
                raise ValueError("changed addresses and owners keys must match")
            resolved_addrs: dict[int, int] = {}
            resolved_owners: dict[int, object] = {}
            for key, raw_addr in changed.items():
                tid = self._resolve_tid(key)
                addr = int(raw_addr)
                if addr <= 0:
                    raise ValueError(f"external address for tensor {key!r} must be non-null, got {addr}")
                owner = owners[key]
                if hasattr(owner, "data_ptr") and int(owner.data_ptr()) != addr:
                    raise ValueError(
                        f"owner tensor data_ptr ({int(owner.data_ptr())}) does not match "
                        f"address ({addr}) for tensor {key!r}"
                    )
                resolved_addrs[tid] = addr
                resolved_owners[tid] = owner

            self._wait_launch_and_consumers()
            self._pending_owners = tuple(resolved_owners.values())
            try:
                self._patch_ios_for_addresses(resolved_addrs)
                self._external_owners.update(resolved_owners)
                self._pending_owners = ()
            except Exception:
                self._quarantine()
                raise

    def record_consumer(self, stream_address) -> None:
        with self._lock:
            self._ensure_usable()
            stream_addr = int(stream_address.npu_stream) if hasattr(stream_address, "npu_stream") else int(stream_address)
            consumer_stream, _ = self._stream_for(stream_address)
            if consumer_stream is None:
                self._raw_consumer_streams.add(stream_addr)
                return
            try:
                ev = torch.npu.Event()
                ev.record(consumer_stream)
            except Exception:
                # Stream may still have in-flight readers after Event/record fails;
                # retain raw stream tracking and quarantine session before failing.
                self._raw_consumer_streams.add(stream_addr)
                self._quarantine()
                raise
            self._consumer_events[stream_addr] = ev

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
            "collective_order": self._collective_order,
            "collective_descriptors": self._collective_descriptors,
        }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self.quarantined:
                self._quarantine()
                raise RuntimeError("decentralized session completion unknown; storage retained, restart this process")
            try:
                self._wait_launch_and_consumers()
            except Exception:
                self._quarantine()
                raise
            self._closed = True
            self._base_owners = ()
            self._external_owners.clear()
            self._pending_owners = ()
