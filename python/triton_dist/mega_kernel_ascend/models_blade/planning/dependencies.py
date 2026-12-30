# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L2 tile-level dependency derivation from GM backing values and L1-A AccessWindows."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Mapping

from ..ir.types import Program
from ..operators.contracts import AccessWindow, VariantSolution
from .contracts import TaskNode


@dataclass(frozen=True)
class DependencyGraph:
    """Derived tile tasks plus raw footprint intersection metrics."""

    tasks: tuple[TaskNode, ...]
    raw_dependency_edges: int
    max_task_predecessors: int
    op_task_ranges: Mapping[str, tuple[int, int]]


def _index_windows(
    variant: VariantSolution,
) -> tuple[dict[tuple[int, int], list[AccessWindow]], dict[tuple[int, int], list[AccessWindow]]]:
    reads: dict[tuple[int, int], list[AccessWindow]] = defaultdict(list)
    writes: dict[tuple[int, int], list[AccessWindow]] = defaultdict(list)
    for w in variant.access_windows:
        key = (w.tile_id, w.port_index)
        if w.role in ("read", "read_write"):
            reads[key].append(w)
        if w.role in ("write", "read_write"):
            writes[key].append(w)
    return reads, writes


def _project_window_to_root(
    program: Program,
    in_vid: str,
    root_vid: str,
    win: AccessWindow,
) -> AccessWindow:
    """Translate a consumer AccessWindow from view-local coordinates into backing-root GM coordinates."""
    if in_vid == root_vid:
        return win
    in_val = program.values[in_vid]
    root_val = program.values[root_vid]
    byte_off = program.root_byte_offset(in_vid)

    # Exact 2D row-slice shift when contiguous, same dtype, and matching trailing width.
    if (
        win.exact
        and win.box_offsets
        and in_val.type.is_contiguous()
        and root_val.type.is_contiguous()
        and in_val.type.dtype is root_val.type.dtype
        and len(in_val.type.concrete_shape()) == 2
        and len(root_val.type.concrete_shape()) == 2
    ):
        _, root_cols = root_val.type.concrete_shape()
        _, in_cols = in_val.type.concrete_shape()
        row_bytes = root_cols * root_val.type.dtype.element_size
        if in_cols == root_cols and row_bytes > 0 and byte_off % row_bytes == 0:
            row_shift = byte_off // row_bytes
            return AccessWindow(
                port_index=win.port_index,
                role=win.role,
                tile_id=win.tile_id,
                byte_start=win.byte_start + byte_off,
                byte_end=win.byte_end + byte_off,
                exact=True,
                box_offsets=(win.box_offsets[0] + row_shift, win.box_offsets[1]),
                box_extents=win.box_extents,
            )

    # Non-contiguous or shape-reinterpreted views fall back to conservative shifted root byte interval.
    if not in_val.type.is_contiguous():
        return AccessWindow(
            port_index=win.port_index,
            role=win.role,
            tile_id=win.tile_id,
            byte_start=0,
            byte_end=root_val.type.nbytes(),
            exact=False,
        )
    return AccessWindow(
        port_index=win.port_index,
        role=win.role,
        tile_id=win.tile_id,
        byte_start=win.byte_start + byte_off,
        byte_end=win.byte_end + byte_off,
        exact=False,
    )


def derive_dependencies(
    program: Program,
    variants: Mapping[str, VariantSolution],
    *,
    expert_skip_groups: tuple[tuple[int, int, int], ...] = (),
) -> DependencyGraph:
    """Build concrete tile TaskNodes and exact GM tile-footprint dependency edges.

    When ``expert_skip_groups`` are declared from L1-A ``expert_lane_parallel`` ops,
    constructs the exact 1-to-1 per-lane dependency chain required by
    ``driver.cpp::prepareInactiveExperts()`` while verifying every pruned ancestor
    (e.g. sort/count outputs) is transitively dominated by the chain.
    """
    # Map each GM value (and backing root for state updates) to its producer (op_id, out_port_idx, task_ids).
    value_producer: dict[str, tuple[str, int, tuple[int, ...]]] = {}
    value_readers: dict[str, list[int]] = defaultdict(list)
    state_writer: dict[tuple[str, int], tuple[int, ...]] = {}
    state_readers: dict[tuple[str, int], list[int]] = defaultdict(list)

    tasks_list: list[TaskNode] = []
    op_task_ranges: dict[str, tuple[int, int]] = {}
    raw_edges = 0
    max_preds = 0
    task_ancestors: list[set[int]] = []

    skip_up_to_prod: dict[int, int] = {up: prod for prod, up, _down in expert_skip_groups}
    skip_lane_prev: dict[int, int] = {
        k: k - 1 for _prod, up, down in expert_skip_groups for k in range(up + 1, down + 1)
    }

    # Pre-index access windows per op.
    op_reads: dict[str, dict[tuple[int, int], list[AccessWindow]]] = {}
    op_writes: dict[str, dict[tuple[int, int], list[AccessWindow]]] = {}
    for op in program.ops:
        reads, writes = _index_windows(variants[op.id])
        op_reads[op.id] = reads
        op_writes[op.id] = writes

    for op_idx, op in enumerate(program.ops):
        var = variants[op.id]
        start_tid = len(tasks_list)
        op_tids = tuple(range(start_tid, start_tid + var.tile_count))
        op_task_ranges[op.id] = (start_tid, start_tid + var.tile_count)

        for tile_id in range(var.tile_count):
            tid = start_tid + tile_id
            preds: set[int] = set()

            # 1. Data dependencies via shared backing GM values (windows translated to root coordinates).
            for in_port_idx, in_vid in enumerate(op.inputs):
                root_vid = program.root_value_id(in_vid)
                prod = value_producer.get(root_vid)
                if prod is None:
                    continue
                prod_op_id, prod_out_port, prod_tids = prod
                raw_c_wins = op_reads[op.id].get((tile_id, in_port_idx), ())
                c_wins = tuple(
                    _project_window_to_root(program, in_vid, root_vid, cw) for cw in raw_c_wins
                )
                for prod_tile_id, prod_tid in enumerate(prod_tids):
                    p_wins = op_writes[prod_op_id].get((prod_tile_id, prod_out_port), ())
                    if not c_wins or not p_wins:
                        preds.add(prod_tid)
                    elif any(pw.intersects(cw) for pw in p_wins for cw in c_wins):
                        preds.add(prod_tid)

            # 2. Explicit state version dependencies and in-place alias WAR/WAW dependencies:
            for sname, sver in op.state_reads:
                if sver > 0 and (sname, sver) in state_writer:
                    preds.update(state_writer[(sname, sver)])
            for sname, sver in op.state_writes:
                if sver > 0:
                    if (sname, sver - 1) in state_readers:
                        preds.update(state_readers[(sname, sver - 1)])
                    if (sname, sver - 1) in state_writer:
                        preds.update(state_writer[(sname, sver - 1)])
            for alias_idx in var.alias_input_indices:
                if alias_idx < len(op.inputs):
                    alias_root = program.root_value_id(op.inputs[alias_idx])
                    if alias_root in value_readers:
                        preds.update(value_readers[alias_root])
                    if alias_root in value_producer:
                        preds.update(value_producer[alias_root][2])

            # 3. Exact expert-lane dependency reduction for L1-A expert_lane_parallel skip chains:
            #    - up[lane] depends strictly on all producer tiles (any ancestor such as sort
            #      must already be transitively dominated by every producer tile);
            #    - op[lane] (up < op <= down) depends strictly on (op - 1)[lane] (1-to-1 lane chain,
            #      pruning cross-lane whole-tensor edges and transitively dominated ancestors).
            if op_idx in skip_up_to_prod:
                prod_lo, prod_hi = op_task_ranges[program.ops[skip_up_to_prod[op_idx]].id]
                prod_set = set(range(prod_lo, prod_hi))
                dom_anc = set(prod_set)
                for pt in prod_set:
                    dom_anc.update(task_ancestors[pt])
                if prod_set and preds.issubset(dom_anc):
                    preds = prod_set
            elif op_idx in skip_lane_prev and var.expert_lane_parallel:
                prev_op = program.ops[skip_lane_prev[op_idx]]
                prev_var = variants[prev_op.id]
                if prev_var.expert_lane_parallel and prev_var.tile_count == var.tile_count:
                    prev_lo, prev_hi = op_task_ranges[prev_op.id]
                    prev_lane_tid = prev_lo + tile_id
                    prev_set = set(range(prev_lo, prev_hi))
                    dom_anc = {prev_lane_tid} | task_ancestors[prev_lane_tid] | prev_set
                    if preds.issubset(dom_anc):
                        preds = {prev_lane_tid}

            sorted_preds = tuple(sorted(preds))
            anc: set[int] = set(sorted_preds)
            for p in sorted_preds:
                anc.update(task_ancestors[p])
            task_ancestors.append(anc)
            raw_edges += len(sorted_preds)
            if len(sorted_preds) > max_preds:
                max_preds = len(sorted_preds)

            tasks_list.append(
                TaskNode(
                    task_id=tid,
                    op_index=op_idx,
                    op_id=op.id,
                    tile_id=tile_id,
                    tile_count=var.tile_count,
                    variant=var,
                    input_value_ids=op.inputs,
                    output_value_ids=op.outputs,
                    predecessors=sorted_preds,
                )
            )

        for in_vid in op.inputs:
            value_readers[program.root_value_id(in_vid)].extend(op_tids)
        for out_port_idx, out_vid in enumerate(op.outputs):
            value_producer[out_vid] = (op.id, out_port_idx, op_tids)
        for alias_idx in var.alias_input_indices:
            if alias_idx < len(op.inputs):
                alias_root = program.root_value_id(op.inputs[alias_idx])
                value_producer[alias_root] = (op.id, 0, op_tids)
        for sname, sver in op.state_reads:
            state_readers[(sname, sver)].extend(op_tids)
        for sname, sver in op.state_writes:
            state_writer[(sname, sver)] = op_tids

    return DependencyGraph(
        tasks=tuple(tasks_list),
        raw_dependency_edges=raw_edges,
        max_task_predecessors=max_preds,
        op_task_ranges=op_task_ranges,
    )
