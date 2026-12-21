# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Native static fusion: source wave packing, CSR scoreboard and full phase IO.

The schedule is shared by inline Triton dispatch and separately compiled native
fusion bitcode. Neither path requires a reference checkout or compiler bridge.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
import hashlib
import struct
import textwrap
from types import MappingProxyType, SimpleNamespace
import weakref

from ..core.registry import OpIOPolicy
from ..core.task_base import OpTask


def select_fusion_groups(graph, enabled, kernel_types, op_order=None):
    """Session's local linear grouping, returning graph IDs in creation order.

    Visit registration order, choose the latest compatible input producer,
    and extend an existing group only through its current tail. Workspace and
    control dependencies do not opt a pair into fusion.
    """
    order = tuple(range(len(graph.ops))) if op_order is None else tuple(op_order)
    if len(order) != len(graph.ops) or set(order) != set(range(len(graph.ops))):
        raise ValueError("fusion order must contain every graph op exactly once")
    group_of, groups, producer_by_tensor = {}, [], {}
    for consumer_index, consumer in enumerate(order):
        if enabled.get(consumer, False) and consumer not in group_of:
            selected_producer = None
            for tid in graph.ops[consumer].inputs:
                producer_index = producer_by_tensor.get(tid)
                if producer_index is None:
                    continue
                producer = order[producer_index]
                if not enabled.get(producer, False) or kernel_types[producer] != kernel_types[consumer]:
                    continue
                producer_group = group_of.get(producer)
                if producer_group is not None and groups[producer_group][-1] != producer:
                    continue
                if selected_producer is None or producer_index > selected_producer:
                    selected_producer = producer_index
            if selected_producer is not None:
                producer = order[selected_producer]
                producer_group = group_of.get(producer)
                if producer_group is None:
                    producer_group = len(groups)
                    groups.append([producer, consumer])
                    group_of[producer] = producer_group
                else:
                    groups[producer_group].append(consumer)
                group_of[consumer] = producer_group
        for tid in graph.ops[consumer].outputs:
            producer_by_tensor[tid] = consumer_index
    return tuple(tuple(group) for group in groups)


def _fusion_groups(builder, kernel_types):
    groups = tuple(getattr(builder, "_fusion_groups", ()))
    if not getattr(builder, "_enable_static_fusion", False):
        return groups
    from ..core.registry import registry
    order = builder._registration_ordered_ids()
    positions = {op: index for index, op in enumerate(order)}
    enabled = {op: registry.get_op_mapping(task.op_type).static_fusion
               for op, task in builder._op_table.items()}
    kinds = {op: kernel_types.get(task.op_type, {"aic": 0, "aiv": 1, "mix": 2}.get(
        getattr(builder._tiling_specs[op], "engine", None), -1)) for op, task in builder._op_table.items()}
    selected = select_fusion_groups(builder._graph.export(), enabled, kinds, order)
    # Both paths queue registration IDs into the same contraction. Existing
    # overlap/convexity/engine checks also apply when callers supply groups.
    return groups + tuple((tuple(positions[op] for op in group), builder._intended_block_dim) for group in selected)


@dataclass(frozen=True)
class FusionSchedule:
    op_ids: tuple
    counts: tuple
    starts: tuple
    waves: tuple
    row_ptr: tuple
    col_idx: tuple
    targets: tuple
    workers: int
    lane_local: bool
    kernel_type: int

    @property
    def initializers(self):
        rows = ((0,) * len(self.targets), self.targets, self.row_ptr, self.col_idx)
        return tuple(struct.pack("<" + "i" * len(row), *row) for row in rows)


def schedule(graph, tiles, op_ids, num_cores, kernel_types):
    """Port of generateFusedKernel's wave/CSR decisions, before tile rewrites."""
    ids = tuple(op_ids)
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("static fusion requires at least two distinct ops")
    if type(num_cores) is not int or not 0 < num_cores < 65535:
        raise ValueError("num_cores must be a positive runtime tile count")
    if any(type(i) is not int or not 0 <= i < len(graph.ops) for i in ids):
        raise ValueError("static fusion op ID out of range")
    engines = {kernel_types[i] for i in ids}
    if len(engines) != 1 or next(iter(engines)) not in (0, 1):
        raise ValueError("static fusion supports pure Cube or pure Vector groups, not MIX or heterogeneous groups")
    position = {op: p for p, op in enumerate(ids)}
    counts = tuple(sum(n.op_id == op for n in tiles.nodes) for op in ids)
    if not all(counts):
        raise ValueError("static fusion phases require executable tiles")
    starts, total = [], 0
    for count in counts:
        starts.append(total)
        total += count
    if total >= 2**31:
        raise ValueError("fusion scoreboard exceeds int32")
    inner = {n.id: starts[position[n.op_id]] + n.tile_id for n in tiles.nodes if n.op_id in position}
    phase = {n.id: position[n.op_id] for n in tiles.nodes if n.op_id in position}
    outgoing, targets, predecessors = [[] for _ in range(total)], [0] * total, [set() for _ in ids]
    producers = {tid: op.id for op in graph.ops for tid in op.outputs}
    for p, op_id in enumerate(ids):
        for tid in graph.ops[op_id].inputs:
            producer = producers.get(tid)
            if producer in position and producer != op_id:
                predecessors[p].add(position[producer])
    for edge in tiles.edges:
        if edge.src in inner and edge.dst in inner and edge.src != edge.dst:
            src, dst = inner[edge.src], inner[edge.dst]
            outgoing[src].append(dst)
            targets[dst] += 1
            if phase[edge.src] != phase[edge.dst]:
                predecessors[phase[edge.dst]].add(phase[edge.src])
            elif src >= dst:
                raise ValueError("cyclic or backwards intra-phase fusion dependency")
    wave_ids = [0] * len(ids)
    for p, preds in enumerate(predecessors):
        if any(pred >= p for pred in preds):
            raise ValueError("fusion op IDs must be topological")
        wave_ids[p] = max((wave_ids[pred] + 1 for pred in preds), default=0)
    waves = tuple(tuple(p for p, wave in enumerate(wave_ids) if wave == w) for w in range(max(wave_ids) + 1))
    row_ptr, columns = [0], []
    for row in outgoing:
        columns.extend(row)
        row_ptr.append(len(columns))
    lane = (len(columns) == counts[0] * (len(ids) - 1)
            and all(n == counts[0] for n in counts)
            and wave_ids == list(range(len(ids))))
    if lane:
        lane = all(outgoing[starts[p - 1] + i] == [starts[p] + i] and targets[starts[p] + i] == 1
                   for p in range(1, len(ids)) for i in range(counts[0]))
    return FusionSchedule(ids, counts, tuple(starts), waves, tuple(row_ptr), tuple(columns), tuple(targets),
                          min(num_cores, max(sum(counts[p] for p in wave) for wave in waves)), lane,
                          next(iter(engines)))


class _Rename(ast.NodeTransformer):
    """Substitute runtime names without changing constexpr strings."""
    def __init__(self, names):
        self.names = names

    def visit_Name(self, node):
        return ast.copy_location(ast.parse(self.names[node.id], mode="eval").body, node) if node.id in self.names else node


@dataclass(frozen=True)
class FusedProgram:
    schedule: FusionSchedule
    tasks: tuple
    io_offsets: tuple
    arg_offsets: tuple
    sync_slot: int
    payload: bytes
    cache_contract: tuple = ()

    def codegen(self):
        from ..core.code_generator import _generate_for_each_task
        s = self.schedule
        lines = [f"fusion_sync = ios + {self.sync_slot * 8}"]
        for wave in s.waves:
            total = sum(s.counts[p] for p in wave)
            lines.append(f"for fusion_wave_tile in range(tileid, {total}, {s.workers}):")
            offset = 0
            for p in wave:
                count, start = s.counts[p], s.starts[p]
                branch = [f"fusion_tile = fusion_wave_tile - {offset}",
                          f"fusion_inner = fusion_tile + {start}"]
                if not s.lane_local and any(s.targets[start:start + count]):
                    branch.append("fusion_wait(fusion_sync, fusion_inner)")
                child = ast.parse(_generate_for_each_task(self.tasks[p]))
                child = _Rename(dict(ios=f"(ios + {self.io_offsets[p] * 8})",
                                     args=f"(args + {self.arg_offsets[p]})",
                                     tileid="fusion_tile", tilecnt=str(count), op_id=str(self.tasks[p].op_id))).visit(child)
                if any(isinstance(n, ast.Name) and n.id == "ring" for n in ast.walk(child)):
                    raise ValueError("fusion child codegen must not read the outer task ring")
                branch.append(ast.unparse(ast.fix_missing_locations(child)))
                # Even the source's lane-local path requires the preceding
                # native asynchronous pipelines to finish before buffer reuse.
                branch.append("fusion_fence()")
                if not s.lane_local and s.row_ptr[start + count] != s.row_ptr[start]:
                    branch.append("fusion_notify(fusion_sync, fusion_inner)")
                cond = "if" if offset == 0 else "elif"
                lines.append(f"    {cond} fusion_wave_tile < {offset + count}:")
                lines.append(textwrap.indent("\n".join(branch), "        "))
                offset += count
        mode = "cube" if s.kernel_type == 0 else "vector"
        return f"with al.scope(core_mode={mode!r}):\n" + textwrap.indent("\n".join(lines), "    ")


@dataclass(frozen=True)
class FusionTiling:
    program: FusedProgram
    # This internal payload is an opaque concatenation of resolved child
    # contracts, not a selectable tiling plugin with another packed struct.
    contract = SimpleNamespace(packed_layout=SimpleNamespace(fields=(), names=()))
    inner_block = MappingProxyType({})
    tile_geometry = MappingProxyType({})

    @property
    def tilecnt(self):
        return self.program.schedule.workers

    @property
    def runtime(self):
        from .tiling.types import RuntimeTiling
        return RuntimeTiling({}, self.tilecnt)

    @property
    def packed_args(self):
        return self.program.payload


class ExecutionProgram:
    """A metadata-only execution view; public registration stays on its owner.

    Builder algorithms bind to this view so tiling, graph rewrites and dispatch
    types all use the same derived tables. Runtime resources stay on the
    source builder. No tensor, storage, device pool or session is copied.
    """
    _is_execution_program = True

    def __init__(self, builder, fusion_groups=None):
        self._owner = weakref.ref(builder)
        self._graph = builder._graph.clone()
        for key in ("_tiling", "_tiling_specs", "_tiling_decisions", "_op_types"):
            setattr(self, key, dict(getattr(builder, key)))
        self._op_table = {}
        for op_id, task in builder._op_table.items():
            task = copy.copy(task)
            task.io_tensors = [list(group) for group in task.io_tensors]
            task.extra_params = dict(task.extra_params)
            task.inner_block = self._tiling[op_id].inner_block
            self._op_table[op_id] = task
        self._fusion_groups = list(builder._fusion_groups if fusion_groups is None else fusion_groups)
        self._fusion_applied = False
        previous = getattr(builder, "_last_collective", None)
        self._last_collective = (self._graph._nodes[next(i for i, node in enumerate(builder._graph._nodes) if node is previous)]
                                 if previous is not None else None)

    def refresh_dispatch_types(self, fusion_entries=None, exported_calls=None):
        from .model_builder import _DispatchTypeRegistry
        from ..core.code_generator import _generate_dispatch_body
        self._dispatch_type_registry = _DispatchTypeRegistry()
        for op_id, task in sorted(self._op_table.items()):
            body = _generate_dispatch_body(task, (fusion_entries or {}).get(op_id),
                                            (exported_calls or {}).get(op_id))
            task.dispatch_type = self._dispatch_type_registry.assign(body)
            self._graph._nodes[op_id].extra_params["dispatch_type"] = task.dispatch_type

    def __getattr__(self, name):
        owner = self._owner()
        if owner is None:
            raise RuntimeError("execution program's builder was released")
        value = getattr(owner, name)
        if getattr(value, "__self__", None) is owner:
            return value.__func__.__get__(self, type(self))
        return value


def source_identity(builder, kernel_types, fusion_groups=None):
    """All source inputs that affect a derived graph, without rewriting it."""
    from triton_dist.mega_triton_kernel.core.op_graph import serialize_opgraph
    from ..core.registry import registry
    tasks = tuple((i, task.op_type, registry.get_codegen(task.op_type)(task),
                   kernel_types.get(task.op_type, getattr(builder._tiling_specs[i], "engine", None)),
                   registry.get_op_mapping(task.op_type).static_fusion,
                   tuple(tuple(id(t) for t in group) for group in task.io_tensors))
                  for i, task in sorted(builder._op_table.items()))
    tiling = tuple((i, spec.key, spec.policy_version, tuple(spec.contract.packed_layout.fields),
                    tuple(sorted(builder._tiling[i].inner_block.items())),
                    tuple(sorted(builder._tiling[i].tile_geometry.items())),
                    builder._tiling[i].tilecnt, bytes(builder._tiling[i].packed_args))
                   for i, spec in sorted(builder._tiling_specs.items()))
    return (serialize_opgraph(builder._graph.export()), tasks, tiling,
            tuple(builder._registration_ordered_ids()),
            _fusion_groups(builder, kernel_types) if fusion_groups is None else tuple(fusion_groups),
            getattr(builder, "_enable_static_fusion", False),
            tuple((name, id(ref)) for name, ref in builder._graph.names.items()),
            tuple(id(t) for t in builder._graph.tensors),
            builder._graph.capture.tensor_dump_enabled,
            getattr(builder, "_optimize_tile_graph", True),
            builder._inactive_experts_enabled, tuple(builder._inactive_expert_groups))


def apply_fusions(builder, kernel_types):
    """Derive a complete execution graph atomically, preserving registration."""
    if getattr(builder, "_is_execution_program", False):
        return builder
    groups = _fusion_groups(builder, kernel_types)
    cached = getattr(builder, "_execution_cache", None)
    if not groups:
        if cached is not None and (builder._prepared_memory is not None or builder._runtime_session is not None):
            raise RuntimeError("prepared graph/tiling changed; rebuild the builder")
        builder._execution_cache = None
        return builder
    identity = source_identity(builder, kernel_types, groups)
    if cached is not None and cached._source_identity == identity:
        return cached
    if builder._prepared_memory is not None or builder._runtime_session is not None:
        raise RuntimeError("prepared graph/tiling changed; rebuild the builder")
    builder._execution_cache = None
    program = ExecutionProgram(builder, groups)
    _contract_fusions(program, kernel_types)
    program.refresh_dispatch_types()
    program._source_identity = identity
    builder._execution_cache = program
    return program


def _contract_fusions(builder, kernel_types):
    """Validate all groups against one original graph, then commit contraction."""
    groups = getattr(builder, "_fusion_groups", ())
    if not groups or getattr(builder, "_fusion_applied", False):
        return
    from triton_dist.mega_triton_kernel.core.tile_graph import TileGraph, TileNode
    graph = builder._graph
    original = graph.export()
    order = builder._registration_ordered_ids()
    groups = [(tuple(order[i] for i in ids), cores) for ids, cores in groups]
    if getattr(builder, "_inactive_experts_enabled", False):
        from .inactive_experts import validate_fusion_groups
        validate_fusion_groups(builder, (ids for ids, _ in groups))
    nodes, node_ids = [], {}
    for op in sorted(builder._tiling):
        for t in range(builder._tiling[op].tilecnt):
            node_ids[op, t] = len(nodes)
            nodes.append(TileNode(len(nodes), op, t, 0))
    tiles = TileGraph(nodes, builder._tile_edges(node_ids))
    kinds = {i: kernel_types.get(t.op_type, {"aic": 0, "aiv": 1}.get(
        getattr(builder._tiling_specs[i], "engine", None), -1)) for i, t in builder._op_table.items()}
    plans = [schedule(original, tiles, ids, cores, kinds) for ids, cores in groups]
    owner = {op: s.op_ids[0] for s in plans for op in s.op_ids}
    if sum(len(s.op_ids) for s in plans) != len(owner):
        raise ValueError("fusion groups must not overlap")
    # A non-convex group A->outside->B would deadlock after contraction.
    successors = {owner.get(i, i): set() for i in range(len(original.ops))}
    for edge in tiles.edges:
        a, b = (owner.get(nodes[i].op_id, nodes[i].op_id) for i in (edge.src, edge.dst))
        if a != b:
            successors[a].add(b)
    degrees = {op: 0 for op in successors}
    for targets in successors.values():
        for op in targets:
            degrees[op] += 1
    ready = [op for op, degree in degrees.items() if not degree]
    visited = 0
    while ready:
        op = ready.pop()
        visited += 1
        for other in successors[op]:
            degrees[other] -= 1
            if not degrees[other]:
                ready.append(other)
    if visited != len(successors):
        raise ValueError("fusion contraction would introduce a cycle through an outside op")
    staged = {}
    for s, (_, cores) in zip(plans, groups):
        tasks = tuple(copy.copy(builder._op_table[i]) for i in s.op_ids)
        from triton_dist.mega_kernel_ascend.core.registry import registry
        for wave in s.waves:
            if any(registry.is_collective(t.op_type) or t.extra_params.get("planned_collective")
                   for p, t in enumerate(tasks) if p in wave):
                if sum(s.counts[p] for p in wave) > s.workers:
                    raise ValueError("a collective fusion wave must fit all its tiles on concurrent workers")
        selected = set(s.op_ids)
        consumed = {tid for i in s.op_ids for tid in original.ops[i].inputs}
        outside = {tid for op in original.ops if op.id not in selected for tid in op.inputs}
        outputs = list(dict.fromkeys(tid for i in s.op_ids for tid in original.ops[i].outputs
                                    if tid in outside or tid not in consumed))
        # Keep each TD phase's physical IO permutation. This is the same full
        # IO concatenation as the source, adapted to TD's workspace slots.
        inputs, io_tensors, io_offsets, arg_offsets, payload = [], [], [], [], b""
        for i, task in zip(s.op_ids, tasks):
            io_offsets.append(len(inputs))
            arg_offsets.append(len(payload))
            node = graph._nodes[i]
            inputs.extend(node.input_ids + node.output_ids)
            io_tensors.extend(t for group in node.io_tensors for t in group)
            payload += builder._tiling[i].packed_args
        from triton_dist.mega_triton_kernel.core.op_graph import resolve_op_input_descs
        def desc_key(desc):
            return (tuple(desc.shape), tuple(desc.stride), int(desc.dtype), int(desc.layout), int(desc.pool_hint))
        # Local descriptors and tiling only: registration IDs, tensor names,
        # addresses and unrelated graph nodes must not prevent cross-graph reuse.
        contract = (cores, tuple(
            (original.ops[i].type, tuple(sorted(original.ops[i].attrs.items.items())),
             tuple(desc_key(original.tensors[t].desc) for t in original.ops[i].inputs),
             tuple(desc_key(d) for d in resolve_op_input_descs(original, original.ops[i])),
             tuple(desc_key(original.tensors[t].desc) for t in original.ops[i].outputs),
             tuple(desc_key(original.tensors[t].desc) for t in original.ops[i].workspaces),
             builder._tiling_specs[i].key, builder._tiling_specs[i].policy_version,
             tuple(builder._tiling[i].contract.packed_layout.fields),
             tuple(sorted(builder._tiling[i].inner_block.items())),
             tuple(sorted(builder._tiling[i].tile_geometry.items()))) for i in s.op_ids),
            tuple(desc_key(original.tensors[t].desc) for t in outputs))
        program = FusedProgram(s, tasks, tuple(io_offsets), tuple(arg_offsets), len(inputs), payload, contract)
        identity = (s, payload)
        if any(original.ops[i].input_shapes for i in s.op_ids):
            from triton_dist.mega_triton_kernel.core.op_graph import resolve_op_input_descs
            logical_inputs = tuple(tuple((tuple(d.shape), tuple(d.stride), int(d.dtype), int(d.layout))
                                         for d in resolve_op_input_descs(original, original.ops[i])) for i in s.op_ids)
            identity += (logical_inputs,)
        digest = hashlib.sha256((program.codegen() + repr(identity)).encode()).hexdigest()[:24]
        name = "td_static_fusion_" + digest
        if len(inputs) + 4 + len(outputs) > 32:
            raise ValueError("fused IO exceeds native OpHandle capacity (32)")
        for suffix in ("scoreboard", "target", "rowPtr", "colIdx"):
            if (f"{name}_{s.op_ids[0]}_{suffix}" in graph.names or
                    f"{name}_{s.op_ids[0]}_{suffix}" in graph._name_ids):
                raise ValueError("fusion persistent buffer name collides with an existing tensor")
        staged[s.op_ids[0]] = (s, name, inputs, outputs, io_tensors, program)
    replacements = {}
    for anchor, (s, name, inputs, outputs, io_tensors, program) in staged.items():
        device = io_tensors[0].device
        for suffix, data, count in zip(("scoreboard", "target", "rowPtr", "colIdx"), s.initializers,
                                       (len(s.targets), len(s.targets), len(s.row_ptr), max(1, len(s.col_idx)))):
            ref = graph.intermediate(f"{name}_{anchor}_{suffix}", (count,), "torch.int32", device, pool_hint=0, init_data=data)
            graph.declare_tensor(ref, ref.name)
            inputs.append(graph.tensor_id(ref))
            io_tensors.append(ref)
        node = SimpleNamespace(tasks=[], op_type=name, io_tensors=[io_tensors, [graph.tensors[t] for t in outputs]],
                               extra_params=dict(opgraph_op_name=name, opgraph_omit_attrs=False, td_static_fusion=1),
                               input_ids=inputs, output_ids=outputs, input_producers={}, order_deps=[],
                               io_policy=OpIOPolicy(), static_fusion=program, fusion_consumed_ids=consumed_ids(original, s.op_ids))
        replacements[anchor] = node
    old_nodes = graph._nodes
    new_nodes = [replacements.get(i, copy.copy(node)) for i, node in enumerate(old_nodes) if owner.get(i, i) == i]
    old_index = {id(node): i for i, node in enumerate(old_nodes)}
    new_index = {old: j for j, old in enumerate(i for i in range(len(old_nodes)) if owner.get(i, i) == i)}
    def remap(node):
        return new_nodes[new_index[owner.get(old_index[id(node)], old_index[id(node)])]]
    def producer(node, index):
        updated = remap(node)
        if updated is not node and getattr(updated, "static_fusion", None):
            tid = node.output_ids[index] if index >= 0 else node.input_ids[-index - 1]
            index = updated.output_ids.index(tid) if tid in updated.output_ids else -updated.input_ids.index(tid) - 1
        return updated, index
    for old, current in enumerate(old_nodes):
        if old in replacements:
            target = replacements[old]
            s = target.static_fusion.schedule
            offset, dependencies = 0, {}
            for op in s.op_ids:
                phase = old_nodes[op]
                for slot, (pred, index) in phase.input_producers.items():
                    mapped, output_index = producer(pred, index)
                    if mapped is not target:
                        target.input_producers[offset + slot] = (mapped, output_index)
                for pred in phase.order_deps:
                    mapped = remap(pred)
                    if mapped is not target:
                        dependencies[id(mapped)] = mapped
                offset += sum(map(len, phase.io_tensors))
            target.order_deps = list(dependencies.values())
        elif old not in owner:
            target = new_nodes[new_index[old]]
            target.input_producers = {slot: producer(pred, index) for slot, (pred, index) in current.input_producers.items()}
            target.order_deps = list({id(remap(pred)): remap(pred) for pred in current.order_deps}.values())
    graph._nodes = new_nodes
    for key in ("_op_table", "_tiling", "_tiling_specs", "_tiling_decisions", "_op_types"):
        old_mapping = getattr(builder, key)
        setattr(builder, key, {new_index[i]: value for i, value in old_mapping.items() if i in new_index})
    for anchor, node in replacements.items():
        i, program = new_index[anchor], node.static_fusion
        resolved = FusionTiling(program)
        builder._op_table[i] = OpTask(
            i, node.op_type, node.io_tensors, node.extra_params, {},
            fusion=program, is_mix=(program.schedule.kernel_type == 2))
        builder._tiling[i] = resolved
        builder._tiling_specs[i] = SimpleNamespace(key=node.op_type, policy_version="static-fusion-v1", contract=resolved.contract)
        builder._op_types[i] = node.op_type
    for i, task in builder._op_table.items():
        task.op_id = i
    builder._registration_to_execution = {r: new_index[owner.get(i, i)] for r, i in enumerate(order)}
    phases = {op: phase for s in plans for phase, op in enumerate(s.op_ids)}
    builder._registration_to_phase = {r: (new_index[owner.get(i, i)], phases.get(i)) for r, i in enumerate(order)}
    # Storage hazards are frozen after contraction. Remap their owners too so
    # External rebinding cannot leave an obsolete phase node holding tensors.
    graph.producers = {key: producer(node, index) for key, (node, index) in graph.producers.items()}
    graph._writers = {key: [producer(node, index) for node, index in writers] for key, writers in graph._writers.items()}
    graph._readers = {}  # no registration is permitted after materialization
    if getattr(builder, "_last_collective", None) is not None:
        builder._last_collective = remap(builder._last_collective)
    builder._fusion_applied = True


def consumed_ids(graph, ids):
    return tuple(t for i in ids for t in graph.ops[i].inputs)
