"""Tile-graph contract consumed by the runtime's skip-inactive callback.

Only explicitly registered compatible expert-lane chains participate. Dynamic
expert rows cannot be described by static row footprints: consecutive stages
share a lane, while consumers outside the chain wait for its terminal stage.
This graph must also be used by storage planning, before binding addresses.
"""
from collections import Counter, defaultdict
from dataclasses import replace

from triton_dist.mega_triton_kernel.core.op_graph import DType
from triton_dist.mega_triton_kernel.core.tile_graph import EdgeOrigin, TileEdge

from .tile_optimizer import VIRTUAL_OP_ID


# BlockRT checks the captured operator names, shared by TD and AscendC.
# UB workers own row or column blocks, not matching expert lanes.
_INDEPENDENT_MOE_OPS = frozenset({
    "tiled_grouped_matmul_gateup_swiglu_ub_w4a8",
    "tiled_grouped_matmul_finalize_ub_w4a8",
})


def has_independent_moe_tiles(graph):
    """Check the original capture before skip dependencies or storage are planned."""
    return any(node.op_type in _INDEPENDENT_MOE_OPS for node in graph._nodes)


def validate_inactive_expert_ops(builder, metadata):
    """Validate registration-ID groups against the original logical graph."""
    groups = metadata["inactive_expert_groups"]
    if not groups:
        return
    # configure_inactive_expert_dispatch() returns registration IDs. The public
    # build_opgraph() exports the execution program, where fusion renumbers ops.
    # Keep tensor identities and operator contracts from the captured graph.
    graph = builder._graph.export()
    descriptors = {tensor.id: tensor.desc for tensor in graph.tensors}
    for producer, up, down in groups:
        init_op, up_op, down_op = (graph.ops[i] for i in (producer, up, down))
        fused = up_op.type in (
            "tiled_grouped_matmul_gateup_swiglu_w4a8",
            "tiled_grouped_matmul_w4a8_swiglu_quant",
        )
        if (init_op.type not in ("moe_init_routing_v3", "moe_init_routing",
                                 "ascendc_moe_init_routing_v3")
                or (fused and down != up + 1)
                or (not fused and (down != up + 2 or up_op.type not in (
                    "tiled_grouped_matmul_down_w4a8",
                    "tiled_grouped_matmul_gateup_w4a8")))
                or down_op.type != "tiled_grouped_matmul_down_w4a8"):
            raise ValueError("unsupported native expert chain for skip callback")
        if not fused and graph.ops[up + 1].type not in (
                "ascendc_swiglu_group_quant", "swiglu_group_quant"):
            raise ValueError("skip callback requires expert-lane SwiGLU")
        if (len(up_op.inputs) < 7 or len(down_op.inputs) < 7 or len(init_op.outputs) < 2
                or up_op.inputs[0] != init_op.outputs[0]
                or up_op.inputs[3] != init_op.outputs[1]
                or down_op.inputs[2] != up_op.inputs[2]
                or down_op.inputs[5] != up_op.inputs[5]):
            raise ValueError("skip callback routing/GMM tensor bindings do not match")
        if not any(
            op.type in ("moe_sort_expertidx_and_token_count",
                        "ascendc_moe_sort_expertidx_and_token_count")
            and len(op.outputs) >= 4
            and op.outputs[2] == up_op.inputs[2]
            and op.outputs[3] == up_op.inputs[5]
            for op in graph.ops[:producer]
        ):
            raise ValueError("skip callback compact active list has no sort/count producer")
        weight = descriptors[up_op.inputs[1]]
        compact = descriptors[up_op.inputs[5]]
        experts = metadata["num_experts"]
        if (not weight.shape or weight.shape[0] != experts
                or compact.dtype != DType.I32 or len(compact.shape) != 1
                or compact.shape[0] < experts + 1):
            raise ValueError("skip callback expert count/compact-list descriptor mismatch")
        for op in range(up + 1, down + 1):
            previous, current = graph.ops[op - 1], graph.ops[op]
            output = 1 if fused and op == down else 0
            if (len(previous.outputs) <= output or not current.inputs
                    or previous.outputs[output] != current.inputs[0]):
                raise ValueError("skip callback expert chain IO mismatch")


def remap_expert_groups(groups, registration_to_phase):
    """Resolve stable registration IDs to the final callback's op/lane ABI.

    SkipInactiveCtx recognizes complete native ops, not phases inside a static
    kernel, and addresses down as up + skipSteps. Keep those constraints after
    fusion removes other ops and renumbers the execution graph.
    """
    result = []
    for producer, up, down in groups:
        if not 0 <= producer < up < down < len(registration_to_phase):
            raise ValueError("inactive expert group requires producer < up < down")
        ids = (producer, *range(up, down + 1))
        mapped = [registration_to_phase[i] for i in ids]
        if any(phase is not None for _, phase in mapped):
            raise ValueError("inactive expert callback ops must remain independent, not fused phases")
        final_producer, final_up, final_down = mapped[0][0], mapped[1][0], mapped[-1][0]
        if (not final_producer < final_up < final_down or
                [op for op, _ in mapped[1:]] != list(range(final_up, final_down + 1))):
            raise ValueError("inactive expert chain must retain consecutive execution ops")
        result.append((final_producer, final_up, final_down))
    return tuple(result)


def execution_groups(builder):
    mapping = getattr(builder, "_registration_to_phase", None)
    if mapping is None:
        order = (builder._registration_ordered_ids() if hasattr(builder, "_registration_ordered_ids")
                 else sorted(builder._op_table))
        mapping = {i: (op, None) for i, op in enumerate(order)}
    return remap_expert_groups(getattr(builder, "_inactive_expert_groups", ()), mapping)


def validate_fusion_groups(builder, groups):
    """Reject only groups which erase a node required by SkipInactiveCtx."""
    if not getattr(builder, "_inactive_experts_enabled", False):
        return
    order = builder._registration_ordered_ids()
    protected = set()
    graph = builder._graph.export()
    for producer, up, down in builder._inactive_expert_groups:
        if not 0 <= producer < up < down < len(order):
            raise ValueError("inactive expert group requires producer < up < down")
        protected.update(order[i] for i in (producer, *range(up, down + 1)))
        # Source prepare() also identifies the sort/count ancestor by native
        # type and its group-list binding. A fused wrapper loses that type.
        inputs = graph.ops[order[up]].inputs
        if len(inputs) > 5:
            for op in order[:producer]:
                outputs = graph.ops[op].outputs
                if (builder._op_table[op].op_type == "ascendc_moe_sort_expertidx_and_token_count" and
                        len(outputs) >= 4 and outputs[2] == inputs[2] and outputs[3] == inputs[5]):
                    protected.add(op)
    if any(protected.intersection(group) for group in groups):
        raise ValueError("static fusion cannot absorb a native routing/sort/expert op required by the skip callback")


def callback_metadata(builder):
    groups = execution_groups(builder)
    experts, lanes, steps, occupied = set(), set(), set(), set()
    for producer, up, down in groups:
        if not 0 <= producer < up < down < len(builder._op_table):
            raise ValueError("inactive expert group requires producer < up < down")
        chain = tuple(range(up, down + 1))
        if occupied.intersection((producer, *chain)):
            raise ValueError("inactive expert groups must not overlap")
        occupied.update((producer, *chain))
        tasks = builder._op_table
        if tasks[producer].op_type not in ("ascendc_moe_init_routing_v3", "moe_init_routing_v3"):
            raise ValueError("skip callback requires full-output quantized init-routing completion")
        allowed_prefixes = (("ascendc_grouped_matmul_gateup_swiglu",),
                            ("grouped_matmul_w4a8_swiglu_quant",)) if down - up == 1 else (
                                ("ascendc_grouped_matmul_down", "ascendc_swiglu_group_quant"),
                                ("ascendc_grouped_matmul_down", "swiglu_group_quant_grouped"),
                                ("grouped_matmul_w4a8", "swiglu_group_quant_grouped"),)
        if (tuple(tasks[i].op_type for i in chain[:-1]) not in allowed_prefixes
                or tasks[down].op_type not in ("ascendc_grouped_matmul_down", "grouped_matmul_w4a8")):
            raise ValueError("skip callback requires a compatible fused or native unfused expert-lane chain; "
                             "select libdefault_callback.so for other providers")
        inputs = tasks[up].io_tensors[0]
        if int(inputs[0].shape[0]) <= 0:
            raise ValueError("skip callback requires nonempty routed tokens")
        experts.add(int(inputs[1].shape[0]))
        for i in chain:
            lanes.add(int(builder._tiling[i].tilecnt))
        steps.add(down - up)
    if len(experts) > 1 or len(lanes) > 1 or len(steps) > 1:
        raise ValueError("one skip callback context requires uniform experts, lanes and skip_steps")
    return dict(num_experts=next(iter(experts), 0), skip_steps=next(iter(steps), 0),
                moe_experts_per_tile=next(iter(lanes), 1), inactive_expert_groups=groups)


def build_inactive_tilegraph(builder, graph):
    """Replace only registered dynamic-lane dependencies, preserving fanout."""
    metadata = callback_metadata(builder)
    groups = metadata["inactive_expert_groups"]
    if not groups:
        return graph
    members, producers = {}, {}
    by_op = {}
    for node in graph.nodes:
        by_op.setdefault(node.op_id, []).append(node.id)
    for group in groups:
        producer, up, down = group
        producers[producer] = group
        for op in range(up, down + 1):
            members[op] = group
    edges = {}

    def add(src, dst, origin):
        if src >= dst:
            raise ValueError("skip callback cannot move an early consumer behind expert completion")
        edges.setdefault((src, dst), TileEdge(src, dst, origin))

    for edge in graph.edges:
        source, target = graph.nodes[edge.src], graph.nodes[edge.dst]
        source_group, target_group = members.get(source.op_id), members.get(target.op_id)
        if source_group is not None and source_group == target_group:
            # Replaced below by the native kernel's matching-lane completion.
            continue
        if source.op_id in producers and target_group == producers[source.op_id]:
            continue  # Replaced below by init -> up; the callback consumes this fanout.
        sources = by_op[source_group[2]] if source_group else [edge.src]
        # postTileComplete consumes *all* init-routing fanout. Other consumers
        # must therefore be released by down, rather than silently stranded.
        if source.op_id in producers:
            sources = by_op[producers[source.op_id][2]]
        targets = by_op[target_group[0]] if target_group else [edge.dst]
        for src in sources:
            for dst in targets:
                add(src, dst, EdgeOrigin.Hidden)
    for producer, up, down in groups:
        for src in by_op[producer]:
            for dst in by_op[up]:
                add(src, dst, EdgeOrigin.Hidden)
        for op in range(up, down):
            for src, dst in zip(by_op[op], by_op[op + 1]):
                add(src, dst, EdgeOrigin.Exact)
    result = replace(graph, edges=list(edges.values()))
    if hasattr(graph, "coarse_bindings"):
        # This callback changes scheduling semantics (full -> matching lane),
        # unlike edge pruning/star reduction. Drop invalidated full barriers at
        # construction time; never invent new bindings from callback fanout.
        counts = Counter((graph.nodes[e.src].op_id, graph.nodes[e.dst].op_id)
                         for e in result.edges)
        result.coarse_bindings = tuple((src, dst) for src, dst in graph.coarse_bindings
                                       if counts[src, dst] == len(by_op[src]) * len(by_op[dst]))
    return result


def validate_callback_tilegraph(graph, groups):
    """Check the native skip callback's fanout and scoreboard before selecting it."""
    members = {op for producer, up, down in groups for op in (producer, *range(up, down + 1))}
    tiles, successors, pending = defaultdict(list), defaultdict(set), Counter()
    for node in graph.nodes:
        if node.op_id in members:
            tiles[node.op_id].append(node.id)
    for edge in graph.edges:
        if graph.nodes[edge.src].op_id in members:
            successors[edge.src].add(edge.dst)
        if graph.nodes[edge.dst].op_id in members:
            pending[edge.dst] += 1

    for producer, up, down in groups:
        up_tiles = set(tiles[up])
        if (not tiles[producer] or not up_tiles
                or any(successors[tile] != up_tiles for tile in tiles[producer])
                or any(pending[tile] != len(tiles[producer]) for tile in up_tiles)):
            raise ValueError("skip callback requires up lanes to depend only on init-routing")
        for op in range(up, down):
            if len(tiles[op + 1]) != len(up_tiles):
                raise ValueError("skip callback requires uniform expert lanes")
            for src, dst in zip(tiles[op], tiles[op + 1], strict=True):
                if successors[src] != {dst} or pending[dst] != 1:
                    raise ValueError("skip callback requires matching-lane expert dependencies")
        # A virtual destination cannot be marked skipPreDispatch by the driver.
        fanout = successors[tiles[down][0]]
        if (any(graph.nodes[dst].op_id == VIRTUAL_OP_ID for dst in fanout)
                or any(successors[tile] != fanout for tile in tiles[down][1:])):
            raise ValueError("skip callback requires uniform down-lane fanout to real ops")


def skip_pre_dispatch_ops(graph, groups):
    # Inactive lanes never decrement device counters. Their consumers rely
    # on the callback scoreboard instead, as in Golden's skipPreDispatch.
    ops = {op for _, up, down in groups for op in range(up, down + 1)}
    terminal = {down for _, _, down in groups}
    ops.update(graph.nodes[e.dst].op_id for e in graph.edges
               if graph.nodes[e.src].op_id in terminal)
    return sorted(ops)
