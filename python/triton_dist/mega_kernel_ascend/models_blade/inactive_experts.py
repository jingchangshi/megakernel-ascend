"""Tile-graph contract consumed by the runtime's skip-inactive callback.

Only explicitly registered compatible expert-lane chains participate. Dynamic
expert rows cannot be described by static row footprints: consecutive stages
share a lane, while consumers outside the chain wait for its terminal stage.
This graph must also be used by storage planning, before binding addresses.
"""
from triton_dist.mega_triton_kernel.core.tile_graph import EdgeOrigin, TileEdge, TileGraph


def callback_metadata(builder):
    groups = tuple(getattr(builder, "_inactive_expert_groups", ()))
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
                                ("ascendc_grouped_matmul_down", "ascendc_swiglu_group_quant"),)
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
    return TileGraph(nodes=graph.nodes, edges=list(edges.values()))


def skip_pre_dispatch_ops(graph, groups):
    # Inactive lanes never decrement device counters. Their consumers rely
    # on the callback scoreboard instead, as in Golden's skipPreDispatch.
    ops = {op for _, up, down in groups for op in range(up, down + 1)}
    terminal = {down for _, _, down in groups}
    ops.update(graph.nodes[e.dst].op_id for e in graph.edges
               if graph.nodes[e.src].op_id in terminal)
    return sorted(ops)
