# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Pure functional GraphIR region rewrite preserving external GM consumers and state versions."""
from __future__ import annotations

from typing import Mapping, Sequence

from .types import OpNode, Program, SourceMap, StatePort, Value, ViewSpec, WeightSpec
from .verify import IRVerificationError, verify


def rewrite(
    program: Program,
    region_op_ids: Sequence[str],
    replacement_ops: Sequence[OpNode],
    replacement_values: Sequence[Value],
    output_map: Mapping[str, str],
    *,
    new_weights: Sequence[WeightSpec] = (),
) -> Program:
    """Replace ``region_op_ids`` with ``replacement_ops`` and re-verify the resulting Program.

    Enforces the GM materialization axiom: any value produced inside the removed
    region that still has an external consumer (another op, a view used outside,
    a program output, a diagnostic tap, or a state port) MUST appear in
    ``output_map``. Omitting an externally consumed GM edge fails immediately.
    """
    if not region_op_ids:
        raise IRVerificationError("EMPTY_REWRITE_REGION", program.entry, "region_op_ids must be non-empty")

    region_set = set(region_op_ids)
    op_index = {op.id: idx for idx, op in enumerate(program.ops)}
    for oid in region_op_ids:
        if oid not in op_index:
            raise IRVerificationError("UNKNOWN_REWRITE_OP", oid, f"op {oid!r} not found in program")

    # Find region insertion slot and ensure no external op sits between region ops with cyclic dependency.
    indices = sorted(op_index[oid] for oid in region_set)
    first_idx = indices[0]
    removed_ops = [program.ops[i] for i in indices]

    produced_in_region: set[str] = set()
    for op in removed_ops:
        produced_in_region.update(op.outputs)

    # Identify all external consumers of values produced inside the region.
    external_consumers: dict[str, list[str]] = {}
    for op in program.ops:
        if op.id in region_set:
            continue
        for inp_id in op.inputs:
            if inp_id in produced_in_region:
                external_consumers.setdefault(inp_id, []).append(f"op:{op.id}")
            else:
                root = program.root_value_id(inp_id)
                if root in produced_in_region:
                    external_consumers.setdefault(root, []).append(f"view:{inp_id}->op:{op.id}")
    for out_name, vid in program.outputs.items():
        if vid in produced_in_region:
            external_consumers.setdefault(vid, []).append(f"output:{out_name}")
        else:
            root = program.root_value_id(vid)
            if root in produced_in_region:
                external_consumers.setdefault(root, []).append(f"view:{vid}->output:{out_name}")
    for diag_name, vid in program.diagnostics.items():
        if vid in produced_in_region:
            external_consumers.setdefault(vid, []).append(f"diagnostic:{diag_name}")
        else:
            root = program.root_value_id(vid)
            if root in produced_in_region:
                external_consumers.setdefault(root, []).append(f"view:{vid}->diagnostic:{diag_name}")
    for sname, sport in program.states.items():
        for vid in sport.versions:
            if vid in produced_in_region:
                external_consumers.setdefault(vid, []).append(f"state:{sname}")

    for vid, consumers in sorted(external_consumers.items()):
        if vid not in output_map:
            raise IRVerificationError(
                "DROPPED_EXTERNAL_CONSUMER",
                vid,
                f"rewrite removes value {vid!r} still consumed by {consumers}; "
                "map it in output_map or keep it materialized",
            )

    # Build new value table: drop unmapped internal values (and dead views of them), add replacement values.
    dropped_values = set(produced_in_region)
    # Also drop views exclusively rooted in dropped values if not mapped.
    for vid, val in program.values.items():
        if val.view is not None and program.root_value_id(vid) in dropped_values and vid not in output_map:
            if not any(vid in op.inputs for op in program.ops if op.id not in region_set) and (
                vid not in program.outputs.values() and vid not in program.diagnostics.values()
            ):
                dropped_values.add(vid)

    new_values: dict[str, Value] = {
        vid: val for vid, val in program.values.items() if vid not in dropped_values
    }
    for val in replacement_values:
        if val.id in new_values:
            raise IRVerificationError("DUPLICATE_REWRITE_VALUE", val.id, f"replacement value {val.id!r} collides")
        new_values[val.id] = val

    # Validate output_map targets exist.
    for old_vid, new_vid in output_map.items():
        if new_vid not in new_values:
            raise IRVerificationError(
                "UNDEFINED_OUTPUT_MAP_TARGET",
                old_vid,
                f"output_map[{old_vid!r}] -> {new_vid!r} does not exist in rewritten values",
            )

    # Rewire views whose direct source was remapped.
    for vid, val in list(new_values.items()):
        if val.view is not None and val.view.source_id in output_map:
            new_spec = ViewSpec(
                kind=val.view.kind,
                source_id=output_map[val.view.source_id],
                byte_offset=val.view.byte_offset,
                axes=val.view.axes,
            )
            new_values[vid] = Value(
                id=val.id,
                name=val.name,
                type=val.type,
                kind=val.kind,
                producer_op=val.producer_op,
                state_port=val.state_port,
                state_version=val.state_version,
                view=new_spec,
                pin_no_reuse=val.pin_no_reuse,
                source_origin=val.source_origin,
            )

    # Assemble new op list at first_idx, remapping downstream inputs.
    new_ops: list[OpNode] = []
    inserted = False
    for idx, op in enumerate(program.ops):
        if idx == first_idx:
            new_ops.extend(replacement_ops)
            inserted = True
        if op.id in region_set:
            continue
        remapped_inputs = tuple(output_map.get(inp, inp) for inp in op.inputs)
        if remapped_inputs != op.inputs:
            op = OpNode(
                id=op.id,
                op=op.op,
                inputs=remapped_inputs,
                outputs=op.outputs,
                attrs=op.attrs,
                state_reads=op.state_reads,
                state_writes=op.state_writes,
                source_origin=op.source_origin,
            )
        new_ops.append(op)
    if not inserted:
        new_ops.extend(replacement_ops)

    new_outputs = {k: output_map.get(v, v) for k, v in program.outputs.items()}
    new_diagnostics = {k: output_map.get(v, v) for k, v in program.diagnostics.items()}
    new_states = {
        k: StatePort(
            name=s.name,
            type=s.type,
            versions=tuple(output_map.get(v, v) for v in s.versions),
        )
        for k, s in program.states.items()
    }
    weights_map = dict(program.weights)
    for w in new_weights:
        weights_map[w.name] = w

    new_source_map = SourceMap(
        derived_from=program.entry,
        replaced_ops=(
            *program.source_map.replaced_ops,
            (",".join(region_op_ids), tuple(op.id for op in replacement_ops)),
        ),
        value_remap={**program.source_map.value_remap, **output_map},
    )
    rewritten = Program(
        entry=program.entry,
        values=new_values,
        inputs=program.inputs,
        weights=weights_map,
        states=new_states,
        ops=tuple(new_ops),
        outputs=new_outputs,
        diagnostics=new_diagnostics,
        symbols=program.symbols,
        source_map=new_source_map,
    )
    verify(rewritten)
    return rewritten
