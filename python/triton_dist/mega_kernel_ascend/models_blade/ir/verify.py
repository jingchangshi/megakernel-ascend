# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Deterministic GraphIR structural verification and symbolic specialization."""
from __future__ import annotations

from typing import Mapping

from ..target.spec import Layout, default_strides
from .types import (
    OpNode,
    Program,
    SourceMap,
    StatePort,
    SymDim,
    TensorType,
    Value,
    WeightSpec,
    resolve_shape,
)


class IRVerificationError(ValueError):
    """Structured GraphIR invariant violation."""

    def __init__(self, code: str, location: str, message: str) -> None:
        self.code = code
        self.location = location
        self.detail = message
        super().__init__(f"[{code}] {location}: {message}")


def _verify_view(program: Program, val: Value, defined: set[str]) -> None:
    assert val.view is not None
    src_id = val.view.source_id
    if src_id not in program.values:
        raise IRVerificationError("UNDEFINED_VIEW_SOURCE", val.id, f"view source {src_id!r} does not exist")
    if src_id not in defined:
        raise IRVerificationError("VIEW_BEFORE_DEF", val.id, f"view source {src_id!r} is not defined yet")
    src = program.values[src_id]
    if val.view.kind == "reshape":
        # Any non-contiguous source (explicit non-row-major strides or COL_MAJOR layout)
        # cannot be zero-copy reshaped without an explicit physical reorder Op.
        if not src.type.is_contiguous():
            raise IRVerificationError(
                "PHYSICAL_REORDER_IN_VIEW",
                val.id,
                f"cannot zero-copy reshape non-contiguous source {src_id!r} "
                f"(layout={src.type.layout}, strides={src.type.strides}); emit an explicit reorder Op",
            )
        if src.type.dtype is not val.type.dtype:
            raise IRVerificationError(
                "VIEW_DTYPE_MISMATCH",
                val.id,
                f"reshape view must preserve dtype ({src.type.dtype} != {val.type.dtype})",
            )
        if src.type.is_concrete and val.type.is_concrete and src.type.numel() != val.type.numel():
            raise IRVerificationError(
                "VIEW_NUMEL_MISMATCH",
                val.id,
                f"reshape numel {val.type.numel()} != source {src.type.numel()}",
            )
    elif val.view.kind == "reinterpret_dtype":
        if not src.type.is_contiguous():
            raise IRVerificationError(
                "PHYSICAL_REORDER_IN_VIEW",
                val.id,
                f"cannot reinterpret non-contiguous source {src_id!r}",
            )
        if val.view.byte_offset % val.type.dtype.element_size != 0:
            raise IRVerificationError(
                "VIEW_MISALIGNED_OFFSET",
                val.id,
                f"byte_offset={val.view.byte_offset} is not aligned to dtype size {val.type.dtype.element_size}",
            )
        if src.type.is_concrete and val.type.is_concrete:
            if val.view.byte_offset + val.type.nbytes() > src.type.nbytes():
                raise IRVerificationError(
                    "VIEW_OUT_OF_BOUNDS",
                    val.id,
                    f"reinterpret byte range [{val.view.byte_offset}, "
                    f"{val.view.byte_offset + val.type.nbytes()}) exceeds source {src.type.nbytes()}",
                )
    elif val.view.kind == "slice":
        if val.view.byte_offset % val.type.dtype.element_size != 0:
            raise IRVerificationError(
                "VIEW_MISALIGNED_OFFSET",
                val.id,
                f"byte_offset={val.view.byte_offset} is not aligned to dtype size {val.type.dtype.element_size}",
            )
        if not src.type.is_contiguous():
            if val.type.strides != src.type.strides or val.type.ndim != src.type.ndim:
                raise IRVerificationError(
                    "PHYSICAL_REORDER_IN_VIEW",
                    val.id,
                    f"non-contiguous slice must preserve source strides {src.type.strides} and rank {src.type.ndim}, "
                    f"got strides={val.type.strides}, shape={val.type.shape}",
                )
            if src.type.is_concrete and val.type.is_concrete:
                src_shape = src.type.concrete_shape()
                val_shape = val.type.concrete_shape()
                if any(vd > sd for vd, sd in zip(val_shape, src_shape)):
                    raise IRVerificationError(
                        "VIEW_OUT_OF_BOUNDS",
                        val.id,
                        f"non-contiguous slice shape {val_shape} exceeds source shape {src_shape}",
                    )
                es = val.type.dtype.element_size
                src_span = (
                    sum((sd - 1) * st for sd, st in zip(src_shape, src.type.effective_strides())) + 1
                ) * es if src.type.numel() > 0 else 0
                val_end = (
                    val.view.byte_offset
                    + (sum((vd - 1) * st for vd, st in zip(val_shape, val.type.effective_strides())) + 1) * es
                ) if val.type.numel() > 0 else val.view.byte_offset
                if val_end > src_span:
                    raise IRVerificationError(
                        "VIEW_OUT_OF_BOUNDS",
                        val.id,
                        f"strided slice byte end {val_end} exceeds source span {src_span}",
                    )
        elif src.type.is_concrete and val.type.is_concrete:
            es = val.type.dtype.element_size
            val_shape = val.type.concrete_shape()
            val_end = (
                val.view.byte_offset
                + (sum((vd - 1) * st for vd, st in zip(val_shape, val.type.effective_strides())) + 1) * es
            ) if val.type.numel() > 0 else val.view.byte_offset
            if val_end > src.type.nbytes():
                raise IRVerificationError(
                    "VIEW_OUT_OF_BOUNDS",
                    val.id,
                    f"slice byte range [{val.view.byte_offset}, {val_end}) exceeds source {src.type.nbytes()}",
                )
    elif val.view.kind == "swapaxes":
        if val.view.axes is None:
            raise IRVerificationError("INVALID_SWAPAXES", val.id, "swapaxes requires axes")
        a0, a1 = val.view.axes
        if not (0 <= a0 < src.type.ndim and 0 <= a1 < src.type.ndim):
            raise IRVerificationError(
                "INVALID_SWAPAXES",
                val.id,
                f"axes {val.view.axes} out of range for rank {src.type.ndim}",
            )
        expected = list(src.type.shape)
        expected[a0], expected[a1] = expected[a1], expected[a0]
        if tuple(expected) != val.type.shape:
            raise IRVerificationError(
                "SWAPAXES_SHAPE_MISMATCH",
                val.id,
                f"expected swapped shape {tuple(expected)}, got {val.type.shape}",
            )


def verify(program: Program) -> None:
    """Validate SSA dominance, GM view legality, state version order, and outputs."""
    if not program.outputs and not program.states:
        raise IRVerificationError("EMPTY_OUTPUTS", program.entry, "program must expose at least one output or state")

    # 1. Verify value map keys match Value.id and collect initial definitions.
    defined: set[str] = set()
    for vid, val in program.values.items():
        if vid != val.id:
            raise IRVerificationError("VALUE_ID_MISMATCH", vid, f"key {vid!r} != Value.id {val.id!r}")
        if val.kind in ("input", "weight"):
            defined.add(vid)

    for inp_id in program.inputs:
        if inp_id not in program.values:
            raise IRVerificationError("UNDEFINED_INPUT", inp_id, "program input missing from values")
        if program.values[inp_id].kind != "input":
            raise IRVerificationError("INVALID_INPUT_KIND", inp_id, f"expected kind='input', got {program.values[inp_id].kind!r}")

    for wname, wspec in program.weights.items():
        if wname != wspec.name:
            raise IRVerificationError("WEIGHT_NAME_MISMATCH", wname, f"key {wname!r} != WeightSpec.name {wspec.name!r}")
        if wspec.value_id not in program.values:
            raise IRVerificationError("UNDEFINED_WEIGHT", wname, f"weight value {wspec.value_id!r} missing")
        if program.values[wspec.value_id].kind != "weight":
            raise IRVerificationError("INVALID_WEIGHT_KIND", wname, "weight value must have kind='weight'")

    # 2. Verify initial state ports (version 0) and prepare version tracking.
    state_current_version: dict[str, int] = {}
    state_expected_ids: dict[tuple[str, int], str] = {}
    for sname, sport in program.states.items():
        if sname != sport.name:
            raise IRVerificationError("STATE_NAME_MISMATCH", sname, f"key {sname!r} != StatePort.name {sport.name!r}")
        if not sport.versions:
            raise IRVerificationError("EMPTY_STATE_VERSIONS", sname, "state port must have at least initial version 0")
        for ver, vid in enumerate(sport.versions):
            if vid not in program.values:
                raise IRVerificationError("UNDEFINED_STATE_VALUE", sname, f"state version {ver} value {vid!r} missing")
            val = program.values[vid]
            if val.kind != "state" or val.state_port != sname or val.state_version != ver:
                raise IRVerificationError(
                    "INVALID_STATE_VERSION_META",
                    vid,
                    f"expected state ({sname}, v{ver}), got ({val.state_port}, v{val.state_version}, kind={val.kind})",
                )
            state_expected_ids[(sname, ver)] = vid
        defined.add(sport.versions[0])
        state_current_version[sname] = 0

    # Resolve views that only depend on inputs/weights/initial states before any op.
    views_remaining = {vid for vid, val in program.values.items() if val.kind == "view"}

    def _activate_ready_views() -> None:
        progressed = True
        while progressed:
            progressed = False
            for vid in sorted(views_remaining):
                val = program.values[vid]
                assert val.view is not None
                if val.view.source_id in defined:
                    _verify_view(program, val, defined)
                    defined.add(vid)
                    views_remaining.remove(vid)
                    progressed = True

    _activate_ready_views()

    # 3. Walk ops in program order: check SSA dominance, unique producers, state monotonicity.
    seen_ops: set[str] = set()
    produced_by: dict[str, str] = {}
    for op in program.ops:
        if op.id in seen_ops:
            raise IRVerificationError("DUPLICATE_OP_ID", op.id, f"duplicate op id {op.id!r}")
        seen_ops.add(op.id)

        _activate_ready_views()
        for inp_id in op.inputs:
            if inp_id not in program.values:
                raise IRVerificationError("UNDEFINED_OP_INPUT", op.id, f"input {inp_id!r} does not exist")
            if inp_id not in defined:
                raise IRVerificationError(
                    "USE_BEFORE_DEF",
                    op.id,
                    f"input {inp_id!r} used before definition",
                )
            root_val = program.values[program.root_value_id(inp_id)]
            if root_val.kind == "state" and root_val.state_port is not None:
                cur_v = state_current_version[root_val.state_port]
                if root_val.state_version != cur_v:
                    raise IRVerificationError(
                        "STALE_STATE_READ",
                        op.id,
                        f"reads stale state {root_val.state_port!r} v{root_val.state_version} "
                        f"via {inp_id!r} (current is v{cur_v})",
                    )

        for sname, read_ver in op.state_reads:
            if sname not in state_current_version:
                raise IRVerificationError("UNDEFINED_STATE_PORT", op.id, f"unknown state port {sname!r}")
            if read_ver != state_current_version[sname]:
                raise IRVerificationError(
                    "STALE_STATE_READ",
                    op.id,
                    f"state_reads {sname!r} v{read_ver} != current v{state_current_version[sname]}",
                )

        # Check state writes advance monotonically by +1.
        written_ports: set[str] = set()
        for sname, write_ver in op.state_writes:
            if sname not in state_current_version:
                raise IRVerificationError("UNDEFINED_STATE_PORT", op.id, f"unknown state port {sname!r}")
            if sname in written_ports:
                raise IRVerificationError("DUPLICATE_STATE_WRITE", op.id, f"duplicate write to state {sname!r}")
            expected_next = state_current_version[sname] + 1
            if write_ver != expected_next:
                raise IRVerificationError(
                    "NON_MONOTONIC_STATE_WRITE",
                    op.id,
                    f"state {sname!r} write version {write_ver} != expected {expected_next}",
                )
            written_ports.add(sname)

        for out_id in op.outputs:
            if out_id not in program.values:
                raise IRVerificationError("UNDEFINED_OP_OUTPUT", op.id, f"output {out_id!r} missing from values")
            if out_id in produced_by:
                raise IRVerificationError(
                    "MULTIPLE_PRODUCERS",
                    op.id,
                    f"output {out_id!r} already produced by {produced_by[out_id]!r}",
                )
            out_val = program.values[out_id]
            if out_val.kind == "op_out":
                if out_val.producer_op is not None and out_val.producer_op != op.id:
                    raise IRVerificationError(
                        "PRODUCER_MISMATCH",
                        op.id,
                        f"output {out_id!r} declares producer_op={out_val.producer_op!r}",
                    )
            elif out_val.kind == "state":
                key = (out_val.state_port, out_val.state_version)
                if key not in op.state_writes:
                    raise IRVerificationError(
                        "UNDECLARED_STATE_WRITE",
                        op.id,
                        f"state output {out_id!r} ({key}) not declared in op.state_writes",
                    )
            else:
                raise IRVerificationError(
                    "INVALID_OP_OUTPUT_KIND",
                    op.id,
                    f"op output {out_id!r} has invalid kind {out_val.kind!r}",
                )
            produced_by[out_id] = op.id
            defined.add(out_id)

        for sname, write_ver in op.state_writes:
            state_vid = state_expected_ids.get((sname, write_ver))
            if state_vid is None or state_vid not in op.outputs:
                raise IRVerificationError(
                    "MISSING_STATE_WRITE_OUTPUT",
                    op.id,
                    f"state write ({sname!r}, v{write_ver}) has no matching output value on op",
                )
            state_current_version[sname] = write_ver

    _activate_ready_views()

    # Check any remaining unactivated views (undefined or cyclic).
    if views_remaining:
        bad = sorted(views_remaining)[0]
        _verify_view(program, program.values[bad], defined)
        raise IRVerificationError("CYCLIC_OR_UNRESOLVED_VIEW", bad, f"view {bad!r} could not be resolved")

    # Check every declared op_out has a producer op and every state reached its final version.
    for vid, val in program.values.items():
        if val.kind == "op_out" and vid not in produced_by:
            raise IRVerificationError("ORPHAN_OP_OUT", vid, f"op_out value {vid!r} has no producer op")
    for sname, sport in program.states.items():
        expected_final = len(sport.versions) - 1
        if state_current_version[sname] != expected_final:
            raise IRVerificationError(
                "INCOMPLETE_STATE_CHAIN",
                sname,
                f"state {sname!r} reached v{state_current_version[sname]}, declared {expected_final}",
            )

    # 4. Verify named outputs and diagnostics exist and are defined.
    for out_name, vid in program.outputs.items():
        if vid not in defined:
            raise IRVerificationError("UNDEFINED_PROGRAM_OUTPUT", out_name, f"output value {vid!r} is undefined")
    for diag_name, vid in program.diagnostics.items():
        if vid not in defined:
            raise IRVerificationError("UNDEFINED_DIAGNOSTIC", diag_name, f"diagnostic value {vid!r} is undefined")


def _specialize_type(ttype: TensorType, bindings: Mapping[str, int]) -> TensorType:
    concrete_shape = resolve_shape(ttype.shape, bindings)
    strides = ttype.strides
    if strides is None:
        return TensorType(shape=concrete_shape, dtype=ttype.dtype, layout=ttype.layout, strides=None)
    return TensorType(shape=concrete_shape, dtype=ttype.dtype, layout=ttype.layout, strides=strides)


def specialize(program: Program, dim_bindings: Mapping[str, int]) -> Program:
    """Bind all symbolic dimensions in a Program to concrete ints and re-verify."""
    bindings = dict(dim_bindings)
    # Validate all declared symbols first.
    for sym in program.symbols:
        sym.resolve(bindings)

    new_values: dict[str, Value] = {}
    for vid, val in program.values.items():
        new_type = _specialize_type(val.type, bindings)
        if val.view is not None and val.view.kind == "swapaxes" and val.view.axes is not None:
            src_type = new_values[val.view.source_id].type
            a0, a1 = val.view.axes
            st = list(src_type.effective_strides())
            st[a0], st[a1] = st[a1], st[a0]
            new_type = TensorType(
                shape=new_type.shape,
                dtype=new_type.dtype,
                layout=new_type.layout,
                strides=tuple(st),
            )
        new_values[vid] = Value(
            id=val.id,
            name=val.name,
            type=new_type,
            kind=val.kind,
            producer_op=val.producer_op,
            state_port=val.state_port,
            state_version=val.state_version,
            view=val.view,
            pin_no_reuse=val.pin_no_reuse,
            source_origin=val.source_origin,
        )

    new_weights = {
        k: WeightSpec(
            name=w.name,
            value_id=w.value_id,
            type=_specialize_type(w.type, bindings),
            weight_layout=w.weight_layout,
            scale_for=w.scale_for,
            source_consumers=w.source_consumers,
        )
        for k, w in program.weights.items()
    }
    new_states = {
        k: StatePort(
            name=s.name,
            type=_specialize_type(s.type, bindings),
            versions=s.versions,
        )
        for k, s in program.states.items()
    }
    specialized = Program(
        entry=program.entry,
        values=new_values,
        inputs=program.inputs,
        weights=new_weights,
        states=new_states,
        ops=program.ops,
        outputs=program.outputs,
        diagnostics=program.diagnostics,
        symbols=(),
        source_map=SourceMap(derived_from=program.entry),
    )
    verify(specialized)
    return specialized
