# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Pure-CPU hand-written GraphIR authoring API shared by models and future frontends."""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from ..target.spec import DType, Layout
from .types import (
    Dim,
    OpNode,
    Program,
    StatePort,
    SymDim,
    TensorType,
    Value,
    ViewSpec,
    WeightSpec,
)
from .verify import verify


class GraphBuilder:
    """Direct GraphIR constructor with zero device imports, zero hardware queries, and zero routing."""

    def __init__(self, entry: str = "forward") -> None:
        if not entry:
            raise ValueError("GraphBuilder.entry must be non-empty")
        self.entry = entry
        self._val_seq = 0
        self._op_seq = 0
        self._values: dict[str, Value] = {}
        self._inputs: list[str] = []
        self._weights: dict[str, WeightSpec] = {}
        self._state_versions: dict[str, list[str]] = {}
        self._state_types: dict[str, TensorType] = {}
        self._ops: list[OpNode] = []
        self._outputs: dict[str, str] = {}
        self._diagnostics: dict[str, str] = {}
        self._symbols: dict[str, SymDim] = {}

    def _register_symbols(self, shape: Sequence[Dim]) -> tuple[Dim, ...]:
        out: list[Dim] = []
        for d in shape:
            if isinstance(d, SymDim):
                prev = self._symbols.get(d.name)
                if prev is not None and prev != d:
                    raise ValueError(f"conflicting SymDim definition for {d.name!r}: {prev} vs {d}")
                self._symbols[d.name] = d
                out.append(d)
            else:
                out.append(int(d))
        return tuple(out)

    def _next_val_id(self, prefix: str = "v") -> str:
        vid = f"{prefix}{self._val_seq}"
        self._val_seq += 1
        return vid

    def _next_op_id(self, op_name: str) -> str:
        oid = f"op{self._op_seq}_{op_name}"
        self._op_seq += 1
        return oid

    def _add_value(self, val: Value) -> Value:
        if val.id in self._values:
            raise ValueError(f"duplicate Value.id: {val.id!r}")
        self._values[val.id] = val
        return val

    def input(
        self,
        name: str,
        shape: Sequence[Dim],
        dtype: Any,
        *,
        layout: Layout = Layout.ROW_MAJOR,
        pin_no_reuse: bool = False,
    ) -> Value:
        dims = self._register_symbols(shape)
        tt = TensorType(shape=dims, dtype=DType.from_any(dtype), layout=layout)
        val = Value(
            id=self._next_val_id("in"),
            name=name,
            type=tt,
            kind="input",
            pin_no_reuse=pin_no_reuse,
        )
        self._add_value(val)
        self._inputs.append(val.id)
        return val

    def weight(
        self,
        name: str,
        shape: Sequence[Dim],
        dtype: Any,
        *,
        layout: Layout = Layout.ROW_MAJOR,
        weight_layout: str = "plain",
        scale_for: Optional[str] = None,
        source_consumers: Sequence[str] = (),
    ) -> Value:
        if name in self._weights:
            raise ValueError(f"duplicate weight declaration: {name!r}")
        dims = self._register_symbols(shape)
        tt = TensorType(shape=dims, dtype=DType.from_any(dtype), layout=layout)
        val = Value(id=self._next_val_id("w"), name=name, type=tt, kind="weight")
        self._add_value(val)
        self._weights[name] = WeightSpec(
            name=name,
            value_id=val.id,
            type=tt,
            weight_layout=weight_layout,
            scale_for=scale_for,
            source_consumers=tuple(source_consumers),
        )
        return val

    def state(
        self,
        name: str,
        shape: Sequence[Dim],
        dtype: Any,
        *,
        layout: Layout = Layout.ROW_MAJOR,
    ) -> Value:
        if name in self._state_versions:
            raise ValueError(f"duplicate state port: {name!r}")
        dims = self._register_symbols(shape)
        tt = TensorType(shape=dims, dtype=DType.from_any(dtype), layout=layout)
        val = Value(
            id=self._next_val_id("st"),
            name=f"{name}@v0",
            type=tt,
            kind="state",
            state_port=name,
            state_version=0,
            pin_no_reuse=True,
        )
        self._add_value(val)
        self._state_versions[name] = [val.id]
        self._state_types[name] = tt
        return val

    def state_current(self, name: str) -> Value:
        """Return the latest version Value of a declared StatePort."""
        if name not in self._state_versions:
            raise KeyError(f"unknown state port: {name!r}")
        return self._values[self._state_versions[name][-1]]

    def _assert_owned(self, value: Value, *, role: str) -> None:
        if self._values.get(value.id) is not value:
            raise ValueError(f"{role} {value.id!r} ({value.name!r}) does not belong to this GraphBuilder")

    def view(
        self,
        source: Value,
        *,
        shape: Optional[Sequence[Dim]] = None,
        dtype: Any = None,
        swapaxes: Optional[tuple[int, int]] = None,
        byte_offset: int = 0,
        strides: Optional[Sequence[int]] = None,
        name: str = "",
    ) -> Value:
        """Create a zero-copy same-storage GM view over ``source``."""
        self._assert_owned(source, role="view source")
        target_dtype = source.type.dtype if dtype is None else DType.from_any(dtype)
        explicit_strides = tuple(int(s) for s in strides) if strides is not None else None
        is_prefix_slice = False
        if shape is not None and source.type.is_concrete and all(isinstance(d, int) for d in shape):
            import math
            is_prefix_slice = math.prod(int(d) for d in shape) < source.type.numel()

        if swapaxes is not None:
            a0, a1 = swapaxes[0] % source.ndim, swapaxes[1] % source.ndim
            new_dims = list(source.type.shape)
            new_dims[a0], new_dims[a1] = new_dims[a1], new_dims[a0]
            st_out = None
            if source.type.is_concrete:
                st = list(source.type.effective_strides())
                st[a0], st[a1] = st[a1], st[a0]
                st_out = tuple(st)
            tt = TensorType(shape=tuple(new_dims), dtype=target_dtype, layout=source.type.layout, strides=st_out)
            spec = ViewSpec(kind="swapaxes", source_id=source.id, byte_offset=byte_offset, axes=(a0, a1))
        elif dtype is not None and target_dtype is not source.type.dtype:
            dims = source.type.shape if shape is None else self._register_symbols(shape)
            tt = TensorType(shape=dims, dtype=target_dtype, layout=source.type.layout, strides=explicit_strides)
            spec = ViewSpec(kind="reinterpret_dtype", source_id=source.id, byte_offset=byte_offset)
        elif byte_offset > 0 or is_prefix_slice or explicit_strides is not None:
            dims = source.type.shape if shape is None else self._register_symbols(shape)
            # Preserve exact strides when slicing a non-contiguous view (never silently drop strides!).
            preserved_strides = (
                explicit_strides
                if explicit_strides is not None
                else (None if source.type.is_contiguous() else source.type.strides)
            )
            if preserved_strides is not None and len(dims) != len(preserved_strides):
                raise ValueError(
                    f"cannot slice non-contiguous view {source.id!r} (strides={preserved_strides}) "
                    f"to different rank shape {dims}; emit an explicit reorder Op"
                )
            tt = TensorType(
                shape=dims,
                dtype=target_dtype,
                layout=source.type.layout,
                strides=preserved_strides,
            )
            spec = ViewSpec(kind="slice", source_id=source.id, byte_offset=byte_offset)
        else:
            if shape is None:
                raise ValueError("view requires shape, dtype, swapaxes, or byte_offset")
            dims = self._register_symbols(shape)
            tt = TensorType(shape=dims, dtype=target_dtype, layout=source.type.layout)
            spec = ViewSpec(kind="reshape", source_id=source.id, byte_offset=0)
        val = Value(
            id=self._next_val_id("vw"),
            name=name or f"{source.name}.{spec.kind}",
            type=tt,
            kind="view",
            view=spec,
            pin_no_reuse=source.pin_no_reuse,
        )
        return self._add_value(val)

    def _root_value(self, value: Value) -> Value:
        cur = value
        while cur.view is not None:
            cur = self._values[cur.view.source_id]
        return cur

    def op(
        self,
        op_name: str,
        inputs: Sequence[Value],
        output_specs: Sequence[tuple[str, Sequence[Dim], Any] | tuple[str, Sequence[Dim], Any, Layout]],
        *,
        attrs: Optional[Mapping[str, Any]] = None,
        state_updates: Sequence[str] = (),
        pin_outputs: bool = False,
        source_origin: str = "",
    ) -> tuple[Value, ...]:
        """Emit a semantic OpNode and materialize all output GM values."""
        for inp in inputs:
            self._assert_owned(inp, role=f"op {op_name!r} input")
        oid = self._next_op_id(op_name)
        outputs: list[Value] = []
        state_reads: list[tuple[str, int]] = []
        state_writes: list[tuple[str, int]] = []

        for inp in inputs:
            root = self._root_value(inp)
            if root.kind == "state" and root.state_port is not None and root.state_version is not None:
                pair = (root.state_port, root.state_version)
                if pair not in state_reads:
                    state_reads.append(pair)

        for spec in output_specs:
            out_name = spec[0]
            dims = self._register_symbols(spec[1])
            dt = DType.from_any(spec[2])
            lay = spec[3] if len(spec) > 3 else Layout.ROW_MAJOR
            val = Value(
                id=self._next_val_id("v"),
                name=out_name,
                type=TensorType(shape=dims, dtype=dt, layout=lay),
                kind="op_out",
                producer_op=oid,
                pin_no_reuse=pin_outputs,
                source_origin=source_origin,
            )
            self._add_value(val)
            outputs.append(val)

        for port_name in state_updates:
            if port_name not in self._state_versions:
                raise ValueError(f"op {op_name!r} updates unknown state port {port_name!r}")
            vers = self._state_versions[port_name]
            next_ver = len(vers)
            st_val = Value(
                id=self._next_val_id("st"),
                name=f"{port_name}@v{next_ver}",
                type=self._state_types[port_name],
                kind="state",
                producer_op=oid,
                state_port=port_name,
                state_version=next_ver,
                pin_no_reuse=True,
                source_origin=source_origin,
            )
            self._add_value(st_val)
            vers.append(st_val.id)
            state_writes.append((port_name, next_ver))
            outputs.append(st_val)

        node = OpNode(
            id=oid,
            op=op_name,
            inputs=tuple(v.id for v in inputs),
            outputs=tuple(v.id for v in outputs),
            attrs=attrs or {},
            state_reads=tuple(state_reads),
            state_writes=tuple(state_writes),
            source_origin=source_origin,
        )
        self._ops.append(node)
        return tuple(outputs)

    # --- Thin semantic conveniences (zero hardware query, zero routing) ---

    def matmul(
        self,
        a: Value,
        b: Value,
        *,
        out_dtype: Any = None,
        colmajor_b: bool = False,
        name: str = "matmul_out",
    ) -> Value:
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError(f"matmul expects 2D tensors, got {a.shape} and {b.shape}")
        out_n = b.shape[0] if colmajor_b else b.shape[1]
        dt = a.dtype if out_dtype is None else DType.from_any(out_dtype)
        op_name = "matmul_colmajor" if colmajor_b else "matmul"
        return self.op(op_name, (a, b), ((name, (a.shape[0], out_n), dt),))[0]

    def add(self, a: Value, b: Value, *, name: str = "add_out") -> Value:
        if a.shape != b.shape:
            raise ValueError(f"add shape mismatch: {a.shape} vs {b.shape}")
        return self.op("add", (a, b), ((name, a.shape, a.dtype),))[0]

    def record(self, name: str, value: Value) -> Value:
        self._assert_owned(value, role="diagnostic value")
        self._diagnostics[name] = value.id
        return value

    def diagnostic_items(self) -> tuple[tuple[str, Value], ...]:
        """Public read-only view of recorded diagnostics as ``(name, Value)`` pairs."""
        return tuple((name, self._values[vid]) for name, vid in self._diagnostics.items())

    def op_io_values(self) -> tuple[tuple[str, tuple[Value, ...], tuple[Value, ...]], ...]:
        """Public read-only view of emitted ops as ``(op_name, input_values, output_values)``."""
        return tuple(
            (
                op.op,
                tuple(self._values[vid] for vid in op.inputs),
                tuple(self._values[vid] for vid in op.outputs),
            )
            for op in self._ops
        )

    def has_output(self, name: str) -> bool:
        return name in self._outputs

    def output(self, name: str, value: Value) -> None:
        self._assert_owned(value, role="output value")
        if name in self._outputs:
            raise ValueError(f"duplicate program output name: {name!r}")
        self._outputs[name] = value.id

    def finish(self) -> Program:
        states = {
            sname: StatePort(name=sname, type=self._state_types[sname], versions=tuple(vers))
            for sname, vers in self._state_versions.items()
        }
        program = Program(
            entry=self.entry,
            values=self._values,
            inputs=tuple(self._inputs),
            weights=self._weights,
            states=states,
            ops=tuple(self._ops),
            outputs=self._outputs,
            diagnostics=self._diagnostics,
            symbols=tuple(self._symbols.values()),
        )
        verify(program)
        return program
