# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade op registry, mirroring ``mega_triton_kernel.core.registry``.
#
# Difference: TD keys everything by task class (one class per op, built by a
# TaskBuilder); blade has no task classes, so the key is the op_type string and
# each entry additionally carries the named compute plus the OpGraph wire meta.
# Registration lives next to each ``codegen_<op>`` in ``models_blade/tasks``.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Optional


@dataclass(frozen=True)
class OpIOPolicy:
    """Stable tensor-registration policy for one Blade op."""

    external: bool = False
    weight_input_indices: FrozenSet[int] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "weight_input_indices",
            frozenset(int(index) for index in self.weight_input_indices),
        )


@dataclass(frozen=True)
class OpSpec:
    """One blade-capable op: everything ``make_<op>`` needs to emit a branch.

    Adding an op means filling this in once, next to its codegen function.

        registry.register_op(
            op_type="add",                       # registry key, and make_add's op_type
            compute=add_compute,                 # the @triton.jit the branch calls
            codegen_func=codegen_add,
            wire_op_name="Add",                  # name written into OpGraph
            tiling_spec_key="add.rows",
            io_policy=OpIOPolicy(external=True))

    Runtime shape/outer geometry is packed into args; compiled inner block
    sizes arrive in OpTask.inner_block for codegen.
    """

    compute: Callable  # named @triton.jit compute the generated branch calls
    codegen_func: Callable  # codegen_<op>(OpTask) -> call source
    tiling_spec_key: str = ""
    io_policy: OpIOPolicy = OpIOPolicy()
    # Wire op type/name written into OpGraph; None keeps the registry key.
    # Use it when the Ascend-side op name differs from the make_* spelling
    # (op_type="add" -> "Add", op_type="silu_mul_up" -> "SiluMulUp").
    wire_op_name: Optional[str] = None
    opgraph_omit_attrs: bool = True   # skip exporting this op's attrs to OpGraph
    opgraph_omit_deps: bool = True    # skip exporting its dependency edges
    compiler_options: Dict[str, Any] = field(default_factory=dict)  # Default compiler options for this op.


class Registry:

    def __init__(self):
        self._computes: Dict[str, Callable] = {}  # named compute of each op
        self._codegens: Dict[str, Callable] = {}  # code generator corresponding to each op
        self._op_mapping: Dict[str, OpSpec] = {}  # map op to spec

    def register_op(self, op_type: str, compute: Callable, codegen_func: Callable,
                    wire_op_name: Optional[str] = None, opgraph_omit_attrs: bool = True,
                    opgraph_omit_deps: bool = True, tiling_spec_key: str = "",
                    io_policy: Optional[OpIOPolicy] = None,
                    compiler_options: Optional[Dict[str, Any]] = None) -> OpSpec:
        if op_type in self._op_mapping:
            raise ValueError(f"duplicate blade op registration for op_type={op_type!r}")
        if not isinstance(tiling_spec_key, str) or not tiling_spec_key:
            raise TypeError(
                f"op_type={op_type!r} must declare a non-empty tiling_spec_key")
        spec = OpSpec(compute=compute, codegen_func=codegen_func,
                      wire_op_name=wire_op_name, opgraph_omit_attrs=opgraph_omit_attrs,
                      opgraph_omit_deps=opgraph_omit_deps,
                      tiling_spec_key=tiling_spec_key,
                      io_policy=io_policy or OpIOPolicy(),
                      compiler_options=dict(compiler_options or {}))

        self._computes[op_type] = compute
        self._codegens[op_type] = codegen_func
        self._op_mapping[op_type] = spec

        return spec

    def supported_ops(self) -> List[str]:
        return sorted(self._op_mapping)

    def get_op_mapping(self, op_type: str) -> OpSpec:
        if op_type not in self._op_mapping:
            raise NotImplementedError(f"blade backend has no compute for op_type={op_type!r}; "
                                      f"supported: {', '.join(self.supported_ops())}")
        return self._op_mapping[op_type]

    def get_compute(self, op_type: str) -> Callable:
        if op_type not in self._computes:
            raise ValueError(f"No compute registered for op {op_type}")
        return self._computes[op_type]

    def get_codegen(self, op_type: str) -> Callable:
        if op_type not in self._codegens:
            raise ValueError(f"No codegen registered for op {op_type}")
        return self._codegens[op_type]


registry = Registry()
