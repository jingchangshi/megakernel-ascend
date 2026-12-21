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
    # Input ports intentionally updated through an output alias.
    alias_input_indices: FrozenSet[int] = frozenset()
    weight_input_indices: FrozenSet[int] = frozenset()
    # Semantic scratch buffers remain in their existing kernel IO slots.
    workspace_input_indices: FrozenSet[int] = frozenset()
    workspace_output_indices: FrozenSet[int] = frozenset()
    # Variable port lists derive the first scratch output from existing attrs.
    workspace_output_start: Optional[Callable[[dict], int]] = None
    # Communication scratch still belongs to the caller's symmetric heap.
    borrowed_workspace_inputs: FrozenSet[int] = frozenset()
    borrowed_workspace_outputs: FrozenSet[int] = frozenset()
    requires_bf16_io: bool = False

    def __post_init__(self) -> None:
        aliases = frozenset(self.alias_input_indices)
        if any(type(index) is not int or index < 0 for index in aliases):
            raise ValueError("alias_input_indices requires nonnegative integer IO indices")
        object.__setattr__(self, "alias_input_indices", aliases)
        object.__setattr__(
            self, "weight_input_indices",
            frozenset(int(index) for index in self.weight_input_indices),
        )
        for field in ("workspace_input_indices", "workspace_output_indices",
                      "borrowed_workspace_inputs", "borrowed_workspace_outputs"):
            indices = frozenset(getattr(self, field))
            if any(type(index) is not int or index < 0 for index in indices):
                raise ValueError(f"{field} requires nonnegative integer IO indices")
            object.__setattr__(self, field, indices)
        if (not self.borrowed_workspace_inputs <= self.workspace_input_indices or
                not self.borrowed_workspace_outputs <= self.workspace_output_indices):
            raise ValueError("borrowed workspaces must also be declared as workspaces")
        if self.workspace_output_start is not None and not callable(self.workspace_output_start):
            raise TypeError("workspace_output_start must resolve the scratch boundary from op attrs")


@dataclass(frozen=True)
class OpSpec:
    """One blade-capable op: everything ``make_<op>`` needs to emit a branch.

    Adding an op means filling this in once, next to its codegen function.

        registry.register_op(
            op_type="add",                       # registry key, and make_add's op_type
            compute=add_compute,                 # the @triton.jit the branch calls
            codegen_func=codegen_add,
            wire_op_name="Add",                  # name written into OpGraph
            device_core="aiv",
            tiling_spec_key="add.rows",
            io_policy=OpIOPolicy(external=True))

    Runtime shape/outer geometry is packed into args; compiled inner block
    sizes arrive in OpTask.inner_block for codegen.
    """

    compute: Callable  # named @triton.jit compute the generated branch calls
    codegen_func: Callable  # codegen_<op>(OpTask) -> call source
    device_core: str  # MK dispatch core: "aic", "aiv" or "mix".
    tiling_spec_key: str = ""
    io_policy: OpIOPolicy = OpIOPolicy()
    # Wire op type/name written into OpGraph; None keeps the registry key.
    # Use it when the Ascend-side op name differs from the make_* spelling
    # (op_type="add" -> "Add", op_type="silu_mul_up" -> "SiluMulUp").
    wire_op_name: Optional[str] = None
    opgraph_omit_attrs: bool = True   # skip exporting this op's attrs to OpGraph
    opgraph_omit_deps: bool = True    # skip exporting its dependency edges
    compiler_options: Dict[str, Any] = field(default_factory=dict)  # Default compiler options for this op.
    # Opt into Session's graph-driven grouping; manual fusion is independent.
    static_fusion: bool = False
    # Equivalent scalar C ABI entry for independently compiled native fusion.
    # Empty keeps arbitrary Triton computes on the existing inline path.
    native_fusion_symbol: str = ""
    # Multi-rank TP collective requiring canonical serialization and co-residency.
    is_collective: bool = False


class Registry:

    def __init__(self):
        self._computes: Dict[str, Callable] = {}  # named compute of each op
        self._codegens: Dict[str, Callable] = {}  # code generator corresponding to each op
        self._op_mapping: Dict[str, OpSpec] = {}  # map op to spec

    def register_op(self, op_type: str, compute: Callable, codegen_func: Callable,
                    wire_op_name: Optional[str] = None, opgraph_omit_attrs: bool = True,
                    opgraph_omit_deps: bool = True, tiling_spec_key: str = "",
                    io_policy: Optional[OpIOPolicy] = None,
                    static_fusion: bool = False, native_fusion_symbol: str = "",
                    compiler_options: Optional[Dict[str, Any]] = None,
                    is_collective: bool = False, *,
                    device_core: str) -> OpSpec:
        if op_type in self._op_mapping:
            raise ValueError(f"duplicate blade op registration for op_type={op_type!r}")
        if not isinstance(tiling_spec_key, str) or not tiling_spec_key:
            raise TypeError(
                f"op_type={op_type!r} must declare a non-empty tiling_spec_key")
        if type(static_fusion) is not bool:
            raise TypeError("static_fusion must be bool")
        if type(is_collective) is not bool:
            raise TypeError("is_collective must be bool")
        if not isinstance(native_fusion_symbol, str) or (native_fusion_symbol and not native_fusion_symbol.isidentifier()):
            raise ValueError("native_fusion_symbol must be an empty string or a C identifier")
        if device_core not in ("aic", "aiv", "mix"):
            raise ValueError(f"op_type={op_type!r} must declare device_core as 'aic', 'aiv' or 'mix'")
        spec = OpSpec(compute=compute, codegen_func=codegen_func,
                      wire_op_name=wire_op_name, opgraph_omit_attrs=opgraph_omit_attrs,
                      opgraph_omit_deps=opgraph_omit_deps,
                      tiling_spec_key=tiling_spec_key,
                      static_fusion=static_fusion,
                      native_fusion_symbol=native_fusion_symbol,
                      io_policy=io_policy or OpIOPolicy(),
                      compiler_options=dict(compiler_options or {}),
                      is_collective=is_collective,
                      device_core=device_core)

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

    def is_collective(self, op_type: str) -> bool:
        spec = self._op_mapping.get(op_type)
        return bool(spec.is_collective) if spec is not None else False


registry = Registry()
