# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade op registry, mirroring ``mega_triton_kernel.core.registry``.
#
# Difference: TD keys everything by task class (one class per op, built by a
# TaskBuilder); blade has no task classes, so the key is the op_type string and
# each entry additionally carries the named compute plus the OpGraph wire meta.
# Registration lives next to each ``codegen_<op>`` in ``models_blade/tasks``.
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional


@dataclass(frozen=True)
class OpSpec:
    """One blade-capable op."""

    compute: Callable  # named @triton.jit compute the generated branch calls
    config_factory: Callable  # kernel config (e.g. BLOCK_SIZE/NUM_STAGES)
    codegen_func: Callable  # codegen_<op>(OpTask) -> call source
    # Wire op type/name written into OpGraph; None keeps the registry key.
    wire_op_name: Optional[str] = None
    opgraph_omit_attrs: bool = True
    opgraph_omit_deps: bool = True


class Registry:

    def __init__(self):
        self._computes: Dict[str, Callable] = {}  # named compute of each op
        self._config_factories: Dict[str, Callable] = {}  # kernel config
        self._codegens: Dict[str, Callable] = {}  # code generator corresponding to each op
        self._op_mapping: Dict[str, OpSpec] = {}  # map op to spec

    def register_op(self, op_type: str, compute: Callable, config_factory: Callable, codegen_func: Callable,
                    wire_op_name: Optional[str] = None, opgraph_omit_attrs: bool = True,
                    opgraph_omit_deps: bool = True) -> OpSpec:
        spec = OpSpec(compute=compute, config_factory=config_factory, codegen_func=codegen_func,
                      wire_op_name=wire_op_name, opgraph_omit_attrs=opgraph_omit_attrs,
                      opgraph_omit_deps=opgraph_omit_deps)

        self._computes[op_type] = compute
        self._config_factories[op_type] = config_factory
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

    def get_config_factory(self, op_type: str) -> Callable:
        if op_type not in self._config_factories:
            raise ValueError(f"No config factory registered for op {op_type}")
        return self._config_factories[op_type]

    def get_codegen(self, op_type: str) -> Callable:
        if op_type not in self._codegens:
            raise ValueError(f"No codegen registered for op {op_type}")
        return self._codegens[op_type]


registry = Registry()
