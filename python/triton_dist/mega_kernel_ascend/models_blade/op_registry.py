# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade registry facade and registration-time ABI checks.
from __future__ import annotations

import inspect
import re
import os
from typing import Any, Dict, FrozenSet, Mapping, Optional

import logging

import triton.language as tl

from triton_dist.mega_kernel_ascend.core.registry import OpSpec, registry
from triton_dist.mega_kernel_ascend.core.task_base import OpTask
from triton_dist.mega_kernel_ascend.models_blade import tasks as _tasks  # noqa: F401
from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import get_tiling_spec

_LOGGER = logging.getLogger(__name__)


def get_op_spec(op_type: str) -> OpSpec:
    return registry.get_op_mapping(op_type)


class _OpRegistryView(Mapping):
    """Read-only ``op_type -> OpSpec`` view, kept for call sites that iterate."""

    def __getitem__(self, op_type: str) -> OpSpec:
        return registry.get_op_mapping(op_type)

    def __iter__(self):
        return iter(registry.supported_ops())

    def __len__(self) -> int:
        return len(registry.supported_ops())


OP_REGISTRY = _OpRegistryView()


def _raw_callable(fn):
    return fn.fn if hasattr(fn, "fn") and callable(fn.fn) else fn


def _is_constexpr_param(param: inspect.Parameter) -> bool:
    """True for ``NAME: tl.constexpr`` parameters.

    Compare against the annotation rather than a hardcoded name list: the call
    site can pass any megakernel local, so a name-based split would misclassify
    a compute that legitimately takes e.g. ``op_id``.
    """
    annotation = param.annotation
    if annotation is inspect.Parameter.empty:
        return False
    if annotation is tl.constexpr:
        return True
    # Tolerate string annotations (``from __future__ import annotations``).
    return isinstance(annotation, str) and annotation.split(".")[-1] == "constexpr"


def _compute_constexpr_params(compute) -> FrozenSet[str]:
    params = inspect.signature(_raw_callable(compute)).parameters
    return frozenset(n for n, p in params.items() if _is_constexpr_param(p))


class _AnyExtraParams(dict):
    """Probe stand-in: a codegen may read any extra_param during validation."""

    def __missing__(self, key):
        return 0


class _ProbeTensor:
    """Just enough tensor surface for a codegen to read a shape.

    Some codegens legitimately inspect their io tensors while constructing a
    call, so the probe cannot hand them an empty list.
    """

    shape = (1, 1)
    ndim = 2

    def numel(self) -> int:
        return 1

    def element_size(self) -> int:
        return 2


def _codegen_injected_keys(op_type: str, spec: OpSpec) -> Optional[FrozenSet[str]]:
    """Return constexpr keywords emitted by the op's codegen."""
    tensors = [_ProbeTensor() for _ in range(4)]
    tiling_spec = get_tiling_spec(spec.tiling_spec_key)
    try:
        # Keep probe failures non-fatal; compile() validates the real call.
        probe = OpTask(
            op_id=0, op_type=op_type,
            io_tensors=[list(tensors), list(tensors)],
            extra_params=_AnyExtraParams(),
            inner_block={
                name: 1 for name in tiling_spec.contract.inner_block_fields
            },
        )
        code = spec.codegen_func(probe)
    except Exception as exc:  # noqa: BLE001 - a probe is not worth an import failure
        _LOGGER.warning(
            "op_type=%r: could not validate codegen_%s against its contract "
            "(%s); the check moves to compile() for this op", op_type, op_type, exc)
        return None
    return frozenset(re.findall(r"(\w+)\s*=", code))


def _validate_op_spec(op_type: str, spec: OpSpec) -> None:
    """Catch registry ABI drift before registration."""
    tiling_spec = get_tiling_spec(spec.tiling_spec_key)
    if not tiling_spec.key:
        raise TypeError(f"op_type={op_type!r} has an invalid tiling spec")
    params = inspect.signature(_raw_callable(spec.compute)).parameters
    for name, param in params.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise TypeError(
                f"op_type={op_type!r} compute must not use *args/**kwargs "
                f"(parameter {name!r})"
            )
    # Contract and compute names may differ; codegen supplies the bridge.
    constexpr_params = _compute_constexpr_params(spec.compute)
    injected = _codegen_injected_keys(op_type, spec)
    if injected is None:
        return
    unsupplied = sorted(constexpr_params - injected)
    if unsupplied:
        raise ValueError(
            f"op_type={op_type!r} compute takes constexpr(s) {unsupplied!r} that "
            f"codegen_{op_type} never fills in; it writes {sorted(injected)!r}"
        )


def validate_registry() -> None:
    """Validate every registered op; called at import time."""
    for op_type in registry.supported_ops():
        _validate_op_spec(op_type, registry.get_op_mapping(op_type))


if os.environ.get("BLADE_SKIP_REGISTRY_VALIDATION") != "1":
    validate_registry()
