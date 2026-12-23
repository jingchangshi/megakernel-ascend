"""Legacy ContextVar-backed allocation shim for GLM5.2 hand-written modules."""
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from ...tensor_meta import ParameterSpec, ShapeTensor, register_context_getter
from ...weights.binding_context import (
    RuntimeContext as _BaseRuntimeContext,
    ShapeOnlyContext as _BaseShapeOnlyContext,
    parameter as _parameter,
    record as _record,
    retain_output as _retain_output,
)
# Register GLM5.2-specific derived layouts (mla_kc / mla_vc) on import.
from . import weight_layout as _weight_layout  # noqa: F401
from .weight_layout import convert_parameter  # noqa: F401

_CURRENT = ContextVar("glm52_context", default=None)


def current_context():
    """Return the allocator belonging to the active model build."""
    return _CURRENT.get()


register_context_getter(current_context)


class ShapeOnlyContext(_BaseShapeOnlyContext):
    """ShapeOnlyContext bound to the legacy GLM5.2 ambient ContextVar."""

    @contextmanager
    def activate(self):
        """Scope allocation to this model and restore the previous allocator."""
        token = _CURRENT.set(self)
        try:
            yield self
        finally:
            _CURRENT.reset(token)


class RuntimeContext(_BaseRuntimeContext, ShapeOnlyContext):
    """RuntimeContext bound to the legacy GLM5.2 ambient ContextVar."""


def parameter(name, shape, dtype=torch.bfloat16, *, layout="plain", ctx=None):
    """Bind a model parameter through the active context or create standalone metadata."""
    active = ctx if ctx is not None else current_context()
    return _parameter(name, shape, dtype, layout=layout, ctx=active)


def record(name, value, *, ctx=None):
    """Expose an intermediate tensor without inserting another computation."""
    active = ctx if ctx is not None else current_context()
    return _record(name, value, ctx=active)


def retain_output(value, *, ctx=None):
    """Expose Golden-compatible output retention to model graph code."""
    active = ctx if ctx is not None else current_context()
    return _retain_output(value, ctx=active)


__all__ = [
    "ParameterSpec",
    "ShapeOnlyContext",
    "RuntimeContext",
    "current_context",
    "parameter",
    "record",
    "retain_output",
    "ShapeTensor",
]
