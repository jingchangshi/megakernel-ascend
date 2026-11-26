"""Tensor allocation, checkpoint binding and diagnostics shared by model modes."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from .weight_layout import convert_parameter
from ...memory import storage_key

_CURRENT = ContextVar("glm52_context", default=None)


def current_context():
    """Return the allocator belonging to the active model build."""
    return _CURRENT.get()


@dataclass(frozen=True)
class ParameterSpec:
    """Describe a checkpoint name and the physical representation a kernel reads."""
    name: str
    shape: tuple
    dtype: torch.dtype
    layout: str = "plain"


class ShapeOnlyContext:
    """Create metadata without allocating model storage."""

    def __init__(self):
        """Initialize parameter and semantic-output inventories."""
        self.parameters = {}
        self.outputs = {}
        # Golden's DAGCapture distinguishes public graph outputs from semantic
        # diagnostics. Keep that distinction in the TD capture context too;
        # RuntimeContext retains these boundaries through the TD builder.
        self.retained_outputs = []

    @contextmanager
    def activate(self):
        """Scope allocation to this model and restore the previous allocator."""
        token = _CURRENT.set(self)
        try:
            yield self
        finally:
            _CURRENT.reset(token)

    def tensor(self, shape, dtype, *, name="", value=None, no_reuse=False):
        """Allocate shape metadata, including explicitly known constants."""
        from .graph_builder import ShapeTensor
        return ShapeTensor(shape, dtype, name=name, value=value,
                           no_reuse=no_reuse)

    def parameter(self, spec):
        """Register a unique checkpoint binding and create its metadata."""
        if spec.name in self.parameters and self.parameters[spec.name] != spec:
            raise ValueError(f"inconsistent parameter declaration: {spec.name}")
        self.parameters[spec.name] = spec
        return self.tensor(spec.shape, spec.dtype, name=spec.name)

    def record(self, name, value):
        """Register a semantic boundary for diagnostics and comparison."""
        self.outputs[name] = value
        return value

    def retain_output(self, value):
        """Mark a tensor as a graph boundary whose storage must survive."""
        if not any(item is value for item in self.retained_outputs):
            self.retained_outputs.append(value)
        return value


class RuntimeContext(ShapeOnlyContext):
    """Own real tensors and bind every parameter before graph registration."""

    def __init__(self, weights, *, device="npu:0",
                 workspace_bytes=None):
        """Configure real allocation; missing checkpoint keys always fail closed."""
        super().__init__()
        self.weights = weights
        self.device = torch.device(device)
        self.workspace_bytes = dict(workspace_bytes or {})
        self.bound = {}
        self.consumed = set()
        self.derived_sources = {}
        self.scratch = {}
        self.capturing = False
        self.builder = None
        self._capture_workspaces = {}
        self._capture_dtypes = {}
        self._capture_no_reuse = set()
        self.dump = False

    @contextmanager
    def capture(self, builder, *, dump=False):
        """Let TD capture eager outputs and release recyclable storage."""
        if self.capturing:
            raise RuntimeError("nested model capture")
        if builder._memory_policy != "planned":
            raise ValueError("GLM5.2 runtime requires TD planned memory")
        self.capturing, self.dump, self.builder = True, bool(dump), builder
        self.outputs, self.retained_outputs = {}, []
        self._capture_workspaces = {}
        self._capture_dtypes = {}
        self._capture_no_reuse = set()
        try:
            with self.activate():
                yield self
        finally:
            self.capturing = False
            self.builder = None
            self._capture_workspaces.clear()
            self._capture_dtypes.clear()
            self._capture_no_reuse.clear()

    def tensor(self, shape, dtype, *, name="", value=None, no_reuse=False):
        """Allocate real storage and initialize constants instead of fake pointers."""
        output = torch.empty(tuple(shape), dtype=dtype, device=self.device)
        if self.capturing:
            # Torch dtype views detach their _base chain. Preserve only the
            # original dtype needed by TD's alias-retention safeguards.
            self._capture_dtypes[storage_key(output)] = dtype
            if no_reuse:
                self._capture_no_reuse.add(storage_key(output))
        if value is not None:
            output.copy_(torch.as_tensor(value, dtype=dtype, device=self.device).expand(output.shape))
        return output

    def parameter(self, spec):
        """Convert a named weight once and hold its storage for every cached graph."""
        super_spec = self.parameters.get(spec.name)
        if super_spec is not None and super_spec != spec:
            raise ValueError(f"inconsistent parameter declaration: {spec.name}")
        self.parameters[spec.name] = spec
        if spec.name not in self.bound:
            value, source_name = convert_parameter(self.weights, spec, device=self.device)
            self.bound[spec.name] = value
            self.consumed.add(source_name)
            # KV-B feeds two derived parameters; release it only after both
            # have been materialized. Other sources have one canonical binding.
            if spec.layout in ("mla_kc", "mla_vc"):
                ready = self.derived_sources.setdefault(source_name, set())
                ready.add(spec.layout)
                if ready == {"mla_kc", "mla_vc"}:
                    self.weights.pop(source_name, None)
                    del self.derived_sources[source_name]
            else:
                self.weights.pop(source_name, None)
        return self.bound[spec.name]

    def workspace(self, name, default):
        """Declare private graph scratch or obtain a standalone runtime slot.

        During capture every call has its own logical allocation, even when
        names match across layers. TD memory planning decides whether the
        tile dependencies permit physical reuse. Never borrow a real cached
        scratch buffer from another graph while capturing.

        Outside capture, preserve the named real-buffer API for standalone
        callers, including its size-consistency check.
        """
        size = int(self.workspace_bytes.get(name, default))
        if size <= 0:
            raise ValueError(f"workspace {name} must contain positive bytes")
        if self.capturing:
            return self.tensor((size,), torch.uint8, name=f"workspace.{name}")
        existing = self.scratch.get(name)
        if existing is not None:
            if existing.numel() != size:
                raise ValueError(
                    f"workspace {name!r} already allocated with {existing.numel()} bytes; "
                    f"requested {size} bytes")
            return existing
        self.scratch[name] = self.tensor((size,), torch.uint8, name=name)
        return self.scratch[name]

    def retain_output(self, value):
        super().retain_output(value)
        if self.capturing:
            self.builder._retain_captured_output(value)
        return value

    def record(self, name, value):
        if self.dump or name in ("logits", "final_hidden", "component_output"):
            self.retain_output(value)
            self.outputs[name] = value
        return value

    def binding_report(self):
        """Describe all actual bindings and checkpoint keys not consumed by the graph."""
        return {
            "parameters": [{"name": name, "shape": list(value.shape),
                            "dtype": str(value.dtype), "layout": self.parameters[name].layout}
                           for name, value in sorted(self.bound.items())],
            "unused_checkpoint_keys": sorted(set(self.weights) - self.consumed),
        }


def parameter(name, shape, dtype=torch.bfloat16, *, layout="plain"):
    """Bind a model parameter through the active context or create standalone metadata."""
    spec = ParameterSpec(name, tuple(shape), dtype, layout)
    ctx = current_context()
    if ctx is None:
        from .graph_builder import ShapeTensor
        return ShapeTensor(shape, dtype, name=name)
    return ctx.parameter(spec)


def record(name, value):
    """Expose an intermediate tensor without inserting another computation."""
    ctx = current_context()
    return ctx.record(name, value) if ctx else value


def retain_output(value):
    """Expose Golden-compatible output retention to model graph code."""
    ctx = current_context()
    return ctx.retain_output(value) if ctx else value
