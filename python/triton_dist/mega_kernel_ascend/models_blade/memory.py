# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""TD-native port of Blade's coarse-tree and five-pool memory planner.

The lifecycle/refcount traversal, duplicate removal, greedyMatch and active
occupant rules follow megakernel-mega_rebuild/blade/builder/src/memory_planner.cpp.
Private scratch additionally shares storage across fully ordered workspace
owners. No source-repository import or native planning bridge is required.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import hashlib
import math
import os
from types import SimpleNamespace

ALIGNMENT = 128
SHMEM_PREFIX_BYTES = 16 * 1024 * 1024
ASCENDC_AG_WORKSPACE_BYTES = 100 * 1024 * 1024
ASCENDC_AG_FLAG_OFFSET = 99 * 1024 * 1024
ASCENDC_AG_FLAG_BYTES = ASCENDC_AG_WORKSPACE_BYTES - ASCENDC_AG_FLAG_OFFSET
MAX_BYTES = (1 << 63) - 1


def check_tensor_dump_support(runtime):
    """Use the loaded native build's capability, as source DAGCapture does."""
    path = getattr(runtime, "__file__", "<unknown>")
    if not hasattr(runtime, "TENSOR_DUMP_ENABLED"):
        raise RuntimeError(f"loaded megakernel driver does not expose TENSOR_DUMP_ENABLED: {path}; "
                           "rebuild the TD driver and restart the process")
    enabled = bool(runtime.TENSOR_DUMP_ENABLED)
    if os.environ.get("MK_DUMP_ENABLE", "").strip().lower() in {"1", "true", "yes", "on"} and not enabled:
        raise RuntimeError(f"MK_DUMP_ENABLE is enabled, but the loaded driver was built without tensor-dump support: "
                           f"{path}; set BLADE_TENSOR_DUMP=1 before starting a new process")
    return enabled


def _dtype(dtype):
    from triton_dist.mega_triton_kernel.core.op_graph import DType, dtype_size
    names = {"float16": 0, "half": 0, "bfloat16": 1, "float32": 2, "float": 2,
             "int32": 3, "int": 3, "int64": 4, "long": 4, "float8_e4m3fn": 5,
             "float8_e8m0fnu": 6, "int8": 7, "uint8": 8, "bool": 8}
    if str(dtype).removeprefix("torch.") == "float8_e4m3fnuz":
        raise ValueError("float8_e4m3fnuz is not equivalent to FP8_E4M3 (float8_e4m3fn)")
    value = dtype if isinstance(dtype, int) else names.get(str(dtype).removeprefix("torch."), -1)
    dtype_size(value)
    return DType(value)


def _desc(shape, dtype, layout=0, strides=None):
    from triton_dist.mega_triton_kernel.core.op_graph import LayoutTag, TensorDesc
    layout = LayoutTag(layout)
    shape = list(shape)
    desc = TensorDesc(shape=shape, dtype=_dtype(dtype), layout=layout,
                      stride=TensorDesc.default_stride(shape, layout) if strides is None else list(strides))
    _validate_desc(desc)
    return desc


def _validate_desc(desc):
    size = desc.bytes()
    if int(desc.layout) not in (0, 1):
        raise ValueError("invalid tensor layout")
    if len(desc.stride) != len(desc.shape) or any(
            type(s) is not int or not 0 <= s <= MAX_BYTES for s in desc.stride):
        raise ValueError("tensor strides must match shape and be nonnegative int64 values")
    return size


@dataclass(frozen=True, eq=False)
class TensorRef:
    """Managed logical storage with no eager device allocation."""
    name: str
    shape: tuple
    dtype: object
    device: object
    owner: object
    layout: int = 0
    strides: tuple = None
    pool_hint: int = 1
    init_data: bytes = None

    def __post_init__(self):
        desc = _desc(self.shape, self.dtype, self.layout, self.strides)
        object.__setattr__(self, "shape", tuple(desc.shape))
        object.__setattr__(self, "strides", tuple(desc.stride))
        if int(self.pool_hint) not in (0, 1, 3, 4):
            raise ValueError("TensorRef requires a managed GM or SHMEM pool")
        if self.init_data is not None:
            if int(self.pool_hint) in (3, 4):
                raise ValueError("SHMEM initialization belongs to the borrowed heap, not tensor init_data")
            if not isinstance(self.init_data, bytes) or len(self.init_data) > desc.bytes():
                raise ValueError("init_data must be bytes within the tensor byte capacity")

    @property
    def ndim(self):
        return len(self.shape)

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        from triton_dist.mega_triton_kernel.core.op_graph import dtype_size
        return dtype_size(_dtype(self.dtype))

    @property
    def nbytes(self):
        return self.numel() * self.element_size()

    def stride(self, dim=None):
        return self.strides if dim is None else self.strides[dim]

    def is_contiguous(self):
        from triton_dist.mega_triton_kernel.core.op_graph import TensorDesc
        return list(self.strides) == TensorDesc.default_stride(self.shape)

    def data_ptr(self):
        raise RuntimeError("TensorRef has no data_ptr; prepare() binds its storage")


def metadata(tensor, *, released=False):
    from triton_dist.mega_triton_kernel.core.op_graph import dtype_size
    desc = _desc(tensor.shape, tensor.dtype, getattr(tensor, "layout", 0)
                 if isinstance(tensor, TensorRef) else 0, tensor.stride())
    if tensor.element_size() != dtype_size(desc.dtype):
        raise ValueError("tensor element size disagrees with dtype")
    address = None if isinstance(tensor, TensorRef) or released else int(tensor.data_ptr())
    if address is not None and (address < 0 or (address == 0 and desc.bytes()) or
                                address + desc.bytes() > MAX_BYTES):
        raise ValueError("invalid external tensor address")
    return tuple(desc.shape), tuple(desc.stride), str(tensor.dtype), str(tensor.device), address


def canonical_tensor(tensor):
    """Source capture identity: follow the complete Python _base chain."""
    tensor = getattr(tensor, "_td_physical_tensor", tensor)
    while getattr(tensor, "_base", None) is not None:
        tensor = tensor._base
    return tensor


def storage_key(tensor):
    tensor = getattr(tensor, "_td_physical_tensor", tensor)
    if isinstance(tensor, TensorRef):
        return ("logical", id(tensor))
    storage = getattr(tensor, "untyped_storage", None)
    return ("storage", storage()._cdata) if storage else ("object", id(canonical_tensor(tensor)))


def storage_offset(tensor):
    tensor = getattr(tensor, "_td_physical_tensor", tensor)
    fn = getattr(tensor, "storage_offset", None)
    return int(fn()) if fn else 0


def tensors_overlap(a, b):
    """Byte-range validation that also works after capture discards storage."""
    a, b = getattr(a, "_td_physical_tensor", a), getattr(b, "_td_physical_tensor", b)
    if a.device != b.device or not a.numel() or not b.numel():
        return False
    if isinstance(a, TensorRef) or isinstance(b, TensorRef):
        return a is b
    if hasattr(a, "untyped_storage") and hasattr(b, "untyped_storage"):
        if storage_key(a) == storage_key(b):
            a_start, b_start = storage_offset(a) * a.element_size(), storage_offset(b) * b.element_size()
        elif not a.untyped_storage().nbytes() or not b.untyped_storage().nbytes():
            return False
        else:
            a_start, b_start = a.data_ptr(), b.data_ptr()
    else:
        a_start, b_start = a.data_ptr(), b.data_ptr()
    return (a_start < b_start + b.numel() * b.element_size() and
            b_start < a_start + a.numel() * a.element_size())


class CaptureState:
    """Source eager-storage release/retain rules, independent of the planner."""
    def __init__(self, *, tensor_dump_enabled=False):
        self.tensor_dump_enabled = bool(tensor_dump_enabled)
        self._releasable_outputs = {}
        self._releasable_stores = {}
        self._retained_outputs = {}
        self._released_tensor_ids = set()
        self._released_stores = set()
        self._released_tensor_count = 0
        self._released_storage_bytes = 0
        self._borrowed_stores = set()
        self._view_output_stores = set()
        self._failed = False

    def retain_output(self, tensor):
        base = canonical_tensor(tensor)
        if isinstance(base, TensorRef):
            raise ValueError("retain_output requires a caller-owned output tensor")
        key = id(base)
        if storage_key(base) in self._released_stores:
            raise RuntimeError("captured output storage was already released; "
                               "retain_output() must be called before its first consumer")
        produced = self._releasable_outputs.pop(key, None)
        if produced is not None:
            self._releasable_stores.pop(storage_key(produced), None)
        self._retained_outputs[key] = base
        self._borrowed_stores.add(storage_key(base))
        return tensor

    def validate(self, inputs, outputs, workspaces=()):
        if self._failed:
            raise RuntimeError("capture storage release failed; rebuild the builder")
        if self.tensor_dump_enabled:
            # The D09 safeguards below protect storage that capture releases.
            # Dump never releases it; ordinary graph/alias validation still runs.
            return
        writes = {storage_key(t) for t in (*outputs, *workspaces)}
        pending = self._releasable_stores
        if writes & pending.keys():
            raise ValueError("owned intermediate alias/in-place write requires retain_output() "
                             "before its first consumer (source capture defect D09)")
        for tensor in inputs:
            base = canonical_tensor(tensor)
            key, store = id(base), storage_key(tensor)
            if store in pending and (store in writes or pending[store] != key):
                raise ValueError("owned intermediate alias/in-place write requires retain_output() "
                                 "before its first consumer (source capture defect D09)")
            if store in pending and store in self._view_output_stores:
                raise ValueError("retain_output() before consuming an offset/dtype output view")
            if store in self._released_stores and key not in self._released_tensor_ids:
                raise ValueError("detached alias of a released intermediate requires earlier retain_output()")
            if (key in self._released_tensor_ids or key in self._releasable_outputs) and (
                    storage_offset(tensor) != storage_offset(base) or tensor.dtype != base.dtype):
                raise ValueError("retain_output() before using an offset/dtype alias of an owned intermediate")
        for tensor in outputs:
            if storage_key(tensor) in self._released_stores:
                raise ValueError("cannot write a released captured tensor; use a new output")

    def release(self, tensor):
        if self.tensor_dump_enabled:
            return
        base = canonical_tensor(tensor)
        key = id(base)
        if isinstance(base, TensorRef) or key in self._released_tensor_ids:
            return
        storage_fn = getattr(base, "untyped_storage", None)
        if storage_fn is None:  # metadata-only callers do not own eager storage
            return
        storage = storage_fn()
        size = storage.nbytes()
        if size:
            try:
                storage.resize_(0)
            except Exception:
                self._failed = True
                raise
            self._released_tensor_ids.add(key)
            self._released_stores.add(storage_key(base))
            self._released_tensor_count += 1
            self._released_storage_bytes += size
            return storage_key(base)

    def record(self, inputs, outputs):
        self.validate(inputs, outputs)
        released = []
        for tensor in inputs:
            produced = self._releasable_outputs.pop(id(canonical_tensor(tensor)), None)
            if produced is not None:
                self._releasable_stores.pop(storage_key(produced), None)
                store = self.release(produced)
                if store is not None:
                    released.append(store)
            elif id(canonical_tensor(tensor)) not in self._released_tensor_ids:
                self._borrowed_stores.add(storage_key(tensor))
        input_stores = {storage_key(t) for t in inputs}
        for tensor in outputs:
            base = canonical_tensor(tensor)
            if isinstance(base, TensorRef):
                continue
            if storage_key(tensor) in input_stores or storage_key(tensor) in self._borrowed_stores:
                self.retain_output(tensor)
            elif id(base) not in self._retained_outputs:
                self._releasable_outputs[id(base)] = base
                self._releasable_stores[storage_key(base)] = id(base)
                if storage_offset(tensor) != storage_offset(base) or tensor.dtype != base.dtype:
                    self._view_output_stores.add(storage_key(tensor))
        return released

    def stats(self):
        return dict(released_tensor_count=self._released_tensor_count,
                    released_storage_bytes=self._released_storage_bytes)


class LogicalGraph:
    """Captured values and storage hazards; memory matching remains in plan_memory."""
    def __init__(self, *, tensor_dump_enabled=False):
        self._nodes = []
        self.tensors = []
        self.ids = {}
        self.producers = {}
        self.read = set()
        self.snapshots = {}
        self.names = {}
        # Names belong to stable descriptor IDs, not Python objects or op IDs.
        # `names` above also reserves TensorRef names before registration.
        self._tensor_names = {}
        self._name_ids = {}
        self.token = object()
        self.capture = CaptureState(tensor_dump_enabled=tensor_dump_enabled)
        self._views = {}
        # Immutable ID tuples let cloned graphs share index values safely.
        self._views_by_storage = {}
        self._storage_snapshots = {}
        self._device = None
        self._writers = {}
        self._readers = {}
        self._workspace_ids = set()
        self._borrowed_ids = set()
        self._output_ids = set()
        self._managed_inputs = set()

    def clone(self):
        """Copy graph metadata while retaining the exact tensor/storage owners."""
        import copy
        graph = copy.copy(self)
        for key, value in self.__dict__.items():
            if isinstance(value, (dict, list, set)):
                setattr(graph, key, value.copy())
        graph.capture = copy.copy(self.capture)
        for key, value in self.capture.__dict__.items():
            if isinstance(value, (dict, list, set)):
                setattr(graph.capture, key, value.copy())
        nodes = {id(node): copy.copy(node) for node in self._nodes}
        remap = lambda writer: (nodes[id(writer[0])], writer[1])
        for node in self._nodes:
            target = nodes[id(node)]
            target.tasks = list(node.tasks)
            target.io_tensors = [list(group) for group in node.io_tensors]
            target.extra_params = dict(node.extra_params)
            target.input_ids, target.output_ids = list(node.input_ids), list(node.output_ids)
            target.input_producers = {index: remap(writer) for index, writer in node.input_producers.items()}
            target.order_deps = [nodes[id(pred)] for pred in node.order_deps]
        graph._nodes = [nodes[id(node)] for node in self._nodes]
        graph.producers = {key: remap(writer) for key, writer in self.producers.items()}
        graph._writers = {key: [remap(writer) for writer in values] for key, values in self._writers.items()}
        graph._readers = {key: [(nodes[id(node)], index) for node, index in values]
                          for key, values in self._readers.items()}
        return graph

    def intermediate(self, name, shape, dtype, device, *, layout=0, strides=None, pool_hint=1, init_data=None):
        if not isinstance(name, str) or not name or name in self.names or name in self._name_ids:
            raise ValueError("intermediate names must be nonempty and unique")
        tensor = TensorRef(name, shape, dtype, device, self.token, layout, strides, pool_hint, init_data)
        self.names[name] = tensor
        return tensor

    def declare_input(self, tensor):
        """Register caller-filled GM storage, independently of init_data.

        This is a capture role only. The exported descriptor retains its GM
        pool and uses the source planner's ordinary consumer/refcount records.
        Register even unused inputs, just as GraphBuilder.addTensor does.
        """
        if not isinstance(tensor, TensorRef) or tensor.owner is not self.token:
            raise ValueError("managed input requires a TensorRef from this builder")
        if int(tensor.pool_hint) not in (0, 1):
            raise ValueError("managed input requires Persistent or Recyclable GM")
        if id(tensor) in self.producers or id(tensor) in self.read:
            raise ValueError("declare a managed input before its first operator use")
        self.declare_tensor(tensor)
        self._managed_inputs.add(id(tensor))
        return tensor

    def validate_input_plan(self, graph, report):
        """Check that the source plan can preserve inputs filled before run().

        Source producerless Recyclable values also represent scratch storage:
        their consumer lifetime may start after another value in the block.
        Do not change that planner policy. Reject only a prefilled-input
        contract it cannot satisfy; plan_only still exposes the original plan.
        """
        inputs = {self.ids[key] for key in self._managed_inputs}
        producers = {tid: op.id for op in graph.ops for tid in op.outputs}
        predecessors = {op.id: set(op.depend_ops_id) | {producers[tid] for tid in op.inputs if tid in producers}
                        for op in graph.ops}
        ancestors = {}

        def prior_ops(op_id):
            if op_id not in ancestors:
                pending, seen = list(predecessors[op_id]), set()
                while pending:
                    pred = pending.pop()
                    if pred not in seen:
                        seen.add(pred)
                        pending.extend(predecessors[pred])
                ancestors[op_id] = seen
            return ancestors[op_id]

        readers, writers = {}, {}
        for op in graph.ops:
            for tid in op.inputs:
                readers.setdefault(tid, set()).add(op.id)
            for tid in (*op.outputs, *op.workspaces):
                writers.setdefault(tid, set()).add(op.id)
        for block in report["blocks"]:
            members = {tid for tid in block["members"] if graph.tensors[tid].desc.bytes()}
            for tid in members & inputs:
                for other in members - {tid}:
                    initial = graph.tensor_init_data.get(tid, b"")
                    other_initial = graph.tensor_init_data.get(other, b"")
                    overlap = min(len(initial), len(other_initial))
                    if (other in inputs or
                            any(not readers.get(tid, set()) <= prior_ops(op) for op in writers.get(other, ())) or
                            initial[:overlap] != other_initial[:overlap]):
                        name = graph.tensors[tid].name
                        raise ValueError(f"source reuse plan cannot preserve prefilled managed input {name!r}; "
                                         "use Persistent GM or prepare(reuse=False)")

    def is_released(self, tensor):
        return storage_key(tensor) in self.capture._released_stores

    def _metadata(self, tensor):
        return metadata(tensor, released=self.is_released(tensor))

    def _descriptor_tensor(self, tensor):
        base = canonical_tensor(tensor)
        return base if tensor.dtype == base.dtype and storage_offset(tensor) == storage_offset(base) else tensor

    def tensor_id(self, tensor):
        """Latest value for compatible borrowed aliases, retaining byte coordinates."""
        if getattr(self, "_rebound", False):
            return self.ids[id(tensor)]
        base = self._descriptor_tensor(tensor)
        writers = self._overlapping_writers(tensor)
        if writers and writers[-1][1] >= 0:
            node, index = writers[-1]
            other = self._descriptor_tensor(node.io_tensors[1][index])
            if (tuple(base.shape), base.dtype, tuple(base.stride()), storage_offset(base)) == (
                    tuple(other.shape), other.dtype, tuple(other.stride()), storage_offset(other)):
                return node.output_ids[index]
        return self.ids[id(base)]

    @staticmethod
    def _write_tensor(writer):
        node, index = writer
        return node.io_tensors[1][index] if index >= 0 else node.io_tensors[0][-index - 1]

    @staticmethod
    def _overlaps(a, b):
        if storage_key(a) != storage_key(b):
            return False
        # Do not infer exact byte footprints for arbitrary strided aliases.
        if not a.is_contiguous() or not b.is_contiguous():
            return True
        return tensors_overlap(a, b)

    def _overlapping_writers(self, tensor):
        return [w for w in self._writers.get(storage_key(tensor), ())
                if self._overlaps(tensor, self._write_tensor(w))]

    @staticmethod
    def _roles(inputs, outputs, policy):
        wi = set(getattr(policy, "workspace_input_indices", ()))
        wo = set(getattr(policy, "workspace_output_indices", ()))
        if any(i < 0 or i >= len(inputs) for i in wi) or any(i < 0 or i >= len(outputs) for i in wo):
            raise ValueError("workspace policy index outside operator IO")
        return wi, wo

    def validate_op(self, op_type, inputs, outputs, *, policy=None):
        if not isinstance(op_type, str) or not op_type:
            raise ValueError("planned memory requires an operator type")
        wi, wo = self._roles(inputs, outputs, policy)
        if not outputs or len({id(t) for t in outputs}) != len(outputs):
            raise ValueError("planned ops require distinct outputs")
        if self.capture._failed:
            raise RuntimeError("capture storage release failed; rebuild the builder")
        tensors = {id(t): t for t in (*inputs, *outputs)}
        # Capture only touches this op and previously registered aliases of its
        # storage. Complete graph validation belongs to export/preparation.
        related = {}
        stores = set()
        for tensor in tensors.values():
            for view in (canonical_tensor(tensor), tensor):
                stores.add(storage_key(view))
                saved = self._storage_snapshots.get(id(view))
                if saved is not None:
                    stores.add(saved[0])
        for store in stores:
            related.update((key, self._views[key]) for key in self._views_by_storage.get(store, ()))
        self._validate_views(related)
        self._validate_tensors(tensors)
        logical_inputs = [t for i, t in enumerate(inputs) if i not in wi]
        workspaces = [t for i, t in enumerate(inputs) if i in wi] + [t for i, t in enumerate(outputs) if i in wo]
        logical_outputs = [t for i, t in enumerate(outputs) if i not in wo]
        if any(id(t) in self._managed_inputs for t in workspaces):
            raise ValueError("managed input cannot be scratch workspace; use intermediate()")
        output_stores = [storage_key(t) for t in logical_outputs]
        input_stores = {storage_key(t) for t in inputs}
        if any(output_stores.count(store) > 1 and store not in input_stores for store in output_stores):
            raise ValueError("aliased outputs require an explicit borrowed input")
        logical_stores = {storage_key(t) for t in (*logical_inputs, *logical_outputs)}
        if any(storage_key(t) in logical_stores for t in workspaces):
            raise ValueError("workspace must not alias an operator input or output")
        borrowed_in = set(getattr(policy, "borrowed_workspace_inputs", ()))
        borrowed_out = set(getattr(policy, "borrowed_workspace_outputs", ()))
        for group, indices in ((inputs, borrowed_in), (outputs, borrowed_out)):
            for i in indices:
                if i >= len(group) or self.is_released(group[i]):
                    raise ValueError("communication workspace requires live borrowed storage or a SHMEM TensorRef")
                if isinstance(group[i], TensorRef) and int(group[i].pool_hint) not in (3, 4):
                    raise ValueError("communication workspace requires a SHMEM TensorRef")
        owned_workspaces = [t for i, t in enumerate(inputs) if i in wi - borrowed_in]
        owned_workspaces += [t for i, t in enumerate(outputs) if i in wo - borrowed_out]
        for tensor in owned_workspaces:
            if storage_key(tensor) in self.capture._borrowed_stores:
                raise ValueError("workspace cannot take ownership of previously borrowed storage")
            if id(canonical_tensor(tensor)) in self.producers:
                raise ValueError("workspace must be scratch storage, not a captured output")
        allowed_aliases = set(getattr(policy, "alias_input_indices", ()))
        for output in logical_outputs:
            aliases = {i for i, t in enumerate(inputs) if storage_key(t) == storage_key(output)}
            if aliases and (policy is None or not aliases <= allowed_aliases):
                raise ValueError("operator policy does not allow in-place output aliases")
            if id(output) in self._managed_inputs:
                raise ValueError("managed input cannot be an operator output; use intermediate()")
            if isinstance(output, TensorRef) and (id(output) in self.producers or id(output) in self.read):
                raise ValueError("logical intermediates reject in-place and repeated writes")
            if id(canonical_tensor(output)) in self.producers and not aliases:
                raise ValueError("repeated writes require an explicit input/output alias")
        for i, tensor in enumerate(inputs):
            if (i not in wi and isinstance(tensor, TensorRef) and tensor.pool_hint in (1, 3) and
                    id(tensor) not in self._managed_inputs and id(tensor) not in self.producers):
                raise ValueError(f"intermediate {tensor.name!r} is read before its producer")
        self.capture.validate(logical_inputs, logical_outputs, workspaces)

    def _validate_tensors(self, tensors):
        """Validate one IO set during capture, or all views at preparation."""
        metas = {key: self._metadata(t) for key, t in tensors.items()}
        devices = {m[3] for m in metas.values()}
        if self._device is not None:
            devices.add(self._device)
        if len(devices) > 1:
            raise ValueError("planned tensors must share one device")
        intervals = []
        ref_names = {}
        for key, tensor in tensors.items():
            if isinstance(tensor, TensorRef):
                if tensor.owner is not self.token:
                    raise ValueError("intermediate belongs to another builder")
                name = tensor.name
                if not isinstance(name, str):
                    raise ValueError("tensor name must be a string")
                if ((name in ref_names and ref_names[name] is not tensor) or
                        (name in self.names and self.names[name] is not tensor) or
                        (name in self._name_ids and self._name_ids[name] != self.ids.get(key))):
                    raise ValueError(f"duplicate tensor name: {name!r}")
                ref_names[name] = tensor
            elif metas[key][-1] is not None:
                address = metas[key][-1]
                shape, strides = metas[key][:2]
                span = (1 + sum((n - 1) * s for n, s in zip(shape, strides))) if math.prod(shape) else 0
                if span:
                    intervals.append((address, address + span * tensor.element_size(), storage_key(tensor)))
        intervals.sort(key=lambda x: x[:2])
        end, store = 0, None
        for begin, stop, current in intervals:
            if begin < end and current != store:
                raise ValueError("planned memory rejects overlapping external storage objects")
            if stop > end:
                end, store = stop, current

    def _record_name(self, tensor, tid, name=None):
        previous = self._tensor_names.get(tid)
        if isinstance(tensor, TensorRef):
            if tensor.owner is not self.token:
                raise ValueError("intermediate belongs to another builder")
            if name is not None and name != tensor.name:
                raise ValueError("TensorRef must keep its intermediate name")
            name = tensor.name
        elif name is None:
            name = previous
            if name is None:
                stem = name = f"tensor_{tid}"
                suffix = 0
                while name in self._name_ids or name in self.names:
                    suffix += 1
                    name = f"{stem}_{suffix}"
        if not isinstance(name, str):
            raise ValueError("tensor name must be a string")
        if previous is not None and name != previous:
            raise ValueError(f"tensor already named {previous!r}; declare its name before the first make_* call")
        if ((name in self._name_ids and self._name_ids[name] != tid) or
                (name in self.names and self.names[name] is not tensor)):
            raise ValueError(f"duplicate tensor name: {name!r}")
        self._tensor_names[tid] = name
        self._name_ids[name] = tid

    def declare_tensor(self, tensor, name=None, pool_hint=0, external_addr=0):
        base = self._descriptor_tensor(tensor)
        tid = self.ids.get(id(base), len(self.tensors))
        views = {id(view): view for view in (base, tensor) if id(view) not in self._views}
        snapshots = {key: self._metadata(view) for key, view in views.items()}
        self._record_name(base, tid, name)
        if id(base) not in self.ids:
            self.ids[id(base)] = tid
            self.tensors.append(base)
        self.ids[id(tensor)] = self.ids[id(base)]
        for key, view in views.items():
            self._views[key] = view
            self.snapshots[key] = snapshots[key]
            store = storage_key(view)
            self._storage_snapshots[key] = (store, storage_offset(view))
            self._views_by_storage[store] = (*self._views_by_storage.get(store, ()), key)
            if self._device is None:
                self._device = snapshots[key][3]

    def new_node(self, tasks, op_type, io_tensors, extra_params, *, policy=None):
        inputs, outputs = (list(x) for x in io_tensors)
        wi, wo = self._roles(inputs, outputs, policy)
        input_ids = [self.tensor_id(t) for t in inputs]
        output_ids = []
        for index, tensor in enumerate(outputs):
            base = self._descriptor_tensor(tensor)
            # Repeated/aliased writes are distinct graph values sharing borrowed
            # storage. Planner input/output IDs therefore remain SSA as in Session.
            if index not in wo and (id(base) in self.producers or any(storage_key(t) == storage_key(tensor) for t in inputs)):
                self._record_name(base, len(self.tensors))
                self.ids[id(base)] = len(self.tensors)
                self.tensors.append(base)
            self.ids[id(tensor)] = self.ids[id(base)]
            output_ids.append(self.ids[id(tensor)])
        node = SimpleNamespace(tasks=tasks, op_type=op_type, io_tensors=[inputs, outputs],
                               extra_params=extra_params, input_producers={}, order_deps=[],
                               input_ids=input_ids, output_ids=output_ids, io_policy=policy)
        deps = {}
        reads = [(index, tensor) for index, tensor in enumerate(inputs) if index not in wi]
        writes = [(index, tensor) for index, tensor in enumerate(outputs)]
        writes += [(-index - 1, inputs[index]) for index in wi]
        for index, tensor in enumerate(inputs):
            writers = self._overlapping_writers(tensor)
            if writers:
                # A single semantic producer can use tile footprints. Partial
                # writes spanning several producers need complete prior writes.
                node.input_producers[index] = writers[-1]
                for writer, _ in writers[:-1]:
                    deps[id(writer)] = writer
            self.read.add(id(tensor))
        for _, tensor in writes:
            for writer, _ in self._overlapping_writers(tensor):
                deps[id(writer)] = writer
            for reader, index in self._readers.get(storage_key(tensor), ()):
                if self._overlaps(tensor, reader.io_tensors[0][index]):
                    deps[id(reader)] = reader
        node.order_deps = list(deps.values())
        # Keep disjoint accesses. Prune only writes/readers fully covered by a
        # new contiguous write; their ordering is carried transitively by node.
        def covers(tensor, other):
            return (storage_key(tensor) == storage_key(other) and
                    tensor.is_contiguous() and other.is_contiguous() and
                    storage_offset(tensor) * tensor.element_size() <= storage_offset(other) * other.element_size() and
                    (storage_offset(tensor) + tensor.numel()) * tensor.element_size() >=
                    (storage_offset(other) + other.numel()) * other.element_size())
        for index, tensor in writes:
            store = storage_key(tensor)
            self._readers[store] = [(n, j) for n, j in self._readers.get(store, ())
                                    if not covers(tensor, n.io_tensors[0][j])]
            self._writers[store] = [w for w in self._writers.get(store, ())
                                    if not covers(tensor, self._write_tensor(w))]
            self._writers[store].append((node, index))
        for index, tensor in reads:
            # A partial alias write carries ordering only for its own bytes.
            # Retain a wider read so future disjoint writes still wait for it.
            if not any(covers(t, tensor) for _, t in writes):
                self._readers.setdefault(storage_key(tensor), []).append((node, index))
        for index, tensor in enumerate(outputs):
            if index not in wo:
                self.producers[id(self._descriptor_tensor(tensor))] = node, index
        work_ids = {input_ids[i] for i in wi} | {output_ids[i] for i in wo}
        self._workspace_ids.update(work_ids)
        borrowed = {input_ids[i] for i in getattr(policy, "borrowed_workspace_inputs", ())}
        borrowed.update(output_ids[i] for i in getattr(policy, "borrowed_workspace_outputs", ()))
        self._borrowed_ids.update(borrowed)
        self.capture._borrowed_stores.update(storage_key(self.tensors[tid]) for tid in borrowed)
        self._output_ids.update(output_ids[i] for i in range(len(outputs)) if i not in wo)
        logical_inputs = [t for i, t in enumerate(inputs) if i not in wi]
        logical_outputs = [t for i, t in enumerate(outputs) if i not in wo]
        released = self.capture.record(logical_inputs, logical_outputs)
        for tid in work_ids - self._borrowed_ids:
            store = self.capture.release(self.tensors[tid])
            if store is not None:
                released.append(store)
        for store in released:
            for key in self._views_by_storage.get(store, ()):
                # Releasing storage changes only the address. Do not bless
                # unrelated shape/stride mutations by taking a new snapshot.
                self.snapshots[key] = (*self.snapshots[key][:-1], None)
        self._nodes.append(node)
        return node

    def retain_output(self, tensor):
        key = id(self._descriptor_tensor(tensor))
        if key not in self.ids or self.ids[key] not in self._output_ids:
            raise ValueError("retain_output requires a captured output descriptor")
        return self.capture.retain_output(tensor)

    def validate_unchanged(self):
        if self.capture._failed:
            raise RuntimeError("capture storage release failed; rebuild the builder")
        self._validate_views(self._views)
        self._validate_tensors(self._views)

    def _validate_views(self, views):
        for key, tensor in views.items():
            if ((storage_key(tensor), storage_offset(tensor)) != self._storage_snapshots[key] or
                    self._metadata(tensor) != self.snapshots[key]):
                raise RuntimeError("tensor metadata/storage changed; rebuild the planned graph")
            if self.is_released(tensor) and tensor.untyped_storage().nbytes() != 0:
                raise RuntimeError("released tensor storage changed; rebuild the planned graph")

    def retained_bindings(self):
        result = {}
        if any(type(tid) is not int or not 0 <= tid < len(self.tensors) for tid in self._output_ids):
            raise ValueError("captured output descriptor index out of range")
        for base in self.capture._retained_outputs.values():
            descriptors = [tid for tid in self._output_ids
                           if storage_key(self.tensors[tid]) == storage_key(base)]
            if not descriptors or self.is_released(base) or not base.data_ptr():
                raise RuntimeError("retained output requires a valid descriptor and live captured storage")
            for tid in descriptors:
                result[tid] = int(self.tensors[tid].data_ptr())
        if self.capture.tensor_dump_enabled:
            for tid in self._output_ids:
                tensor = self.tensors[tid]
                if not isinstance(tensor, TensorRef) and tensor.data_ptr():
                    result[tid] = int(tensor.data_ptr())
        return result

    def export(self):
        from triton_dist.mega_triton_kernel.core.op_graph import (
            LayoutTag, MemoryPool, OpAttributes, OpGraph, OpNode, Tensor, TensorDesc, _coerce_attr_value,
        )
        self.validate_unchanged()
        self.retained_bindings()
        node_ids = {id(n): i for i, n in enumerate(self._nodes)}
        consumed = {tid for n in self._nodes for tid in getattr(n, "fusion_consumed_ids", n.input_ids)}
        tensors = []
        for i, tensor in enumerate(self.tensors):
            ref = isinstance(tensor, TensorRef)
            discardable = (not self.capture.tensor_dump_enabled and i in self._output_ids and i in consumed and
                           storage_key(tensor) not in self.capture._borrowed_stores)
            managed = (ref or self.is_released(tensor) or discardable or
                       (i in self._workspace_ids and i not in self._borrowed_ids))
            layout = tensor.layout if ref else LayoutTag.RowMajor
            if (not ref and list(tensor.stride()) != TensorDesc.default_stride(tensor.shape) and
                    list(tensor.stride()) == TensorDesc.default_stride(tensor.shape, LayoutTag.ColMajor)):
                layout = LayoutTag.ColMajor
            name = self._tensor_names[i]
            tensors.append(Tensor(i, name, TensorDesc(
                shape=list(tensor.shape), stride=list(tensor.stride()), dtype=_dtype(tensor.dtype), layout=layout,
                pool_hint=MemoryPool(tensor.pool_hint) if ref else MemoryPool.Recyclable if managed else MemoryPool.External,
                external_addr=0 if managed else int(tensor.data_ptr()))))
        ops = []
        for i, node in enumerate(self._nodes):
            wi, wo = self._roles(*node.io_tensors, node.io_policy)
            inputs = [tid for index, tid in enumerate(node.input_ids) if index not in wi]
            outputs = [tid for index, tid in enumerate(node.output_ids) if index not in wo]
            workspaces = [node.input_ids[j] for j in sorted(wi)] + [node.output_ids[j] for j in sorted(wo)]
            deps = {node_ids[id(n)] for n, _ in node.input_producers.values()}
            deps.update(node_ids[id(n)] for n in node.order_deps)
            attrs = {}
            if not node.extra_params.get("opgraph_omit_attrs", True):
                for key, value in node.extra_params.items():
                    encoded = _coerce_attr_value(value)
                    if not key.startswith("opgraph_") and encoded is not None:
                        attrs[key] = encoded
            original_io = node.input_ids + node.output_ids
            input_shapes = node.extra_params.get("opgraph_input_shapes", ())
            input_shapes = [list(input_shapes[j]) for j in range(len(node.input_ids)) if j not in wi] if input_shapes else []
            if original_io != inputs + outputs + workspaces:
                attrs["td_io_order"] = _coerce_attr_value(original_io)
            ops.append(OpNode(id=i, name=node.extra_params.get("opgraph_op_name", node.op_type),
                              type=node.op_type, inputs=inputs, outputs=outputs, workspaces=workspaces,
                              depend_ops_id=sorted(deps), attrs=OpAttributes(attrs),
                              coarse=getattr(node, "static_fusion", None) is not None,
                              input_shapes=input_shapes))
        for op in ops:
            for pred in op.depend_ops_id:
                ops[pred].depended_ops_id.append(op.id)
        initial = {i: t.init_data for i, t in enumerate(self.tensors)
                   if isinstance(t, TensorRef) and t.init_data is not None}
        return OpGraph(tensors=tensors, ops=ops, tensor_init_data=initial)


def _validate_graph(graph, tiles):
    """Validate descriptors and topology before the source planning policy."""
    if len(graph.ops) >= 65535:
        raise ValueError("planned graph exceeds the runtime op limit")
    sizes, managed = [], []
    for i, t in enumerate(graph.tensors):
        d = t.desc
        if t.id != i or int(d.pool_hint) not in range(5):
            raise ValueError("planned graph requires dense tensor IDs and a valid memory pool")
        sizes.append(_validate_desc(d))
        managed.append(int(d.pool_hint) == 1)
    producers = {}
    for i, op in enumerate(graph.ops):
        if op.id != i:
            raise ValueError("planned graph requires dense op IDs")
        fused = (op.type.startswith("td_static_fusion_") and op.coarse
                 and op.attrs.items.get("td_static_fusion") == (0, 1))
        if set(op.inputs) & set(op.outputs) and not fused:
            raise ValueError("planned graph rejects in-place writes")
        for tid in (*op.inputs, *op.outputs, *op.workspaces):
            if not 0 <= tid < len(sizes):
                raise ValueError("invalid tensor ID")
        for tid in op.outputs:
            if tid in producers:
                raise ValueError("multiple tensor producers")
            producers[tid] = i
    op_tiles = [[] for _ in graph.ops]
    for i, node in enumerate(tiles.nodes):
        if node.id != i:
            raise ValueError("invalid tile ID")
        if node.op_id == 65535:
            if node.tile_id not in (0, 1) or node.output_index != 0:
                raise ValueError("invalid virtual node mode")
            continue
        if not 0 <= node.op_id < len(graph.ops):
            raise ValueError("invalid tile op ID")
        if node.tile_id != len(op_tiles[node.op_id]) or node.tile_id >= 65535:
            raise ValueError("invalid tile sequence or runtime tile count overflow")
        op_tiles[node.op_id].append(i)
    if any(not ts for ts in op_tiles):
        raise ValueError("every op needs tiles")
    successors = [set() for _ in tiles.nodes]
    indegrees = [0] * len(tiles.nodes)
    for edge in tiles.edges:
        if not (0 <= edge.src < len(tiles.nodes) and 0 <= edge.dst < len(tiles.nodes)):
            raise ValueError("invalid tile edge")
        if edge.dst not in successors[edge.src]:
            successors[edge.src].add(edge.dst)
            indegrees[edge.dst] += 1
    ready = [i for i, degree in enumerate(indegrees) if not degree]
    visited = 0
    while ready:
        node = ready.pop()
        visited += 1
        for dst in successors[node]:
            indegrees[dst] -= 1
            if not indegrees[dst]:
                ready.append(dst)
    if visited != len(tiles.nodes):
        raise ValueError("cyclic TileGraph")
    predecessors = [set() for _ in tiles.nodes]
    for src, posts in enumerate(successors):
        for dst in posts:
            predecessors[dst].add(src)
    for node in tiles.nodes:
        if node.op_id != 65535:
            continue
        if not predecessors[node.id] or not successors[node.id]:
            raise ValueError("virtual node requires predecessors and successors")
        if any(tiles.nodes[i].op_id == 65535 for i in predecessors[node.id] | successors[node.id]):
            raise ValueError("nested virtual nodes are not supported by the star reducer")
        if node.tile_id == 1 and any(len(predecessors[i]) != 1 for i in successors[node.id]):
            raise ValueError("single-producer virtual node cannot bypass another dependency")
    return sizes, managed, producers, op_tiles


def _coarse_bindings(graph, tiles, producers, op_tiles):
    # Same order as source buildOpEdges: final op order, then input order.
    # Source buildTileGraphEdges records a pair only when its direct edges
    # cover the entire producer x consumer tile product (including fallback).
    counts = Counter((tiles.nodes[e.src].op_id, tiles.nodes[e.dst].op_id)
                     for e in {(edge.src, edge.dst): edge for edge in tiles.edges}.values())
    result, seen = [], set()
    for op in graph.ops:
        for tid in op.inputs:
            src = producers.get(tid)
            pair = (src, op.id)
            if src is None or src == op.id or pair in seen:
                continue
            seen.add(pair)
            if counts[pair] == len(op_tiles[src]) * len(op_tiles[op.id]):
                result.append(pair)
    return result


def _fully_ordered_ops(tiles, op_tiles, workspace_owners):
    """Return (owner, target) pairs ordered across all of their tiles."""
    if not workspace_owners:
        return set()
    successors = [set() for _ in tiles.nodes]
    for edge in tiles.edges:
        successors[edge.src].add(edge.dst)
    indegrees = [0] * len(tiles.nodes)
    for posts in successors:
        for dst in posts:
            indegrees[dst] += 1
    ready = deque(i for i, degree in enumerate(indegrees) if degree == 0)
    order = []
    while ready:
        node = ready.popleft()
        order.append(node)
        for dst in successors[node]:
            indegrees[dst] -= 1
            if indegrees[dst] == 0:
                ready.append(dst)
    if len(order) != len(tiles.nodes):
        raise ValueError("cyclic TileGraph")

    # Only workspace-owner source tiles need identities. Forward propagation
    # records which of those source tiles precede each node; unrelated tiles
    # never widen these bitsets or produce op-pair records.
    source_indices, owner_masks = {}, {}
    for owner in workspace_owners:
        first = len(source_indices)
        for tile in op_tiles[owner]:
            source_indices[tile] = len(source_indices)
        owner_masks[owner] = ((1 << len(op_tiles[owner])) - 1) << first
    ancestors = [0] * len(tiles.nodes)
    for src in order:
        mask = ancestors[src]
        index = source_indices.get(src)
        if index is not None:
            mask |= 1 << index
        if mask:
            for dst in successors[src]:
                ancestors[dst] |= mask

    result = set()
    for dst, target_tiles in enumerate(op_tiles):
        # Every target tile must have every tile of an owner as an ancestor.
        common = ancestors[target_tiles[0]]
        for tile in target_tiles[1:]:
            common &= ancestors[tile]
            if not common:
                break
        if not common:
            continue
        for src, sources in owner_masks.items():
            if src == dst:
                continue
            if common & sources == sources:
                result.add((src, dst))
    return result


@dataclass(eq=False)
class _CoarseNode:
    op_id: int
    producer: bool = True
    pres: list = field(default_factory=list)
    posts: list = field(default_factory=list)
    produce: set = field(default_factory=set)
    consume: set = field(default_factory=set)


@dataclass(eq=False)
class _MemoryBlock:
    size: int
    active: int
    members: list
    offset: object = None


def _walk(start, direction):
    queue, seen = deque([start]), set()
    while queue:
        node = queue.popleft()
        if node in seen:
            continue
        seen.add(node)
        queue.extend(getattr(node, direction))
        yield node


def _role_neighbors(node, *, producer, recurse):
    # getPreProducerCoarseNodes / getPostConsumerCoarseNodes.
    direction = "pres" if producer else "posts"
    queue, seen, result = deque(getattr(node, direction)), set(), set()
    while queue:
        other = queue.popleft()
        if other in seen:
            continue
        seen.add(other)
        if other.producer == producer:
            result.add(other)
            if recurse:
                queue.extend(getattr(other, direction))
        else:
            queue.extend(getattr(other, direction))
    return result


def _coarse_tree(graph, bindings, producers):
    # filterCoarseBind: one role per op, retain the first disjoint pair.
    occupied, filtered = set(), []
    for src, dst in bindings:
        if src not in occupied and dst not in occupied:
            filtered.append((src, dst))
            occupied.update((src, dst))
    root, nodes = _CoarseNode(-1), {}
    complete = set(bindings)

    def link(a, b):
        if b not in a.posts:
            a.posts.append(b)
            b.pres.append(a)

    for src, dst in filtered:
        if src not in nodes:
            nodes[src] = _CoarseNode(src)
            link(root, nodes[src])
        if dst not in nodes:
            nodes[dst] = _CoarseNode(dst, producer=False)
        link(nodes[src], nodes[dst])
    for index, same_role in ((0, False), (1, True)):
        visited = set()
        for pair in filtered:
            op_id = pair[index]
            if op_id in visited:
                continue
            visited.add(op_id)
            current = nodes[op_id]
            queue = deque(
                (producers.get(tid), op_id)
                for tid in graph.ops[op_id].inputs
            )
            seen = set()
            while queue:
                pred, consumer = queue.popleft()
                if pred is None or (pred, consumer) not in complete or pred in seen:
                    continue
                seen.add(pred)
                if pred not in nodes:
                    queue.extend(
                        (producers.get(tid), pred)
                        for tid in graph.ops[pred].inputs
                    )
                elif not same_role or nodes[pred].producer == current.producer:
                    link(nodes[pred], current)
    return root, filtered


def _record_coarse_nodes(graph, root, producers, managed, complete_bindings, workspaces, fully_ordered):
    consumers = {}
    refs = Counter(t for op in graph.ops for t in op.inputs)
    for op in graph.ops:
        for tid in op.inputs:
            consumers.setdefault(tid, set()).add(op.id)
    for node in _walk(root, "posts"):
        if node.op_id == -1:
            continue
        queue, completed = deque([node.op_id]), set()
        remaining = refs.copy()
        while queue:
            op_id = queue.popleft()
            if op_id in completed:
                continue
            completed.add(op_id)
            op = graph.ops[op_id]
            if node.producer:
                queue.extend(
                    producers[t]
                    for t in op.inputs
                    if t in producers and (producers[t], op_id) in complete_bindings
                )
                for tid in op.inputs:
                    if managed[tid]:
                        remaining[tid] -= 1
                        if remaining[tid] == 0:
                            node.produce.add(tid)
                node.produce.update(t for t in op.outputs if managed[t] and t not in consumers)
            else:
                for tid in op.outputs:
                    queue.extend(
                        consumer
                        for consumer in consumers.get(tid, ())
                        if (op_id, consumer) in complete_bindings
                    )
                    if managed[tid]:
                        node.consume.add(tid)
                node.consume.update(t for t in op.inputs if managed[t] and t not in producers)
        if node.producer:
            for owner, tensors in workspaces.items():
                if owner == node.op_id or (owner, node.op_id) in fully_ordered:
                    node.produce.update(tensors)
    # Source removes duplicate sets using the original records, then commits
    # all records together. Mutating them during traversal changes the policy.
    records = {}
    for node in _walk(root, "posts"):
        if node.op_id == -1:
            continue
        values = set(node.produce if node.producer else node.consume)
        for other in _role_neighbors(node, producer=node.producer, recurse=False):
            values.difference_update(other.produce if node.producer else other.consume)
        records[node] = values
    for node, values in records.items():
        if node.producer:
            node.produce = values
        else:
            node.consume = values


def _greedy_match(node, predecessors, blocks, producers, workspace_owners, fully_ordered):
    # Source priority is descending (current block size, tensor ID), with
    # heaps captured before matching. Do not re-sort after a merge.
    consume = sorted(((blocks[t].size, t) for t in node.consume if t in blocks), reverse=True)
    produce = {}
    for pred in predecessors:
        for tid in pred.produce:
            if tid in blocks:
                produce[blocks[tid].size, tid] = pred
    for (consumer_size, consumer), producer_key in zip(consume, sorted(produce, reverse=True)):
        producer_size, producer = producer_key
        cb, pb = blocks[consumer], blocks[producer]
        predecessor = produce[producer_key]
        if cb is pb:
            predecessor.produce.discard(producer)
            continue
        if pb.active != producer or len(cb.members) != 1:
            continue
        # Coarse matching can reach a workspace through an earlier consumer.
        # Its storage is available only after all its owners have retired.
        writer = producers.get(consumer)
        if any((owner, writer) not in fully_ordered
               for tid in pb.members for owner in workspace_owners.get(tid, ())):
            continue
        if consumer_size > producer_size:
            cb.members.extend(pb.members)
            merged = cb
        else:
            pb.members.extend(cb.members)
            merged = pb
        for tid in merged.members:
            blocks[tid] = merged
        merged.active = consumer
        predecessor.produce.discard(producer)


def _reuse_ordered_workspaces(graph, blocks, fully_ordered):
    """Seed scratch chains only across complete owner-to-owner tile order."""
    owners = {}
    logical = {tid for op in graph.ops for tid in (*op.inputs, *op.outputs)}
    for op in graph.ops:
        for tid in op.workspaces:
            owners.setdefault(tid, set()).add(op.id)
    chains = []
    for tid, users in sorted(owners.items()):
        # Shared or semantically exposed storage has a wider lifetime than a
        # single task's private scratch; leave it to the ordinary planner.
        if tid not in blocks or tid in logical or len(users) != 1:
            continue
        owner = next(iter(users))
        current = blocks[tid]
        available = [(block, last) for block, last in chains
                     if (last, owner) in fully_ordered]
        if not available:
            chains.append((current, owner))
            continue
        fitting = [(block, last) for block, last in available if block.size >= current.size]
        previous, last = (min(fitting, key=lambda pair: pair[0].size) if fitting
                          else max(available, key=lambda pair: pair[0].size))
        chains.remove((previous, last))
        previous.size = max(previous.size, current.size)
        previous.members.append(tid)
        # Coarse matching must not release this chain at an earlier owner's
        # retirement. Only its final scratch occupant is considered active.
        previous.active = tid
        blocks[tid] = previous
        chains.append((previous, owner))


def plan_memory(graph, tiles, *, reuse=True, coarse_bindings=None, tensor_dump_enabled=False,
                reuse_shmem=True):
    """Plan five pools using the source coarse-tree/refcount/greedyMatch policy.

    ``pools`` and ``tensors`` are the full source-equivalent plan. The legacy
    ``pool_bytes``/``baseline_bytes``/``blocks`` fields describe Recyclable GM;
    ``offsets`` retains -1 for External for existing prepared-session callers.
    Offsets in ``tensors`` are pool-relative (External uses the source's 0).
    SHMEM stages start after SHMEM_PREFIX_BYTES in the borrowed heap.
    Source collectives require reuse_shmem=False: local tile completion does
    not establish that every remote rank has stopped reading a stage.
    Private scratch chains require complete owner-to-owner tile ordering and
    remain pinned through their final owner before ordinary coarse matching.
    """
    from triton_dist.mega_triton_kernel.core.op_graph import MemoryPool
    sizes, managed, producers, op_tiles = _validate_graph(graph, tiles)
    bindings = coarse_bindings if coarse_bindings is not None else getattr(tiles, "coarse_bindings", None)
    if bindings is None:
        # Compatibility for legacy unoptimized TileGraph callers. A reduced
        # graph must carry the construction result, never infer it from stars.
        if any(n.op_id == 65535 for n in tiles.nodes):
            raise ValueError("optimized TileGraph requires explicit coarse bindings")
        bindings = _coarse_bindings(graph, tiles, producers, op_tiles)
    else:
        bindings = [tuple(pair) for pair in bindings]
        for pair in bindings:
            if (len(pair) != 2 or any(type(i) is not int or not 0 <= i < len(graph.ops) for i in pair)
                    or pair[0] == pair[1] or
                    not any(producers.get(t) == pair[0] for t in graph.ops[pair[1]].inputs)):
                raise ValueError("invalid coarse binding; expected real producer/consumer op IDs")
    root, filtered = _coarse_tree(graph, bindings, producers)
    workspaces = {
        op.id: tuple(t for t in op.workspaces if managed[t])
        for op in graph.ops if any(managed[t] for t in op.workspaces)
    }
    workspace_owners = {}
    for owner, tensors in workspaces.items():
        for tid in tensors:
            workspace_owners.setdefault(tid, set()).add(owner)
    fully_ordered = _fully_ordered_ops(tiles, op_tiles, workspaces)
    _record_coarse_nodes(graph, root, producers, managed, set(filtered), workspaces, fully_ordered)
    def _seed():
        return {i: _MemoryBlock(size, i, [i]) for i, size in enumerate(sizes) if managed[i]}
    blocks = _seed()
    # Scratch is live for the entire owner task. Matching it as an ordinary
    # coarse consumer can alias it with an input still read by that same task.
    _reuse_ordered_workspaces(graph, blocks, fully_ordered)
    for node in _walk(root, "posts"):
        if not node.producer:
            _greedy_match(node, _role_neighbors(node, producer=True, recurse=True),
                          blocks, producers, workspace_owners, fully_ordered)
    enabled = bool(reuse) and not tensor_dump_enabled and os.environ.get("MK_DISABLE_MEMORY_REUSE") != "1"
    if not enabled:
        blocks = _seed()
    align = lambda n: (n + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
    baseline = sum(align(size) for i, size in enumerate(sizes) if managed[i])
    offsets, report_blocks, addresses = [-1] * len(sizes), [], []
    pools = {pool.name: 0 for pool in MemoryPool if pool != MemoryPool.External}

    # Source assigns offsets in tensor ID order, after all block merges.
    for tid in range(len(sizes)):
        pool = MemoryPool(graph.tensors[tid].desc.pool_hint)
        offset = 0
        if pool == MemoryPool.Recyclable:
            block = blocks[tid]
            if block.offset is None:
                block.offset = pools[pool.name]
                capacity = align(block.size)
                report_blocks.append(dict(offset=block.offset, capacity=capacity, members=list(block.members)))
                pools[pool.name] += capacity
            offset = block.offset
        elif pool == MemoryPool.ShmemRecyclable:
            # Native collectives serialize stage reuse through sync flags.
            # Source kernels instead need disjoint regions for remote reads.
            if reuse_shmem:
                pools[pool.name] = max(pools[pool.name], align(sizes[tid]))
            else:
                offset = pools[pool.name]
                pools[pool.name] += align(sizes[tid])
        elif pool != MemoryPool.External:
            offset = pools[pool.name]
            pools[pool.name] += align(sizes[tid])
        if pool != MemoryPool.External:
            offsets[tid] = offset
        addresses.append(dict(id=tid, pool=int(pool), offset=offset, bytes=sizes[tid]))
    if pools["ShmemPersistent"] > SHMEM_PREFIX_BYTES:
        raise ValueError("ShmemPersistent sync demand exceeds kShmemPersistentReserve; "
                         "increase the reserve or reduce allreduce count")
    if pools["ShmemPersistent"] or pools["ShmemRecyclable"]:
        pools["ShmemPersistent"] = SHMEM_PREFIX_BYTES
    if any(size > MAX_BYTES for size in pools.values()):
        raise ValueError("planned pool byte size overflows int64")
    total = pools["Recyclable"]
    return dict(version=3, algorithm="blade_coarse_tree", reuse=enabled, shmem_stage_reuse=bool(reuse_shmem),
                tensor_dump_enabled=bool(tensor_dump_enabled),
                baseline_bytes=baseline, pool_bytes=total, saved_bytes=baseline - total,
                pools=pools, tensors=addresses,
                offsets=offsets, blocks=report_blocks, coarse_bindings=bindings,
                filtered_coarse_bindings=filtered)


def verify_shmem_stage_ordering(graph, tiles, report, *, world_size=1, collective_ops=()):
    """Verify overlapping Pool 3 stages and multi-rank collectives are fully ordered."""
    tensors = report.get("tensors") or ()
    stage_spans = {}
    for op in graph.ops:
        spans = []
        seen = set()
        for tid in (*op.inputs, *op.outputs, *op.workspaces):
            if not 0 <= tid < len(tensors):
                continue
            entry = tensors[tid]
            if int(entry["pool"]) == 3 and int(entry["bytes"]) > 0:
                span = (int(entry["offset"]), int(entry["offset"]) + int(entry["bytes"]))
                if span not in seen:
                    seen.add(span)
                    spans.append(span)
        if spans:
            stage_spans[op.id] = tuple(spans)
    collective_set = {int(op_id) for op_id in collective_ops if 0 <= int(op_id) < len(graph.ops)}
    checked = set(stage_spans) | (collective_set if world_size > 1 else set())
    if len(checked) < 2:
        return
    op_tiles = [[] for _ in graph.ops]
    for node in tiles.nodes:
        if node.op_id != 65535 and 0 <= node.op_id < len(graph.ops):
            op_tiles[node.op_id].append(node.id)
    fully_ordered = _fully_ordered_ops(tiles, op_tiles, checked)
    ordered_ops = sorted(checked)
    for i, u in enumerate(ordered_ops):
        u_spans = stage_spans.get(u, ())
        for v in ordered_ops[i + 1:]:
            v_spans = stage_spans.get(v, ())
            overlaps = any(max(us, vs) < min(ue, ve) for us, ue in u_spans for vs, ve in v_spans)
            if overlaps and (u, v) not in fully_ordered and (v, u) not in fully_ordered:
                raise RuntimeError(
                    f"overlapping ShmemRecyclable stages between op {u} ({graph.ops[u].type}) "
                    f"and op {v} ({graph.ops[v].type}) are not fully ordered in TileGraph"
                )
            if (world_size > 1 and u in collective_set and v in collective_set
                    and (u, v) not in fully_ordered and (v, u) not in fully_ordered):
                raise RuntimeError(
                    f"multi-rank collectives op {u} ({graph.ops[u].type}) and op {v} "
                    f"({graph.ops[v].type}) are not fully ordered in TileGraph"
                )


def planning_graph_bytes(graph):
    """Plan identity excludes External addresses, but keeps all construction data."""
    import copy
    from triton_dist.mega_triton_kernel.core.op_graph import serialize_opgraph
    graph = copy.deepcopy(graph)
    for tensor in graph.tensors:
        tensor.desc.external_addr = 0
    return serialize_opgraph(graph)


class ExternalRebind:
    """Stage same-spec replacements, including every captured alias, before IO upload."""

    def __init__(self, graph, replacements, device_id):
        graph.validate_unchanged()
        exported = graph.export()
        anchors = {}
        for tid, new in replacements.items():
            if exported.tensors[tid].desc.pool_hint != 2 or isinstance(new, TensorRef):
                raise ValueError("rebind_external requires External tensors")
            old = graph.tensors[tid]
            if metadata(old)[:-1] != metadata(new)[:-1]:
                raise ValueError("External shape/dtype/stride/device changed; select or build another graph")
            if new.device.type != "npu" or new.device.index != device_id:
                raise ValueError("External replacement must belong to the prepared NPU")
            store = storage_key(old)
            previous = anchors.get(store)
            if previous is not None:
                before, after = previous
                if (storage_key(after) != storage_key(new) or
                        new.data_ptr() - after.data_ptr() != old.data_ptr() - before.data_ptr()):
                    raise ValueError("External aliases must retain their relative byte offsets")
            else:
                anchors[store] = old, new

        self.mapping = {}
        views = dict(graph._views)
        for tensor in (*graph.tensors, *graph.capture._retained_outputs.values(),
                       *graph.capture._releasable_outputs.values()):
            views[id(tensor)] = tensor
        for key, old in views.items():
            pair = anchors.get(storage_key(old))
            if pair is None:
                self.mapping[key] = old
                continue
            before, after = pair
            offset = (storage_offset(after) * after.element_size() +
                      storage_offset(old) * old.element_size() - storage_offset(before) * before.element_size())
            # Validate the whole captured view range without growing caller storage.
            span = (1 + sum((n - 1) * s for n, s in zip(old.shape, old.stride()))) if old.numel() else 0
            if (offset < 0 or offset % old.element_size() or
                    offset + span * old.element_size() > after.untyped_storage().nbytes()):
                raise ValueError("External replacement storage does not cover all captured aliases")
            if old is before:
                new = after
            elif old.dtype == after.dtype:
                new = after.as_strided(old.shape, old.stride(), offset // old.element_size())
            else:
                import torch
                new = torch.empty(0, dtype=old.dtype, device=after.device).set_(
                    after.untyped_storage(), offset // old.element_size(), old.shape, old.stride())
            self.mapping[key] = new

        def mapped(tensor):
            return self.mapping[id(tensor)]

        self.tensors = [mapped(t) for t in graph.tensors]
        # New storage may not merge formerly independent alias groups. That
        # would require new hazard edges and a different graph/plan.
        live = [i for i, t in enumerate(exported.tensors) if t.desc.pool_hint == 2]
        stores = {}
        for i in live:
            old_store, new_store = storage_key(graph.tensors[i]), storage_key(self.tensors[i])
            if new_store in stores and stores[new_store] != old_store:
                raise ValueError("External rebinding cannot introduce new storage aliases")
            stores[new_store] = old_store
        ranges = sorted((self.tensors[i].data_ptr(),
                         self.tensors[i].data_ptr() + self.tensors[i].numel() * self.tensors[i].element_size(),
                         storage_key(graph.tensors[i])) for i in live if self.tensors[i].numel())
        end, store = 0, None
        for begin, stop, current in ranges:
            if begin < end and current != store:
                raise ValueError("External rebinding cannot introduce new overlapping ranges")
            if stop > end:
                end, store = stop, current
        self.addresses = {i: int(self.tensors[i].data_ptr()) for i in live
                          if self.tensors[i].data_ptr() != graph.tensors[i].data_ptr()}
        self.owners = tuple(self.tensors)
        self.node_io = [[[mapped(t) for t in group] for group in n.io_tensors] for n in graph._nodes]
        ids = lambda values: {id(self.mapping[k]) for k in values}
        store_map = {storage_key(old): storage_key(mapped(old)) for old in views.values()}
        self.attributes = dict(
            tensors=self.tensors, ids={id(self.mapping[k]): v for k, v in graph.ids.items()},
            producers={id(self.mapping[k]): v for k, v in graph.producers.items()},
            read=ids(graph.read), _views={id(t): t for t in self.mapping.values()},
            snapshots={id(t): metadata(t, released=graph.is_released(old))
                       for key, old in views.items() for t in [self.mapping[key]]},
            _storage_snapshots={id(t): (storage_key(t), storage_offset(t)) for t in self.mapping.values()},
            _writers={store_map.get(k, k): v for k, v in graph._writers.items()},
            _readers={store_map.get(k, k): v for k, v in graph._readers.items()}, _rebound=True)
        storage_views = {}
        for tensor in self.attributes["_views"].values():
            store = storage_key(tensor)
            storage_views[store] = (*storage_views.get(store, ()), id(tensor))
        self.attributes["_views_by_storage"] = storage_views
        import copy
        capture = copy.copy(graph.capture)
        for field in ("_retained_outputs", "_releasable_outputs"):
            setattr(capture, field, {id(mapped(t)): mapped(t) for t in getattr(capture, field).values()})
        capture._releasable_stores = {storage_key(t): key for key, t in capture._releasable_outputs.items()}
        for field in ("_borrowed_stores", "_view_output_stores"):
            setattr(capture, field, {store_map.get(k, k) for k in getattr(capture, field)})
        self.attributes["capture"] = capture

    def commit(self, graph):
        graph.__dict__.update(self.attributes)
        for node, io in zip(graph._nodes, self.node_io):
            node.io_tensors = io


def signature(graph_bytes, tile_bytes, packed_args, *, coarse_bindings=None):
    digest = hashlib.sha256()
    for value in (graph_bytes, tile_bytes, *packed_args):
        digest.update(len(value).to_bytes(8, "little"))
        digest.update(value)
    if coarse_bindings is not None:
        digest.update(b"coarse_bindings")
        digest.update(len(coarse_bindings).to_bytes(8, "little"))
        for src, dst in coarse_bindings:
            digest.update(int(src).to_bytes(4, "little"))
            digest.update(int(dst).to_bytes(4, "little"))
    return digest.hexdigest()


def _native_buffer_manager(*args, **kwargs):
    # Lazy import keeps planning and all fixed-reference tests independent of NPU dependencies.
    from .driver import MegaKernelUtils
    return MegaKernelUtils().buffer_cls(*args, **kwargs)


class PreparedMemory:
    """Pin native GM storage, borrowed tensors and the optional symmetric heap."""
    def __init__(self, logical_graph, report, fingerprint, device_id, *, shmem_heap=None):
        from triton_dist.mega_triton_kernel.core.op_graph import serialize_opgraph
        self.fingerprint, self.device_id = fingerprint, device_id
        self.owners = tuple(logical_graph.tensors)
        for tensor in self.owners:
            if tensor.device.type != "npu" or tensor.device.index != device_id:
                raise ValueError("prepare requires tensors on the selected NPU")
        # These existing compute kernels cast their IO pointers to BF16. The
        # allocator supports all storage types, but cannot widen a kernel ABI.
        # Standalone descriptors/auxiliary buffers are not subject to this rule.
        for node in logical_graph._nodes:
            policy = getattr(node, "io_policy", None)
            if not getattr(policy, "requires_bf16_io", False):
                continue
            for group in node.io_tensors:
                for tensor in group:
                    if (_dtype(tensor.dtype) != 1 or not tensor.is_contiguous() or
                            not tensor.shape or not tensor.numel()):
                        raise ValueError(f"{node.op_type} execution requires nonempty contiguous BF16 IO; "
                                         "use plan_only=True for other descriptors")
        borrowed = {} if shmem_heap is None else shmem_heap.binding(report, device_id)
        self.native = _native_buffer_manager(serialize_opgraph(logical_graph.export()), report,
                                             device_id, owners=self.owners, **borrowed)
        try:
            for tid, expected in logical_graph.retained_bindings().items():
                if self.native.device_ptr(tid) != expected:
                    raise RuntimeError("retained output address changed during memory binding")
        except Exception:
            self.close()
            raise

    def close(self):
        # The native session independently pins this manager and its borrowed
        # owners. A quarantined session rejects close and retains the full chain.
        if self.native is not None:
            self.native.close()
            self.native = None
        self.owners = ()
