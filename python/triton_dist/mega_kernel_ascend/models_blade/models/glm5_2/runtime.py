"""GLM5.2 capture and replay using TD's native planned memory."""
from collections import OrderedDict
from contextlib import contextmanager
import copy
from dataclasses import asdict, dataclass, fields, replace
import inspect
import json
import os
from pathlib import Path

import torch

from ...compile_utils import compile_exported

from .context import RuntimeContext
from .runtime_adapters import RuntimeProviderBuilder, ASCENDC_DEBUG_BACKENDS
from .symmetric_memory import SymmetricMemory

_ASCENDC_DEBUG_BACKENDS = ASCENDC_DEBUG_BACKENDS
from .glm5_2_model import Glm52MegaModel
from .model_args import ForwardBatchInfo, ModelArgsGLM5
from .weight_loader import load_glm5_2_weights, infer_mlp_quantization, shard_weights
from .mtp_weights import prepare_mtp_weights
from ...graph_cache import GraphCache
from ...memory import ALIGNMENT, SHMEM_PREFIX_BYTES, canonical_tensor, storage_offset, storage_key
from .graph_builder import (
    ShapeTensor,
    moe_down_block_n_override,
    moe_gateup_block_n_override,
    moe_n_tiles_max_m,
    moe_n_tiles_partitions,
    validate_moe_down_block_n,
    validate_moe_down_work_domain,
    validate_moe_expert_lanes,
    validate_moe_gateup_block_n,
    validate_moe_gateup_work_domain,
)
from ...tiling.ops.ascendc._moe_partition import moe_partition_edges_enabled
from ...tiling import HardwareProfile, TilingOptions

REFERENCE_COMMIT = "b3d366423633c05d2530e5b39a048c6b9a566ea0"
DEFAULT_MODEL_PATH = os.environ.get("GLM52_MODEL_PATH")



@dataclass(frozen=True)
class RuntimePlan:
    """Execution policy shared by target and MTP graph captures.

    By default each captured graph selects its callback from its registered
    expert groups; an explicit callback fixes the policy for the facade.
    Expert counts, lane counts and producer mappings come from that same graph.
    Static launch-plan fusion remains separate from a fused compute kernel
    inside an expert lane.
    """

    callback: str | None = None
    static_fusion: bool = False
    num_experts: int = 0
    skip_steps: int = 0
    moe_experts_per_tile: int = 1
    fusion_groups: tuple = ()
    matmul_max_tiles: int | None = None
    moe_expert_lanes: int | None = None
    moe_down_work_domain: str | None = None
    moe_down_block_n: int | None = None
    moe_gateup_work_domain: str | None = None
    moe_gateup_block_n: int | None = None
    execution_backend: str = "aicpu"

    def __post_init__(self):
        if self.static_fusion and self.fusion_groups:
            raise ValueError("manual fusion_groups require static_fusion=False")
        if self.execution_backend not in ("aicpu", "decentralized"):
            raise ValueError(
                f"execution_backend must be 'aicpu' or 'decentralized', got {self.execution_backend!r}"
            )
        if self.matmul_max_tiles is not None:
            from ...tiling.ops.ascendc._matmul_budget import validate_matmul_tile_budget
            val = validate_matmul_tile_budget(
                self.matmul_max_tiles, name="RuntimePlan.matmul_max_tiles"
            )
            object.__setattr__(self, "matmul_max_tiles", val)
        if self.moe_expert_lanes is not None:
            lanes = validate_moe_expert_lanes(
                self.moe_expert_lanes, name="RuntimePlan.moe_expert_lanes"
            )
            object.__setattr__(self, "moe_expert_lanes", lanes)
        uses_skip_inactive = (
            self.callback is not None
            and Path(self.callback).name == "libskip_inactive_callback.so"
        )
        uses_explicit_non_skip = (
            self.callback is not None and not uses_skip_inactive
        )
        auto_domain = (
            "expert_n_tiles"
            if (self.execution_backend == "decentralized" or uses_explicit_non_skip)
            else "whole_expert"
        )
        domain = validate_moe_down_work_domain(
            auto_domain if self.moe_down_work_domain is None else self.moe_down_work_domain,
            name="RuntimePlan.moe_down_work_domain",
        )
        object.__setattr__(self, "moe_down_work_domain", domain)
        if self.moe_down_block_n is not None:
            if domain != "expert_n_tiles":
                raise ValueError(
                    "RuntimePlan.moe_down_block_n requires moe_down_work_domain='expert_n_tiles'"
                )
            bn = validate_moe_down_block_n(
                self.moe_down_block_n, name="RuntimePlan.moe_down_block_n"
            )
            object.__setattr__(self, "moe_down_block_n", bn)
        gu_domain = validate_moe_gateup_work_domain(
            auto_domain if self.moe_gateup_work_domain is None else self.moe_gateup_work_domain,
            name="RuntimePlan.moe_gateup_work_domain",
        )
        object.__setattr__(self, "moe_gateup_work_domain", gu_domain)
        if self.moe_gateup_block_n is not None:
            if gu_domain != "expert_n_tiles":
                raise ValueError(
                    "RuntimePlan.moe_gateup_block_n requires moe_gateup_work_domain='expert_n_tiles'"
                )
            gu_bn = validate_moe_gateup_block_n(
                self.moe_gateup_block_n, name="RuntimePlan.moe_gateup_block_n"
            )
            object.__setattr__(self, "moe_gateup_block_n", gu_bn)
        if (
            self.callback is not None
            and Path(self.callback).name == "libskip_inactive_callback.so"
            and (domain == "expert_n_tiles" or gu_domain == "expert_n_tiles")
        ):
            raise ValueError("expert_n_tiles work domain is incompatible with libskip_inactive_callback.so")

    def cache_key(self):
        return (
            str(self.callback) if self.callback is not None else None,
            bool(self.static_fusion),
            int(self.num_experts),
            int(self.skip_steps),
            int(self.moe_experts_per_tile),
            tuple(self.fusion_groups),
            self.execution_backend,
            self.matmul_max_tiles,
            self.moe_expert_lanes,
            self.moe_down_work_domain,
            self.moe_down_block_n,
            self.moe_gateup_work_domain,
            self.moe_gateup_block_n,
            moe_n_tiles_max_m(),
            moe_n_tiles_partitions(),
            moe_down_block_n_override(),
            moe_gateup_block_n_override(),
            "1" if moe_partition_edges_enabled(getattr(self, "execution_backend", "aicpu")) else "0",
            os.environ.get("MK_MATMUL_MAX_TILES", ""),
            os.environ.get("MK_DEC_MOE_AFFINITY", "1"),
            os.environ.get("MK_USE_MATMULA5_FP8", "0"),
            os.environ.get("MK_SFA_HEADS_PER_TILE", ""),
            os.environ.get("MK_DYNAMIC_MX_QUANT_2D_COL_SPLIT", "0"),
        )

    def for_graph(self, *, has_moe):
        """Fix the callback ABI before configuring graph dependencies/storage."""
        uses_n_tiles = (
            self.moe_down_work_domain == "expert_n_tiles"
            or self.moe_gateup_work_domain == "expert_n_tiles"
        )
        if self.callback is not None:
            if (
                uses_n_tiles
                and Path(self.callback).name == "libskip_inactive_callback.so"
            ):
                raise ValueError("expert_n_tiles work domain is incompatible with libskip_inactive_callback.so")
            return self
        if uses_n_tiles and has_moe:
            raise ValueError(
                "expert_n_tiles work domain cannot use libskip_inactive_callback.so; "
                "use execution_backend='decentralized' or an explicit non-skip callback"
            )
        callback = ("libskip_inactive_callback.so" if has_moe
                    else "libdefault_callback.so")
        return replace(self, callback=callback)

    def resolve_callback(self, callback=None):
        """Return the explicit callback file expected by the driver ABI."""
        if self.callback is None:
            raise RuntimeError("select the callback from the captured graph before launch")
        configured = Path(self.callback)
        path = Path(self.callback if callback is None else callback)
        if not configured.is_absolute():
            home = os.environ.get("MEGA_KERNEL_HOME")
            if not home:
                raise RuntimeError(
                    "MEGA_KERNEL_HOME is required to resolve the TD callback "
                    f"{self.callback!r}"
                )
            configured = Path(home) / configured
        if not path.is_absolute():
            home = os.environ.get("MEGA_KERNEL_HOME")
            if not home:
                raise RuntimeError(
                    "MEGA_KERNEL_HOME is required to resolve the callback override "
                    f"{callback!r}"
                )
            path = Path(home) / path
        configured, path = configured.resolve(), path.resolve()
        if callback is not None and path != configured:
            raise ValueError(
                "callback_path differs from the TD callback configured for "
                f"this captured graph: {path} != {configured}"
            )
        if not configured.is_file():
            raise FileNotFoundError(
                f"TD callback is missing: {configured}; build/install "
                f"{self.callback} in MEGA_KERNEL_HOME"
            )
        return str(configured)


def load_model_args(checkpoint, *, layers=None, tp_size=1, tp_rank=0,
                    ep_size=1, ep_rank=0):
    raw = json.loads((Path(checkpoint) / "config.json").read_text(encoding="utf-8"))
    names = {field.name for field in fields(ModelArgsGLM5)}
    values = {key: value for key, value in raw.items() if key in names}
    if "num_hidden_layers" not in values:
        raise ValueError("checkpoint must specify num_hidden_layers")
    if layers is not None:
        if not 0 < layers <= int(values["num_hidden_layers"]):
            raise ValueError("layers must be within the checkpoint range")
        values["num_hidden_layers"] = layers
    values.update(tp_size=tp_size, tp_rank=tp_rank,
                  ep_size=ep_size, ep_rank=ep_rank)
    return ModelArgsGLM5(**values)


class RuntimeModelBuilder(RuntimeProviderBuilder):
    """One captured graph, including provider-supplied communication nodes."""

    def __init__(self, *, context, communication, hardware="950", prune=True,
                 op_backends=None, world_size=1, rank=0, runtime_plan=None,
                 plan_cache=None, export_root=None, export_options=None):
        self.runtime_plan = runtime_plan or RuntimePlan()
        super().__init__(memory_policy="planned", auto_declare=True, hardware=HardwareProfile.pinned(hardware),
                         tiling_options=TilingOptions(prune=prune), op_backends=op_backends,
                         world_size=world_size, rank=rank, plan_cache=plan_cache,
                         enable_static_fusion=self.runtime_plan.static_fusion,
                         execution_backend=self.runtime_plan.execution_backend,
                         matmul_max_tiles=self.runtime_plan.matmul_max_tiles,
                         moe_expert_lanes=self.runtime_plan.moe_expert_lanes,
                         moe_down_work_domain=self.runtime_plan.moe_down_work_domain,
                         moe_down_block_n=self.runtime_plan.moe_down_block_n,
                         moe_gateup_work_domain=self.runtime_plan.moe_gateup_work_domain,
                         moe_gateup_block_n=self.runtime_plan.moe_gateup_block_n)
        self.context, self.communication = context, communication
        self.runtime_plan = runtime_plan or RuntimePlan()
        self.export_root = Path(export_root).resolve() if export_root is not None else None
        self.export_options = dict(export_options or {})
        self._compiled = False
        self._prepared_launch = None
        self._descriptors_verified = False

    def _register_op(self, op_type, io_tensors, **kwargs):
        self._retain_reinterpreted_outputs(io_tensors)
        op_id = super()._register_op(op_type, io_tensors, **kwargs)
        for group in io_tensors:
            for tensor in group:
                if storage_key(tensor) in self.context._capture_no_reuse:
                    self._retain_captured_output(tensor)
        self._retain_reinterpreted_outputs(io_tensors)
        return op_id

    def _retain_captured_output(self, tensor):
        # Semantic boundaries can be detached/dtype/reshape views which have
        # no descriptor of their own. Retain their recorded storage writers.
        for writer in self._graph._overlapping_writers(tensor):
            if writer[1] >= 0:
                self.retain_output(self._graph._write_tensor(writer))

    def _retain_reinterpreted_outputs(self, groups):
        # Raw-word zeroing and packed quantization scales use dtype aliases.
        # Keep those allocations through TD's existing retain contract, before
        # an input consumer could release the original eager storage.
        for tensor in (t for group in groups for t in group):
            base = canonical_tensor(tensor)
            original_dtype = self.context._capture_dtypes.get(storage_key(tensor), base.dtype)
            if (tensor.dtype == original_dtype == base.dtype and
                    storage_offset(tensor) == storage_offset(base)):
                continue
            if self._graph.is_released(tensor):
                continue
            writers = self._graph._overlapping_writers(tensor)
            if writers and writers[-1][1] >= 0:
                self.retain_output(self._graph._write_tensor(writers[-1]))

    def _configure_dispatch(self):
        if self.runtime_plan.execution_backend == "decentralized":
            self._callback_metadata = self.configure_inactive_expert_dispatch(False)
            return
        self.runtime_plan = self.runtime_plan.for_graph(
            has_moe=bool(self._inactive_expert_groups))
        self._callback_metadata = self.configure_inactive_expert_dispatch(
            Path(self.runtime_plan.callback).name == "libskip_inactive_callback.so")
        if self._inactive_experts_enabled:
            from .inactive_experts import validate_inactive_expert_ops
            validate_inactive_expert_ops(self, self._callback_metadata)
            for name in ("num_experts", "skip_steps", "moe_experts_per_tile"):
                configured = getattr(self.runtime_plan, name)
                default = getattr(RuntimePlan(), name)
                if configured != default and configured != self._callback_metadata[name]:
                    raise ValueError(f"RuntimePlan.{name} differs from the captured expert graph")
        elif (self.runtime_plan.num_experts or self.runtime_plan.skip_steps or
              self.runtime_plan.moe_experts_per_tile != 1):
            raise ValueError("expert callback metadata requires libskip_inactive_callback.so")

    def compile_dispatch(self):
        """Compile a capture without materializing planned pools or a native Session.

        Use a disposable builder; execution prepares planned pools separately.
        """
        if self._prepared_memory is not None or self._runtime_session is not None:
            raise RuntimeError("dispatch preparation requires an unmaterialized builder")
        self._configure_dispatch()
        self._apply_fusion_groups()
        self._compile_exported()
        return self.compilation_report()

    def _apply_fusion_groups(self):
        for group in self.runtime_plan.fusion_groups:
            self.fuse_ops(group, num_cores=self._intended_block_dim)

    def _compile_exported(self):
        return compile_exported(self, options=self.export_options, directory=self.export_root)

    def write_dump_artifacts(self, dump_dir):
        if not dump_dir:
            return
        root = Path(dump_dir)
        root.mkdir(parents=True, exist_ok=True)
        self.save_opgraph(str(root / "opgraph.bin"))
        self.save_tilegraph(str(root / "tilegraph.bin"))
        from .visualize import tiling_report_json
        (root / "tiling.json").write_text(json.dumps(tiling_report_json(self), indent=2), encoding="utf-8")
        (root / "memory.json").write_text(json.dumps(self.memory_report(), indent=2), encoding="utf-8")

    def compile_pipeline(self, dump_dir=None, *, outputs=()):
        if self._compiled:
            return
        self._configure_dispatch()
        try:
            for output in (*outputs, *self.context.retained_outputs):
                self._retain_captured_output(output)
            self._apply_fusion_groups()
            self._compile_exported()
            report = self.prepare(plan_only=True)
            if report["pools"]["ShmemPersistent"] or report["pools"]["ShmemRecyclable"]:
                self.communication.bind(self)
            self.prepare(device_id=self.context.device.index or 0)
            self._compiled = True
            self.write_dump_artifacts(dump_dir)
        except Exception:
            self.close()
            raise

    def resolve(self, tensor):
        if not self._compiled:
            raise RuntimeError("graph has not been prepared")
        if self._graph.is_released(tensor):
            raise ValueError("retain public outputs before their first consumer")
        return tensor

    def run_pipeline(self, *, device_id=0, callback_path=None, synchronize=False):
        if self._session_closed or self._memory_closed:
            raise RuntimeError("builder is closed")
        if self._session_quarantined:
            raise RuntimeError("session completion unknown; storage retained, restart this process")
        if not self._compiled:
            raise RuntimeError("compile the captured graph before running it")
        if self.runtime_plan.execution_backend == "decentralized":
            if self._prepared_launch is not None:
                plan, device, callback, memory = self._prepared_launch
                if self.runtime_plan != plan or device_id != device or self._prepared_memory is not memory:
                    raise RuntimeError("prepared runtime configuration changed; capture a new graph instead")
            callback_path = None
        else:
            if self._prepared_launch is not None:
                plan, device, callback, memory = self._prepared_launch
                if self.runtime_plan != plan or device_id != device or self._prepared_memory is not memory:
                    raise RuntimeError("prepared runtime configuration changed; capture a new graph instead")
                if callback_path is not None and self.runtime_plan.resolve_callback(callback_path) != callback:
                    raise ValueError("callback_path differs from the prepared session")
                callback_path = callback
            else:
                callback_path = self.runtime_plan.resolve_callback(callback_path)
            # Host extension compilation/loading is part of rank readiness too.
            # Finish it before the rendezvous, not after peers start collectives.
            from ...driver import MegaKernelDriver
            if self._runtime_session is None:
                MegaKernelDriver()
        session_before = self._runtime_session
        try:
            if self._runtime_session is None:
                self.prepare_runtime(
                    device_id=device_id,
                    callback_path=callback_path,
                    **self._callback_metadata,
                )
            if self._runtime_session is not session_before:
                self._descriptors_verified = False
            if self._world_size > 1 and not self._descriptors_verified:
                descriptors = ()
                if self.runtime_plan.execution_backend == "decentralized":
                    descriptors = tuple(
                        self._runtime_session.runtime_report().get("collective_descriptors", ())
                    )
                self.communication.verify_ready_descriptors(descriptors)
                self._descriptors_verified = True
        except BaseException:
            self.close()
            raise
        trace = os.environ.get("GLM52_TRACE_REPLAY") == "1"
        if trace:
            print(f"[rank{self._rank}] [TD_REPLAY_BEGIN]", flush=True)
        if self._prepared_launch is not None:
            self.run_prepared(device_id=device_id, callback_path=callback_path,
                              **self._callback_metadata)
            if synchronize or trace:
                self.synchronize()
        else:
            self.run(
                device_id=device_id,
                callback_path=callback_path,
                synchronize=synchronize or trace,
                **self._callback_metadata,
            )
            # forward() keeps validating external bindings and updating request
            # data; the framework can replay this immutable graph directly.
            self._freeze_runtime()
            self._prepared_launch = (self.runtime_plan, device_id, callback_path, self._prepared_memory)
        if trace:
            print(f"[rank{self._rank}] [TD_REPLAY_END]", flush=True)

    def close(self):
        try:
            self.finalize()
        except Exception:
            # Native quarantine retains planned storage and its borrowed owners.
            if self.communication is not None:
                self.communication.quarantine()
            self._session_quarantined = True
            raise
        self._compiled = False
        self._prepared_launch = None
        self._descriptors_verified = False


def _tensor_signature(value):
    if isinstance(value, dict):
        return tuple(sorted((str(key), _tensor_signature(item))
                            for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_tensor_signature(v) for v in value)
    if isinstance(value, torch.Tensor):
        return (tuple(value.shape), str(value.dtype), str(value.device),
                tuple(value.stride()), value.data_ptr())
    return value


def _tensor_layout_signature(value):
    """Describe an external value without making its address part of layout."""
    if isinstance(value, dict):
        return tuple(sorted((str(key), _tensor_layout_signature(item))
                            for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_tensor_layout_signature(v) for v in value)
    if isinstance(value, torch.Tensor):
        return (tuple(value.shape), str(value.dtype), str(value.device),
                tuple(value.stride()))
    return value


_CACHE_BINDING_FIELDS = (
    "k_cache", "v_cache", "index_k_buffer", "index_k_scale_buffer",
)


def _cache_binding_signature(info):
    """Read current addresses and layouts, including in-place pool changes.

    Neither info identity nor Tensor identity protects against list mutation,
    set_(), resize_() or as_strided_(). Do not memoize mutable tensor metadata.
    """
    def signature(value):
        if value is None:
            return None
        if not isinstance(value, torch.Tensor):
            raise ValueError("persistent cache bindings must contain tensors")
        return (int(value.data_ptr()), int(value.nbytes), tuple(value.shape),
                str(value.dtype), str(value.device), tuple(value.stride()))

    identity = []
    for name in _CACHE_BINDING_FIELDS:
        values = getattr(info, name, None)
        if isinstance(values, (list, tuple)):
            identity.append((name, tuple(
                signature(value)
                for value in values)))
        elif values is None:
            identity.append((name, None))
        else:
            identity.append((name, signature(values)))
    return tuple(identity)


def _cache_binding_pairs(previous, current):
    """Return captured/current KV and index tensors for Session rebinding."""
    pairs, seen = [], set()
    for name in _CACHE_BINDING_FIELDS:
        old_values = getattr(previous, name, None)
        new_values = getattr(current, name, None)
        if isinstance(old_values, (list, tuple)) or isinstance(new_values, (list, tuple)):
            if (not isinstance(old_values, (list, tuple)) or
                    not isinstance(new_values, (list, tuple)) or
                    len(old_values) != len(new_values)):
                raise ValueError(f"persistent cache binding structure changed for {name!r}")
            values = zip(old_values, new_values)
        else:
            values = ((old_values, new_values),)
        for old, new in values:
            if old is None or new is None:
                if old is not new:
                    raise ValueError(f"persistent cache binding presence changed for {name!r}")
                continue
            if not isinstance(old, torch.Tensor) or not isinstance(new, torch.Tensor):
                raise ValueError(f"persistent cache binding {name!r} must contain tensors")
            key = (id(old), id(new))
            if key not in seen:
                pairs.append((old, new))
                seen.add(key)
    return pairs


def _path_value(value, path):
    """Resolve one precomputed replay path without walking unrelated fields."""
    for kind, key in path:
        if kind == "field":
            if not hasattr(value, key):
                raise ValueError("replay input metadata field changed")
            value = getattr(value, key)
        elif kind == "index":
            if not isinstance(value, (list, tuple)) or key >= len(value):
                raise ValueError("replay input sequence changed")
            value = value[key]
        else:
            if not isinstance(value, dict) or key not in value:
                raise ValueError("replay input mapping changed")
            value = value[key]
    return value


def _snapshot_replay_tree(value):
    """Own container structure while sharing the captured Tensor storage."""
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, list):
        return [_snapshot_replay_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_snapshot_replay_tree(item) for item in value)
    if isinstance(value, dict):
        return {key: _snapshot_replay_tree(item) for key, item in value.items()}
    if hasattr(value, "__dataclass_fields__"):
        return replace(value, **{field.name: _snapshot_replay_tree(getattr(value, field.name))
                                 for field in fields(value) if field.init})
    return value


class _ReplayPlan:
    """Flatten a captured input tree for cheap, checked cache-hit updates.

    The old replay path recursively rebuilt every list, mapping and dataclass
    on every decode.  A plan records tensor leaves and container contracts once
    during capture.  A hit then resolves only those paths, copies dynamic
    tensors into their captured storage, and leaves persistent KV fields to the
    binding-signature/update path.
    """

    def __init__(self, template):
        self.template = _snapshot_replay_tree(template)
        self._containers = []
        self._tensors = []
        self._constants = []
        self._pools = []
        self._compile(self.template, ())

    def _compile(self, value, path):
        if isinstance(value, torch.Tensor):
            self._tensors.append((path, value, tuple(value.shape), value.dtype,
                                  value.device, tuple(value.stride()), int(value.data_ptr())))
            return
        if isinstance(value, (list, tuple)):
            self._containers.append((path, "sequence", type(value), len(value)))
            for index, item in enumerate(value):
                self._compile(item, path + (("index", index),))
            return
        if isinstance(value, dict):
            keys = tuple(value.keys())
            self._containers.append((path, "mapping", type(value), keys))
            for key, item in value.items():
                self._compile(item, path + (("key", key),))
            return
        if hasattr(value, "__dataclass_fields__"):
            self._containers.append((path, "dataclass", type(value),
                                     tuple(field.name for field in fields(value))))
            for field in fields(value):
                # KV/index pools are rebound separately and must never be
                # copied as ordinary request metadata.
                if field.name in _CACHE_BINDING_FIELDS:
                    pool = getattr(value, field.name)
                    self._pools.append((path + (("field", field.name),),
                                        _tensor_signature(pool),
                                        _tensor_layout_signature(pool)))
                    continue
                self._compile(getattr(value, field.name),
                              path + (("field", field.name),))
            return
        self._constants.append((path, type(value), value))

    def apply(self, source):
        for path, kind, expected_type, expected_shape in self._containers:
            value = _path_value(source, path)
            if kind == "sequence":
                valid = (type(value) is expected_type and
                         len(value) == expected_shape)
            elif kind == "mapping":
                valid = (type(value) is expected_type and
                         value.keys() == dict.fromkeys(expected_shape).keys())
            else:
                valid = (type(value) is expected_type and
                         tuple(field.name for field in fields(value)) == expected_shape)
            if not valid:
                raise ValueError("replay input structure changed for the same graph cache key")
        for path, expected_type, expected in self._constants:
            value = _path_value(source, path)
            if type(value) is not expected_type or value != expected:
                raise ValueError("replay input constant or optional input changed; recapture the graph")
        for path, signature, layout in self._pools:
            if _tensor_signature(_path_value(self.template, path)) != signature:
                raise ValueError("captured persistent cache storage or layout changed; recapture the graph")
            if _tensor_layout_signature(_path_value(source, path)) != layout:
                raise ValueError("persistent cache layout changed for the same graph cache key")
        copies = []
        for path, target, shape, dtype, device, stride, address in self._tensors:
            source_tensor = _path_value(source, path)
            if (not isinstance(source_tensor, torch.Tensor) or
                    tuple(source_tensor.shape) != shape or
                    source_tensor.dtype != dtype or
                    source_tensor.device != device or
                    tuple(source_tensor.stride()) != stride):
                raise ValueError("replay input layout changed for the same graph cache key")
            if (tuple(target.shape) != shape or target.dtype != dtype or
                    target.device != device or tuple(target.stride()) != stride or
                    int(target.data_ptr()) != address):
                raise ValueError("captured replay input storage or layout changed; recapture the graph")
            if target.data_ptr() != source_tensor.data_ptr():
                copies.append((target, source_tensor))
        # Validate the whole tree before enqueuing any request copies.
        for target, source_tensor in copies:
            target.copy_(source_tensor)
        return self.template


def graph_cache_key(ids, info, *, binding_signature=None):
    """Return the shape key plus persistent KV-pool binding identity.

    Request metadata can be copied into a captured graph, but KV/index cache
    tensors are rebound on a layout hit. The binding part detects changes;
    target/MTP remove it when selecting the reusable graph.
    """
    batch = int(getattr(info, "batch_size", None) or 1)
    count = int(ids.shape[0])
    return (batch, count // batch, int(info.num_blocks or 0),
            int(info.mask_type or 0), count,
            _cache_binding_signature(info) if binding_signature is None else binding_signature)


def external_signature(ids, positions, info):
    """A captured graph owns bindings, not copies of changing external inputs."""
    return (_tensor_layout_signature(ids), _tensor_layout_signature(positions),
            tuple((f.name, _tensor_layout_signature(getattr(info, f.name))) for f in fields(info)
                  if getattr(info, f.name) is not None))


class GraphEntry:
    def __init__(self, builder, outputs, bindings, *, model=None, owners=(),
                 collective_key=None):
        self.builder, self.outputs, self.bindings = builder, outputs, bindings
        self.model, self.owners = model, owners
        # Assigned after TP agreement; reused graphs still rendezvous to catch
        # a pool switch or cache invalidation that occurs on only one rank.
        self.collective_key = collective_key

    def close(self):
        # Eviction drains the native session before dropping its public tensors.
        builder, self.builder = self.builder, None
        try:
            if builder is not None:
                builder.close()
        finally:
            self.outputs.clear()
            self.bindings = None
            self.model, self.owners, self.collective_key = None, (), None


class StaticGraphReplayError(RuntimeError):
    """Fatal to the TP worker group; the launcher must stop every peer."""


class ModelCache:
    """FIFO of captured model entries; allocation is owned by TD sessions."""
    def __init__(self, capacity=16):
        if capacity < 1:
            raise ValueError("cache capacity must be positive")
        self.capacity, self.entries = int(capacity), OrderedDict()
        self.static_keys = None
        self._static_failure = None

    def invalidate_static(self, reason):
        if self._static_failure is None:
            self._static_failure = reason
        return StaticGraphReplayError(
            f"TD static graph replay: {self._static_failure}; restart all TP workers")

    def static_graph_key(self, local_key):
        if self._static_failure is not None:
            raise self.invalidate_static(self._static_failure)
        if self.static_keys is None:
            return None
        key = self.static_keys.get(local_key)
        if key not in self.entries:
            raise self.invalidate_static("graph layout or KV/index binding changed, or graph is missing")
        return key

    def require_mutable(self):
        if self.static_keys is not None or self._static_failure is not None:
            raise self.invalidate_static("sealed graph cache cannot be changed in place")

    def get(self, key, bindings):
        entry = self.entries.get(key)
        # Dynamic External addresses (KV/index pools and request buffers) are
        # refreshed by Session.update_external_addrs() on a layout hit.  The
        # binding record remains useful for diagnostics, but must not turn a
        # pool replacement into a graph rebuild.
        return entry

    def put(self, key, entry):
        self.require_mutable()
        old = self.entries.pop(key, None)
        if old is not None and old is not entry:
            old.close()
        evicted_key = None
        while len(self.entries) >= self.capacity:
            evicted_key, evicted = self.entries.popitem(last=False)
            evicted.close()
        self.entries[key] = entry
        return evicted_key

    def discard(self, key):
        self.require_mutable()
        entry = self.entries.pop(key, None)
        if entry is not None:
            entry.close()

    def __len__(self):
        return len(self.entries)

    def clear(self):
        self.require_mutable()
        self._clear_entries()

    def close(self):
        # Terminal teardown may release sealed graphs, but must never restore
        # the dynamic capture path on a rank that has already been sealed.
        if self.static_keys is not None:
            self.invalidate_static("sealed graph cache is closed")
            self.static_keys = None
        self._clear_entries()

    def _clear_entries(self):
        for entry in self.entries.values():
            entry.close()
        self.entries.clear()


def _replay_input(target, source, *, allow_cache_rebind=False, validate_layout=True):
    """Update a captured input buffer while preserving its device address.

    Golden's graph cache keeps one caller-owned input object per shape key and
    copies the next request into it before replay.  TD sessions bind external
    addresses at capture time, so passing a freshly allocated tensor on a hit
    would either use stale data or force a new graph.  Apply the same recursive
    update to batch metadata, lists and dictionaries.
    """
    if isinstance(source, torch.Tensor):
        if validate_layout and (not isinstance(target, torch.Tensor)
                or target.shape != source.shape
                or target.dtype != source.dtype or target.device != source.device
                or target.stride() != source.stride()):
            raise ValueError("replay input layout changed for the same graph cache key")
        if not isinstance(target, torch.Tensor):
            raise ValueError("replay input type changed for the same graph cache key")
        if target.data_ptr() != source.data_ptr():
            target.copy_(source)
        return target
    if isinstance(source, (list, tuple)):
        if validate_layout and (type(target) is not type(source) or len(target) != len(source)):
            raise ValueError("replay input structure changed for the same graph cache key")
        if type(target) is not type(source) or len(target) != len(source):
            raise ValueError("replay input structure changed for the same graph cache key")
        return type(source)(_replay_input(old, new,
                                          allow_cache_rebind=allow_cache_rebind,
                                          validate_layout=validate_layout)
                           for old, new in zip(target, source))
    if isinstance(source, dict):
        if validate_layout and (not isinstance(target, dict) or target.keys() != source.keys()):
            raise ValueError("replay input mapping changed for the same graph cache key")
        if not isinstance(target, dict) or target.keys() != source.keys():
            raise ValueError("replay input mapping changed for the same graph cache key")
        return {key: _replay_input(target[key], value,
                                   allow_cache_rebind=allow_cache_rebind,
                                   validate_layout=validate_layout)
                for key, value in source.items()}
    if hasattr(source, "__dataclass_fields__"):
        if validate_layout and type(target) is not type(source):
            raise ValueError("replay input metadata type changed for the same graph cache key")
        if type(target) is not type(source):
            raise ValueError("replay input metadata type changed for the same graph cache key")
        values = {}
        for field in fields(source):
            old, new = getattr(target, field.name), getattr(source, field.name)
            if field.name in _CACHE_BINDING_FIELDS:
                if (not allow_cache_rebind and
                        _tensor_signature(old) != _tensor_signature(new)):
                    raise ValueError(
                        f"persistent cache binding changed for replay field {field.name!r}")
                # Keep the captured cache object and its address.  Its
                # contents are produced/updated by the graph itself.
                values[field.name] = old
            else:
                values[field.name] = _replay_input(
                    old, new, allow_cache_rebind=allow_cache_rebind,
                    validate_layout=validate_layout)
        return replace(target, **values)
    return source


class PagedKVState:
    """Optional caller-side batch preparation; not part of graph capture."""
    def __init__(self, args, context, *, capacity=4096, extra_layers=0, active_layers=None, rope_tables=None):
        if capacity < 1 or args.kv_lora_rank % 128:
            raise ValueError("invalid packed KV capacity/latent width")
        self.args, self.context = args, context
        self.capacity, self.length = capacity, 0
        count = args.num_hidden_layers + extra_layers
        active = set(range(count) if active_layers is None else active_layers)
        blocks = (capacity + 127) // 128
        record_bytes = args.kv_lora_rank + 2 * args.qk_rope_head_dim + 4 * (args.kv_lora_rank // 128)
        self.kv = [context.tensor((blocks, 128, 1, record_bytes), torch.float8_e4m3fn, value=0)
                   if i in active else None for i in range(count)]
        self.index_k = [context.tensor((blocks * 128, args.index_head_dim), torch.float8_e4m3fn, value=0)
                        if i in active else None for i in range(count)]
        self.index_scale = [context.tensor((blocks * 128, 1), torch.float32, value=1)
                            if i in active else None for i in range(count)]
        self._batches = {}
        if rope_tables is None:
            if args.rope_parameters.get("rope_type", "default") != "default":
                raise NotImplementedError("provide reference tables for scaled RoPE")
            dim = args.qk_rope_head_dim
            theta = float(args.rope_parameters.get("rope_theta", 1000000))
            inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
            angles = torch.arange(capacity, dtype=torch.float32)[:, None] * inv[None, :]
            rope_tables = {"sin": angles.sin().repeat(1, 2).to(torch.bfloat16),
                           "cos": angles.cos().repeat(1, 2).to(torch.bfloat16),
                           "index_rope": torch.cat((angles.cos(), angles.sin()), -1).to(torch.bfloat16)}
        self.sin, self.cos, self.index_rope = (
            rope_tables[name].to(context.device).contiguous() for name in ("sin", "cos", "index_rope"))

    def batch(self, positions):
        pos = positions.detach().to("cpu", dtype=torch.int64).reshape(-1)
        count = pos.numel()
        if not torch.equal(pos, torch.arange(self.length, self.length + count)) or self.length + count > self.capacity:
            raise ValueError("automatic KV state requires contiguous appended positions")
        blocks = (self.length + count + 127) // 128
        key = (count, blocks)
        ctx = self.context
        if key not in self._batches:
            self._batches[key] = ForwardBatchInfo(
                num_tokens=count, num_blocks=blocks,
                q_seq_len=ctx.tensor((1,), torch.int32),
                kv_seq_len=ctx.tensor((1,), torch.int32),
                block_tables=torch.arange(blocks, dtype=torch.int32, device=ctx.device).reshape(1, blocks),
                slot_mapping=ctx.tensor((count, 1), torch.int64), k_cache=self.kv, v_cache=self.kv,
                mla_sin_cache=ctx.tensor((count, self.sin.shape[1]), self.sin.dtype),
                mla_cos_cache=ctx.tensor((count, self.cos.shape[1]), self.cos.dtype),
                index_rope_positions=ctx.tensor((count,), torch.int64),
                index_cos_sin_cache=self.index_rope, index_k_buffer=self.index_k,
                index_k_scale_buffer=self.index_scale)
        info = self._batches[key]
        device_pos = pos.to(ctx.device)
        info.q_seq_len.fill_(count)
        info.kv_seq_len.fill_(self.length + count)
        info.slot_mapping.copy_(device_pos.reshape(-1, 1))
        info.index_rope_positions.copy_(device_pos)
        info.mla_sin_cache.copy_(self.sin.index_select(0, device_pos))
        info.mla_cos_cache.copy_(self.cos.index_select(0, device_pos))
        return info

    def reset(self):
        for value in (*self.kv, *self.index_k):
            if value is not None:
                value.zero_()
        for value in self.index_scale:
            if value is not None:
                value.fill_(1)
        self.length = 0


class Glm52Runtime:
    """Reference model semantics with TD compilation and explicit provider adapters."""
    def __init__(self, args, weights, *, device="npu:0", hardware="950", prune=True,
                 capacity=4096, cache_entries=16,
                 workspace_bytes=None, tp_group=None, rope_tables=None, op_backends=None,
                 weights_rank_local=False, _mtp_only=False, runtime_plan=None,
                 export_root=None, export_options=None, shmem_bytes=None):
        self.ep_size = int(getattr(args, "ep_size", 1))
        self.ep_rank = int(getattr(args, "ep_rank", 0))
        if self.ep_size > 1 and args.tp_size > 1:
            raise NotImplementedError("EP expert parallelism currently requires TP1")
        if args.tp_size > 1:
            import torch.distributed as dist
            if not dist.is_initialized() or (dist.get_world_size(tp_group), dist.get_rank(tp_group)) != (args.tp_size, args.tp_rank):
                raise ValueError("TP process group must match model configuration")
        elif self.ep_size > 1:
            import torch.distributed as dist
            if (not dist.is_initialized() or dist.get_world_size() != self.ep_size
                    or dist.get_rank() != self.ep_rank):
                raise ValueError("EP process group must match model configuration")
        comm_world = self.ep_size if self.ep_size > 1 else args.tp_size
        comm_rank = self.ep_rank if self.ep_size > 1 else args.tp_rank
        self.weights_rank_local = bool(weights_rank_local)
        self._mtp_only = bool(_mtp_only)
        if self._mtp_only:
            weights = prepare_mtp_weights(weights, args)
        infer_mlp_quantization(
            weights, args, rank_local=self.weights_rank_local,
            layer_ids=range(args.num_hidden_layers,
                            args.num_hidden_layers + args.num_nextn_predict_layers)
            if self._mtp_only else None)
        self.args, self.hardware, self.prune, self.tp_group = args, hardware, prune, tp_group
        self.runtime_plan = runtime_plan or RuntimePlan()
        self.export_root = Path(export_root).resolve() if export_root is not None else None
        self.export_options = dict(export_options or {})
        self.op_backends = dict(op_backends or {})
        self._dispatch_frozen = False
        # One borrowed heap covers the largest BF16 model collective up to the
        # configured token capacity, plus the fixed 100 MiB AscendC all_gather
        # staging floor and per-layer AR staging when multi-rank reuse is off.
        token_stage_bytes = int(capacity) * max(args.hidden_size, args.vocab_size // args.tp_size) * 2
        if comm_world > 1:
            ar_layers = max(1, int(args.num_hidden_layers) + int(args.num_nextn_predict_layers))
            min_comm_stage = 100 * 1024 * 1024 + 2 * ar_layers * min(int(capacity), 256) * args.hidden_size * 2
            stage_bytes = max(token_stage_bytes, min_comm_stage)
        else:
            stage_bytes = token_stage_bytes
        heap_bytes = ((SHMEM_PREFIX_BYTES + stage_bytes + ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT
        self.communication = SymmetricMemory(
            comm_rank, comm_world, device, group=tp_group,
            heap_bytes=heap_bytes if shmem_bytes is None else shmem_bytes)
        try:
            if comm_world > 1:
                self.communication.initialize()
            local_weights = dict(weights) if self.weights_rank_local else shard_weights(weights, args)
            self.context = RuntimeContext(local_weights,
                                          device=device,
                                          workspace_bytes=workspace_bytes)
            self.plan_cache = GraphCache()
            self.cache, self.mtp_cache = ModelCache(cache_entries), ModelCache(cache_entries)
            self._replay_inputs = {}
            # Per-entry pointer fingerprints avoid rebuilding KV binding pairs
            # when the same pools are replayed on the next decode step.
            self._replay_binding_signatures = {}
            # Remember the latest local binding per collective graph. Host
            # agreement still runs on every TP call, including local hits.
            self._collective_keys = {}
            # Planned memory and immutable launch templates share this cache.
            self.launch_plan_cache = self.plan_cache
            self._mtp_indices = {}
            self._mtp_proposer = None
            self._mtp_runner = None
            self._mtp_phase_proposer = None
            self._mtp_phase_runner = None
            self.last_outputs, self.last_builder = {}, None
            self.state = (None if self._mtp_only else PagedKVState(
                args, self.context, capacity=capacity, rope_tables=rope_tables))
            # Model modules are constructed with the real graph builder at
            # capture time.  Keeping a builder-less object and patching it
            # later makes graph construction depend on hidden object-tree
            # reflection and ContextVar state.
            self.model = None
            self.mtp_model = None
            self.mtp_args = args if self._mtp_only else None
        except BaseException:
            self.communication.close()
            raise

    def _release_checkpoint_sources(self):
        for name in self.context.consumed:
            self.context.weights.pop(name, None)

    @classmethod
    def from_checkpoint(cls, path=None, *, layers=None, tp_size=1, tp_rank=0,
                        ep_size=1, ep_rank=0, include_mtp=False, **kwargs):
        if path is None:
            path = DEFAULT_MODEL_PATH
        if not path:
            raise ValueError("provide checkpoint path or set GLM52_MODEL_PATH")
        args = load_model_args(path, layers=layers, tp_size=tp_size, tp_rank=tp_rank,
                               ep_size=ep_size, ep_rank=ep_rank)
        if include_mtp and args.num_hidden_layers != load_model_args(path).num_hidden_layers:
            raise ValueError("MTP requires the full target layer configuration")
        weights = load_glm5_2_weights(path, args, include_mtp=include_mtp,
                                      tp_size=tp_size, tp_rank=tp_rank)
        kwargs["weights_rank_local"] = True
        runtime = cls(args, weights, **kwargs)
        if include_mtp:
            try:
                runtime.mtp_load_weights(weights)
            except Exception:
                runtime.close()
                raise
        return runtime

    def _builder(self):
        builder = RuntimeModelBuilder(context=self.context, hardware=self.hardware, prune=self.prune,
                                      communication=self.communication, op_backends=self.op_backends,
                                      world_size=self.communication.world_size,
                                      rank=self.communication.rank,
                                      runtime_plan=self.runtime_plan,
                                      plan_cache=self.plan_cache,
                                      export_root=self.export_root,
                                      export_options=self.export_options)
        builder._require_cached_dispatch = getattr(self, "_dispatch_frozen", False)
        return builder

    def freeze_dispatch(self):
        """End worker startup: subsequent graphs must use prepared dispatch binaries.

        Call after prepare_forward/prepare_mtp_sequence, before accepting
        requests. New graph/Session layouts remain allowed, but a dispatch
        cache miss raises before compiling the dispatch kernel.
        This policy survives graph-cache eviction and clear_graph_cache().
        """
        # Finish the driver's lazy host-extension build/load during startup,
        # without creating a native Session or allocating execution storage.
        if self.runtime_plan.execution_backend != "decentralized":
            from ...driver import MegaKernelDriver
            MegaKernelDriver()
        self._dispatch_frozen = True

    def seal_static_graphs(self, *, expected_count, mtp=False):
        """Collectively enable replay with fixed graph layouts and KV/index bindings.

        The caller declares how many Sessions it prepared. Once sealed, any
        replay failure must reach a supervisor that stops the whole TP group.
        Use dynamic replay if the caller needs cache clears or pool rebinding.
        """
        if self.communication.world_size <= 1:
            return
        if mtp:
            runner = self._mtp_runner
            # A rank missing its runner must still report that state to peers.
            cache = runner.graph_cache if runner is not None else None
            local_keys = runner._collective_keys if runner is not None else {}
        else:
            cache = self.cache
            local_keys = self._collective_keys
        self.communication.seal_graph_cache(
            cache, local_keys, expected_count=expected_count, phase="mtp" if mtp else "target")

    @contextmanager
    def _dispatch_preparation(self):
        """Discard a temporary capture while retaining its compiled artifact.

        Parameter bindings are shared with subsequent captures. Execution
        outputs, graph caches, replay inputs and KV contents are not changed.
        """
        context = self.context
        if getattr(self, "_dispatch_frozen", False):
            raise RuntimeError("dispatch preparation is closed; prepare layouts before freeze_dispatch()")
        if context.capturing:
            raise RuntimeError("cannot prepare dispatch during model capture")
        saved = (context.outputs, context.retained_outputs, context.dump)
        builder = self._builder()
        try:
            yield builder
        finally:
            try:
                builder.close()
            finally:
                (context.outputs, context.retained_outputs,
                 context.dump) = saved

    def _capture_forward(self, builder, input_ids, info, *, intermediate_tensors=None,
                         inputs_embeds=None, dump=False):
        with self.context.capture(builder, dump=dump):
            model = Glm52MegaModel(builder, self.args, run_attention=True)
            logits = model(info, input_ids, intermediate_tensors=intermediate_tensors,
                           inputs_embeds=inputs_embeds)
        return model, logits

    def prepare_forward(self, input_ids, positions, *, info,
                        intermediate_tensors=None, inputs_embeds=None):
        """Precompile target dispatch for this layout without executing it.

        Supply caller-owned batch metadata, as for forward(). Input values
        need not be inference results; shapes, dtypes and compile options must
        match execution. Weights may be converted/bound, but graph temporaries,
        symmetric workspaces and Sessions are not allocated here.
        """
        self._validate_forward_inputs(input_ids, positions, intermediate_tensors, inputs_embeds)
        if info is None:
            raise ValueError("dispatch preparation requires explicit batch metadata")
        with self._dispatch_preparation() as builder:
            self._capture_forward(builder, input_ids, info,
                                  intermediate_tensors=intermediate_tensors,
                                  inputs_embeds=inputs_embeds)
            return builder.compile_dispatch()

    def _validate_forward_inputs(self, input_ids, positions, intermediate_tensors, inputs_embeds):
        if self._mtp_only:
            raise RuntimeError("MTP-only runtime has no target forward; use forward_mtp_phase/sequence")
        if input_ids.ndim != 1 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must be an integer vector")
        if positions.shape != input_ids.shape or positions.dtype not in (torch.int32, torch.int64):
            raise ValueError("positions must match input_ids")
        if input_ids.device != self.context.device or positions.device != self.context.device:
            raise ValueError("external inputs must already reside on the runtime device")
        hidden_inputs = (intermediate_tensors if intermediate_tensors is not None
                         else {"inputs_embeds": inputs_embeds} if inputs_embeds is not None else {})
        for name, value in hidden_inputs.items():
            if value is None and name == "residual":
                continue
            if (value.device != self.context.device or value.dtype != torch.bfloat16 or
                    tuple(value.shape) != (input_ids.numel(), self.args.hidden_size)):
                raise ValueError(f"{name} must be device-local BF16 [tokens,hidden_size]")

    def _validate_kv_batch_bounds(self, positions, info):
        """Reject out-of-range KV lengths, block tables, slots, or positions before launch."""
        if info is None or not getattr(info, "k_cache", None):
            return
        k_caches = (info.k_cache,) if isinstance(info.k_cache, torch.Tensor) else info.k_cache
        ref_kv = next((t for t in k_caches if t is not None), None)
        if ref_kv is None:
            return
        if ref_kv.ndim < 2 or ref_kv.shape[0] <= 0 or ref_kv.shape[1] <= 0:
            raise ValueError(f"invalid KV cache shape {tuple(ref_kv.shape)}")
        num_blocks_alloc = int(ref_kv.shape[0])
        block_size = int(ref_kv.shape[1])
        total_slots = num_blocks_alloc * block_size

        for label, seq in (
            ("k_cache", k_caches),
            ("v_cache", (info.v_cache,) if isinstance(info.v_cache, torch.Tensor) else (info.v_cache or ())),
        ):
            for idx, tensor in enumerate(seq):
                if tensor is None:
                    continue
                if int(tensor.shape[0]) * int(tensor.shape[1]) < total_slots:
                    raise ValueError(
                        f"{label}[{idx}] capacity {int(tensor.shape[0]) * int(tensor.shape[1])} "
                        f"is smaller than expected total_slots={total_slots}"
                    )

        for label, seq in (
            ("index_k_buffer", info.index_k_buffer),
            ("index_k_scale_buffer", info.index_k_scale_buffer),
        ):
            if seq is None:
                continue
            tensors = (seq,) if isinstance(seq, torch.Tensor) else seq
            for idx, tensor in enumerate(tensors):
                if tensor is not None and int(tensor.shape[0]) < total_slots:
                    raise ValueError(
                        f"{label}[{idx}] capacity {int(tensor.shape[0])} < total_slots={total_slots}"
                    )

        max_table_slots = total_slots
        kv_lens = None
        if getattr(info, "kv_seq_len", None) is not None:
            kv_cpu = info.kv_seq_len.detach().to("cpu", dtype=torch.int64).reshape(-1)
            if kv_cpu.numel() > 0:
                min_kv, max_kv = int(kv_cpu.min().item()), int(kv_cpu.max().item())
                if min_kv <= 0 or max_kv > total_slots:
                    raise ValueError(
                        f"kv_seq_len out of valid range (1..{total_slots}): "
                        f"[{min_kv}, {max_kv}]"
                    )
                kv_lens = kv_cpu.tolist()

        if getattr(info, "block_tables", None) is not None:
            bt_tensor = info.block_tables
            num_blocks = int(getattr(info, "num_blocks", 0) or 0)
            if num_blocks > 0:
                if num_blocks > num_blocks_alloc:
                    raise ValueError(
                        f"info.num_blocks={num_blocks} exceeds allocated KV blocks {num_blocks_alloc}; "
                        "create a new session with larger max_seq capacity"
                    )
                if bt_tensor.ndim >= 2 and int(bt_tensor.shape[1]) < num_blocks:
                    raise ValueError(
                        f"block_tables width {int(bt_tensor.shape[1])} < info.num_blocks={num_blocks}"
                    )
            max_table_slots = (
                int(bt_tensor.shape[1]) if bt_tensor.ndim >= 2 else int(bt_tensor.numel())
            ) * block_size
            if kv_lens is not None and max(kv_lens) > max_table_slots:
                raise ValueError(
                    f"kv_seq_len out of valid range (1..{min(total_slots, max_table_slots)}): "
                    f"[{min(kv_lens)}, {max(kv_lens)}]"
                )
            bt_rows = (
                bt_tensor.detach().to("cpu", dtype=torch.int64).reshape(1, -1)
                if bt_tensor.ndim < 2
                else bt_tensor.detach().to("cpu", dtype=torch.int64)
            )
            if bt_rows.numel() > 0:
                row_kv = kv_lens if (kv_lens is not None and len(kv_lens) == bt_rows.shape[0]) else None
                for r_idx, row_vals in enumerate(bt_rows.tolist()):
                    active_blocks = (
                        min(len(row_vals), (int(row_kv[r_idx]) + block_size - 1) // block_size)
                        if row_kv is not None
                        else len(row_vals)
                    )
                    for blk in row_vals[:active_blocks]:
                        if blk < 0 or blk >= num_blocks_alloc:
                            raise ValueError(
                                f"block_tables index out of range [0, {num_blocks_alloc}): {blk}"
                            )
                    for blk in row_vals[active_blocks:]:
                        if blk != -1 and (blk < 0 or blk >= num_blocks_alloc):
                            raise ValueError(
                                f"block_tables index out of range [0, {num_blocks_alloc}): {blk}"
                            )

        if getattr(info, "slot_mapping", None) is not None:
            sm_cpu = info.slot_mapping.detach().to("cpu", dtype=torch.int64).reshape(-1)
            if sm_cpu.numel() > 0:
                min_s, max_s = int(sm_cpu.min().item()), int(sm_cpu.max().item())
                if min_s < 0 or max_s >= total_slots:
                    raise ValueError(
                        f"slot_mapping out of range [0, {total_slots}): [{min_s}, {max_s}]"
                    )

        pos_cpu = positions.detach().to("cpu", dtype=torch.int64).reshape(-1)
        if pos_cpu.numel() > 0:
            min_p, max_p = int(pos_cpu.min().item()), int(pos_cpu.max().item())
            if min_p < 0 or max_p >= total_slots:
                raise ValueError(
                    f"positions out of range [0, {total_slots}): [{min_p}, {max_p}]"
                )

        if getattr(info, "index_rope_positions", None) is not None:
            rope_limit = total_slots
            if getattr(info, "index_cos_sin_cache", None) is not None:
                rope_limit = int(info.index_cos_sin_cache.shape[0])
            elif getattr(getattr(self, "state", None), "index_rope", None) is not None:
                rope_limit = int(self.state.index_rope.shape[0])
            irp_cpu = info.index_rope_positions.detach().to("cpu", dtype=torch.int64).reshape(-1)
            if irp_cpu.numel() > 0:
                min_r, max_r = int(irp_cpu.min().item()), int(irp_cpu.max().item())
                if min_r < 0 or max_r >= rope_limit:
                    raise ValueError(
                        f"index_rope_positions out of range [0, {rope_limit}): [{min_r}, {max_r}]"
                    )

    def _graph_cache_key(self, ids, info):
        base = graph_cache_key(ids, info)
        plan = getattr(self, "runtime_plan", None)
        plan_key = plan.cache_key() if plan is not None else None
        return (self.ep_size, self.ep_rank, *base[:-1], plan_key, base[-1])

    def prepare_forward_graph(self, input_ids, positions, *, info,
                              intermediate_tensors=None, inputs_embeds=None,
                              dump=False):
        """Prepare a target graph without submitting it and return its compile report."""
        return self.forward(
            input_ids,
            positions,
            info=info,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            dump=dump,
            _prepare_only=True,
        )

    def forward(self, input_ids, positions, *, info=None, dump_dir=None, callback_path=None,
                intermediate_tensors=None, inputs_embeds=None, dump=False, _prepare_only=False):
        if getattr(self, "_closed", False):
            raise RuntimeError("TD runtime is closed")
        if not hasattr(self, "_replay_binding_signatures"):
            self._replay_binding_signatures = {}
        self._validate_forward_inputs(input_ids, positions, intermediate_tensors, inputs_embeds)
        automatic = info is None
        info = self.state.batch(positions) if automatic else info
        self._validate_kv_batch_bounds(positions, info)
        dump_enabled = bool(dump or dump_dir)
        local_key = self._graph_cache_key(input_ids, info)
        collective_lookup_key = (local_key, dump_enabled)
        layout_key = (local_key[:-1], dump_enabled)
        key = self._collective_keys.get(collective_lookup_key)
        collective_layout = collective_binding = None
        if self.args.tp_size > 1 or getattr(self, "ep_size", 1) > 1:
            # Only a collectively sealed graph set can skip the rendezvous.
            collective_layout, collective_binding = ("target", layout_key), local_key[-1]
            key = self.cache.static_graph_key(collective_lookup_key)
            if key is None:
                key = self.communication.graph_cache_key(
                    collective_layout, collective_binding, self.cache)
        elif key is None:
            key = layout_key
        entry = self.cache.entries.get(key)
        if entry is None:
            self._replay_inputs.pop(key, None)
            self._replay_binding_signatures.pop(key, None)
            replay = None
        else:
            replay = self._replay_inputs.get(key)
        if replay is None:
            replay_inputs = (input_ids, positions, info, intermediate_tensors, inputs_embeds)
        else:
            current_inputs = (input_ids, positions, info, intermediate_tensors, inputs_embeds)
            local_needs_recapture = False
            local_error = None
            applied = None
            try:
                applied = replay.apply(current_inputs)
            except ValueError as err:
                if (self.cache.static_keys is None and
                        ("captured replay input storage or layout changed" in str(err) or
                         "captured persistent cache storage or layout changed" in str(err))):
                    local_needs_recapture = True
                else:
                    local_error = err
            needs_recapture = local_needs_recapture
            if (collective_layout is not None and
                    (local_error is not None or self.cache.static_keys is None) and
                    callable(sync_fn := getattr(self.communication, "sync_recapture", None))):
                if "error" in inspect.signature(sync_fn).parameters:
                    synced = sync_fn(
                        local_needs_recapture,
                        error=str(local_error) if local_error is not None else None,
                    )
                else:
                    synced = sync_fn(local_needs_recapture)
                if isinstance(synced, bool):
                    needs_recapture = synced
            if local_error is not None:
                raise local_error
            if needs_recapture:
                self.cache.discard(key)
                self._replay_inputs.pop(key, None)
                self._replay_binding_signatures.pop(key, None)
                self._collective_keys = {
                    local: collective for local, collective in self._collective_keys.items()
                    if collective != key
                }
                entry = None
                replay = None
                replay_inputs = current_inputs
            else:
                fixed_ids, fixed_positions, fixed_info, fixed_intermediate, fixed_embeds = applied
                binding = local_key[-1]
                if self._replay_binding_signatures.get(key) != binding:
                    entry.builder.update_external_addrs(
                        _cache_binding_pairs(fixed_info, info), allow_unused=True)
                    self._replay_binding_signatures[key] = binding
                replay_inputs = current_inputs
                input_ids, positions, info, intermediate_tensors, inputs_embeds = fixed_ids, fixed_positions, fixed_info, fixed_intermediate, fixed_embeds
        # Full binding signatures are needed only for a new capture.  A stable
        # replay already passed its input contracts and current pool layout
        # and address checks above.
        entry = self.cache.entries.get(key)
        if entry is None:
            bindings = (external_signature(input_ids, positions, info),
                        _tensor_signature(intermediate_tensors),
                        _tensor_signature(inputs_embeds))
            builder = self._builder()
            try:
                model, logits = self._capture_forward(
                    builder, input_ids, info, intermediate_tensors=intermediate_tensors,
                    inputs_embeds=inputs_embeds, dump=dump_enabled)
                builder.compile_pipeline(dump_dir, outputs=(logits,))
                outputs = {name: builder.resolve(value) for name, value in self.context.outputs.items()}
                entry = GraphEntry(
                    builder, outputs, bindings, model=model,
                    owners=(input_ids, positions, info, intermediate_tensors, inputs_embeds),
                    collective_key=key if collective_layout is not None else None)
                evicted_key = self.cache.put(key, entry)
                if evicted_key is not None:
                    self._replay_inputs.pop(evicted_key, None)
                    self._replay_binding_signatures.pop(evicted_key, None)
                    for local, collective in tuple(self._collective_keys.items()):
                        if collective == evicted_key:
                            self._collective_keys.pop(local, None)
                self.model = model
                self._replay_binding_signatures[key] = local_key[-1]
            except Exception:
                self._replay_inputs.pop(key, None)
                self._replay_binding_signatures.pop(key, None)
                builder.close()
                raise
        elif dump_dir:
            entry.builder.write_dump_artifacts(dump_dir)
        if replay is None:
            self._replay_inputs[key] = _ReplayPlan(replay_inputs)
            self._replay_binding_signatures.setdefault(key, local_key[-1])
        if collective_layout is not None and self.cache.static_keys is None:
            self._collective_keys = {local: collective for local, collective in self._collective_keys.items()
                                     if collective != key}
            self._collective_keys[collective_lookup_key] = key
        if not _prepare_only:
            try:
                entry.builder.run_pipeline(
                    device_id=self.context.device.index or 0,
                    callback_path=callback_path,
                )
            except Exception as exc:
                if self.cache.static_keys is not None:
                    # Leave Session teardown to the supervisor. Closing here
                    # can wait on device collectives before failure propagates.
                    raise self.cache.invalidate_static("target graph launch failed") from exc
                self.cache.discard(key)
                self._collective_keys = {
                    local: collective for local, collective in self._collective_keys.items()
                    if collective != key
                }
                if self.communication.world_size > 1:
                    self.communication.invalidate_graph_cache_keys()
                self._replay_inputs.pop(key, None)
                self._replay_binding_signatures.pop(key, None)
                self.last_outputs, self.last_builder = {}, None
                self.model = None
                raise
        if automatic and not _prepare_only:
            self.state.length += input_ids.numel()
        self.last_outputs, self.last_builder = entry.outputs, entry.builder
        self.model = entry.model
        if _prepare_only:
            return entry.builder.compilation_report()
        return entry.outputs["logits"]

    def dump_outputs(self, directory):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        for name, value in self.last_outputs.items():
            torch.save(value.detach().cpu(), root / (name + ".pt"))
        (root / "bindings.json").write_text(json.dumps(self.context.binding_report(), indent=2), encoding="utf-8")
        (root / "config.json").write_text(json.dumps(asdict(self.args), indent=2), encoding="utf-8")
        (root / "reference.json").write_text(json.dumps({"reference_commit": REFERENCE_COMMIT}, indent=2), encoding="utf-8")

    def dump_layer_outputs(self, directory):
        """BlockRT-compatible name for the TD semantic-output dump."""
        self.dump_outputs(directory)

    def close(self):
        # Captured communication buffers must be released before the shared
        # heap is finalized, including buffers owned by the MTP runners.
        self._closed = True
        self._clear_graph_cache(closing=True)
        self.context.outputs.clear()
        self.context.retained_outputs.clear()
        self.context.scratch.clear()
        self.communication.close()
        self._mtp_runner = self._mtp_phase_runner = None
        self._mtp_proposer = self._mtp_phase_proposer = None
        self.mtp_model = None
        self.model = None
        self.context.bound.clear()
        self.context.weights.clear()
        self.last_outputs, self.last_builder = {}, None
        self.launch_plan_cache.clear()

    def clear_graph_cache(self):
        """Drop dynamic graph captures. Sealed runtimes require group teardown."""
        self.cache.require_mutable()
        if self._mtp_runner is not None:
            self._mtp_runner.graph_cache.require_mutable()
        self._clear_graph_cache(closing=False)

    def _clear_graph_cache(self, *, closing):
        if closing:
            self.cache.close()
        else:
            self.cache.clear()
        self._collective_keys.clear()
        self.mtp_cache.clear()
        self._replay_inputs.clear()
        self.plan_cache.clear()
        self._replay_binding_signatures.clear()
        self._mtp_indices.clear()
        # The compatibility phase runner delegates to this same sequence runner.
        if self._mtp_runner is not None:
            if closing:
                self._mtp_runner.close()
            else:
                self._mtp_runner.clear()
        if self.communication.world_size > 1:
            self.communication.invalidate_graph_cache_keys()
        self.last_outputs, self.last_builder = {}, None
        self.model = self.mtp_model = None

    def load_weights(self, weights, *, include_mtp=False):
        """Replace runtime parameters through the TD checkpoint contract.

        Unlike BlockRT's eager ``weight_dict`` loader this method keeps the
        graph's already-declared parameter names and binds the supplied logical
        tensors through ``RuntimeContext``.  Existing captures are discarded
        because their external parameter addresses are no longer valid.
        """
        if not isinstance(weights, dict):
            raise TypeError("weights must be a mapping of checkpoint tensors")
        if self._mtp_only:
            raise RuntimeError("reload MTP-only weights through Glm52MTPMegaKernel.load_weights")
        had_mtp = self.mtp_args is not None
        self.clear_graph_cache()
        self.weights_rank_local = True
        infer_mlp_quantization(weights, self.args, rank_local=True)
        self.context.weights = dict(weights)
        self.context.parameters.clear()
        self.context.bound.clear()
        self.context.consumed.clear()
        self.context.derived_sources.clear()
        self.model = None
        self.mtp_model = None
        self.mtp_args = self.args if had_mtp else None
        self._release_checkpoint_sources()
        self._mtp_runner = self._mtp_phase_runner = None
        self._mtp_proposer = self._mtp_phase_proposer = None

    def mtp_load_weights(self, weight_dict, *, model_args=None):
        """Load a BlockRT/SGLang MTP shard without rebuilding the target model.

        The target graph and the NextN graph have different parameter roots.
        BlockRT exposes ``model.decoder``/``model.shared_head`` while the TD
        graph keeps those objects under the absolute MTP layer id.  Translate
        those public names once, retain the target ``RuntimeContext`` and let
        the normal MTP capture path bind the translated tensors.
        """
        if not isinstance(weight_dict, dict):
            raise TypeError("weight_dict must be a mapping of checkpoint tensors")
        if self.mtp_args is not None:
            raise RuntimeError(
                "MTP weights are already bound; call clear_graph_cache() and "
                "recreate the runtime before loading a different MTP shard")
        mtp_args = copy.deepcopy(self.args) if model_args is None else model_args
        mapped = prepare_mtp_weights(weight_dict, mtp_args)
        infer_mlp_quantization(
            mapped, mtp_args, rank_local=True,
            layer_ids=range(mtp_args.num_hidden_layers,
                            mtp_args.num_hidden_layers + mtp_args.num_nextn_predict_layers))
        self.clear_graph_cache()
        self.context.weights.update(mapped)
        self.mtp_model = None
        self.mtp_args = mtp_args
        self._release_checkpoint_sources()
        from .modules.glm5_2_mtp_graph import Glm52MTPGraphRunner
        self._mtp_runner = Glm52MTPGraphRunner(None, runtime=self,
                                               cache_capacity=self.mtp_cache.capacity)
        self._mtp_phase_proposer = None
        self._mtp_phase_runner = None
        return self.mtp_model

    def run_mtp_sequence(self, first_batch_info, input_ids, positions,
                         target_hidden_states, token_indices_to_sample,
                         num_spec_steps, next_batch_infos=None,
                         return_step_logits=False, **kwargs):
        """Reference-compatible name for TD's captured recurrent MTP path."""
        if getattr(self, "_closed", False):
            raise RuntimeError("TD runtime is closed")
        if self.mtp_args is None:
            raise RuntimeError("call mtp_load_weights() before running MTP")
        if num_spec_steps <= 0:
            raise ValueError("num_spec_steps must be positive")
        self._validate_mtp_inputs(input_ids, positions, target_hidden_states)
        if (token_indices_to_sample.ndim != 1 or
                token_indices_to_sample.dtype != torch.int64 or
                token_indices_to_sample.device != input_ids.device):
            raise ValueError("token_indices_to_sample must be a device-local int64 vector")
        if set(kwargs) - {"dump_dir", "callback_path", "position_zero"}:
            raise TypeError(f"unsupported MTP options: {sorted(kwargs)}")
        if self._mtp_runner is None:
            from .modules.glm5_2_mtp_graph import Glm52MTPGraphRunner
            self._mtp_runner = Glm52MTPGraphRunner(
                None, runtime=self, cache_capacity=self.mtp_cache.capacity)
        return self._mtp_runner(
            first_batch_info, input_ids, positions, target_hidden_states,
            token_indices_to_sample, num_spec_steps,
            next_batch_infos=next_batch_infos,
            return_step_logits=return_step_logits,
            position_zero=kwargs.pop("position_zero", None),
            dump_dir=kwargs.pop("dump_dir", None),
            callback_path=kwargs.pop("callback_path", None))

    def prepare_mtp_sequence(self, first_batch_info, input_ids, positions,
                             target_hidden_states, token_indices_to_sample,
                             num_spec_steps, *, next_batch_infos=None,
                             return_step_logits=False, position_zero=None, dump=False):
        """Prepare the same MTP Session used by replay, without launching it."""
        if getattr(self, "_closed", False):
            raise RuntimeError("TD runtime is closed")
        if self.mtp_args is None:
            raise RuntimeError("call mtp_load_weights() before preparing MTP")
        self._validate_mtp_inputs(input_ids, positions, target_hidden_states)
        if (token_indices_to_sample.ndim != 1 or
                token_indices_to_sample.dtype != torch.int64 or
                token_indices_to_sample.device != input_ids.device):
            raise ValueError("token_indices_to_sample must be a device-local int64 vector")
        from .modules.glm5_2_mtp_graph import Glm52MTPGraphRunner
        if self._mtp_runner is None:
            self._mtp_runner = Glm52MTPGraphRunner(
                None, runtime=self, cache_capacity=self.mtp_cache.capacity)
        runner = self._mtp_runner
        return runner.prepare(
            first_batch_info, input_ids, positions, target_hidden_states,
            token_indices_to_sample, num_spec_steps, next_batch_infos=next_batch_infos,
            return_step_logits=return_step_logits, position_zero=position_zero,
            dump=dump)

    def _validate_mtp_inputs(self, input_ids, positions, hidden):
        if input_ids.ndim != 1 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must be an integer vector")
        if positions.shape != input_ids.shape or positions.dtype not in (torch.int32, torch.int64):
            raise ValueError("positions must match input_ids")
        if hidden.ndim != 2 or tuple(hidden.shape) != (input_ids.numel(), self.mtp_args.hidden_size):
            raise ValueError("previous hidden states must have [tokens,hidden_size] shape")
        if any(t.device != self.context.device for t in (input_ids, positions, hidden)):
            raise ValueError("MTP inputs must already reside on the runtime device")
        if hidden.dtype != torch.bfloat16:
            raise ValueError("MTP hidden states must be BF16")

    def forward_mtp_sequence(self, phase, first_batch_info, input_ids, positions,
                             previous_hidden_states, num_forward_steps,
                             next_batch_infos=None, **kwargs):
        """Run the recurrent SGLang MTP suffix with implicit all-row sampling."""
        if phase != "mtp_decode":
            raise ValueError(f"MTP sequence requires phase='mtp_decode', got {phase!r}")
        if previous_hidden_states.ndim != 2 or previous_hidden_states.shape[0] != input_ids.numel():
            raise ValueError("previous_hidden_states must match flattened input_ids")
        indices = self._mtp_sample_indices(input_ids)
        return self.run_mtp_sequence(
            first_batch_info, input_ids, positions, previous_hidden_states,
            indices, num_forward_steps, next_batch_infos=next_batch_infos,
            **kwargs)

    def _mtp_sample_indices(self, input_ids):
        key = (int(input_ids.numel()), input_ids.device)
        indices = self._mtp_indices.get(key)
        if indices is None:
            indices = torch.arange(input_ids.numel(), dtype=torch.int64,
                                   device=input_ids.device)
            self._mtp_indices[key] = indices
        return indices

    def forward_mtp_phase(self, phase, batch_info, input_ids, positions,
                          previous_hidden_states, prev_dsa_topk_indices=None,
                          capture_dsa_topk_indices=False, **kwargs):
        """Hidden-only one-step MTP API; sampling remains owned by SGLang."""
        del prev_dsa_topk_indices
        if capture_dsa_topk_indices:
            raise ValueError("TD MTP phase does not export DSA top-k indices")
        # Golden treats phase as scheduler metadata; single-step sequence
        # defines the graph and returns every flattened input row.
        del phase
        if previous_hidden_states.ndim != 2 or previous_hidden_states.shape[0] != input_ids.numel():
            raise ValueError("previous_hidden_states must match flattened input_ids")
        if self.mtp_args is None:
            raise RuntimeError("call mtp_load_weights() before running MTP")
        self._validate_mtp_inputs(input_ids, positions, previous_hidden_states)
        if set(kwargs) - {"position_zero", "dump_dir", "callback_path"}:
            raise TypeError(f"unsupported MTP phase options: {sorted(kwargs)}")
        from .modules.glm5_2_mtp import Glm52MTPPhaseOutput
        output = self.forward_mtp_sequence(
            "mtp_decode", batch_info, input_ids, positions,
            previous_hidden_states, 1, **kwargs)
        return Glm52MTPPhaseOutput(output.final_hidden_states[:input_ids.numel()], None)

    def propose(self, input_ids, positions, target_hidden, *, steps=1, sample_indices=None,
                return_step_logits=False, dump_dir=None, callback_path=None,
                first_batch_info=None, next_batch_infos=None):
        """Capture and cache the complete recurrent MTP chain, as in blockrt.

        Every metadata object is caller owned and must reference MTP caches.
        Cache hits update the captured input buffers before replaying.
        """
        if steps < 0:
            raise ValueError("MTP steps must be nonnegative")
        if sample_indices is None:
            raise ValueError("provide stable token_indices_to_sample")
        if steps == 0:
            from .modules.glm5_2_mtp import Glm52MTPDraftOutput
            return Glm52MTPDraftOutput(
                torch.empty((sample_indices.numel(), 0), dtype=torch.int32,
                            device=input_ids.device),
                target_hidden.index_select(0, sample_indices),
                positions.index_select(0, sample_indices), None,
                () if return_step_logits else None)
        if first_batch_info is None or (steps > 1 and len(next_batch_infos or ()) < steps - 1):
            raise ValueError("provide first_batch_info and every later MTP metadata object")
        if self.mtp_args is None:
            raise RuntimeError("call mtp_load_weights() before running MTP")
        return self.run_mtp_sequence(
            first_batch_info, input_ids, positions, target_hidden,
            sample_indices, steps, next_batch_infos=next_batch_infos,
            return_step_logits=return_step_logits, dump_dir=dump_dir,
            callback_path=callback_path)
