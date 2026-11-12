"""GLM5.2 capture, FIFO graph ownership and reference external-buffer contract."""
from collections import OrderedDict
from dataclasses import asdict, dataclass, fields, replace
import json
import os
from pathlib import Path
import tempfile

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
from .memory import GraphStorage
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

    def cache_key(self):
        return (
            self.callback,
            bool(self.static_fusion),
            int(self.num_experts),
            int(self.skip_steps),
            int(self.moe_experts_per_tile),
            tuple(self.fusion_groups),
        )

    def for_graph(self, *, has_moe, native_expert_lanes=True):
        """Fix the callback ABI before configuring graph dependencies/storage."""
        if self.callback is not None:
            return self
        callback = ("libskip_inactive_callback.so" if has_moe and native_expert_lanes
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
                    "MEGA_KERNEL_HOME is required to resolve the Golden callback "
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
                "callback_path differs from the Golden callback configured for "
                f"this captured graph: {path} != {configured}"
            )
        if not configured.is_file():
            raise FileNotFoundError(
                f"Golden callback is missing: {configured}; build/install "
                f"{self.callback} in MEGA_KERNEL_HOME"
            )
        return str(configured)


_ROUTING_REFRESH_OPS = ("ascendc_moe_init_routing_v3",
                        "grouped_matmul_w4a8_swiglu_quant",
                        "ascendc_moe_sort_expertidx_and_token_count",
                        "ascendc_grouped_matmul_down", "ascendc_grouped_matmul_gateup_swiglu",
                        "ascendc_moe_finalize_routing_v2", "grouped_matmul_w4a8")


def load_model_args(checkpoint, *, layers=None, tp_size=1, tp_rank=0):
    raw = json.loads((Path(checkpoint) / "config.json").read_text(encoding="utf-8"))
    names = {field.name for field in fields(ModelArgsGLM5)}
    values = {key: value for key, value in raw.items() if key in names}
    if "num_hidden_layers" not in values:
        raise ValueError("checkpoint must specify num_hidden_layers")
    if layers is not None:
        if not 0 < layers <= int(values["num_hidden_layers"]):
            raise ValueError("layers must be within the checkpoint range")
        values["num_hidden_layers"] = layers
    values.update(tp_size=tp_size, tp_rank=tp_rank)
    return ModelArgsGLM5(**values)


class RuntimeModelBuilder(RuntimeProviderBuilder):
    """One captured graph, including provider-supplied communication nodes."""

    def __init__(self, *, context, communication, hardware="950", prune=True,
                 op_backends=None, world_size=1, rank=0, runtime_plan=None,
                 export_root=None, export_options=None):
        super().__init__(auto_declare=False, hardware=HardwareProfile.pinned(hardware),
                         tiling_options=TilingOptions(prune=prune), op_backends=op_backends,
                         world_size=world_size, rank=rank)
        self.context, self.communication = context, communication
        self.runtime_plan = runtime_plan or RuntimePlan()
        self.export_root = Path(export_root).resolve() if export_root is not None else None
        self.export_options = dict(export_options or {})
        self.storage = None
        self._compiled = False

    def _register_op(self, op_type, io_tensors, **kwargs):
        op_id = super()._register_op(op_type, io_tensors, **kwargs)
        if op_type in _ROUTING_REFRESH_OPS:
            inputs, _ = io_tensors
            if op_type == "ascendc_moe_sort_expertidx_and_token_count":
                ranges = [(len(inputs), inputs[0].numel() * 4)]
            elif "grouped_matmul" in op_type:
                ranges = [(i, inputs[i].numel() * inputs[i].element_size()) for i in (2, 5)]
            elif op_type == "ascendc_moe_finalize_routing_v2":
                ranges = [(1, inputs[1].numel() * inputs[1].element_size())]
            else:
                ranges = [(3, inputs[3].numel() * inputs[3].element_size())]
            self.set_task_cache_refresh(op_id, ranges)
        return op_id

    def compile_pipeline(self, dump_dir=None, *, outputs=()):
        if self._compiled:
            return
        self.runtime_plan = self.runtime_plan.for_graph(
            has_moe=bool(self._inactive_expert_groups),
            native_expert_lanes=all(
                self._op_table[op].op_type.startswith("ascendc_")
                or (op == down and self._op_table[op].op_type == "grouped_matmul_w4a8")
                for _, up, down in self._inactive_expert_groups
                for op in range(up, down + 1)),
        )
        self._callback_metadata = self.configure_inactive_expert_dispatch(
            Path(self.runtime_plan.callback).name == "libskip_inactive_callback.so")
        if self._inactive_experts_enabled:
            for name in ("num_experts", "skip_steps", "moe_experts_per_tile"):
                configured = getattr(self.runtime_plan, name)
                default = getattr(RuntimePlan(), name)
                if configured != default and configured != self._callback_metadata[name]:
                    raise ValueError(f"RuntimePlan.{name} differs from the captured expert graph")
        elif (self.runtime_plan.num_experts or self.runtime_plan.skip_steps or
              self.runtime_plan.moe_experts_per_tile != 1):
            raise ValueError("expert callback metadata requires libskip_inactive_callback.so")
        # Golden pins only explicit graph outputs in normal mode. Semantic
        # boundaries become retained storage only for a dump capture; keeping
        # every context output pinned during ordinary execution changes the
        # allocator/lifetime contract and prevents the same reuse decisions.
        retained = list(outputs) + list(self.context.retained_outputs)
        if self.context.dump:
            retained.extend(self.context.allocations)
        self.storage = GraphStorage(self, self.context.allocations, retained,
                                    device=self.context.device, shared=self._shared)
        if dump_dir:
            root = Path(dump_dir)
            root.mkdir(parents=True, exist_ok=True)
            self.save_opgraph(str(root / "opgraph.bin"))
            self.save_tilegraph(str(root / "tilegraph.bin"))
            from .visualize import tiling_report_json
            (root / "tiling.json").write_text(json.dumps(tiling_report_json(self), indent=2), encoding="utf-8")
            (root / "memory.json").write_text(json.dumps(self.storage.report, indent=2), encoding="utf-8")
        try:
            directory = None
            if self.export_root is not None:
                self.export_root.mkdir(parents=True, exist_ok=True)
                directory = tempfile.mkdtemp(prefix="graph-", dir=self.export_root)
            compile_exported(self, options=self.export_options, directory=directory)
            self._compiled = True
        except Exception:
            self.close()
            raise

    def resolve(self, tensor):
        if self.storage is None:
            raise RuntimeError("graph storage has not been materialized")
        return self.storage.resolve(tensor)

    def run_pipeline(self, *, device_id=0, callback_path=None):
        if not self._compiled:
            raise RuntimeError("compile the captured graph before running it")
        callback_path = self.runtime_plan.resolve_callback(callback_path)
        # Host extension compilation/loading is part of rank readiness too.
        # Finish it before the rendezvous, not after peers start collectives.
        from ...driver import MegaKernelDriver
        MegaKernelDriver()
        # The driver launches on its own stream. Finish Torch's input/weight
        # initialization before that stream can read external addresses.
        if self.context.device.type == "npu":
            torch.npu.synchronize(self.context.device)
        if self._world_size > 1:
            # Compilation may finish at different times on each rank. Do not
            # start device-side collectives while a peer is still compiling.
            self.communication.barrier()
        if self.runtime_plan.static_fusion:
            raise NotImplementedError(
                "static fusion is reserved in RuntimePlan but is not implemented "
                "by the TD driver"
            )
        if self.runtime_plan.fusion_groups:
            raise NotImplementedError("fusion groups are not implemented by the TD driver")
        self.run(
            device_id=device_id,
            callback_path=callback_path,
            **self._callback_metadata,
        )

    def close(self):
        try:
            self.finalize()
        finally:
            if self.storage is not None:
                self.storage.close()
                self.storage = None
            self._compiled = False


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


def graph_cache_key(ids, info):
    """Same runtime fields as blockrt compute_graph_cache_key (no KV values)."""
    batch = int(getattr(info, "batch_size", None) or 1)
    count = int(ids.shape[0])
    return (batch, count // batch, int(info.num_blocks or 0),
            int(info.mask_type or 0), count)


def external_signature(ids, positions, info):
    """A captured graph owns bindings, not copies of changing external inputs."""
    return (_tensor_signature(ids), _tensor_signature(positions),
            tuple((f.name, _tensor_signature(getattr(info, f.name))) for f in fields(info)
                  if getattr(info, f.name) is not None))


class GraphEntry:
    def __init__(self, builder, outputs, bindings):
        self.builder, self.outputs, self.bindings = builder, outputs, bindings

    def close(self):
        # Golden's ModelCache owns the graph object until eviction.  Releasing
        # the TD equivalent must therefore close GraphStorage first and drop
        # every Python reference which can keep an address-bound buffer alive.
        builder, self.builder = self.builder, None
        try:
            if builder is not None:
                builder.close()
        finally:
            self.outputs.clear()
            self.bindings = None


class ModelCache:
    """Reference FIFO model cache, default capacity 16; hits do not promote."""
    def __init__(self, capacity=16):
        if capacity < 1:
            raise ValueError("cache capacity must be positive")
        self.capacity, self.entries = int(capacity), OrderedDict()

    def get(self, key, bindings):
        entry = self.entries.get(key)
        if entry is not None and entry.bindings != bindings:
            raise ValueError("cached graph binds external addresses; update the original buffers in place")
        return entry

    def put(self, key, entry):
        old = self.entries.pop(key, None)
        if old is not None and old is not entry:
            old.close()
        while len(self.entries) >= self.capacity:
            _, evicted = self.entries.popitem(last=False)
            evicted.close()
        self.entries[key] = entry

    def discard(self, key):
        entry = self.entries.pop(key, None)
        if entry is not None:
            entry.close()

    def __len__(self):
        return len(self.entries)

    def clear(self):
        for entry in self.entries.values():
            entry.close()
        self.entries.clear()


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
                 export_root=None, export_options=None):
        if args.tp_size > 1:
            import torch.distributed as dist
            if not dist.is_initialized() or (dist.get_world_size(tp_group), dist.get_rank(tp_group)) != (args.tp_size, args.tp_rank):
                raise ValueError("TP process group must match model configuration")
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
        if self.runtime_plan.static_fusion:
            raise NotImplementedError(
                "static fusion is reserved in RuntimePlan but is not implemented "
                "by the TD driver"
            )
        self.op_backends = dict(op_backends or {})
        self.communication = SymmetricMemory(args.tp_rank, args.tp_size, device, group=tp_group)
        try:
            if args.tp_size > 1:
                self.communication.initialize()
            local_weights = dict(weights) if self.weights_rank_local else shard_weights(weights, args)
            self.context = RuntimeContext(local_weights,
                                          device=device,
                                          workspace_bytes=workspace_bytes)
            self.context.symmetric_allocator = self.communication.allocate
            self.cache, self.mtp_cache = ModelCache(cache_entries), ModelCache(cache_entries)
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
                        include_mtp=False, **kwargs):
        if path is None:
            path = DEFAULT_MODEL_PATH
        if not path:
            raise ValueError("provide checkpoint path or set GLM52_MODEL_PATH")
        args = load_model_args(path, layers=layers, tp_size=tp_size, tp_rank=tp_rank)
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
        return RuntimeModelBuilder(context=self.context, hardware=self.hardware, prune=self.prune,
                                   communication=self.communication, op_backends=self.op_backends,
                                   world_size=self.args.tp_size, rank=self.args.tp_rank,
                                   runtime_plan=self.runtime_plan,
                                   export_root=self.export_root,
                                   export_options=self.export_options)

    def forward(self, input_ids, positions, *, info=None, dump_dir=None, callback_path=None):
        if self._mtp_only:
            raise RuntimeError("MTP-only runtime has no target forward; use forward_mtp_phase/sequence")
        if input_ids.ndim != 1 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must be an integer vector")
        if positions.shape != input_ids.shape or positions.dtype not in (torch.int32, torch.int64):
            raise ValueError("positions must match input_ids")
        if input_ids.device != self.context.device or positions.device != self.context.device:
            raise ValueError("external inputs must already reside on the runtime device")
        automatic = info is None
        info = self.state.batch(positions) if automatic else info
        key = graph_cache_key(input_ids, info)
        bindings = external_signature(input_ids, positions, info)
        # Keep the cache identity equal to Golden's graph_cache_key.  Dumping
        # is a process-wide capture mode in Golden; it is not a second graph
        # configuration and must not create an aliasing cache entry here.
        entry = self.cache.get(key, bindings)
        if entry is None:
            builder = self._builder()
            try:
                with self.context.capture(dump=bool(dump_dir)):
                    model = Glm52MegaModel(builder, self.args, run_attention=True)
                    logits = model(info, input_ids)
                builder.compile_pipeline(dump_dir, outputs=(logits,))
                outputs = {name: builder.resolve(value) for name, value in self.context.outputs.items()}
                entry = GraphEntry(builder, outputs, bindings)
                self.cache.put(key, entry)
                self.model = model
            except Exception:
                builder.close()
                raise
        try:
            entry.builder.run_pipeline(
                device_id=self.context.device.index or 0,
                callback_path=callback_path,
            )
        except Exception:
            self.cache.discard(key)
            self.last_outputs, self.last_builder = {}, None
            raise
        if automatic:
            self.state.length += input_ids.numel()
        self.last_outputs, self.last_builder = entry.outputs, entry.builder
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
        self.clear_graph_cache()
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

    def clear_graph_cache(self):
        """Drop captured target and MTP graphs, matching BlockRT's API."""
        self.cache.clear()
        self.mtp_cache.clear()
        self._mtp_indices.clear()
        for name in ("_mtp_runner", "_mtp_phase_runner"):
            runner = getattr(self, name, None)
            if runner is not None:
                runner.clear()
        self.last_outputs, self.last_builder = {}, None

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
        mtp_args = model_args or self.args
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
        if self.mtp_args is None:
            raise RuntimeError("call mtp_load_weights() before running MTP")
        if num_spec_steps <= 0:
            raise ValueError("num_spec_steps must be positive")
        self._validate_mtp_inputs(input_ids, positions, target_hidden_states)
        if (token_indices_to_sample.ndim != 1 or
                token_indices_to_sample.dtype != torch.int64 or
                token_indices_to_sample.device != input_ids.device):
            raise ValueError("token_indices_to_sample must be a device-local int64 vector")
        if set(kwargs) - {"dump_dir", "callback_path"}:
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
            dump_dir=kwargs.pop("dump_dir", None),
            callback_path=kwargs.pop("callback_path", None))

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
        key = (int(input_ids.numel()), input_ids.device)
        indices = self._mtp_indices.get(key)
        if indices is None:
            indices = torch.arange(input_ids.numel(), dtype=torch.int64,
                                   device=input_ids.device)
            self._mtp_indices[key] = indices
        return self.run_mtp_sequence(
            first_batch_info, input_ids, positions, previous_hidden_states,
            indices, num_forward_steps, next_batch_infos=next_batch_infos,
            **kwargs)

    def forward_mtp_phase(self, phase, batch_info, input_ids, positions,
                          previous_hidden_states, prev_dsa_topk_indices=None,
                          capture_dsa_topk_indices=False, **kwargs):
        """Hidden-only one-step MTP API; sampling remains owned by SGLang."""
        del prev_dsa_topk_indices
        if capture_dsa_topk_indices:
            raise ValueError("TD MTP phase does not export DSA top-k indices")
        if phase not in ("mtp_decode", "mtp_prefill"):
            raise ValueError(f"unsupported MTP phase {phase!r}")
        if previous_hidden_states.ndim != 2 or previous_hidden_states.shape[0] != input_ids.numel():
            raise ValueError("previous_hidden_states must match flattened input_ids")
        if self.mtp_args is None:
            raise RuntimeError("call mtp_load_weights() before running MTP")
        self._validate_mtp_inputs(input_ids, positions, previous_hidden_states)
        if set(kwargs) - {"position_zero", "dump_dir", "callback_path"}:
            raise TypeError(f"unsupported MTP phase options: {sorted(kwargs)}")
        from .modules.glm5_2_mtp_graph import Glm52MTPPhaseGraphRunner
        if self._mtp_phase_runner is None:
            self._mtp_phase_runner = Glm52MTPPhaseGraphRunner(
                None, runtime=self,
                cache_capacity=self.mtp_cache.capacity)
        return self._mtp_phase_runner.forward(
            batch_info, input_ids, positions, previous_hidden_states,
            position_zero=kwargs.pop("position_zero", None),
            dump_dir=kwargs.pop("dump_dir", None),
            callback_path=kwargs.pop("callback_path", None))

    def propose(self, input_ids, positions, target_hidden, *, steps=1, sample_indices=None,
                return_step_logits=False, dump_dir=None, callback_path=None,
                first_batch_info=None, next_batch_infos=None):
        """Capture and cache the complete recurrent MTP chain, as in blockrt.

        Every metadata object is caller owned and must reference MTP caches.
        Cache hits require updating those same input buffers in place.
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
