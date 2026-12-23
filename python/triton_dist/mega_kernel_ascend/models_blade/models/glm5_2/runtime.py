"""GLM5.2 capture and replay delegating to models_blade.engine."""
from contextlib import contextmanager
from dataclasses import asdict, fields
import json
import logging
import os
from pathlib import Path

import torch

from ...compile_utils import compile_exported  # noqa: F401
from ...engine.cache import (
    GraphEntry,
    ModelCache,
    _CACHE_BINDING_FIELDS,
    _ReplayPlan,
    _cache_binding_pairs,
    _cache_binding_signature,
    _path_value,
    _replay_input,
    _snapshot_replay_tree,
    _tensor_signature,
    graph_cache_key,
)
from ...engine.distributed_shmem import SymmetricMemory
from ...engine.session import (
    CompiledSessionBuilder,
    RuntimePlan,
    _emit_atomic_stdout,
    _trace_pipeline_stage,
)
from ...graph_cache import GraphCache
from ...inactive_experts import has_independent_moe_tiles, validate_inactive_expert_ops  # noqa: F401
from ...memory import ALIGNMENT, SHMEM_PREFIX_BYTES, canonical_tensor, storage_key, storage_offset  # noqa: F401
from ...profile_metadata import run_profiled_session
from ...tiling import HardwareProfile, TilingOptions  # noqa: F401
from .context import RuntimeContext
from .glm5_2_model import Glm52MegaModel
from .graph_builder import ShapeTensor  # noqa: F401
from .model_args import ForwardBatchInfo, ModelArgsGLM5
from .mtp_weights import prepare_mtp_weights
from .runtime_adapters import ASCENDC_DEBUG_BACKENDS, RuntimeProviderBuilder  # noqa: F401
from .weight_loader import infer_mlp_quantization, load_glm5_2_weights, shard_weights

_ASCENDC_DEBUG_BACKENDS = ASCENDC_DEBUG_BACKENDS
REFERENCE_COMMIT = "b3d366423633c05d2530e5b39a048c6b9a566ea0"
DEFAULT_MODEL_PATH = os.environ.get("GLM52_MODEL_PATH")
logger = logging.getLogger(__name__)


class RuntimeModelBuilder(CompiledSessionBuilder):
    """Backward-compatible alias subclass forwarding legacy module patch hooks."""

    def _sync_device(self):
        torch.npu.synchronize(self.context.device)

    def _run_session(self, session, stream):
        run_profiled_session(session, stream)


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
                 export_root=None, export_options=None, shmem_bytes=None,
                 disable_communication=False):
        self._disable_communication = bool(disable_communication)
        self.ep_size = int(getattr(args, "ep_size", 1))
        self.ep_rank = int(getattr(args, "ep_rank", 0))
        if self.ep_size > 1 and args.tp_size > 1:
            raise NotImplementedError("EP expert parallelism currently requires TP1")
        if self.ep_size > 1 and self._disable_communication:
            raise ValueError("disable_communication is only supported for TP simulation")
        if args.tp_size > 1 and not self._disable_communication:
            import torch.distributed as dist
            if not dist.is_initialized() or (dist.get_world_size(tp_group), dist.get_rank(tp_group)) != (args.tp_size, args.tp_rank):
                raise ValueError("TP process group must match model configuration")
        elif self.ep_size > 1:
            import torch.distributed as dist
            if (not dist.is_initialized() or dist.get_world_size() != self.ep_size
                    or dist.get_rank() != self.ep_rank):
                raise ValueError("EP process group must match model configuration")
        # Logical TP simulation keeps ``args.tp_size`` for model shapes and
        # weight sharding, but has one physical process.  The communication
        # domain must therefore also be physical; leaving world_size=8 here
        # makes planned memory and native sessions wait for seven ranks that
        # do not exist.  Real TP/EP keeps the configured collective domain.
        comm_world = (1 if self._disable_communication else
                      self.ep_size if self.ep_size > 1 else args.tp_size)
        comm_rank = 0 if self._disable_communication else (
            self.ep_rank if self.ep_size > 1 else args.tp_rank)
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
        # configured token capacity, including graphs captured after prefill.
        stage_bytes = int(capacity) * max(args.hidden_size, args.vocab_size // args.tp_size) * 2
        heap_bytes = ((SHMEM_PREFIX_BYTES + stage_bytes + ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT
        self.communication = SymmetricMemory(
            comm_rank, comm_world, device, group=tp_group,
            heap_bytes=heap_bytes if shmem_bytes is None else shmem_bytes)
        try:
            if comm_world > 1 and not self._disable_communication:
                self.communication.initialize()
            local_weights = dict(weights) if self.weights_rank_local else shard_weights(weights, args)
            self.context = RuntimeContext(local_weights,
                                          device=device,
                                          workspace_bytes=workspace_bytes)
            self.plan_cache = GraphCache()
            self.cache, self.mtp_cache = ModelCache(cache_entries), ModelCache(cache_entries)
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
                                      tp_size=tp_size, tp_rank=tp_rank,
                                      ep_size=ep_size, ep_rank=ep_rank)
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
                                      export_options=self.export_options,
                                      disable_communication=self._disable_communication)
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

    def _graph_cache_key(self, ids, info):
        return graph_cache_key(ids, info)

    def prepare_forward_graph(self, input_ids, positions, *, info,
                              intermediate_tensors=None, inputs_embeds=None, dump_dir=None):
        """Cache the graph, storage and Session without executing or updating KV.

        Replay must use these caller-owned buffers, updated in place.
        Unlike prepare_forward(), this retains an executable graph.
        """
        if info is None:
            raise ValueError("graph preparation requires explicit batch metadata")
        return self.forward(
            input_ids, positions, info=info, dump_dir=dump_dir,
            intermediate_tensors=intermediate_tensors, inputs_embeds=inputs_embeds,
            _prepare_only=True)

    def forward(self, input_ids, positions, *, info=None, dump_dir=None, callback_path=None,
                intermediate_tensors=None, inputs_embeds=None, _prepare_only=False):
        """Replay explicit batches from fixed caller buffers.

        Update their contents in place. TP ranks must request the same layouts
        in the same order and clear their caches together before replacing
        storage or changing capture metadata outside the key.
        """
        automatic = info is None
        self._validate_forward_inputs(input_ids, positions, intermediate_tensors, inputs_embeds)
        if automatic:
            info = self.state.batch(positions)
        key = self._graph_cache_key(input_ids, info)
        if automatic:
            key = ("automatic", key)
        ep = self.ep_size > 1
        if ep:
            binding = _cache_binding_signature(info)
            # Match Golden/BlockRT: the key is rank-independent and local.
            key = self.communication.local_graph_cache_key(
                ("target", self.ep_size, key))
        entry = self.cache.get(key)
        if entry is None:
            builder = self._builder()
            try:
                model, logits = self._capture_forward(
                    builder, input_ids, info, intermediate_tensors=intermediate_tensors,
                    inputs_embeds=inputs_embeds, dump=bool(dump_dir))
                builder.compile_pipeline(dump_dir, outputs=(logits,))
                outputs = {name: builder.resolve(value) for name, value in self.context.outputs.items()}
                entry = GraphEntry(
                    builder, outputs, model=model,
                    owners=(input_ids, positions, info, intermediate_tensors, inputs_embeds))
                if ep:
                    entry.replay = _ReplayPlan(entry.owners)
                    entry.replay_binding = binding
                self.cache.put(key, entry)
            except Exception:
                builder.close()
                raise
        elif ep:
            _, _, fixed_info, _, _ = entry.replay.apply(
                (input_ids, positions, info, intermediate_tensors, inputs_embeds))
            if entry.replay_binding != binding:
                entry.builder.update_external_addrs(_cache_binding_pairs(fixed_info, info), allow_unused=True)
                entry.replay_binding = binding
        elif automatic:
            # PagedKVState updates its own fixed metadata before lookup.
            fixed_ids, fixed_positions, _, fixed_intermediate, fixed_embeds = entry.owners
            _replay_input(fixed_ids, input_ids)
            _replay_input(fixed_positions, positions)
            _replay_input(fixed_intermediate, intermediate_tensors)
            _replay_input(fixed_embeds, inputs_embeds)
        if _prepare_only:
            return entry.builder.compilation_report()
        try:
            entry.builder.run_pipeline(
                device_id=self.context.device.index or 0,
                callback_path=callback_path,
            )
        except Exception:
            self.cache.discard(key)
            self.last_outputs, self.last_builder = {}, None
            self.model = None
            raise
        if automatic:
            self.state.length += input_ids.numel()
        self.last_outputs, self.last_builder = entry.outputs, entry.builder
        self.model = entry.model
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
        for cache in (self.cache, self.mtp_cache):
            cache.close()
        for name in ("_mtp_runner", "_mtp_phase_runner", "_mtp_fused_extend_runner"):
            runner = getattr(self, name, None)
            if runner is not None:
                runner.graph_cache.close()
        self.clear_graph_cache()
        self.context.outputs.clear()
        self.context.retained_outputs.clear()
        self.context.scratch.clear()
        self.communication.close()
        self._mtp_runner = self._mtp_phase_runner = None
        self._mtp_fused_extend_runner = None
        self._mtp_proposer = self._mtp_phase_proposer = None
        self.mtp_model = None
        self.model = None
        self.context.bound.clear()
        self.context.weights.clear()
        self.last_outputs, self.last_builder = {}, None
        self.launch_plan_cache.clear()

    def clear_graph_cache(self):
        """Drop all captured graphs before replacing caller-owned storage."""
        self.clear_target_graph_cache()
        self.clear_mtp_graph_cache()
        self.plan_cache.clear()
        self.last_outputs, self.last_builder = {}, None

    def clear_target_graph_cache(self):
        """Retire target captures before changing their external storage."""
        if any(entry.builder is self.last_builder for entry in self.cache.entries.values()):
            self.last_outputs, self.last_builder = {}, None
        self.cache.clear()
        self.model = None

    def clear_mtp_graph_cache(self):
        """Retire MTP captures before changing their external storage."""
        self.mtp_cache.clear()
        for name in ("_mtp_runner", "_mtp_phase_runner", "_mtp_fused_extend_runner"):
            runner = getattr(self, name, None)
            if runner is not None:
                runner.clear()
        self._mtp_indices.clear()
        self.mtp_model = None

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
        if mtp_args.num_hidden_layers < self.args.num_hidden_layers:
            raise ValueError("MTP layers overlap the target layer prefix")
        mtp_ep = (int(getattr(mtp_args, "ep_size", 1)),
                  int(getattr(mtp_args, "ep_rank", 0)))
        if mtp_ep != (self.ep_size, self.ep_rank):
            raise ValueError(
                "MTP model args must match the target runtime EP configuration: "
                f"mtp={mtp_ep}, target=({self.ep_size}, {self.ep_rank})")
        mtp_tp = (int(getattr(mtp_args, "tp_size", 1)),
                  int(getattr(mtp_args, "tp_rank", 0)))
        target_tp = (int(self.args.tp_size), int(self.args.tp_rank))
        if mtp_tp != target_tp:
            raise ValueError(
                "MTP model args must match the target runtime TP configuration: "
                f"mtp={mtp_tp}, target={target_tp}")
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
        if num_spec_steps > 1 and len(next_batch_infos or ()) < num_spec_steps - 1:
            raise ValueError("next_batch_infos must contain every later MTP step")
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
                             return_step_logits=False, position_zero=None, dump_dir=None):
        """Cache executable MTP storage and Session without running the graph.

        Use the same fixed inputs and sampling indices for subsequent replay.
        """
        if self.mtp_args is None:
            raise RuntimeError("call mtp_load_weights() before preparing MTP")
        self._validate_mtp_inputs(input_ids, positions, target_hidden_states)
        if (token_indices_to_sample.ndim != 1 or
                token_indices_to_sample.dtype != torch.int64 or
                token_indices_to_sample.device != input_ids.device):
            raise ValueError("token_indices_to_sample must be a device-local int64 vector")
        if self._mtp_runner is None:
            from .modules.glm5_2_mtp_graph import Glm52MTPGraphRunner
            self._mtp_runner = Glm52MTPGraphRunner(
                None, runtime=self, cache_capacity=self.mtp_cache.capacity)
        return self._mtp_runner.prepare(
            first_batch_info, input_ids, positions, target_hidden_states,
            token_indices_to_sample, num_spec_steps, next_batch_infos=next_batch_infos,
            return_step_logits=return_step_logits, position_zero=position_zero,
            dump_dir=dump_dir)

    def forward_mtp_fused_extend(
        self, *, first_batch_info, input_ids, positions, target_hidden_states,
        token_indices_to_sample, num_spec_steps, next_batch_infos,
        return_step_logits=False, prepare_only=False, dump_dir=None,
    ):
        """Capture/replay a BS1 fused window with caller-owned fixed buffers.

        With prepare_only, create the same Session without submitting it.
        Replacing bound addresses requires clearing the MTP graph cache even
        if the corresponding Session was evicted.
        """
        if self.mtp_args is None or self.mtp_args.num_nextn_predict_layers != 1:
            raise ValueError("TD fused extend requires one NextN layer")
        if not self.mtp_args.uses_fused_extend_index_share:
            raise ValueError("TD fused extend requires TD-owned recurrent IndexShare")
        if num_spec_steps <= 1 or len(next_batch_infos or ()) != num_spec_steps - 1:
            raise ValueError("TD fused extend requires N>1 and exactly N-1 decode steps")
        runner = getattr(self, "_mtp_fused_extend_runner", None)
        if runner is None:
            from .modules.glm5_2_mtp_graph import Glm52MTPGraphRunner

            runner = self._mtp_fused_extend_runner = Glm52MTPGraphRunner(
                runtime=self, cache_capacity=self.mtp_cache.capacity, fused_extend=True)
        run = runner.prepare if prepare_only else runner.forward
        return run(
            first_batch_info, input_ids, positions, target_hidden_states,
            token_indices_to_sample, num_spec_steps, next_batch_infos=next_batch_infos,
            return_step_logits=return_step_logits, dump_dir=dump_dir)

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

        The caller updates captured buffers in place and clears the graph cache
        before replacing their storage or changing the captured layout.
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
