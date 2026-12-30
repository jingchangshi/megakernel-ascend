# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L4 production target runtime entrypoint for GLM 5.2 and MTP (zero legacy ModelBuilder deps).

Strictly L4: imports ONLY L0 target, L2 ir/planning, L3 serving, and sibling clean L4 modules
(``target_program``, ``mtp_program``). Derives MLA weights inside L4 via ``Glm52WeightBinder``
before handing concrete bindings to L3 ``Session`` (zero L3 -> L4 reverse callbacks, zero
hardcoded hardware defaults).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Optional

from ...ir import Program
from ...planning import CompileRequest
from ...serving import (
    PreparedEntry,
    Session,
    SessionRunResult,
    make_device_executor,
    make_image_cache,
    make_image_compiler,
    make_torch_arena_allocator,
)
from ...target import DType, TargetSpec
from .model_args import ModelArgsGLM5
from .mtp_program import (
    build_glm52_mtp_fused_extend_program,
    build_glm52_mtp_hidden_only_program,
    build_glm52_mtp_recurrent_program,
    mtp_accessed_layer_ids,
    mtp_fused_extend_entry_name,
    mtp_hidden_only_entry_name,
    mtp_recurrent_entry_name,
)
from .target_program import (
    Glm52Config,
    Glm52WeightBinder,
    build_glm52_target_program,
)
from .weight_loader import WeightLoader


@dataclass(frozen=True)
class Glm52BucketSpec:
    """Concrete static bucket identity for GLM 5.2 target preparation."""

    tokens: int
    num_blocks: int
    block_size: int = 128
    max_blocks: Optional[int] = None
    batch_size: int = 1
    index_rope_table_len: Optional[int] = None
    use_inputs_embeds: bool = False
    start_layer: int = 0
    end_layer: Optional[int] = None
    use_fused_moe_ub: bool = True
    capture_boundaries: bool = False

    @property
    def entry_name(self) -> str:
        eff_max = self.num_blocks if self.max_blocks is None else self.max_blocks
        eff_end = "all" if self.end_layer is None else str(self.end_layer)
        eff_p = "cfg" if self.index_rope_table_len is None else str(self.index_rope_table_len)
        emb = "emb" if self.use_inputs_embeds else "ids"
        moe = "ub" if self.use_fused_moe_ub else "unfused"
        cap = "_cap" if self.capture_boundaries else ""
        return (
            f"glm52_b{self.batch_size}_t{self.tokens}_nb{self.num_blocks}_mb{eff_max}"
            f"_bs{self.block_size}_p{eff_p}_{emb}_l{self.start_layer}_{eff_end}_{moe}{cap}"
        )


@dataclass(frozen=True)
class MtpPhaseOutput:
    """Output of a single-step hidden-only MTP phase."""

    hidden_states: Any


@dataclass(frozen=True)
class MtpDraftOutput:
    """Output of a recurrent or fused-extend MTP draft run."""

    token_ids: Any
    final_hidden_states: Any
    final_positions: Any
    first_hidden_states: Any = None
    first_topk_indices: Any = None
    step_logits: Optional[tuple[Any, ...]] = None


class Glm52TargetRuntime:
    """Production L4 serving facade driving GLM 5.2 + MTP directly on the L0-L3 target compiler/runtime."""

    def __init__(
        self,
        cfg: Glm52Config,
        *,
        target: TargetSpec,
        device: str = "cpu",
        execution_backend: Literal["decentralized", "aicpu"] = "decentralized",
        launch_hook: Optional[Callable[..., Any]] = None,
        launcher_factory: Optional[Callable[[], Any]] = None,
        compile_fn: Optional[Callable[[Any, Any, dict[str, Any]], Any]] = None,
        arena_allocator: Optional[Callable[..., Any]] = None,
        shmem_heap: Optional[Any] = None,
        image_cache: Optional[Any] = None,
        cache_dir: Optional[str] = None,
        image_compiler: Optional[Callable[[Any, str], Any]] = None,
        toolchain_identity: str = "ascend-v1",
        memory_reuse: bool = True,
        op_providers: Optional[Mapping[str, str]] = None,
        exported_libraries: Optional[Mapping[str, str]] = None,
    ) -> None:
        if not isinstance(target, TargetSpec):
            raise TypeError(f"Glm52TargetRuntime requires explicit TargetSpec, got {type(target).__name__}")
        self.cfg = cfg
        self.target = target
        self.device = str(device)
        self.execution_backend: Literal["decentralized", "aicpu"] = execution_backend
        self.memory_reuse = bool(memory_reuse)
        self._op_providers: dict[str, str] = dict(op_providers) if op_providers else {}
        self._exported_libraries: dict[str, str] = dict(exported_libraries) if exported_libraries else {}
        eff_arena = (
            arena_allocator
            if arena_allocator is not None
            else make_torch_arena_allocator(
                self.device,
                shmem_heap=shmem_heap,
                allow_host_shmem_staging=(self.device == "cpu" and shmem_heap is None),
            )
        )
        self._executor = make_device_executor(
            arena_allocator=eff_arena,
            launch_hook=launch_hook,
            launcher_factory=launcher_factory,
            compile_fn=compile_fn,
        )
        self._bucket_outputs: dict[tuple[str, str], dict[str, tuple[int, int, Any]]] = {}
        eff_cache = image_cache if image_cache is not None else make_image_cache(cache_dir)
        eff_compiler = image_compiler if image_compiler is not None else make_image_compiler(cache_dir)
        # Weight derivation runs strictly inside L4 before entering L3 Session (zero L3->L4 callbacks).
        self._weight_binder = Glm52WeightBinder()
        self._session = Session(
            executor=self._executor,
            image_cache=eff_cache,
            image_compiler=eff_compiler,
            toolchain_identity=toolchain_identity,
        )
        self._programs: dict[str, Program] = {}
        self._weights: dict[str, Any] = {}
        self._mtp_weights: dict[str, Any] = {}
        self._merged_mtp_weights: Optional[dict[str, Any]] = None
        self._entry_weight_source_ids: dict[str, set[int]] = {}
        self._mtp_args: Any = None
        self._mtp_cfg: Optional[Glm52Config] = None
        self._rope_tables: dict[str, Any] = {}
        self._last_result: Optional[SessionRunResult] = None
        self._last_outputs: dict[str, Any] = {}
        self._last_entry_name: Optional[str] = None

    @staticmethod
    def _expand_logical_layer_weights(
        weights: dict[str, Any],
        base_layers: int,
        logical_layers: int,
        cfg: Optional[Glm52Config] = None,
    ) -> dict[str, Any]:
        """Replicate layer weights from ``base_layers`` up to ``logical_layers`` matching dense/MoE & indexer parity."""
        if logical_layers <= base_layers:
            return weights
        expanded = dict(weights)
        layer_entries: dict[int, list[tuple[str, Any]]] = {}
        for k, v in weights.items():
            if not k.startswith("model.layers."):
                continue
            parts = k.split(".", 3)
            if len(parts) == 4 and parts[2].isdigit():
                layer_entries.setdefault(int(parts[2]), []).append((parts[3], v))
        if not layer_entries:
            raise ValueError("cannot expand logical layers: no model.layers.* entries in checkpoint")
        dense_prefix = 3 if base_layers > 3 else 0
        for layer_idx in range(base_layers, logical_layers):
            # Exact BlockRT-aligned layer donor rotation: preserve dense prefix [0..2],
            # rotate MoE layers across [3..base_layers-1] (or modulo base_layers for tiny <=3-layer fixtures).
            donor = (
                dense_prefix + (layer_idx - dense_prefix) % (base_layers - dense_prefix)
                if base_layers > dense_prefix and (dense_prefix == 0 or layer_idx >= dense_prefix)
                else layer_idx % base_layers
            )
            if donor not in layer_entries:
                donor = min(layer_entries)
            dst_prefix = f"model.layers.{layer_idx}."
            for suffix, tensor in layer_entries[donor]:
                expanded[dst_prefix + suffix] = tensor
        return expanded

    @classmethod
    def from_checkpoint(
        cls,
        model_path: str | Path,
        *,
        target: TargetSpec,
        layers: Optional[int] = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        ep_size: int = 1,
        ep_rank: int = 0,
        device: str = "cpu",
        execution_backend: Literal["decentralized", "aicpu"] = "decentralized",
        include_mtp: bool = False,
        rope_tables: Optional[Mapping[str, Any]] = None,
        disable_communication: bool = False,
        op_providers: Optional[Mapping[str, str]] = None,
        exported_libraries: Optional[Mapping[str, str]] = None,
        launch_hook: Optional[Callable[..., Any]] = None,
        arena_allocator: Optional[Callable[..., Any]] = None,
        shmem_heap: Optional[Any] = None,
        image_cache: Optional[Any] = None,
        cache_dir: Optional[str] = None,
        image_compiler: Optional[Callable[[Any, str], Any]] = None,
        memory_reuse: bool = True,
    ) -> "Glm52TargetRuntime":
        """Load a HuggingFace GLM 5.2 safetensors checkpoint directly into the L0-L4 target runtime.

        ``WeightLoader.load()`` already applies rank-local TP/EP slicing, MoE fusion,
        and projection key normalization; do not double-shard here.
        """
        root = Path(model_path)
        cfg_file = root / "config.json"
        if not cfg_file.is_file():
            raise FileNotFoundError(f"GLM 5.2 checkpoint missing config.json: {cfg_file}")
        raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        if "num_hidden_layers" not in raw_cfg:
            raise KeyError(f"GLM 5.2 config.json missing required 'num_hidden_layers': {cfg_file}")
        ckpt_layers = int(raw_cfg["num_hidden_layers"])
        req_layers = int(layers if layers is not None else ckpt_layers)
        if include_mtp and req_layers != ckpt_layers:
            raise ValueError(
                f"include_mtp=True requires requested layers == checkpoint num_hidden_layers "
                f"(got layers={req_layers}, checkpoint num_hidden_layers={ckpt_layers}); "
                f"for truncated or logically expanded checkpoints load NextN weights via mtp_load_weights()"
            )
        load_layers = min(req_layers, ckpt_layers)
        cfg = Glm52Config.from_checkpoint_dict(
            raw_cfg,
            layers=req_layers,
            tp_size=tp_size,
            tp_rank=tp_rank,
            ep_size=ep_size,
            ep_rank=ep_rank,
            disable_communication=disable_communication,
            mtp_layer_start=max(req_layers, ckpt_layers),
        )
        margs = ModelArgsGLM5(
            num_hidden_layers=load_layers,
            first_k_dense_replace=cfg.first_k_dense_replace,
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.intermediate_size,
            moe_intermediate_size=cfg.moe_intermediate_size,
            vocab_size=cfg.vocab_size,
            num_attention_heads=cfg.num_attention_heads,
            num_key_value_heads=cfg.num_attention_heads,
            q_lora_rank=cfg.q_lora_rank,
            kv_lora_rank=cfg.kv_lora_rank,
            qk_nope_head_dim=cfg.qk_nope_head_dim,
            qk_rope_head_dim=cfg.qk_rope_head_dim,
            v_head_dim=cfg.v_head_dim,
            index_n_heads=cfg.index_n_heads,
            index_head_dim=cfg.index_head_dim,
            index_topk=cfg.index_topk,
            index_topk_freq=cfg.index_topk_freq,
            index_skip_topk_offset=cfg.index_skip_topk_offset,
            n_routed_experts=cfg.n_routed_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            num_nextn_predict_layers=cfg.num_nextn_predict_layers,
            index_share_for_mtp_iteration=cfg.index_share_for_mtp_iteration,
            routed_scaling_factor=cfg.routed_scaling_factor,
            rms_norm_eps=cfg.rms_norm_eps,
            max_position_embeddings=cfg.max_position_embeddings,
            tp_size=cfg.tp_size,
            tp_rank=cfg.tp_rank,
            ep_size=cfg.ep_size,
            ep_rank=cfg.ep_rank,
        )
        loaded = WeightLoader(margs, root, include_mtp=include_mtp).load(
            device=device,
            fuse_moe=True,
            tp_size=tp_size,
            tp_rank=tp_rank,
            ep_size=ep_size,
            ep_rank=ep_rank,
        )
        if req_layers > ckpt_layers:
            loaded = cls._expand_logical_layer_weights(loaded, ckpt_layers, req_layers, cfg=cfg)
        rt = cls(
            cfg,
            target=target,
            device=device,
            execution_backend=execution_backend,
            launch_hook=launch_hook,
            arena_allocator=arena_allocator,
            shmem_heap=shmem_heap,
            image_cache=image_cache,
            cache_dir=cache_dir,
            image_compiler=image_compiler,
            memory_reuse=memory_reuse,
            op_providers=op_providers,
            exported_libraries=exported_libraries,
        )
        rt._weights = dict(loaded)
        if rope_tables is not None:
            rt._rope_tables = dict(rope_tables)
        return rt

    @property
    def loaded_weights(self) -> Mapping[str, Any]:
        return self._weights

    @property
    def last_outputs(self) -> Mapping[str, Any]:
        return self._last_outputs

    @property
    def last_native_payload(self) -> Any:
        return self._executor.last_native_payload

    @property
    def mtp_args(self) -> Any:
        return self._mtp_args if self._mtp_args is not None else self.cfg

    def _effective_mtp_cfg(self) -> Glm52Config:
        return self._mtp_cfg if self._mtp_cfg is not None else self.cfg

    def mtp_load_weights(self, weights: Mapping[str, Any], *, model_args: Any = None) -> None:
        if self._session.is_frozen:
            raise RuntimeError(
                "cannot reload MTP weights while Session is frozen; "
                "call clear_mtp_graph_cache() explicitly before reloading"
            )
        self.clear_mtp_graph_cache()
        self._mtp_cfg = None
        self._mtp_args = model_args
        self._mtp_weights = dict(weights)
        if model_args is not None:
            mtp_start = getattr(model_args, "num_hidden_layers", None)
            nextn = getattr(model_args, "num_nextn_predict_layers", None)
            idx_share = getattr(model_args, "index_share_for_mtp_iteration", None)
            self._mtp_cfg = replace(
                self.cfg,
                mtp_layer_start=int(mtp_start) if mtp_start is not None else self.cfg.effective_mtp_layer_start,
                num_nextn_predict_layers=int(nextn) if nextn is not None else self.cfg.num_nextn_predict_layers,
                index_share_for_mtp_iteration=(
                    bool(idx_share) if idx_share is not None else self.cfg.index_share_for_mtp_iteration
                ),
            )
        else:
            # Infer NextN layer start from loaded weights if present (e.g. model.layers.78.enorm.weight).
            inferred_start: Optional[int] = None
            for k in weights:
                if k.startswith("model.layers.") and k.endswith(".enorm.weight"):
                    parts = k.split(".")
                    if len(parts) >= 3 and parts[2].isdigit():
                        idx = int(parts[2])
                        inferred_start = idx if inferred_start is None else min(inferred_start, idx)
            if inferred_start is not None and inferred_start != self.cfg.effective_mtp_layer_start:
                self._mtp_cfg = replace(self.cfg, mtp_layer_start=inferred_start)

    def _evict_binder_sources_for(self, evicted_entries: list[str]) -> None:
        removed_ids: set[int] = set()
        for entry_name in evicted_entries:
            removed_ids.update(self._entry_weight_source_ids.pop(entry_name, ()))
        if not removed_ids:
            return
        active_ids: set[int] = set()
        for sids in self._entry_weight_source_ids.values():
            active_ids.update(sids)
        for sid in removed_ids - active_ids:
            self._weight_binder.evict_source_id(sid)

    def clear_target_graph_cache(self) -> None:
        evict_names = [k for k in self._programs if not k.startswith("glm52_mtp_")]
        self._session.evict_entries(evict_names)
        for k in evict_names:
            self._programs.pop(k, None)
        for ck in [ck for ck in self._bucket_outputs if ck[0] in evict_names]:
            self._bucket_outputs.pop(ck, None)
        self._evict_binder_sources_for(evict_names)
        if self._last_entry_name is not None and not self._last_entry_name.startswith("glm52_mtp_"):
            self._last_entry_name = None

    def clear_mtp_graph_cache(self) -> None:
        evict_names = [k for k in self._programs if k.startswith("glm52_mtp_")]
        self._session.evict_entries(evict_names)
        for k in evict_names:
            self._programs.pop(k, None)
        for ck in [ck for ck in self._bucket_outputs if ck[0] in evict_names]:
            self._bucket_outputs.pop(ck, None)
        self._evict_binder_sources_for(evict_names)
        if self._merged_mtp_weights is not None:
            merged_id = id(self._merged_mtp_weights)
            self._merged_mtp_weights = None
            if not any(merged_id in sids for sids in self._entry_weight_source_ids.values()):
                self._weight_binder.evict_source_id(merged_id)
        if self._last_entry_name is not None and self._last_entry_name.startswith("glm52_mtp_"):
            self._last_entry_name = None

    def clear_graph_cache(self) -> None:
        self.clear_target_graph_cache()
        self.clear_mtp_graph_cache()
        self._weight_binder.clear()

    def runtime_report(self) -> dict[str, Any]:
        inst = self.last_prepared_image
        base = inst.runtime_report() if (inst is not None and hasattr(inst, "runtime_report")) else {}
        return {
            "graph_id": inst.image_identity if inst is not None else None,
            "backend": self.execution_backend,
            "target": self.target.name,
            "prepared_entries": list(self._session.prepared_keys),
            "last_image_identity": inst.image_identity if inst is not None else None,
            "frozen": self._session.is_frozen,
            **base,
        }

    @property
    def session(self) -> Session:
        return self._session

    @property
    def last_prepared_image(self) -> Any:
        if self._last_entry_name is None or not self._has_prepared_entry(self._last_entry_name):
            return None
        return self._session.get_prepared_entry(self._last_entry_name).instance

    def _has_prepared_entry(self, entry_name: str) -> bool:
        return any(k[0] == entry_name for k in self._session.prepared_keys)

    def _prepare_program(
        self,
        prog: Program,
        io_buffers: Mapping[str, tuple[int, int, Any]],
        *,
        weight_buffers: dict[str, Any],
        execution_backend: Optional[Literal["decentralized", "aicpu"]] = None,
    ) -> PreparedEntry:
        if prog.entry not in self._programs:
            self._session.register_program(prog)
            self._programs[prog.entry] = prog
        owned_weights = (
            (self._weights is not None and weight_buffers is self._weights)
            or (self._merged_mtp_weights is not None and weight_buffers is self._merged_mtp_weights)
        )
        resolved_weights = self._weight_binder.resolve(
            weight_buffers, prog.weights, release_sources=owned_weights
        )
        self._entry_weight_source_ids.setdefault(prog.entry, set()).add(id(weight_buffers))
        req = CompileRequest(
            target=self.target,
            execution_backend=execution_backend or self.execution_backend,
            memory_reuse=self.memory_reuse,
            op_providers=self._op_providers,
            exported_libraries=self._exported_libraries,
        )
        entry = self._session.prepare(prog.entry, req, io_buffers, weight_buffers=resolved_weights)
        self._last_entry_name = entry.entry
        return entry

    @staticmethod
    def _torch_dtype_for_ir(dt: DType) -> Any:
        import torch

        mapping = {
            DType.BF16: torch.bfloat16,
            DType.FP16: torch.float16,
            DType.FP32: torch.float32,
            DType.INT32: torch.int32,
            DType.INT64: torch.int64,
            DType.INT8: torch.int8,
            DType.UINT8: torch.uint8,
            DType.FP8_E4M3: torch.float8_e4m3fn,
            DType.FP8_E8M0: torch.float8_e8m0fnu,
        }
        return mapping[dt]

    def _populate_capture_output_buffers(
        self,
        prog: Program,
        io_buffers: dict[str, tuple[int, int, Any]],
        *,
        device: Any,
    ) -> None:
        """Bind cached output storage for every extra semantic boundary in ``prog.outputs``."""
        import torch

        out_cache_key = (prog.entry, str(device))
        cached_outs = self._bucket_outputs.setdefault(out_cache_key, {})

        # Index root values already bound via caller inputs/states/outputs or program weights.
        bound_roots: dict[str, tuple[int, int, Any]] = {}
        weight_root_vids = {ws.value_id for ws in prog.weights.values()}
        for vid in prog.inputs:
            name = prog.values[vid].name
            if name in io_buffers:
                bound_roots[vid] = io_buffers[name]
        for sname, sport in prog.states.items():
            if sname in io_buffers:
                for svid in sport.versions:
                    bound_roots[svid] = io_buffers[sname]
        for out_name, vid in prog.outputs.items():
            if out_name in io_buffers:
                bound_roots[prog.root_value_id(vid)] = io_buffers[out_name]

        for out_name, vid in prog.outputs.items():
            if out_name in io_buffers:
                continue
            root_vid = prog.root_value_id(vid)
            if root_vid in weight_root_vids:
                # Weight slots are bound via weight_buffers (never duplicated in io_buffers).
                continue
            if root_vid in bound_roots:
                io_buffers[out_name] = bound_roots[root_vid]
                continue
            existing = cached_outs.get(root_vid)
            if existing is None:
                vtype = prog.values[root_vid].type
                buf = torch.empty(
                    vtype.concrete_shape(),
                    dtype=self._torch_dtype_for_ir(vtype.dtype),
                    device=device,
                )
                existing = self._bind_tensor(buf)
                cached_outs[root_vid] = existing
            bound_roots[root_vid] = existing
            io_buffers[out_name] = existing

    def prepare_bucket(
        self,
        bucket: Glm52BucketSpec,
        io_buffers: Mapping[str, tuple[int, int, Any]],
        *,
        weight_buffers: dict[str, Any],
        execution_backend: Optional[Literal["decentralized", "aicpu"]] = None,
    ) -> PreparedEntry:
        """Build, compile, and bind a GLM 5.2 forward bucket."""
        entry = bucket.entry_name
        prog = self._programs.get(entry)
        if prog is None:
            prog = build_glm52_target_program(
                self.cfg,
                tokens=bucket.tokens,
                num_blocks=bucket.num_blocks,
                block_size=bucket.block_size,
                max_blocks=bucket.max_blocks,
                batch_size=bucket.batch_size,
                index_rope_table_len=bucket.index_rope_table_len,
                use_inputs_embeds=bucket.use_inputs_embeds,
                start_layer=bucket.start_layer,
                end_layer=bucket.end_layer,
                use_fused_moe_ub=bucket.use_fused_moe_ub,
                capture_boundaries=bucket.capture_boundaries,
                entry=entry,
            )
        merged_io = dict(io_buffers)
        if bucket.capture_boundaries:
            ref_dev = next((b[2].device for b in merged_io.values() if hasattr(b[2], "device")), self.device)
            self._populate_capture_output_buffers(prog, merged_io, device=ref_dev)
        return self._prepare_program(
            prog,
            merged_io,
            weight_buffers=weight_buffers,
            execution_backend=execution_backend,
        )

    def prepare_mtp(
        self,
        form: Literal["hidden_only", "recurrent", "fused_extend"],
        *,
        io_buffers: Mapping[str, tuple[int, int, Any]],
        weight_buffers: dict[str, Any],
        tokens: Optional[int] = None,
        batch_size: int = 1,
        num_spec_steps: int = 1,
        num_blocks: int = 16,
        block_size: int = 128,
        max_blocks: Optional[int] = None,
        index_rope_table_len: Optional[int] = None,
        return_step_logits: bool = False,
        capture_boundaries: bool = False,
        execution_backend: Optional[Literal["decentralized", "aicpu"]] = None,
    ) -> PreparedEntry:
        """Build, compile, and bind one of the 3 GLM 5.2 MTP graph forms directly on Session."""
        mtp_cfg = self._effective_mtp_cfg()
        if form == "hidden_only":
            if tokens is None:
                raise ValueError("hidden_only MTP requires explicit 'tokens'")
            prog = build_glm52_mtp_hidden_only_program(
                mtp_cfg,
                tokens=tokens,
                num_blocks=num_blocks,
                block_size=block_size,
                max_blocks=max_blocks,
                batch_size=batch_size,
                index_rope_table_len=index_rope_table_len,
                capture_boundaries=capture_boundaries,
            )
        elif form == "recurrent":
            prog = build_glm52_mtp_recurrent_program(
                mtp_cfg,
                batch_size=batch_size,
                num_spec_steps=num_spec_steps,
                num_blocks=num_blocks,
                block_size=block_size,
                max_blocks=max_blocks,
                index_rope_table_len=index_rope_table_len,
                return_step_logits=return_step_logits,
                capture_boundaries=capture_boundaries,
            )
        elif form == "fused_extend":
            prog = build_glm52_mtp_fused_extend_program(
                mtp_cfg,
                num_spec_steps=num_spec_steps,
                num_blocks=num_blocks,
                block_size=block_size,
                max_blocks=max_blocks,
                index_rope_table_len=index_rope_table_len,
                return_step_logits=return_step_logits,
                capture_boundaries=capture_boundaries,
            )
        else:
            raise ValueError(f"unsupported MTP form: {form!r}")
        merged_io = dict(io_buffers)
        if capture_boundaries:
            ref_dev = next((b[2].device for b in merged_io.values() if hasattr(b[2], "device")), self.device)
            self._populate_capture_output_buffers(prog, merged_io, device=ref_dev)
        return self._prepare_program(
            prog,
            merged_io,
            weight_buffers=weight_buffers,
            execution_backend=execution_backend,
        )

    def freeze(self) -> None:
        """Freeze underlying Session so hot-path misses fail loudly."""
        self._session.freeze()

    def forward(
        self,
        entry: str,
        *,
        named_buffers: Mapping[str, tuple[int, int, Any]] = (),
        stream_id: int = 0,
    ) -> SessionRunResult:
        """Run a prepared GLM 5.2 or MTP entry, rebinding dynamic buffers cleanly."""
        res = self._session.run(entry, named_buffers=named_buffers, stream_id=stream_id)
        self._last_entry_name = entry
        self._last_result = res
        prog = self._programs.get(entry)
        outs: dict[str, Any] = {}
        for k, b in res.outputs.items():
            owner = b.owner
            if prog is not None and k in prog.outputs and owner is not None and hasattr(owner, "reshape"):
                vtype = prog.values[prog.outputs[k]].type
                expected_dtype = self._torch_dtype_for_ir(vtype.dtype)
                if owner.dtype != expected_dtype and owner.element_size() == expected_dtype.itemsize:
                    owner = owner.view(expected_dtype)
                expected_shape = vtype.concrete_shape()
                if tuple(owner.shape) != expected_shape and int(owner.numel()) == int(vtype.numel()):
                    owner = owner.reshape(expected_shape)
            outs[k] = owner
        self._last_outputs = outs
        return res

    @staticmethod
    def _bind_tensor(t: Any) -> tuple[int, int, Any]:
        return (int(t.data_ptr()), int(t.numel() * t.element_size()), t)

    def _resolve_rope_tables(self, info: Any) -> tuple[Any, Any, Any]:
        index_cos_sin = getattr(info, "index_cos_sin_cache", None)
        if index_cos_sin is None:
            index_cos_sin = self._rope_tables.get("index_rope")
        sin_t = getattr(info, "mla_sin_cache", None)
        if sin_t is None:
            sin_t = self._rope_tables.get("sin")
        cos_t = getattr(info, "mla_cos_cache", None)
        if cos_t is None:
            cos_t = self._rope_tables.get("cos")
        if sin_t is None or cos_t is None or index_cos_sin is None:
            raise ValueError("forward_batch requires sin, cos, and index_cos_sin_cache RoPE tables")
        return sin_t, cos_t, index_cos_sin

    def _build_target_bucket_and_io(
        self,
        input_ids: Any,
        positions: Any,
        *,
        info: Any,
        use_fused_moe_ub: bool = True,
        capture_boundaries: bool = False,
    ) -> tuple[Glm52BucketSpec, dict[str, tuple[int, int, Any]]]:
        import torch

        tokens = int(input_ids.numel())
        batch_size = int(getattr(info, "batch_size", 1))
        k_caches = getattr(info, "k_cache", None) or ()
        first_kv = next((c for c in k_caches if c is not None), None)
        if first_kv is None:
            raise ValueError("forward_batch requires non-empty info.k_cache")
        num_blocks = int(first_kv.shape[0])
        block_size = int(first_kv.shape[1])
        block_tables = info.block_tables
        max_blocks = int(block_tables.shape[-1])
        sin_t, cos_t, index_cos_sin = self._resolve_rope_tables(info)
        bucket = Glm52BucketSpec(
            tokens=tokens,
            num_blocks=num_blocks,
            block_size=block_size,
            max_blocks=max_blocks,
            batch_size=batch_size,
            index_rope_table_len=int(index_cos_sin.shape[0]),
            use_fused_moe_ub=use_fused_moe_ub,
            capture_boundaries=capture_boundaries,
        )
        device = input_ids.device
        # Reuse steady-state per-bucket output buffers so repeated prepare/forward replays
        # preserve stable external addresses without triggering unnecessary rebinds.
        out_cache_key = (bucket.entry_name, str(device))
        cached_outs = self._bucket_outputs.setdefault(out_cache_key, {})
        if "logits" not in cached_outs:
            cached_outs["logits"] = self._bind_tensor(
                torch.empty((tokens, self.cfg.effective_logits_vocab), dtype=torch.bfloat16, device=device)
            )
        if "final_hidden" not in cached_outs:
            cached_outs["final_hidden"] = self._bind_tensor(
                torch.empty((tokens, self.cfg.hidden_size), dtype=torch.bfloat16, device=device)
            )
        pos_t = getattr(info, "index_rope_positions", None)
        if pos_t is None:
            pos_t = positions
        io_buffers: dict[str, tuple[int, int, Any]] = {
            "input_ids": self._bind_tensor(input_ids.reshape(tokens)),
            "index_rope_positions": self._bind_tensor(pos_t.reshape(tokens)),
            "mla_sin_cache": self._bind_tensor(sin_t),
            "mla_cos_cache": self._bind_tensor(cos_t),
            "index_cos_sin_cache": self._bind_tensor(index_cos_sin),
            "slot_mapping": self._bind_tensor(info.slot_mapping.reshape(tokens, 1)),
            "q_seq_len": self._bind_tensor(info.q_seq_len),
            "kv_seq_len": self._bind_tensor(info.kv_seq_len),
            "block_tables": self._bind_tensor(block_tables),
            "logits": cached_outs["logits"],
            "final_hidden": cached_outs["final_hidden"],
        }
        idx_k_bufs = getattr(info, "index_k_buffer", ()) or ()
        idx_s_bufs = getattr(info, "index_k_scale_buffer", ()) or ()
        for layer_idx in range(self.cfg.num_hidden_layers):
            io_buffers[f"layer.{layer_idx}.kv_cache"] = self._bind_tensor(k_caches[layer_idx])
            if not self.cfg.skips_indexer(layer_idx):
                io_buffers[f"layer.{layer_idx}.index_k_cache"] = self._bind_tensor(idx_k_bufs[layer_idx])
                io_buffers[f"layer.{layer_idx}.index_k_scale"] = self._bind_tensor(idx_s_bufs[layer_idx])
        return bucket, io_buffers

    def prepare_forward_graph(
        self,
        input_ids: Any,
        positions: Any,
        *,
        info: Any,
        weight_buffers: Optional[dict[str, Any]] = None,
        use_fused_moe_ub: bool = True,
        capture_boundaries: bool = False,
    ) -> dict[str, Any]:
        """Compile and bind a GLM 5.2 target forward bucket without launching."""
        bucket, io_buffers = self._build_target_bucket_and_io(
            input_ids,
            positions,
            info=info,
            use_fused_moe_ub=use_fused_moe_ub,
            capture_boundaries=capture_boundaries,
        )
        weights_src = weight_buffers if weight_buffers is not None else self._weights
        entry = self.prepare_bucket(bucket, io_buffers, weight_buffers=weights_src)
        return {
            "entry": entry.entry,
            "image_identity": entry.instance.image_identity,
            "backend": self.execution_backend,
        }

    def forward_batch(
        self,
        input_ids: Any,
        positions: Any,
        *,
        info: Any,
        weight_buffers: Optional[dict[str, Any]] = None,
        stream_id: int = 0,
        use_fused_moe_ub: bool = True,
        capture_boundaries: bool = False,
    ) -> Any:
        """Prepare (if needed) and run a GLM 5.2 target batch directly on the L0-L3 GraphIR chain."""
        bucket, io_buffers = self._build_target_bucket_and_io(
            input_ids,
            positions,
            info=info,
            use_fused_moe_ub=use_fused_moe_ub,
            capture_boundaries=capture_boundaries,
        )
        weights_src = weight_buffers if weight_buffers is not None else self._weights
        if not self._session.is_frozen and not self._has_prepared_entry(bucket.entry_name):
            self.prepare_bucket(bucket, io_buffers, weight_buffers=weights_src)
        prog = self._programs.get(bucket.entry_name)
        if capture_boundaries and prog is not None:
            self._populate_capture_output_buffers(prog, io_buffers, device=input_ids.device)
        res = self.forward(bucket.entry_name, named_buffers=io_buffers, stream_id=stream_id)
        return res.outputs["logits"].owner

    def _mtp_weight_map(self, weight_buffers: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        if weight_buffers is not None:
            return weight_buffers
        if self._merged_mtp_weights is None:
            merged = dict(self._weights)
            merged.update(self._mtp_weights)
            self._merged_mtp_weights = merged
        return self._merged_mtp_weights

    def _mtp_cache_buffers(
        self, info: Any, *, num_spec_steps: int = 1
    ) -> tuple[int, int, dict[str, tuple[int, int, Any]]]:
        k_caches = getattr(info, "k_cache", None) or ()
        idx_k_bufs = getattr(info, "index_k_buffer", ()) or ()
        idx_s_bufs = getattr(info, "index_k_scale_buffer", ()) or ()
        layer_ids = mtp_accessed_layer_ids(self._effective_mtp_cfg(), num_spec_steps)
        state_bufs: dict[str, tuple[int, int, Any]] = {}
        num_blocks: Optional[int] = None
        block_size: Optional[int] = None
        for lid in layer_ids:
            if lid >= len(k_caches) or k_caches[lid] is None:
                raise ValueError(f"MTP requires non-empty info.k_cache[{lid}]")
            if lid >= len(idx_k_bufs) or idx_k_bufs[lid] is None:
                raise ValueError(f"MTP requires non-empty info.index_k_buffer[{lid}]")
            if lid >= len(idx_s_bufs) or idx_s_bufs[lid] is None:
                raise ValueError(f"MTP requires non-empty info.index_k_scale_buffer[{lid}]")
            kv = k_caches[lid]
            idx_k = idx_k_bufs[lid]
            idx_s = idx_s_bufs[lid]
            nb, bs = int(kv.shape[0]), int(kv.shape[1])
            if num_blocks is None:
                num_blocks, block_size = nb, bs
            elif (nb, bs) != (num_blocks, block_size):
                raise ValueError(
                    f"MTP layer {lid} k_cache geometry {(nb, bs)} != expected {(num_blocks, block_size)}"
                )
            state_bufs[f"mtp.layer.{lid}.kv_cache"] = self._bind_tensor(kv)
            state_bufs[f"mtp.layer.{lid}.index_k_cache"] = self._bind_tensor(idx_k)
            state_bufs[f"mtp.layer.{lid}.index_k_scale"] = self._bind_tensor(idx_s)
        assert num_blocks is not None and block_size is not None
        return num_blocks, block_size, state_bufs

    def _bind_mtp_step_attention_boundaries(
        self,
        io_buffers: dict[str, tuple[int, int, Any]],
        mtp_cfg: Glm52Config,
        *,
        step: int,
        tokens: int,
        device: Any,
        block_table_binding: tuple[int, int, Any],
        q_len_binding: tuple[int, int, Any],
        kv_len_binding: tuple[int, int, Any],
        shared_indices_binding: Optional[tuple[int, int, Any]] = None,
    ) -> None:
        import torch

        pfx = f"mtp_attention.step_{step}."
        q_buf = torch.empty(
            (tokens, mtp_cfg.local_num_heads, mtp_cfg.kv_lora_rank + mtp_cfg.qk_rope_head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        lat_buf = torch.empty(
            (tokens, mtp_cfg.local_num_heads, mtp_cfg.kv_lora_rank),
            dtype=torch.bfloat16,
            device=device,
        )
        io_buffers[pfx + "query"] = self._bind_tensor(q_buf)
        if shared_indices_binding is not None:
            io_buffers[pfx + "indices"] = shared_indices_binding
        else:
            idx_buf = torch.empty((tokens, mtp_cfg.index_topk), dtype=torch.int32, device=device)
            io_buffers[pfx + "indices"] = self._bind_tensor(idx_buf)
        io_buffers[pfx + "block_table"] = block_table_binding
        io_buffers[pfx + "query_lengths"] = q_len_binding
        io_buffers[pfx + "kv_lengths"] = kv_len_binding
        io_buffers[pfx + "latent"] = self._bind_tensor(lat_buf)

    def forward_mtp_phase(
        self,
        phase_name: str,
        info: Any,
        input_ids: Any,
        positions: Any,
        hidden_states: Any,
        *,
        weight_buffers: Optional[dict[str, Any]] = None,
        prepare_only: bool = False,
        capture_boundaries: bool = False,
        stream_id: int = 0,
    ) -> Any:
        """Prepare and run single-step hidden-only MTP directly on GraphIR/Session."""
        del phase_name
        import torch

        mtp_cfg = self._effective_mtp_cfg()
        tokens = int(input_ids.numel())
        batch_size = int(getattr(info, "batch_size", 1))
        num_blocks, block_size, state_bufs = self._mtp_cache_buffers(info, num_spec_steps=1)
        sin_t, cos_t, index_cos_sin = self._resolve_rope_tables(info)
        device = input_ids.device
        pos64 = positions.to(dtype=torch.int64).reshape(tokens)
        out_hidden = torch.empty((tokens, mtp_cfg.hidden_size), dtype=torch.bfloat16, device=device)
        out_topk = torch.empty((batch_size, tokens // batch_size, mtp_cfg.index_topk), dtype=torch.int32, device=device)
        # Note: final_positions aliases the input positions Value directly in hidden_only MTP;
        # bind the exact same pos64 tensor so the input slot pointer is never overwritten.
        pos_binding = self._bind_tensor(pos64)
        io_buffers: dict[str, tuple[int, int, Any]] = {
            **state_bufs,
            "input_ids": self._bind_tensor(input_ids.to(dtype=torch.int32).reshape(tokens)),
            "positions": pos_binding,
            "previous_hidden_states": self._bind_tensor(hidden_states),
            "q_seq_len": self._bind_tensor(info.q_seq_len),
            "kv_seq_len": self._bind_tensor(info.kv_seq_len),
            "block_tables": self._bind_tensor(info.block_tables),
            "slot_mapping": self._bind_tensor(info.slot_mapping.reshape(tokens, 1)),
            "mla_sin_cache": self._bind_tensor(sin_t),
            "mla_cos_cache": self._bind_tensor(cos_t),
            "index_cos_sin_cache": self._bind_tensor(index_cos_sin),
            "final_hidden_states": self._bind_tensor(out_hidden),
            "final_positions": pos_binding,
            "first_topk_indices": self._bind_tensor(out_topk),
        }
        if capture_boundaries:
            self._bind_mtp_step_attention_boundaries(
                io_buffers,
                mtp_cfg,
                step=0,
                tokens=tokens,
                device=device,
                block_table_binding=io_buffers["block_tables"],
                q_len_binding=io_buffers["q_seq_len"],
                kv_len_binding=io_buffers["kv_seq_len"],
                shared_indices_binding=io_buffers["first_topk_indices"],
            )
        entry_name = mtp_hidden_only_entry_name(
            mtp_cfg,
            tokens=tokens,
            num_blocks=num_blocks,
            block_size=block_size,
            max_blocks=int(info.block_tables.shape[-1]),
            batch_size=batch_size,
            index_rope_table_len=int(index_cos_sin.shape[0]),
            capture_boundaries=capture_boundaries,
        )
        if prepare_only or (not self._session.is_frozen and not self._has_prepared_entry(entry_name)):
            entry = self.prepare_mtp(
                "hidden_only",
                io_buffers=io_buffers,
                weight_buffers=self._mtp_weight_map(weight_buffers),
                tokens=tokens,
                batch_size=batch_size,
                num_blocks=num_blocks,
                block_size=block_size,
                max_blocks=int(info.block_tables.shape[-1]),
                index_rope_table_len=int(index_cos_sin.shape[0]),
                capture_boundaries=capture_boundaries,
            )
            if prepare_only:
                return {"entry": entry.entry, "image_identity": entry.instance.image_identity, "backend": self.execution_backend}
        prog_m = self._programs.get(entry_name)
        if capture_boundaries and prog_m is not None:
            self._populate_capture_output_buffers(prog_m, io_buffers, device=device)
        res = self.forward(entry_name, named_buffers=io_buffers, stream_id=stream_id)
        return MtpPhaseOutput(hidden_states=res.outputs["final_hidden_states"].owner)

    def prepare_mtp_sequence(
        self,
        info: Any,
        input_ids: Any,
        positions: Any,
        hidden_states: Any,
        sample_indices: Any,
        num_spec_steps: int,
        *,
        next_batch_infos: tuple[Any, ...] = (),
        weight_buffers: Optional[dict[str, Any]] = None,
        capture_boundaries: bool = False,
    ) -> dict[str, Any]:
        """Compile and bind a 1-step or multi-step MTP sequence bucket without launching."""
        del sample_indices
        if int(num_spec_steps) <= 1:
            return self.forward_mtp_phase(
                "mtp_phase",
                info,
                input_ids,
                positions,
                hidden_states,
                weight_buffers=weight_buffers,
                prepare_only=True,
                capture_boundaries=capture_boundaries,
            )
        return self.forward_mtp_sequence(
            "mtp_sequence",
            info,
            input_ids,
            positions,
            hidden_states,
            num_spec_steps,
            next_batch_infos=next_batch_infos,
            weight_buffers=weight_buffers,
            prepare_only=True,
            capture_boundaries=capture_boundaries,
        )

    def forward_mtp_sequence(
        self,
        phase_name: str,
        info: Any,
        input_ids: Any,
        positions: Any,
        hidden_states: Any,
        num_spec_steps: int,
        *,
        next_batch_infos: tuple[Any, ...] = (),
        return_step_logits: bool = False,
        weight_buffers: Optional[dict[str, Any]] = None,
        prepare_only: bool = False,
        capture_boundaries: bool = False,
        stream_id: int = 0,
    ) -> Any:
        """Prepare and run multi-step recurrent MTP directly on GraphIR/Session."""
        del phase_name
        import torch

        steps = int(num_spec_steps)
        if steps <= 1:
            phase = self.forward_mtp_phase(
                "mtp_phase",
                info,
                input_ids,
                positions,
                hidden_states,
                weight_buffers=weight_buffers,
                prepare_only=prepare_only,
                capture_boundaries=capture_boundaries,
                stream_id=stream_id,
            )
            if prepare_only:
                return phase
            return MtpDraftOutput(
                token_ids=torch.zeros((1, int(input_ids.numel())), dtype=torch.int32, device=input_ids.device),
                final_hidden_states=phase.hidden_states,
                final_positions=positions,
                first_topk_indices=self._last_outputs.get("first_topk_indices"),
            )
        all_infos = (info, *next_batch_infos)
        if len(all_infos) != steps:
            raise ValueError(f"forward_mtp_sequence requires {steps} batch infos, got {len(all_infos)}")
        mtp_cfg = self._effective_mtp_cfg()
        batch_size = int(input_ids.numel())
        num_blocks, block_size, state_bufs = self._mtp_cache_buffers(info, num_spec_steps=steps)
        _, _, index_cos_sin = self._resolve_rope_tables(info)
        device = input_ids.device
        draft_tokens = torch.empty((steps, batch_size), dtype=torch.int32, device=device)
        sample_idx = torch.arange(batch_size, dtype=torch.int64, device=device)
        out_hidden = torch.empty((batch_size, mtp_cfg.hidden_size), dtype=torch.bfloat16, device=device)
        out_topk = torch.empty((batch_size, 1, mtp_cfg.index_topk), dtype=torch.int32, device=device)
        io_buffers: dict[str, tuple[int, int, Any]] = {
            **state_bufs,
            "draft_token_ids": self._bind_tensor(draft_tokens),
            "input_ids": self._bind_tensor(input_ids.to(dtype=torch.int32).reshape(batch_size)),
            "target_hidden_states": self._bind_tensor(hidden_states),
            "token_indices_to_sample": self._bind_tensor(sample_idx),
            "index_cos_sin_cache": self._bind_tensor(index_cos_sin),
            "final_hidden_states": self._bind_tensor(out_hidden),
            "first_topk_indices": self._bind_tensor(out_topk),
        }
        step_logits_bufs: list[Any] = []
        last_pos_binding: Optional[tuple[int, int, Any]] = None
        for s, s_info in enumerate(all_infos):
            sin_s, cos_s, _ = self._resolve_rope_tables(s_info)
            s_pos = getattr(s_info, "index_rope_positions", None)
            if s_pos is None:
                s_pos = positions + s
            p = f"step.{s}"
            last_pos_binding = self._bind_tensor(s_pos.to(dtype=torch.int64).reshape(batch_size))
            io_buffers[f"{p}.positions"] = last_pos_binding
            io_buffers[f"{p}.q_seq_len"] = self._bind_tensor(s_info.q_seq_len)
            io_buffers[f"{p}.kv_seq_len"] = self._bind_tensor(s_info.kv_seq_len)
            io_buffers[f"{p}.block_tables"] = self._bind_tensor(s_info.block_tables)
            io_buffers[f"{p}.slot_mapping"] = self._bind_tensor(s_info.slot_mapping.reshape(batch_size, 1))
            io_buffers[f"{p}.mla_sin_cache"] = self._bind_tensor(sin_s)
            io_buffers[f"{p}.mla_cos_cache"] = self._bind_tensor(cos_s)
            if return_step_logits:
                lb = torch.empty((batch_size, mtp_cfg.effective_logits_vocab), dtype=torch.bfloat16, device=device)
                step_logits_bufs.append(lb)
                io_buffers[f"step_{s}_logits"] = self._bind_tensor(lb)
            if capture_boundaries:
                shared_idx = (
                    io_buffers["first_topk_indices"]
                    if (s > 0 and mtp_cfg.index_share_for_mtp_iteration)
                    else None
                )
                self._bind_mtp_step_attention_boundaries(
                    io_buffers,
                    mtp_cfg,
                    step=s,
                    tokens=batch_size,
                    device=device,
                    block_table_binding=io_buffers[f"{p}.block_tables"],
                    q_len_binding=io_buffers[f"{p}.q_seq_len"],
                    kv_len_binding=io_buffers[f"{p}.kv_seq_len"],
                    shared_indices_binding=shared_idx,
                )
        assert last_pos_binding is not None
        io_buffers["final_positions"] = last_pos_binding
        entry_name = mtp_recurrent_entry_name(
            mtp_cfg,
            batch_size=batch_size,
            num_spec_steps=steps,
            num_blocks=num_blocks,
            block_size=block_size,
            max_blocks=int(info.block_tables.shape[-1]),
            index_rope_table_len=int(index_cos_sin.shape[0]),
            return_step_logits=return_step_logits,
            capture_boundaries=capture_boundaries,
        )
        if prepare_only or (not self._session.is_frozen and not self._has_prepared_entry(entry_name)):
            entry = self.prepare_mtp(
                "recurrent",
                io_buffers=io_buffers,
                weight_buffers=self._mtp_weight_map(weight_buffers),
                batch_size=batch_size,
                num_spec_steps=steps,
                num_blocks=num_blocks,
                block_size=block_size,
                max_blocks=int(info.block_tables.shape[-1]),
                index_rope_table_len=int(index_cos_sin.shape[0]),
                return_step_logits=return_step_logits,
                capture_boundaries=capture_boundaries,
            )
            if prepare_only:
                return {"entry": entry.entry, "image_identity": entry.instance.image_identity, "backend": self.execution_backend}
        prog_m = self._programs.get(entry_name)
        if capture_boundaries and prog_m is not None:
            self._populate_capture_output_buffers(prog_m, io_buffers, device=device)
        res = self.forward(entry_name, named_buffers=io_buffers, stream_id=stream_id)
        return MtpDraftOutput(
            token_ids=draft_tokens.swapaxes(0, 1),
            final_hidden_states=res.outputs["final_hidden_states"].owner,
            final_positions=res.outputs["final_positions"].owner,
            first_topk_indices=res.outputs["first_topk_indices"].owner if "first_topk_indices" in res.outputs else None,
            step_logits=tuple(step_logits_bufs) if return_step_logits else None,
        )

    def forward_mtp_fused_extend(
        self,
        *,
        first_batch_info: Any,
        input_ids: Any,
        positions: Any,
        target_hidden_states: Any,
        token_indices_to_sample: Any,
        num_spec_steps: int,
        next_batch_infos: tuple[Any, ...] = (),
        return_step_logits: bool = False,
        weight_buffers: Optional[dict[str, Any]] = None,
        prepare_only: bool = False,
        capture_boundaries: bool = False,
        stream_id: int = 0,
    ) -> Any:
        """Prepare and run BS=1 fused-extend MTP directly on GraphIR/Session."""
        import torch

        mtp_cfg = self._effective_mtp_cfg()
        steps = int(num_spec_steps)
        all_infos = (first_batch_info, *next_batch_infos)
        if len(all_infos) != steps:
            raise ValueError(f"forward_mtp_fused_extend requires {steps} batch infos, got {len(all_infos)}")
        extend_tokens = steps + 1
        num_blocks, block_size, state_bufs = self._mtp_cache_buffers(first_batch_info, num_spec_steps=steps)
        _, _, index_cos_sin = self._resolve_rope_tables(first_batch_info)
        device = input_ids.device
        draft_tokens = torch.empty((steps, 1), dtype=torch.int32, device=device)
        later_idx = torch.zeros((1,), dtype=torch.int64, device=device)
        first_hidden = torch.empty((1, mtp_cfg.hidden_size), dtype=torch.bfloat16, device=device)
        final_hidden = torch.empty((1, mtp_cfg.hidden_size), dtype=torch.bfloat16, device=device)
        first_topk = torch.empty((1, 1, mtp_cfg.index_topk), dtype=torch.int32, device=device)
        rec_topk = torch.empty((1, 1, mtp_cfg.index_topk), dtype=torch.int32, device=device)
        io_buffers: dict[str, tuple[int, int, Any]] = {
            **state_bufs,
            "draft_token_ids": self._bind_tensor(draft_tokens),
            "input_ids": self._bind_tensor(input_ids.to(dtype=torch.int32).reshape(extend_tokens)),
            "target_hidden_states": self._bind_tensor(target_hidden_states),
            "token_indices_to_sample": self._bind_tensor(token_indices_to_sample.to(dtype=torch.int64).reshape(1)),
            "later_sample_indices": self._bind_tensor(later_idx),
            "index_cos_sin_cache": self._bind_tensor(index_cos_sin),
            "first_hidden_states": self._bind_tensor(first_hidden),
            "first_topk_indices": self._bind_tensor(first_topk),
            "recurrent_topk_indices": self._bind_tensor(rec_topk),
            "final_hidden_states": self._bind_tensor(final_hidden),
        }
        step_logits_bufs: list[Any] = []
        last_pos_binding: Optional[tuple[int, int, Any]] = None
        for s, s_info in enumerate(all_infos):
            tok = extend_tokens if s == 0 else 1
            sin_s, cos_s, _ = self._resolve_rope_tables(s_info)
            s_pos = getattr(s_info, "index_rope_positions", None)
            if s_pos is None:
                s_pos = positions if s == 0 else (positions[-1:] + s)
            p = f"step.{s}"
            last_pos_binding = self._bind_tensor(s_pos.to(dtype=torch.int64).reshape(tok))
            io_buffers[f"{p}.positions"] = last_pos_binding
            io_buffers[f"{p}.q_seq_len"] = self._bind_tensor(s_info.q_seq_len)
            io_buffers[f"{p}.kv_seq_len"] = self._bind_tensor(s_info.kv_seq_len)
            io_buffers[f"{p}.block_tables"] = self._bind_tensor(s_info.block_tables)
            io_buffers[f"{p}.slot_mapping"] = self._bind_tensor(s_info.slot_mapping.reshape(tok, 1))
            io_buffers[f"{p}.mla_sin_cache"] = self._bind_tensor(sin_s)
            io_buffers[f"{p}.mla_cos_cache"] = self._bind_tensor(cos_s)
            if return_step_logits:
                lb = torch.empty((1, mtp_cfg.effective_logits_vocab), dtype=torch.bfloat16, device=device)
                step_logits_bufs.append(lb)
                io_buffers[f"step_{s}_logits"] = self._bind_tensor(lb)
            if capture_boundaries:
                shared_idx = io_buffers["recurrent_topk_indices"] if s >= 2 else None
                self._bind_mtp_step_attention_boundaries(
                    io_buffers,
                    mtp_cfg,
                    step=s,
                    tokens=tok,
                    device=device,
                    block_table_binding=io_buffers[f"{p}.block_tables"],
                    q_len_binding=io_buffers[f"{p}.q_seq_len"],
                    kv_len_binding=io_buffers[f"{p}.kv_seq_len"],
                    shared_indices_binding=shared_idx,
                )
        assert last_pos_binding is not None
        io_buffers["final_positions"] = last_pos_binding
        entry_name = mtp_fused_extend_entry_name(
            mtp_cfg,
            num_spec_steps=steps,
            num_blocks=num_blocks,
            block_size=block_size,
            max_blocks=int(first_batch_info.block_tables.shape[-1]),
            index_rope_table_len=int(index_cos_sin.shape[0]),
            return_step_logits=return_step_logits,
            capture_boundaries=capture_boundaries,
        )
        if prepare_only or (not self._session.is_frozen and not self._has_prepared_entry(entry_name)):
            entry = self.prepare_mtp(
                "fused_extend",
                io_buffers=io_buffers,
                weight_buffers=self._mtp_weight_map(weight_buffers),
                num_spec_steps=steps,
                num_blocks=num_blocks,
                block_size=block_size,
                max_blocks=int(first_batch_info.block_tables.shape[-1]),
                index_rope_table_len=int(index_cos_sin.shape[0]),
                return_step_logits=return_step_logits,
                capture_boundaries=capture_boundaries,
            )
            if prepare_only:
                return {"entry": entry.entry, "image_identity": entry.instance.image_identity, "backend": self.execution_backend}
        prog_m = self._programs.get(entry_name)
        if capture_boundaries and prog_m is not None:
            self._populate_capture_output_buffers(prog_m, io_buffers, device=device)
        res = self.forward(entry_name, named_buffers=io_buffers, stream_id=stream_id)
        return MtpDraftOutput(
            token_ids=draft_tokens.swapaxes(0, 1),
            final_hidden_states=res.outputs["final_hidden_states"].owner,
            final_positions=res.outputs["final_positions"].owner,
            first_hidden_states=res.outputs["first_hidden_states"].owner,
            first_topk_indices=res.outputs["first_topk_indices"].owner,
            step_logits=tuple(step_logits_bufs) if return_step_logits else None,
        )

    def close(self) -> None:
        self._session.close()
        self._weight_binder.clear()
        self._merged_mtp_weights = None
        self._entry_weight_source_ids.clear()
