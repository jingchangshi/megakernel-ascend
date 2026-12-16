"""MTP capture/cache/launch using TD storage and compilation, not DAGCapture."""
from dataclasses import dataclass
import inspect

import torch

from ....memory import storage_key
from ..model_args import ForwardBatchInfo
from .glm5_2_mtp import Glm52MTPDraftOutput


_FUSED_STEP_FIELDS = (
    "block_tables", "slot_mapping", "kv_seq_len", "q_seq_len",
    "index_rope_positions", "mla_cos_cache", "mla_sin_cache",
)
_FUSED_OVERRIDE_FIELDS = tuple(
    name for name in ForwardBatchInfo.__dataclass_fields__ if name.endswith("_overrides")
)


@dataclass(frozen=True)
class Glm52MTPGraphCacheKey:
    batch_size: int
    first_num_tokens: int
    num_spec_steps: int
    num_mtp_layers: int
    first_batch_info_hash: int
    next_batch_infos_hash: int
    return_step_logits: bool
    dump_enabled: bool = False

    def hash(self):
        value = 0
        for item in (self.batch_size, self.first_num_tokens, self.num_spec_steps,
                     self.num_mtp_layers, self.first_batch_info_hash,
                     self.next_batch_infos_hash, int(self.return_step_logits),
                     int(self.dump_enabled)):
            value ^= int(item) + 0x9E3779B97F4A7C15 + (value << 6) + (value >> 2)
            value &= 0xFFFFFFFFFFFFFFFF
        return value


class Glm52MTPGraphRunner:
    """Own captured graphs and recurrent external buffers, like BlockRT.

    ``runtime`` explicitly supplies the TD builder/storage backend. Each graph
    entry owns its draft buffer and later indices until FIFO eviction. No
    BlockRT callback or static-fusion ABI is silently applied to the TD driver.
    """

    def __init__(self, proposer=None, *, runtime, device_id=None, cache_capacity=16,
                 fused_extend=False):
        from ..runtime import ModelCache
        self.proposer, self.runtime = proposer, runtime
        self.device_id = (runtime.context.device.index or 0) if device_id is None else device_id
        self.graph_cache = ModelCache(cache_capacity)
        self.fused_extend = fused_extend
        # Unlike the FIFO of executable Sessions, bindings live until clear().
        self._fused_signatures = {}

    def clear(self):
        if any(entry.builder is self.runtime.last_builder for entry in self.graph_cache.entries.values()):
            self.runtime.last_outputs, self.runtime.last_builder = {}, None
        self.graph_cache.clear()
        self._fused_signatures.clear()
        self.proposer = None

    @staticmethod
    def _step_infos(first_batch_info, next_batch_infos, num_spec_steps):
        if num_spec_steps <= 0:
            raise ValueError("num_spec_steps must be positive")
        if num_spec_steps > 1 and len(next_batch_infos or ()) < num_spec_steps - 1:
            raise ValueError("next_batch_infos must contain every later MTP step")
        infos = (first_batch_info, *(next_batch_infos or ())[:num_spec_steps - 1])
        for step, info in enumerate(infos[1:], 1):
            if info.index_rope_positions is None:
                raise ValueError(f"next_batch_infos[{step - 1}] lacks index_rope_positions")
        return infos

    def _capture(self, builder, infos, input_ids, positions, target_hidden_states,
                 token_indices_to_sample, num_spec_steps, *, return_step_logits=False,
                 position_zero=None, dump=False, symbolic_buffers=False):
        context = self.runtime.context
        with context.capture(builder, dump=dump):
            if symbolic_buffers:
                draft = context.tensor((num_spec_steps, token_indices_to_sample.numel()), torch.int32)
                later = (context.tensor((token_indices_to_sample.numel(),), torch.int64)
                         if num_spec_steps > 1 else None)
            else:
                # Zero-initialize the draft buffer so stale allocator content
                # cannot become an out-of-range embedding-gather index at capture/replay.
                draft = torch.zeros((num_spec_steps, token_indices_to_sample.numel()),
                                    dtype=torch.int32, device=input_ids.device)
                later = (torch.arange(token_indices_to_sample.numel(), dtype=torch.int64,
                                      device=input_ids.device)
                         if num_spec_steps > 1 else None)
            from .glm5_2_mtp import (
                Glm52FusedMTPProposer, Glm52MTPModel, Glm52SGLangMTPProposer,
            )
            mtp_model = Glm52MTPModel(builder, self.runtime.mtp_args)
            proposer_type = (Glm52FusedMTPProposer if self.fused_extend
                             else Glm52SGLangMTPProposer)
            proposer = proposer_type(mtp_model, mtp_model.embedding)
            result = proposer(
                infos[0], input_ids, positions, target_hidden_states,
                token_indices_to_sample, num_spec_steps,
                next_batch_infos=infos[1:], draft_token_ids_tensor=draft,
                later_sample_indices=later, return_step_logits=return_step_logits,
                position_zero=position_zero)
        return mtp_model, proposer, result, draft, later

    def _validate_launch_inputs(self, infos, input_ids, positions):
        """Reject out-of-range token ids, block tables, or KV lengths before capture/replay."""
        vocab = int(getattr(self.runtime.mtp_args, "vocab_size", 0) or 0)
        if vocab > 0 and input_ids.numel() > 0:
            ids_cpu = input_ids.detach().to("cpu", dtype=torch.int64)
            lo, hi = int(ids_cpu.min().item()), int(ids_cpu.max().item())
            if lo < 0 or hi >= vocab:
                raise ValueError(
                    f"MTP input_ids range [{lo}, {hi}] is outside [0, {vocab})"
                )
        validate_kv = getattr(self.runtime, "_validate_kv_batch_bounds", None)
        for step, info in enumerate(infos):
            step_pos = (positions if step == 0
                        else (info.index_rope_positions
                              if info.index_rope_positions is not None else positions))
            k_cache = getattr(info, "k_cache", None)
            if k_cache is not None:
                k_caches = (k_cache,) if isinstance(k_cache, torch.Tensor) else k_cache
                ref_kv = next((t for t in k_caches if t is not None), None)
                if ref_kv is not None and ref_kv.ndim >= 2 and callable(validate_kv):
                    validate_kv(step_pos, info)
                    continue
            num_blocks = int(getattr(info, "num_blocks", 0) or 0)
            if num_blocks <= 0:
                continue
            max_slots = num_blocks * 128
            bt = getattr(info, "block_tables", None)
            if bt is not None and bt.numel() > 0:
                bt_cpu = bt.detach().to("cpu", dtype=torch.int64).reshape(-1)
                lo_b, hi_b = int(bt_cpu.min().item()), int(bt_cpu.max().item())
                if lo_b < 0 or hi_b >= num_blocks:
                    raise ValueError(
                        f"block_tables index out of range [0, {num_blocks}): [{lo_b}, {hi_b}]"
                    )
                bt_blocks = int(bt.shape[1]) if bt.ndim >= 2 else int(bt.numel())
                max_slots = min(max_slots, bt_blocks * 128)
            kv = getattr(info, "kv_seq_len", None)
            if kv is not None and kv.numel() > 0:
                kv_cpu = kv.detach().to("cpu", dtype=torch.int64).reshape(-1)
                lo_kv, hi_kv = int(kv_cpu.min().item()), int(kv_cpu.max().item())
                if lo_kv <= 0 or hi_kv > max_slots:
                    raise ValueError(
                        f"kv_seq_len out of valid range (1..{max_slots}): [{lo_kv}, {hi_kv}]"
                    )
            sm = getattr(info, "slot_mapping", None)
            if sm is not None and sm.numel() > 0:
                sm_cpu = sm.detach().to("cpu", dtype=torch.int64).reshape(-1)
                lo_s, hi_s = int(sm_cpu.min().item()), int(sm_cpu.max().item())
                if lo_s < 0 or hi_s >= num_blocks * 128:
                    raise ValueError(
                        f"slot_mapping out of range [0, {num_blocks * 128}): [{lo_s}, {hi_s}]"
                    )

    def prepare(self, first_batch_info, input_ids, positions,
                target_hidden_states, token_indices_to_sample, num_spec_steps,
                *, next_batch_infos=None, return_step_logits=False, position_zero=None,
                dump_dir=None, dump=None):
        """Prepare the same executable graph used by forward, without launching."""
        return self.forward(
            first_batch_info, input_ids, positions, target_hidden_states,
            token_indices_to_sample, num_spec_steps, next_batch_infos=next_batch_infos,
            return_step_logits=return_step_logits, position_zero=position_zero,
            dump_dir=dump_dir, dump=dump, _prepare_only=True)

    def forward(self, first_batch_info, input_ids, positions,
                 target_hidden_states, token_indices_to_sample,
                 num_spec_steps, *, next_batch_infos=None,
                 return_step_logits=False, dump_dir=None, callback_path=None,
                 position_zero=None, dump=None, _prepare_only=False):
        """Replay fixed inputs. TP ranks must capture and invalidate together."""
        from ..runtime import GraphEntry

        infos = self._step_infos(first_batch_info, next_batch_infos, num_spec_steps)
        if not _prepare_only and not getattr(input_ids, "is_meta", False):
            self._validate_launch_inputs(infos, input_ids, positions)
        dump_enabled = bool(dump_dir if dump is None else dump)
        # Address and layout checks are separate from graph identity: a change
        # to caller-owned buffers must not silently create a new graph key.
        # Separate dump vs non-dump precompiles so dump builds never mask
        # non-dump replays or miss artifacts.
        key = Glm52MTPGraphCacheKey(
            token_indices_to_sample.numel(), input_ids.numel(), num_spec_steps,
            int(self.runtime.mtp_args.num_nextn_predict_layers),
            0,
            len(next_batch_infos or ()),
            bool(return_step_logits),
            dump_enabled)
        entry = self.graph_cache.get(key)
        if self.fused_extend:
            bindings = self._fused_bindings(
                infos, input_ids, positions, target_hidden_states,
                token_indices_to_sample, num_spec_steps, check_storage=entry is None,
            )
            previous = self._fused_signatures.get(key)
            if previous is not None and previous != bindings:
                raise RuntimeError(
                    "TD fused MTP inputs changed address or layout; clear its graph cache first"
                )
        if entry is None:
            self.runtime._validate_mtp_inputs(input_ids, positions, target_hidden_states)
            if (token_indices_to_sample.ndim != 1 or
                    token_indices_to_sample.dtype != torch.int64 or
                    token_indices_to_sample.device != input_ids.device):
                raise ValueError("token_indices_to_sample must be a device-local int64 vector")
            builder = self.runtime._builder()
            try:
                context = self.runtime.context
                mtp_model, proposer, result, draft, later = self._capture(
                    builder, infos, input_ids, positions, target_hidden_states,
                    token_indices_to_sample, num_spec_steps,
                    return_step_logits=return_step_logits, position_zero=position_zero,
                    dump=dump_enabled)
                retained = [result.final_hidden_states, result.final_positions]
                # Hidden-only MTP never writes the placeholder draft storage.
                # Only a generated draft is a retained graph output.
                if num_spec_steps > 1:
                    retained.append(draft)
                if result.first_topk_indices is not None:
                    retained.append(result.first_topk_indices)
                if result.first_hidden_states is not None:
                    retained.append(result.first_hidden_states)
                retained.extend(result.step_logits or ())
                builder.compile_pipeline(
                    dump_dir, outputs=retained, fused_extend=self.fused_extend,
                )
                output = Glm52MTPDraftOutput(
                    builder.resolve(draft).swapaxes(0, 1), builder.resolve(result.final_hidden_states),
                    builder.resolve(result.final_positions),
                    builder.resolve(result.first_topk_indices)
                    if result.first_topk_indices is not None else None,
                    tuple(builder.resolve(t) for t in result.step_logits)
                    if result.step_logits is not None else None,
                    builder.resolve(draft),
                    builder.resolve(result.first_hidden_states)
                    if result.first_hidden_states is not None else None)
                outputs = {name: builder.resolve(t) for name, t in context.outputs.items()}
                entry = GraphEntry(builder, outputs, model=mtp_model,
                                   owners=(draft, later, infos, input_ids, positions,
                                           target_hidden_states, token_indices_to_sample,
                                           position_zero, output))
                self.graph_cache.put(key, entry)
                if self.fused_extend:
                    self._fused_signatures[key] = bindings
                self.proposer = proposer
                # Publish only after the graph has been resolved and cached.
                # This mirrors Runtime.forward's model lifecycle and prevents
                # a partial capture from looking usable to MTP callers.
                self.runtime.mtp_model = mtp_model
            except Exception:
                builder.close()
                raise
        elif dump_dir:
            entry.builder.write_dump_artifacts(dump_dir)
        if _prepare_only:
            return entry.builder.compilation_report()
        try:
            entry.builder.run_pipeline(device_id=self.device_id, callback_path=callback_path)
        except Exception:
            self.graph_cache.discard(key)
            self.runtime.last_outputs, self.runtime.last_builder = {}, None
            self.runtime.mtp_model = None
            raise
        self.runtime.last_builder = entry.builder
        self.runtime.mtp_model = entry.model
        self.runtime.last_outputs = entry.outputs
        return entry.owners[-1]

    __call__ = forward

    @staticmethod
    def _fused_bindings(infos, ids, positions, hidden, selection, steps, *, check_storage=True):
        from ..runtime import _tensor_signature

        if steps <= 1 or ids.shape != (steps + 1,) or selection.shape != (1,):
            raise ValueError("TD fused MTP requires BS=1 and an N+1 token extend window")

        def binding(tensor):
            if tensor is None:
                return None
            return (tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, tensor.device)

        bindings = [binding(t) for t in (ids, positions, hidden, selection)]
        step_storage = {}
        # Caches are often shared across steps. Reuse their signatures only
        # within this call, so in-place rebinding is still detected on replay.
        shared_signatures = {}
        for step, info in enumerate(infos):
            tokens = steps + 1 if step == 0 else 1
            if info.batch_size != 1 or info.num_tokens != tokens or info.num_blocks <= 0:
                raise ValueError(f"TD fused MTP step {step} has invalid batch, token or page count")
            expected_shapes = {
                "block_tables": (1, info.num_blocks), "slot_mapping": (tokens, 1),
                "kv_seq_len": (1,), "q_seq_len": (1,), "index_rope_positions": (tokens,),
            }
            bindings.append((info.num_tokens, info.num_blocks, info.mask_type))
            for field in _FUSED_STEP_FIELDS:
                tensor = getattr(info, field)
                if not isinstance(tensor, torch.Tensor) or tensor.device != ids.device:
                    raise ValueError(f"TD fused MTP step {step} {field} requires a device-local tensor")
                expected = expected_shapes.get(field)
                if expected is not None and tensor.shape != expected:
                    raise ValueError(f"TD fused MTP step {step} {field} must have shape {expected}")
                if not tensor.is_contiguous() or tensor.storage_offset() != 0:
                    raise ValueError(f"TD fused MTP step {step} {field} requires zero-offset contiguous storage")
                signature = binding(tensor)
                if check_storage:
                    for identity in (storage_key(tensor), (tensor.device, signature[0])):
                        if step_storage.setdefault(identity, step) != step:
                            raise ValueError(
                                f"TD fused MTP step {step} {field} must have independent per-step storage"
                            )
                bindings.append(signature)
            bindings.extend((binding(info.index_cos_sin_cache), binding(info.mask)))
            for field in ("k_cache", "index_k_buffer", "index_k_scale_buffer"):
                value = getattr(info, field)
                identity = id(value)
                if identity not in shared_signatures:
                    shared_signatures[identity] = _tensor_signature(value)
                bindings.append(shared_signatures[identity])
            overrides = tuple(getattr(info, field) for field in _FUSED_OVERRIDE_FIELDS)
            bindings.append(_tensor_signature(overrides) if any(overrides) else None)
        return tuple(bindings)


class Glm52MTPPhaseGraphRunner:
    """Compatibility wrapper around the public one-step sequence runner."""

    def __init__(self, proposer=None, *, runtime, cache_capacity=16):
        self.proposer, self.runtime = proposer, runtime
        if runtime._mtp_runner is None:
            runtime._mtp_runner = Glm52MTPGraphRunner(
                proposer, runtime=runtime, cache_capacity=cache_capacity)

    @property
    def graph_cache(self):
        return self.runtime._mtp_runner.graph_cache

    def clear(self):
        self.runtime._mtp_runner.clear()

    def forward(self, batch_info, input_ids, positions, previous_hidden_states,
                *, position_zero=None, dump_dir=None, callback_path=None):
        return self.runtime.forward_mtp_phase(
            "mtp_decode", batch_info, input_ids, positions, previous_hidden_states,
            position_zero=position_zero, dump_dir=dump_dir, callback_path=callback_path)


__all__ = ["Glm52MTPGraphCacheKey", "Glm52MTPGraphRunner",
           "Glm52MTPPhaseGraphRunner"]
