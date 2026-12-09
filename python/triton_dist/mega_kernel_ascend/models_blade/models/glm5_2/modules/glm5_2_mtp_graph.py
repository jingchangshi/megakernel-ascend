"""MTP capture/cache/launch using TD storage and compilation, not DAGCapture."""
from dataclasses import dataclass
import inspect

import torch

from .glm5_2_mtp import Glm52MTPDraftOutput


@dataclass(frozen=True)
class Glm52MTPGraphCacheKey:
    batch_size: int
    first_num_tokens: int
    num_spec_steps: int
    num_mtp_layers: int
    first_batch_info_hash: tuple
    next_batch_infos_hash: tuple
    return_step_logits: bool
    dump_enabled: bool = False

    def hash(self):
        return hash(self)


class Glm52MTPGraphRunner:
    """Own captured graphs and recurrent external buffers, like BlockRT.

    ``runtime`` explicitly supplies the TD builder/storage backend. Each graph
    entry owns its draft buffer and later indices until FIFO eviction. No
    BlockRT callback or static-fusion ABI is silently applied to the TD driver.
    """

    def __init__(self, proposer=None, *, runtime, device_id=None, cache_capacity=16):
        from ..runtime import ModelCache
        self.proposer, self.runtime = proposer, runtime
        self.device_id = (runtime.context.device.index or 0) if device_id is None else device_id
        self.graph_cache = ModelCache(cache_capacity)
        self._replay_inputs = {}
        self._replay_binding_signatures = {}
        # Latest local binding per collective graph, also used when sealing.
        self._collective_keys = {}

    def clear(self):
        self.graph_cache.clear()
        self._clear_replay_state()

    def close(self):
        self.graph_cache.close()
        self._clear_replay_state()

    def _clear_replay_state(self):
        self._replay_inputs.clear()
        self._replay_binding_signatures.clear()
        self._collective_keys.clear()
        if self.runtime.args.tp_size > 1:
            self.runtime.communication.invalidate_graph_cache_keys()

    @staticmethod
    def _layout_key(key):
        """Return MTP graph layout without rank-local KV bindings."""
        step_keys = (key.first_batch_info_hash, *key.next_batch_infos_hash)
        return (key.batch_size, key.first_num_tokens, key.num_spec_steps,
                key.num_mtp_layers, tuple(step[:-1] for step in step_keys),
                key.return_step_logits, key.dump_enabled)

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
                later = context.tensor((token_indices_to_sample.numel(),), torch.int64)
            else:
                # Zero-initialize the draft buffer so stale allocator content
                # cannot become an out-of-range embedding-gather index at capture/replay.
                draft = torch.zeros((num_spec_steps, token_indices_to_sample.numel()),
                                    dtype=torch.int32, device=input_ids.device)
                later = torch.arange(token_indices_to_sample.numel(), dtype=torch.int64,
                                     device=input_ids.device)
            from .glm5_2_mtp import Glm52MTPModel, Glm52SGLangMTPProposer
            mtp_model = Glm52MTPModel(builder, self.runtime.mtp_args)
            proposer = Glm52SGLangMTPProposer(mtp_model, mtp_model.embedding)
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
                dump=False):
        """Capture and compile the MTP Session without submitting it."""
        self.forward(
            first_batch_info, input_ids, positions, target_hidden_states,
            token_indices_to_sample, num_spec_steps,
            next_batch_infos=next_batch_infos,
            return_step_logits=return_step_logits,
            position_zero=position_zero,
            dump=dump,
            _prepare_only=True,
        )
        return {"prepared": True}

    def forward(self, first_batch_info, input_ids, positions,
                 target_hidden_states, token_indices_to_sample,
                 num_spec_steps, *, next_batch_infos=None,
                 return_step_logits=False, dump_dir=None, callback_path=None,
                 position_zero=None, dump=False, _prepare_only=False):
        from ..runtime import (GraphEntry, external_signature, graph_cache_key,
                               _cache_binding_pairs, _tensor_signature, _ReplayPlan)
        infos = self._step_infos(first_batch_info, next_batch_infos, num_spec_steps)
        if not _prepare_only and not getattr(input_ids, "is_meta", False):
            self._validate_launch_inputs(infos, input_ids, positions)
        key_builder = getattr(self.runtime, "_graph_cache_key", graph_cache_key)
        dump_enabled = bool(dump or dump_dir)
        local_key = Glm52MTPGraphCacheKey(
            token_indices_to_sample.numel(), input_ids.numel(), num_spec_steps,
            int(self.runtime.mtp_args.num_nextn_predict_layers),
            key_builder(input_ids, first_batch_info),
            tuple(key_builder(info.index_rope_positions, info)
                  for info in infos[1:]),
            bool(return_step_logits),
            dump_enabled)
        key = self._collective_keys.get(local_key)
        collective_layout = collective_binding = None
        if self.runtime.args.tp_size > 1:
            step_keys = (local_key.first_batch_info_hash, *local_key.next_batch_infos_hash)
            collective_layout = ("mtp", local_key.batch_size, local_key.first_num_tokens,
                                 local_key.num_spec_steps, local_key.num_mtp_layers,
                                 tuple(step[:-1] for step in step_keys),
                                 local_key.return_step_logits, local_key.dump_enabled)
            collective_binding = tuple(step[-1] for step in step_keys)
            key = self.graph_cache.static_graph_key(local_key)
            if key is None:
                key = self.runtime.communication.graph_cache_key(
                    collective_layout, collective_binding, self.graph_cache)
        else:
            key = self._layout_key(local_key)
        inputs = (input_ids, positions, target_hidden_states,
                  token_indices_to_sample, position_zero, infos)
        # Sessions bind device addresses at capture time. As in target decode,
        # copy new requests into those buffers before replaying the same graph.
        entry = self.graph_cache.entries.get(key)
        if entry is None:
            self._replay_inputs.pop(key, None)
            self._replay_binding_signatures.pop(key, None)
            replay = None
        else:
            replay = self._replay_inputs.get(key)
        if replay is not None:
            local_needs_recapture = False
            local_error = None
            fixed_inputs = None
            try:
                fixed_inputs = replay.apply(inputs)
            except ValueError as err:
                if (self.graph_cache.static_keys is None and
                        ("captured replay input storage or layout changed" in str(err) or
                         "captured persistent cache storage or layout changed" in str(err))):
                    local_needs_recapture = True
                else:
                    local_error = err
            needs_recapture = local_needs_recapture
            if (collective_layout is not None and
                    (local_error is not None or self.graph_cache.static_keys is None) and
                    callable(sync_fn := getattr(self.runtime.communication, "sync_recapture", None))):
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
                self.graph_cache.discard(key)
                self._replay_inputs.pop(key, None)
                self._replay_binding_signatures.pop(key, None)
                self._collective_keys = {
                    local: collective for local, collective in self._collective_keys.items()
                    if collective != key
                }
                entry = None
                replay = None
            else:
                old_infos = fixed_inputs[-1]
                binding = tuple(step[-1] for step in (local_key.first_batch_info_hash,
                                                      *local_key.next_batch_infos_hash))
                if self._replay_binding_signatures.get(key) != binding:
                    # Validate aliases across the whole sequence and upload
                    # once; per-step commits would silently make the last
                    # address win for a pool shared at capture time.
                    pairs = [pair for old_info, new_info in zip(old_infos, infos)
                             for pair in _cache_binding_pairs(old_info, new_info)]
                    entry.builder.update_external_addrs(pairs, allow_unused=True)
                    self._replay_binding_signatures[key] = binding
                inputs = fixed_inputs
        (input_ids, positions, target_hidden_states,
         token_indices_to_sample, position_zero, infos) = inputs
        first_batch_info = infos[0]
        # The captured builder selects and validates its callback before launch;
        # target and MTP graphs can have different expert groups.
        # Do not recursively rebuild external signatures on a stable replay;
        # the input contracts and current pool layouts/addresses selected the
        # captured entry. Full input signatures remain on the capture path.
        entry = self.graph_cache.entries.get(key)
        if entry is None:
            bindings = (external_signature(input_ids, positions, first_batch_info),
                        _tensor_signature(target_hidden_states),
                        _tensor_signature(token_indices_to_sample),
                        _tensor_signature(position_zero),
                        tuple(external_signature(info.index_rope_positions,
                                                 info.index_rope_positions, info)
                              for info in infos[1:]))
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
                retained.extend(result.step_logits or ())
                builder.compile_pipeline(dump_dir, outputs=retained)
                output = Glm52MTPDraftOutput(
                    builder.resolve(draft).swapaxes(0, 1), builder.resolve(result.final_hidden_states),
                    builder.resolve(result.final_positions),
                    builder.resolve(result.first_topk_indices)
                    if result.first_topk_indices is not None else None,
                    tuple(builder.resolve(t) for t in result.step_logits)
                    if result.step_logits is not None else None,
                    builder.resolve(draft))
                outputs = {name: builder.resolve(t) for name, t in context.outputs.items()}
                outputs.update(draft=output, external=(draft, later, infos, input_ids,
                               positions, target_hidden_states, token_indices_to_sample,
                               position_zero))
                entry = GraphEntry(builder, outputs, bindings, model=mtp_model,
                                   collective_key=key if collective_layout is not None else None)
                evicted_key = self.graph_cache.put(key, entry)
                if evicted_key is not None:
                    self._replay_inputs.pop(evicted_key, None)
                    self._replay_binding_signatures.pop(evicted_key, None)
                    for local, collective in tuple(self._collective_keys.items()):
                        if collective == evicted_key:
                            self._collective_keys.pop(local, None)
                self.proposer = proposer
                # Publish only after the graph has been resolved and cached.
                # This mirrors Runtime.forward's model lifecycle and prevents
                # a partial capture from looking usable to MTP callers.
                self.runtime.mtp_model = mtp_model
                self._replay_binding_signatures[key] = tuple(
                    step[-1] for step in (local_key.first_batch_info_hash,
                                          *local_key.next_batch_infos_hash))
            except Exception:
                self._replay_inputs.pop(key, None)
                self._replay_binding_signatures.pop(key, None)
                builder.close()
                raise
        elif dump_dir:
            entry.builder.write_dump_artifacts(dump_dir)
        if replay is None:
            self._replay_inputs[key] = _ReplayPlan(inputs)
        if collective_layout is not None and self.graph_cache.static_keys is None:
            self._collective_keys = {local: collective for local, collective in self._collective_keys.items()
                                     if collective != key}
            self._collective_keys[local_key] = key
        if not _prepare_only:
            try:
                entry.builder.run_pipeline(device_id=self.device_id, callback_path=callback_path)
            except Exception as exc:
                if self.graph_cache.static_keys is not None:
                    raise self.graph_cache.invalidate_static("MTP graph launch failed") from exc
                self.graph_cache.discard(key)
                self._collective_keys = {
                    local: collective for local, collective in self._collective_keys.items()
                    if collective != key
                }
                if self.runtime.args.tp_size > 1:
                    self.runtime.communication.invalidate_graph_cache_keys()
                self._replay_inputs.pop(key, None)
                self._replay_binding_signatures.pop(key, None)
                self.runtime.last_outputs, self.runtime.last_builder = {}, None
                self.runtime.mtp_model = None
                raise
        self.runtime.last_builder = entry.builder
        self.runtime.mtp_model = entry.model
        self.runtime.last_outputs = {k: v for k, v in entry.outputs.items()
                                     if k not in ("draft", "external")}
        return entry.outputs["draft"]

    __call__ = forward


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
