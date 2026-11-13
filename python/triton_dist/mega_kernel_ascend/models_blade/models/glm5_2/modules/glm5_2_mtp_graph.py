"""MTP capture/cache/launch using TD storage and compilation, not DAGCapture."""
from dataclasses import dataclass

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
        # Local MTP layout/binding -> collective key. Stable replay uses the
        # captured key; only a new layout enters host rendezvous.
        self._collective_keys = {}

    def clear(self):
        self.graph_cache.clear()
        self._replay_inputs.clear()
        self._collective_keys.clear()
        if self.runtime.args.tp_size > 1:
            self.runtime.communication.invalidate_graph_cache_keys()

    @staticmethod
    def _layout_key(key):
        """Return MTP graph layout without rank-local KV bindings."""
        step_keys = (key.first_batch_info_hash, *key.next_batch_infos_hash)
        return (key.batch_size, key.first_num_tokens, key.num_spec_steps,
                key.num_mtp_layers, tuple(step[:-1] for step in step_keys),
                key.return_step_logits)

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
        with context.capture(dump=dump):
            if symbolic_buffers:
                draft = context.tensor((num_spec_steps, token_indices_to_sample.numel()), torch.int32)
                later = context.tensor((token_indices_to_sample.numel(),), torch.int64)
            else:
                # Preserve the execution path's caller-visible draft buffer,
                # including its unwritten placeholder in hidden-only mode.
                draft = torch.empty((num_spec_steps, token_indices_to_sample.numel()),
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

    def prepare(self, first_batch_info, input_ids, positions,
                target_hidden_states, token_indices_to_sample, num_spec_steps,
                *, next_batch_infos=None, return_step_logits=False, position_zero=None):
        """Compile the same proposer with no draft storage or execution context."""
        infos = self._step_infos(first_batch_info, next_batch_infos, num_spec_steps)
        with self.runtime._dispatch_preparation() as builder:
            self._capture(
                builder, infos, input_ids, positions, target_hidden_states,
                token_indices_to_sample, num_spec_steps,
                return_step_logits=return_step_logits, position_zero=position_zero,
                symbolic_buffers=True)
            return builder.compile_dispatch()

    def forward(self, first_batch_info, input_ids, positions,
                 target_hidden_states, token_indices_to_sample,
                 num_spec_steps, *, next_batch_infos=None,
                 return_step_logits=False, dump_dir=None, callback_path=None,
                 position_zero=None):
        from ..runtime import (GraphEntry, external_signature, graph_cache_key,
                               _replay_input, _tensor_signature)
        infos = self._step_infos(first_batch_info, next_batch_infos, num_spec_steps)
        local_key = Glm52MTPGraphCacheKey(
            token_indices_to_sample.numel(), input_ids.numel(), num_spec_steps,
            int(self.runtime.mtp_args.num_nextn_predict_layers),
            graph_cache_key(input_ids, first_batch_info),
            tuple(graph_cache_key(info.index_rope_positions, info) for info in infos[1:]),
            bool(return_step_logits))
        key = self._collective_keys.get(local_key)
        collective_layout = collective_binding = None
        if self.runtime.args.tp_size > 1:
            if key is None or key not in self.graph_cache.entries:
                if any(self._layout_key(local) == self._layout_key(local_key)
                       for local in self._collective_keys):
                    raise RuntimeError(
                        "MTP KV/index cache binding changed for an active graph; "
                        "call clear_graph_cache() collectively on all TP ranks")
                step_keys = (local_key.first_batch_info_hash, *local_key.next_batch_infos_hash)
                collective_layout = ("mtp", local_key.batch_size, local_key.first_num_tokens,
                                     local_key.num_spec_steps, local_key.num_mtp_layers,
                                     tuple(step[:-1] for step in step_keys),
                                     local_key.return_step_logits)
                collective_binding = tuple(step[-1] for step in step_keys)
                key = self.runtime.communication.graph_cache_key(
                    collective_layout, collective_binding, self.graph_cache)
        else:
            key = local_key
        inputs = (input_ids, positions, target_hidden_states,
                  token_indices_to_sample, position_zero, infos)
        # Sessions bind device addresses at capture time. As in target decode,
        # copy new requests into those buffers before replaying the same graph.
        fixed_inputs = self._replay_inputs.get(key)
        if fixed_inputs is not None:
            inputs = _replay_input(fixed_inputs, inputs)
        (input_ids, positions, target_hidden_states,
         token_indices_to_sample, position_zero, infos) = inputs
        first_batch_info = infos[0]
        # The captured builder selects and validates its callback before launch;
        # target and MTP graphs can have different expert groups.
        bindings = (external_signature(input_ids, positions, first_batch_info),
                    _tensor_signature(target_hidden_states),
                    _tensor_signature(token_indices_to_sample),
                    _tensor_signature(position_zero),
                    tuple(external_signature(info.index_rope_positions,
                                             info.index_rope_positions, info)
                          for info in infos[1:]))
        entry = self.graph_cache.get(key, bindings)
        if entry is None:
            builder = self.runtime._builder()
            try:
                context = self.runtime.context
                mtp_model, proposer, result, draft, later = self._capture(
                    builder, infos, input_ids, positions, target_hidden_states,
                    token_indices_to_sample, num_spec_steps,
                    return_step_logits=return_step_logits, position_zero=position_zero,
                    dump=bool(dump_dir))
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
                    for local, collective in tuple(self._collective_keys.items()):
                        if collective == evicted_key:
                            self._collective_keys.pop(local, None)
                if collective_layout is not None:
                    self._collective_keys[local_key] = key
                self.proposer = proposer
                # Publish only after the graph has been resolved and cached.
                # This mirrors Runtime.forward's model lifecycle and prevents
                # a partial capture from looking usable to MTP callers.
                self.runtime.mtp_model = mtp_model
            except Exception:
                builder.close()
                raise
        self._replay_inputs[key] = inputs
        try:
            entry.builder.run_pipeline(device_id=self.device_id, callback_path=callback_path)
        except Exception:
            self.graph_cache.discard(key)
            self._collective_keys = {
                local: collective for local, collective in self._collective_keys.items()
                if collective != key
            }
            if self.runtime.args.tp_size > 1:
                self.runtime.communication.invalidate_graph_cache_keys()
            self._replay_inputs.pop(key, None)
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
