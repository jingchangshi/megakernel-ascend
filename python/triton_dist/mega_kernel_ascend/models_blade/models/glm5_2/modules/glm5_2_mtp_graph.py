"""MTP capture/cache/launch using TD storage and compilation, not DAGCapture."""
from dataclasses import dataclass

import torch

from .glm5_2_mtp import Glm52MTPDraftOutput, Glm52MTPPhaseOutput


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

    def clear(self):
        self.graph_cache.clear()

    def forward(self, first_batch_info, input_ids, positions,
                 target_hidden_states, token_indices_to_sample,
                 num_spec_steps, *, next_batch_infos=None,
                 return_step_logits=False, dump_dir=None, callback_path=None):
        from ..runtime import (GraphEntry, external_signature, graph_cache_key,
                               _tensor_signature)
        if num_spec_steps <= 0:
            raise ValueError("num_spec_steps must be positive")
        if num_spec_steps > 1 and len(next_batch_infos or ()) < num_spec_steps - 1:
            raise ValueError("next_batch_infos must contain every later MTP step")
        infos = (first_batch_info, *(next_batch_infos or ())[:num_spec_steps - 1])
        for step, info in enumerate(infos[1:], 1):
            if info.index_rope_positions is None:
                raise ValueError(f"next_batch_infos[{step - 1}] lacks index_rope_positions")
        key = Glm52MTPGraphCacheKey(
            token_indices_to_sample.numel(), input_ids.numel(), num_spec_steps,
            int(self.runtime.mtp_args.num_nextn_predict_layers),
            graph_cache_key(input_ids, first_batch_info),
            tuple(graph_cache_key(info.index_rope_positions, info) for info in infos[1:]),
            bool(return_step_logits))
        # The captured builder selects and validates its callback before launch;
        # target and MTP graphs can have different expert groups.
        bindings = (external_signature(input_ids, positions, first_batch_info),
                    _tensor_signature(target_hidden_states),
                    _tensor_signature(token_indices_to_sample),
                    tuple(external_signature(info.index_rope_positions,
                                             info.index_rope_positions, info)
                          for info in infos[1:]))
        entry = self.graph_cache.get(key, bindings)
        if entry is None:
            builder = self.runtime._builder()
            try:
                context = self.runtime.context
                draft = context.tensor((num_spec_steps, token_indices_to_sample.numel()), torch.int32)
                later = torch.arange(token_indices_to_sample.numel(), dtype=torch.int64,
                                     device=input_ids.device)
                with context.capture(dump=bool(dump_dir)):
                    from .glm5_2_mtp import Glm52MTPModel, Glm52SGLangMTPProposer
                    mtp_model = Glm52MTPModel(builder, self.runtime.mtp_args)
                    # Match BlockRT's public runner: a single step returns
                    # hidden/positions only; multi-step delegates to greedy
                    # LM-head/argmax generation in the base proposer.
                    proposer = Glm52SGLangMTPProposer(mtp_model, mtp_model.embedding)
                    result = proposer(
                        first_batch_info, input_ids, positions, target_hidden_states,
                        token_indices_to_sample, num_spec_steps,
                        next_batch_infos=infos[1:], draft_token_ids_tensor=draft,
                        later_sample_indices=later, return_step_logits=return_step_logits)
                retained = [draft, result.final_hidden_states, result.final_positions]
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
                    if result.step_logits is not None else None)
                outputs = {name: builder.resolve(t) for name, t in context.outputs.items()}
                outputs.update(draft=output, external=(draft, later, infos, input_ids,
                               positions, target_hidden_states, token_indices_to_sample))
                entry = GraphEntry(builder, outputs, bindings)
                self.graph_cache.put(key, entry)
                self.proposer = proposer
                # Publish only after the graph has been resolved and cached.
                # This mirrors Runtime.forward's model lifecycle and prevents
                # a partial capture from looking usable to MTP callers.
                self.runtime.mtp_model = mtp_model
            except Exception:
                builder.close()
                raise
        try:
            entry.builder.run_pipeline(device_id=self.device_id, callback_path=callback_path)
        except Exception:
            self.graph_cache.discard(key)
            self.runtime.last_outputs, self.runtime.last_builder = {}, None
            raise
        self.runtime.last_builder = entry.builder
        self.runtime.last_outputs = {k: v for k, v in entry.outputs.items()
                                     if k not in ("draft", "external")}
        return entry.outputs["draft"]

    __call__ = forward


class Glm52MTPPhaseGraphRunner:
    """Capture/cache a hidden-only MTP phase with external input bindings."""

    def __init__(self, proposer=None, *, runtime, cache_capacity=16):
        from ..runtime import ModelCache
        self.proposer, self.runtime = proposer, runtime
        self.graph_cache = ModelCache(cache_capacity)

    def clear(self):
        self.graph_cache.clear()

    def forward(self, batch_info, input_ids, positions, previous_hidden_states,
                *, position_zero=None, dump_dir=None, callback_path=None):
        from ..runtime import GraphEntry, external_signature, graph_cache_key, _tensor_signature
        key = ("mtp-phase", graph_cache_key(input_ids, batch_info))
        bindings = (external_signature(input_ids, positions, batch_info),
                    _tensor_signature(previous_hidden_states),
                    _tensor_signature(position_zero))
        entry = self.graph_cache.get(key, bindings)
        if entry is None:
            builder = self.runtime._builder()
            try:
                with self.runtime.context.capture(dump=bool(dump_dir)):
                    from .glm5_2_mtp import Glm52MTPModel, Glm52SGLangMTPProposer
                    mtp_model = Glm52MTPModel(builder, self.runtime.mtp_args)
                    proposer = Glm52SGLangMTPProposer(mtp_model, mtp_model.embedding)
                    hidden, _ = proposer.build_phase(
                        batch_info, input_ids, positions, previous_hidden_states,
                        position_zero=position_zero)
                builder.compile_pipeline(dump_dir, outputs=(hidden,))
                outputs = {name: builder.resolve(value)
                           for name, value in self.runtime.context.outputs.items()}
                outputs["hidden"] = builder.resolve(hidden)
                # Keep all address-bound inputs alive for the cached graph.
                outputs["external"] = (input_ids, positions, batch_info,
                                        previous_hidden_states, position_zero)
                entry = GraphEntry(builder, outputs, bindings)
                self.graph_cache.put(key, entry)
                self.proposer = proposer
                # The phase capture is a valid MTP model only after its
                # outputs have been resolved and the entry is cached.
                self.runtime.mtp_model = mtp_model
            except Exception:
                builder.close()
                raise
        try:
            entry.builder.run_pipeline(
                device_id=self.runtime.context.device.index or 0,
                callback_path=callback_path)
        except Exception:
            self.graph_cache.discard(key)
            self.runtime.last_outputs, self.runtime.last_builder = {}, None
            raise
        self.runtime.last_builder = entry.builder
        self.runtime.last_outputs = {k: v for k, v in entry.outputs.items() if k != "external"}
        return Glm52MTPPhaseOutput(entry.outputs["hidden"], None)


__all__ = ["Glm52MTPGraphCacheKey", "Glm52MTPGraphRunner",
           "Glm52MTPPhaseGraphRunner"]
