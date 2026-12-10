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
    first_batch_info_hash: int
    next_batch_infos_hash: int
    return_step_logits: bool

    def hash(self):
        value = 0
        for item in (self.batch_size, self.first_num_tokens, self.num_spec_steps,
                     self.num_mtp_layers, self.first_batch_info_hash,
                     self.next_batch_infos_hash, int(self.return_step_logits)):
            value ^= int(item) + 0x9E3779B97F4A7C15 + (value << 6) + (value >> 2)
            value &= 0xFFFFFFFFFFFFFFFF
        return value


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
        if any(entry.builder is self.runtime.last_builder for entry in self.graph_cache.entries.values()):
            self.runtime.last_outputs, self.runtime.last_builder = {}, None
        self.graph_cache.clear()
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
                # Preserve the execution path's caller-visible draft buffer,
                # including its unwritten placeholder in hidden-only mode.
                draft = torch.empty((num_spec_steps, token_indices_to_sample.numel()),
                                    dtype=torch.int32, device=input_ids.device)
                later = (torch.arange(token_indices_to_sample.numel(), dtype=torch.int64,
                                      device=input_ids.device)
                         if num_spec_steps > 1 else None)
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
                *, next_batch_infos=None, return_step_logits=False, position_zero=None,
                dump_dir=None):
        """Prepare the same executable graph used by forward, without launching."""
        return self.forward(
            first_batch_info, input_ids, positions, target_hidden_states,
            token_indices_to_sample, num_spec_steps, next_batch_infos=next_batch_infos,
            return_step_logits=return_step_logits, position_zero=position_zero,
            dump_dir=dump_dir, _prepare_only=True)

    def forward(self, first_batch_info, input_ids, positions,
                 target_hidden_states, token_indices_to_sample,
                 num_spec_steps, *, next_batch_infos=None,
                 return_step_logits=False, dump_dir=None, callback_path=None,
                 position_zero=None, _prepare_only=False):
        """Replay fixed inputs. TP ranks must capture and invalidate together."""
        from ..runtime import GraphEntry

        infos = self._step_infos(first_batch_info, next_batch_infos, num_spec_steps)
        # Match Golden's MTP cache identity exactly. Input tensors and batch
        # metadata are fixed caller-owned buffers for a cached graph; they are
        # not additional cache-key fields.
        key = Glm52MTPGraphCacheKey(
            token_indices_to_sample.numel(), input_ids.numel(), num_spec_steps,
            int(self.runtime.mtp_args.num_nextn_predict_layers),
            0,
            len(next_batch_infos or ()),
            bool(return_step_logits))
        entry = self.graph_cache.get(key)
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
                entry = GraphEntry(builder, outputs, model=mtp_model,
                                   owners=(draft, later, infos, input_ids, positions,
                                           target_hidden_states, token_indices_to_sample, position_zero, output))
                self.graph_cache.put(key, entry)
                self.proposer = proposer
                # Publish only after the graph has been resolved and cached.
                # This mirrors Runtime.forward's model lifecycle and prevents
                # a partial capture from looking usable to MTP callers.
                self.runtime.mtp_model = mtp_model
            except Exception:
                builder.close()
                raise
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
