"""Executable GLM5.2 facades and explicitly named graph entry points."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

from .runtime import Glm52Runtime
from .glm5_2_model import Glm52GraphModel, Glm52MegaModel, Glm52ModelCore, build_glm5_2_graph


class Glm52MTPMegaKernel:
    """MTP-only runtime; never constructs target layers, KV state or LM head.

    Weight names follow SGLang/BlockRT. Values follow TD's rank-local logical
    checkpoint contract (not an opaque BlockRT-format tensor descriptor).
    An already device-resident contiguous BF16 embedding aliases its source.
    """

    def __init__(self, model_args, weight_dict, tp_size=1, tp_rank=0,
                 ep_size=1, ep_rank=0, **runtime_kwargs):
        if model_args.num_nextn_predict_layers <= 0:
            raise ValueError("num_nextn_predict_layers must be positive")
        if int(ep_size) > 1 and int(tp_size) > 1:
            raise NotImplementedError("EP expert parallelism currently requires TP1")
        self.model_args = replace(deepcopy(model_args), tp_size=int(tp_size),
                                  tp_rank=int(tp_rank), ep_size=int(ep_size),
                                  ep_rank=int(ep_rank))
        self.tp_size, self.tp_rank = int(tp_size), int(tp_rank)
        self.ep_size, self.ep_rank = int(ep_size), int(ep_rank)
        self._runtime_kwargs = dict(runtime_kwargs)
        self.runtime = None
        self.load_weights(weight_dict)

    @property
    def model(self):
        if self.runtime.mtp_model is None:
            raise RuntimeError("MTP model modules are materialized when an MTP graph is captured")
        return SimpleNamespace(mtp_model=self.runtime.mtp_model,
                               embed_tokens=self.runtime.mtp_model.embedding)

    def load_weights(self, weight_dict):
        from .mtp_weights import prepare_mtp_weights
        from .modules.glm5_2_mtp_graph import Glm52MTPGraphRunner
        # Validate aliases before retiring the old runtime. Binding itself
        # remains strict about missing parameters, dtype and physical shape.
        mapped = prepare_mtp_weights(weight_dict, self.model_args)
        # Discard all address-bound graphs before replacing parameter storage.
        if self.runtime is not None:
            self.runtime.close()
            self.runtime = None
        self.runtime = Glm52Runtime(
            self.model_args, mapped, weights_rank_local=True,
            _mtp_only=True, **self._runtime_kwargs)
        # Match the reference facade: its one-step sequence is hidden-only,
        # while >1 steps dispatch to the greedy proposer. Golden tests use the
        # ordinary Glm52MTPProposer explicitly when they also need logits.
        self.runtime._mtp_runner = Glm52MTPGraphRunner(
            None, runtime=self.runtime,
            cache_capacity=self.runtime.mtp_cache.capacity)

    def run_mtp_sequence(self, first_batch_info, input_ids, positions,
                         target_hidden_states, token_indices_to_sample,
                         num_spec_steps, next_batch_infos=None, return_step_logits=False):
        return self.runtime.run_mtp_sequence(
            first_batch_info, input_ids, positions, target_hidden_states,
            token_indices_to_sample, num_spec_steps, next_batch_infos,
            return_step_logits)

    def forward_mtp_sequence(self, phase, first_batch_info, input_ids, positions,
                             previous_hidden_states, num_forward_steps, next_batch_infos=None):
        return self.runtime.forward_mtp_sequence(
            phase, first_batch_info, input_ids, positions, previous_hidden_states,
            num_forward_steps, next_batch_infos)

    sglang_fused_extend_abi = 2

    def forward_mtp_fused_extend(self, **kwargs):
        return self.runtime.forward_mtp_fused_extend(**kwargs)

    def forward_mtp_phase(self, phase, batch_info, input_ids, positions,
                          previous_hidden_states, prev_dsa_topk_indices=None,
                          capture_dsa_topk_indices=False):
        return self.runtime.forward_mtp_phase(
            phase, batch_info, input_ids, positions, previous_hidden_states,
            prev_dsa_topk_indices, capture_dsa_topk_indices)

    def clear_graph_cache(self):
        self.runtime.clear_graph_cache()

    def close(self):
        if self.runtime is not None:
            self.runtime.close()
            self.runtime = None


# The historical name in glm5_2_model remains graph-only for internal callers.
# Keep public executable ownership unambiguous at this integration boundary.
class Glm52MegaKernel:
    """Executable target facade accepting rank-local TD checkpoint tensors."""

    def __init__(self, model_args, weight_dict, tp_size=1, tp_rank=0,
                 ep_size=1, ep_rank=0, **runtime_kwargs):
        self.model_args = replace(deepcopy(model_args), tp_size=int(tp_size),
                                  tp_rank=int(tp_rank), ep_size=int(ep_size),
                                  ep_rank=int(ep_rank))
        self.runtime = Glm52Runtime(self.model_args, weight_dict,
                                    weights_rank_local=True, **runtime_kwargs)

    @property
    def model(self):
        if self.runtime.model is None:
            raise RuntimeError("target model modules are materialized when a graph is captured")
        return self.runtime.model

    def forward(self, forward_batch_info, input_ids, positions,
                intermediate_tensors=None, inputs_embeds=None):
        """Submit a graph using fixed caller buffers. Clear it before swapping pools."""
        return self.runtime.forward(
            input_ids, positions, info=forward_batch_info,
            intermediate_tensors=intermediate_tensors, inputs_embeds=inputs_embeds)

    @property
    def outs(self):
        return self.runtime.last_outputs.get("logits")

    @property
    def last_hidden_states(self):
        return self.runtime.last_outputs.get("final_hidden")

    def load_weights(self, weight_dict):
        return self.runtime.load_weights(weight_dict)

    def dump_layer_outputs(self, directory):
        return self.runtime.dump_layer_outputs(directory)

    def clear_graph_cache(self):
        self.runtime.clear_graph_cache()

    def close(self):
        self.runtime.close()


__all__ = ["Glm52MegaKernel", "Glm52MTPMegaKernel", "Glm52GraphModel",
           "Glm52MegaModel", "Glm52ModelCore", "build_glm5_2_graph"]
