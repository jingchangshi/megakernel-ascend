"""TD graph-building MTP modules with the BlockRT public layering."""
from dataclasses import dataclass

import torch

from ..context import record, retain_output
from ..graph_builder import tensor
from ..glm5_2_model import Embedding
from ..glm5_2_layer import Glm52DecoderLayer
from ..layernorm import RMSNorm
from ..linear import Linear, LmHead


@dataclass
class Glm52MTPDraftOutput:
    token_ids: torch.Tensor
    final_hidden_states: torch.Tensor
    final_positions: torch.Tensor
    first_topk_indices: torch.Tensor | None
    step_logits: tuple | None = None
    token_ids_storage: torch.Tensor | None = None
    first_hidden_states: torch.Tensor | None = None


@dataclass
class Glm52MTPPhaseOutput:
    hidden_states: torch.Tensor
    dsa_topk_indices: torch.Tensor | None


class Glm52MTPSharedHead:
    """MTP final norm and vocabulary projection."""
    def __init__(self, builder_or_args, args=None, *, prefix="model.shared_head"):
        if args is None:
            builder, args = None, builder_or_args
        else:
            builder = builder_or_args
        self.builder, self.args = builder, args
        self.norm = RMSNorm(builder, args.hidden_size, args.rms_norm_eps,
                            prefix=prefix + ".norm")
        self.head = LmHead(builder, args.hidden_size,
                           args.vocab_size // args.tp_size,
                           prefix=prefix + ".head")

    def normalize(self, hidden_states):
        normalized, _ = self.norm(hidden_states)
        return normalized

    def __call__(self, hidden_states):
        return self.head(self.normalize(hidden_states))

    forward = __call__


class Glm52MTPDecoderLayer:
    """One NextN decoder layer plus its shared head."""
    def __init__(self, builder_or_args, args=None, tp_size=1, tp_rank=0,
                 *, layer_id=None):
        if args is None:
            builder, args = None, builder_or_args
        elif isinstance(args, int):
            # Reference form: (model_args, layer_id, tp_size, tp_rank).
            layer_id, tp_size, tp_rank = args, tp_size, tp_rank
            builder, args = None, builder_or_args
        else:
            builder = builder_or_args
        # TD internal form carries TP in args; reference form passes it
        # explicitly. Validate only the latter rather than applying TP=1
        # defaults to a builder-less internal (None, args) construction.
        if isinstance(builder_or_args, type(args)) and (
                int(tp_size), int(tp_rank)) != (args.tp_size, args.tp_rank):
            raise ValueError("TP size/rank must match model_args")
        if layer_id is None:
            raise TypeError("layer_id is required")
        self.builder, self.args = builder, args
        self.layer_id = int(layer_id)
        root = f"model.layers.{self.layer_id}"
        self.prefix = root
        self.enorm = RMSNorm(builder, args.hidden_size, args.rms_norm_eps,
                             prefix=root + ".enorm")
        self.hnorm = RMSNorm(builder, args.hidden_size, args.rms_norm_eps,
                             prefix=root + ".hnorm")
        self.eh_proj = Linear(builder, 2 * args.hidden_size, args.hidden_size,
                              prefix=root + ".eh_proj")
        self.mtp_block = Glm52DecoderLayer(builder, args, self.layer_id)
        self.shared_head = Glm52MTPSharedHead(builder, args,
                                               prefix=root + ".shared_head")

    def __call__(self, info, positions, token_hidden, previous_hidden_states,
                 position_zero=None, prev_topk_indices=None,
                 force_reuse_topk=False, mask_position_zero=True):
        # The native equal operator embeds scalar zero. The reference also
        # uses equal(positions, 0); its position_zero argument is compatibility
        # metadata, not a dynamically supplied masking threshold.
        if position_zero is not None and (position_zero.numel() != 1 or
                                         position_zero.dtype != positions.dtype):
            raise ValueError("position_zero must be a scalar with positions dtype")
        if token_hidden.shape != previous_hidden_states.shape:
            raise ValueError("token_hidden and previous_hidden_states must have the same shape")
        if mask_position_zero:
            cond = tensor(positions.shape, torch.int8)
            self.builder.make_equal_scalar_1d(positions, cond, scalar_value=0)
            zero = self.builder.make_zeros_like(token_hidden)
            masked = tensor(token_hidden.shape, token_hidden.dtype)
            self.builder.make_select_v2(cond.view(torch.uint8), zero,
                                        token_hidden, masked)
            token_hidden = masked
        token_hidden, _ = self.enorm(token_hidden)
        previous_hidden_states, _ = self.hnorm(previous_hidden_states)
        combined = tensor((token_hidden.shape[0], 2 * self.args.hidden_size),
                          token_hidden.dtype)
        self.builder.make_concat_d(token_hidden, previous_hidden_states, combined)
        hidden = self.eh_proj(combined)
        hidden, residual, topk = self.mtp_block(
            info, hidden, None, run_attention=True,
            prev_topk_indices=prev_topk_indices,
            force_reuse_topk=force_reuse_topk)
        summed = tensor(hidden.shape, hidden.dtype)
        self.builder.make_add(hidden, residual, summed)
        recycle = self.shared_head.normalize(summed)
        record(f"{self.prefix}.mtp_hidden", recycle)
        return summed, recycle, topk

    forward = __call__


class Glm52MTPModel:
    """Container for MTP layers with the reference model method names."""
    def __init__(self, builder_or_args, args=None, tp_size=None, tp_rank=None,
                 *, step=None):
        # TD uses (builder, args); the reference uses (model_args, tp_size,
        # tp_rank).  A graph-only model has no eager device module, so the
        # latter form simply selects the same symbolic implementation.
        if args is None or isinstance(args, int):
            if args is not None:
                tp_size, tp_rank = args, tp_size
            builder, args = None, builder_or_args
        else:
            builder = builder_or_args
        if tp_size is not None and int(tp_size) != args.tp_size:
            raise ValueError("TP size must match model_args")
        if tp_rank is not None and int(tp_rank) != args.tp_rank:
            raise ValueError("TP rank must match model_args")
        if args.num_nextn_predict_layers <= 0:
            raise ValueError("num_nextn_predict_layers must be greater than zero")
        self.builder, self.args = builder, args
        self.num_mtp_layers = (1 if step is not None
                               else int(args.num_nextn_predict_layers))
        self.mtp_start_layer_idx = int(args.num_hidden_layers)
        self.selected_step = int(step or 0)
        self.index_share_for_mtp_iteration = getattr(args, "index_share_for_mtp_iteration", True)
        self.embedding = Embedding(builder, args.vocab_size, args.hidden_size)
        self.layers = [Glm52MTPDecoderLayer(
            builder, args,
            layer_id=self.mtp_start_layer_idx + (self.selected_step if step is not None else i))
            for i in range(self.num_mtp_layers)]
        self.layer_id = self.layers[0].layer_id if step is not None else None

    def _layer(self, step):
        return self.layers[int(step) % self.num_mtp_layers]

    def normalize_for_logits(self, hidden_states, spec_step_idx=0):
        return self._layer(spec_step_idx).shared_head.normalize(hidden_states)

    def compute_logits(self, hidden_states, spec_step_idx=0):
        logits = self._layer(spec_step_idx).shared_head(hidden_states)
        return (self.builder.make_all_gather(logits)
                if self.builder is not None and self.args.tp_size > 1 else logits)

    def project_normalized_logits(self, hidden_states, spec_step_idx):
        logits = self._layer(spec_step_idx).shared_head.head(hidden_states)
        return (self.builder.make_all_gather(logits)
                if self.args.tp_size > 1 else logits)

    def __call__(self, info, input_ids, positions, previous_hidden,
                 *, prev_topk=None, force_reuse_topk=False,
                 position_zero=None, spec_step_idx=0,
                 mask_position_zero=True):
        # Old TD call order is (info, ids, positions, hidden); keep it as a
        # small compatibility adapter while ``forward`` exposes the reference
        # token-hidden call order.
        return self.forward(
            info, positions, self.embedding(input_ids), previous_hidden,
            position_zero=position_zero, spec_step_idx=spec_step_idx,
            prev_topk_indices=prev_topk, force_reuse_topk=force_reuse_topk,
            mask_position_zero=mask_position_zero)

    def _legacy_layer(self, info, input_ids, positions, previous_hidden,
                      *, prev_topk=None, force_reuse_topk=False, step=0):
        layer = self._layer(step)
        token_hidden = self.embedding(input_ids)
        return layer(info, positions, token_hidden, previous_hidden,
                     prev_topk_indices=prev_topk,
                     force_reuse_topk=force_reuse_topk)

    def forward(self, info, positions, token_hidden, previous_hidden_states,
                position_zero=None, spec_step_idx=0, prev_topk_indices=None,
                force_reuse_topk=None, mask_position_zero=True):
        return self._layer(spec_step_idx)(
            info, positions, token_hidden, previous_hidden_states,
            position_zero=position_zero, prev_topk_indices=prev_topk_indices,
            force_reuse_topk=(spec_step_idx > 0 and self.index_share_for_mtp_iteration)
            if force_reuse_topk is None else force_reuse_topk,
            mask_position_zero=mask_position_zero)


class Glm52MTPProposer:
    """Graph-building recurrent proposer matching BlockRT's public contract."""

    def __init__(self, mtp_model, token_embedder):
        self.mtp_model = mtp_model
        self.token_embedder = token_embedder
        self.builder = mtp_model.builder

    @staticmethod
    def _select_rows(builder, value, indices):
        flattened = value.reshape(-1, *value.shape[2:]) if value.ndim >= 3 else value
        return builder.make_select_rows(flattened, indices)

    def build_phase(self, batch_info, input_ids, positions,
                    previous_hidden_states, *, position_zero=None):
        """Build the hidden-only one-step phase consumed by SGLang.

        No shared head, argmax, token buffer, or scatter node is registered;
        sampling remains outside the TD graph exactly as in BlockRT.
        """
        token_hidden = self.token_embedder(input_ids)
        _, recycle, topk = self.mtp_model.forward(
            batch_info, positions, token_hidden, previous_hidden_states,
            position_zero=position_zero, spec_step_idx=0,
            prev_topk_indices=None, force_reuse_topk=False)
        # SGLang owns sampling and consumes one hidden row per input row.  Do
        # not insert an otherwise redundant index op here: the reference
        # hidden-only phase returns the normalized recurrent tensor directly.
        return recycle, topk

    def __call__(self, first_batch_info, input_ids, positions,
                 target_hidden_states, token_indices_to_sample, num_spec_steps,
                 *, next_batch_infos=None, draft_token_ids_tensor=None,
                 later_sample_indices=None, position_zero=None,
                 return_step_logits=False):
        if num_spec_steps < 0:
            raise ValueError("num_spec_steps must be non-negative")
        batch_size = int(token_indices_to_sample.numel())
        if draft_token_ids_tensor is None:
            raise ValueError("draft_token_ids_tensor must be preallocated")
        expected = (num_spec_steps, batch_size)
        if tuple(draft_token_ids_tensor.shape) != expected:
            raise ValueError(f"draft_token_ids_tensor must have shape {expected}")
        if num_spec_steps == 0:
            return Glm52MTPDraftOutput(
                torch.empty((batch_size, 0), dtype=torch.int32,
                            device=input_ids.device),
                self._select_rows(self.builder, target_hidden_states,
                                  token_indices_to_sample),
                self._select_rows(self.builder, positions, token_indices_to_sample),
                None, () if return_step_logits else None, draft_token_ids_tensor)
        if num_spec_steps > 1:
            if next_batch_infos is None or len(next_batch_infos) < num_spec_steps - 1:
                raise ValueError("next_batch_infos must contain every later MTP step")
            if later_sample_indices is None:
                raise ValueError("later_sample_indices is required for recurrent MTP")
        ids, pos, hidden = input_ids, positions, target_hidden_states
        indices, first_topk, step_logits = token_indices_to_sample, None, []
        infos = (first_batch_info, *(next_batch_infos or ())[:num_spec_steps - 1])
        identity_sampling = bool(getattr(self, "identity_recurrent_sampling", False))
        skip_zero_mask = bool(getattr(self, "skip_position_zero_mask", False))
        for step, info in enumerate(infos):
            token_hidden = self.token_embedder(ids)
            logits_hidden, recycle, topk = self.mtp_model.forward(
                info, pos, token_hidden, hidden,
                position_zero=position_zero, spec_step_idx=step,
                prev_topk_indices=first_topk,
                force_reuse_topk=(step > 0 and self.mtp_model.index_share_for_mtp_iteration),
                mask_position_zero=not skip_zero_mask)
            sampled_hidden = (logits_hidden if identity_sampling else
                              self._select_rows(self.builder, logits_hidden, indices))
            logits = self.mtp_model.compute_logits(sampled_hidden, step)
            if return_step_logits:
                retain_output(logits)
            token = tensor((batch_size,), torch.int32)
            self.builder.make_arg_max_v2(
                logits, self.builder.context.workspace("argmax", 1), token)
            self.builder.make_scatter_update_scalar(
                draft_token_ids_tensor, step, token.reshape(1, -1))
            if return_step_logits:
                step_logits.append(logits)
            hidden = (recycle if identity_sampling else
                      self._select_rows(self.builder, recycle, indices))
            if identity_sampling:
                selected_pos = pos
                next_pos = (infos[step + 1].index_rope_positions
                            if step + 1 < num_spec_steps else pos)
            else:
                next_pos, selected_pos = self.builder.make_index_rows(
                    pos.reshape(-1, 1), indices)
            if step == 0 and topk is not None:
                # Golden selects [token, query-group, topk] with index_3d.
                # Keep the singleton group axis instead of flattening it into
                # the 2-D index variant used for hidden/position rows.
                _, selected_topk = self.builder.make_index_3d(
                    topk.reshape(-1, 1, topk.shape[-1]), indices)
                first_topk = selected_topk.reshape(batch_size, 1, selected_topk.shape[-1])
                retain_output(first_topk)
            pos = (selected_pos.reshape(-1)
                   if step + 1 == num_spec_steps else next_pos.reshape(-1))
            ids, indices = token, (later_sample_indices
                                   if later_sample_indices is not None else indices)
        return Glm52MTPDraftOutput(
            draft_token_ids_tensor.swapaxes(0, 1), hidden, pos, first_topk,
            tuple(step_logits) if return_step_logits else None, draft_token_ids_tensor)

    forward = __call__


class Glm52FusedMTPProposer(Glm52MTPProposer):
    """Fixed-width extend followed by the greedy one-token draft suffix."""

    def __call__(self, first_batch_info, input_ids, positions,
                 target_hidden_states, token_indices_to_sample, num_spec_steps,
                 *, next_batch_infos, draft_token_ids_tensor,
                 later_sample_indices, position_zero=None, return_step_logits=False):
        infos = (first_batch_info, *next_batch_infos)
        ids, hidden = input_ids, target_hidden_states
        first_hidden = first_topk = recurrent_topk = None
        step_logits = []
        for step, info in enumerate(infos):
            pos = positions if step == 0 else info.index_rope_positions
            _, hidden, topk = self.mtp_model.forward(
                info, pos, self.token_embedder(ids), hidden,
                position_zero=position_zero, spec_step_idx=step,
                prev_topk_indices=recurrent_topk, force_reuse_topk=step > 1,
                mask_position_zero=False,
            )
            if step < 2:
                if topk is None or topk.dtype != torch.int32:
                    raise RuntimeError("Fused MTP requires INT32 indexer top-k")
                indices = token_indices_to_sample if step == 0 else later_sample_indices
                _, selected_topk = self.builder.make_index_3d(
                    topk.reshape(-1, 1, topk.shape[-1]), indices
                )
                if step == 0:
                    first_topk = selected_topk
                    hidden = self._select_rows(self.builder, hidden, indices)
                    first_hidden = hidden
                    retain_output(first_hidden)
                    retain_output(first_topk)
                else:
                    recurrent_topk = selected_topk
                    retain_output(recurrent_topk)
            if step + 1 == num_spec_steps:
                retain_output(hidden)
            logits = self.mtp_model.project_normalized_logits(hidden, step)
            if return_step_logits:
                retain_output(logits)
                step_logits.append(logits)
            ids = tensor((1,), torch.int32)
            self.builder.make_arg_max_v2(
                logits, self.builder.context.workspace("argmax", 1), ids
            )
            self.builder.make_scatter_update_scalar(
                draft_token_ids_tensor, step, ids.reshape(1, 1)
            )
        return Glm52MTPDraftOutput(
            draft_token_ids_tensor.swapaxes(0, 1), hidden, pos, first_topk,
            tuple(step_logits) if return_step_logits else None,
            draft_token_ids_tensor, first_hidden,
        )


class Glm52SGLangMTPProposer(Glm52MTPProposer):
    """Hidden-only phase adapter; SGLang owns logits and sampling."""

    # Like BlockRT, the recurrent API receives one row per request and exact
    # positive decode positions from the caller's per-step batch metadata.
    identity_recurrent_sampling = True
    skip_position_zero_mask = True

    def build_phase(self, batch_info, input_ids, positions,
                    previous_hidden_states, *, position_zero=None):
        if previous_hidden_states.ndim != 2:
            raise ValueError("previous_hidden_states must be a rank-2 tensor")
        if previous_hidden_states.shape[0] != input_ids.numel():
            raise ValueError("previous_hidden_states must match input_ids rows")
        return super().build_phase(
            batch_info, input_ids, positions, previous_hidden_states,
            position_zero=position_zero)

    def __call__(self, first_batch_info, input_ids, positions,
                 target_hidden_states, token_indices_to_sample, num_spec_steps,
                 *, next_batch_infos=None, draft_token_ids_tensor=None,
                 later_sample_indices=None, position_zero=None,
                 return_step_logits=False):
        if num_spec_steps > 1:
            if input_ids.numel() != token_indices_to_sample.numel():
                raise ValueError("recurrent SGLang MTP requires one input row per request; "
                                 "prefill the MTP cache before selecting request rows")
            return super().__call__(
                first_batch_info, input_ids, positions, target_hidden_states,
                token_indices_to_sample, num_spec_steps,
                next_batch_infos=next_batch_infos,
                draft_token_ids_tensor=draft_token_ids_tensor,
                later_sample_indices=later_sample_indices,
                position_zero=position_zero, return_step_logits=return_step_logits)
        if num_spec_steps != 1 or return_step_logits:
            raise ValueError("one-step SGLang MTP is hidden-only; SGLang owns logits")
        if draft_token_ids_tensor is None or tuple(draft_token_ids_tensor.shape) != (
                1, token_indices_to_sample.numel()):
            raise ValueError("a [1,batch] draft token buffer must be preallocated")
        hidden, _ = self.build_phase(
            first_batch_info, input_ids, positions, target_hidden_states,
            position_zero=position_zero)
        selected = self._select_rows(self.builder, hidden, token_indices_to_sample)
        _, pos = self.builder.make_index_rows(positions.reshape(-1, 1), token_indices_to_sample)
        # Like BlockRT, one-step phase does not write the token buffer: only
        # final_hidden_states is consumed; SGLang performs logits/sampling.
        return Glm52MTPDraftOutput(draft_token_ids_tensor.swapaxes(0, 1),
                                  selected, pos.reshape(-1), None, None,
                                  draft_token_ids_tensor)

    forward = __call__
