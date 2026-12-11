# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Decoder layer and feed-forward graph modules."""
from __future__ import annotations

from .activation import SwigluGroupQuant
from .glm5_2_attention import Glm52Attention
from .graph_builder import ShapeTensor, ReferenceModelBuilder
from .layernorm import RMSNorm
from .linear import Linear, mlp_projection
from .moe import Glm52MoE
from .communicator import AllReduce
from .context import record
from .overrides import layer_override, use_override


class Glm52DenseMLP:
    """Dense quantized SwiGLU feed-forward block."""

    def __init__(self, builder: ReferenceModelBuilder, args, prefix: str = ""):
        self.builder, self.args, self.prefix = builder, args, prefix
        width = args.intermediate_size // args.tp_size
        self.up_proj = mlp_projection(builder, args, f"{prefix}.gate_up_proj", args.hidden_size, 2 * width,
                                      total_tiles=24)
        self.down_proj = mlp_projection(builder, args, f"{prefix}.down_proj", width, args.hidden_size,
                                        total_tiles=32)
        self.all_reduce = AllReduce(builder, args.tp_size)

    def __call__(self, x: ShapeTensor, *, gate_up_override=None, swiglu_override=None) -> ShapeTensor:
        """Build quantization, SwiGLU, and down projection."""
        if isinstance(self.up_proj, Linear):
            fused = self.up_proj(x)
        else:
            x_fp8, x_scale = self.builder.make_dynamic_mx_quant(x)
            fused = self.up_proj(x_fp8, x_scale)
        record(f"{self.prefix}.gate_up", fused)
        fused = use_override("gate_up_output", fused, gate_up_override)
        act = self.builder.make_swiglu(fused)
        record(f"{self.prefix}.swiglu", act)
        act = use_override("swiglu_output", act, swiglu_override)
        if isinstance(self.down_proj, Linear):
            output = self.down_proj(act)
        else:
            act_fp8, act_scale = self.builder.make_dynamic_mx_quant(act)
            output = self.down_proj(act_fp8, act_scale)
        return record(f"{self.prefix}.output", self.all_reduce(output))


class Glm52DecoderLayer:
    """One decoder layer with optional MLA/DSA attention expansion."""

    def __init__(self, builder: ReferenceModelBuilder, args, layer_id: int):
        self.args, self.layer_id = args, layer_id
        self.prefix = f"model.layers.{layer_id}"
        self.input_layernorm = RMSNorm(builder, args.hidden_size, args.rms_norm_eps,
                                       prefix=f"{self.prefix}.input_layernorm")
        self.post_attention_layernorm = RMSNorm(builder, args.hidden_size, args.rms_norm_eps,
                                                prefix=f"{self.prefix}.post_attention_layernorm")
        self.self_attn = Glm52Attention(builder, args, layer_id)
        if layer_id >= args.first_k_dense_replace or layer_id >= args.num_hidden_layers:
            self.mlp = Glm52MoE(builder, args, prefix=f"model.layers.{layer_id}.mlp")
        else:
            self.mlp = Glm52DenseMLP(builder, args, prefix=f"model.layers.{layer_id}.mlp")

    def __call__(self, info, hidden_state: ShapeTensor, residual,
                 *, run_attention: bool = False, prev_topk_indices=None, force_reuse_topk=False):
        """Build normalization, optional attention, and the feed-forward block."""
        get = lambda name: layer_override(info, name, self.layer_id)
        injected = get("decoder_input_overrides")
        if injected is not None:
            if residual is None or get("decoder_residual_overrides") is None:
                raise ValueError("decoder input override requires computed and injected residuals")
            hidden_state = use_override("decoder_input", hidden_state, injected)
            residual = use_override("decoder_residual", residual, get("decoder_residual_overrides"))
        elif get("decoder_residual_overrides") is not None:
            raise ValueError("decoder residual override requires decoder input override")
        hidden_state, residual = self.input_layernorm(hidden_state, residual)
        record(f"{self.prefix}.input_norm", hidden_state)
        topk = prev_topk_indices
        if run_attention:
            hidden_state, topk = self.self_attn(info, hidden_state, prev_topk_indices,
                                               force_reuse_topk=force_reuse_topk)
            record(f"{self.prefix}.attention", hidden_state)
            hidden_state = use_override("attention_output", hidden_state, get("attention_output_overrides"))
        hidden_state, residual = self.post_attention_layernorm(hidden_state, residual)
        record(f"{self.prefix}.post_attention_norm", hidden_state)
        hidden_state = use_override("mlp_input", hidden_state, get("mlp_input_overrides"))
        if isinstance(self.mlp, Glm52DenseMLP):
            hidden_state = self.mlp(hidden_state,
                                    gate_up_override=get("gate_up_output_overrides"),
                                    swiglu_override=get("swiglu_output_overrides"))
        else:
            hidden_state = self.mlp(hidden_state, info=info, layer_id=self.layer_id)
        return record(f"{self.prefix}.hidden", hidden_state), record(
            f"{self.prefix}.residual", residual), topk
