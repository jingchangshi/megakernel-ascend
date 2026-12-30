# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Configuration and runtime batch metadata for the GLM5.2 graph."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence

if TYPE_CHECKING:
    from .graph_builder import ShapeTensor


@dataclass
class ModelArgsGLM5:
    """GLM5.2 configuration matching the reference model defaults."""

    architectures: tuple[str, ...] = ("GlmMoeDsaForCausalLM",)
    attention_bias: bool = False
    attention_dropout: float = 0.0
    dtype: str = "bfloat16"
    eos_token_id: tuple[int, ...] = (154820, 154827, 154829)
    ep_size: int = 1
    ep_rank: int = 0
    first_k_dense_replace: int = 3
    hidden_act: str = "silu"
    head_dim: int = 64
    hidden_size: int = 6144
    indexer_rope_interleave: bool = True
    intermediate_size: int = 12288
    initializer_range: float = 0.02
    moe_intermediate_size: int = 2048
    moe_layer_freq: int = 1
    num_hidden_layers: int = 78
    vocab_size: int = 154880
    num_attention_heads: int = 64
    num_key_value_heads: int = 64
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    qk_head_dim: int = 256
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    index_topk_freq: int = 4
    index_skip_topk_offset: int = 3
    max_position_embeddings: int = 202752
    n_group: int = 1
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    num_nextn_predict_layers: int = 1
    index_share_for_mtp_iteration: bool = True
    norm_topk_prob: bool = True
    pad_token_id: int = 154820
    pretraining_tp: int = 1
    rms_norm_eps: float = 1e-5
    rope_interleave: bool = True
    rope_parameters: Optional[Dict[str, Any]] = None
    quantized: bool = True
    routed_scaling_factor: float = 2.5
    scoring_func: str = "sigmoid"
    tie_word_embeddings: bool = False
    topk_group: int = 1
    topk_method: str = "noaux_tc"
    transformers_version: str = "5.0.2.dev0"
    use_cache: bool = True
    tp_size: int = 1
    tp_rank: int = 0
    mlp_quantization_plan: Optional[Dict[str, str]] = None
    # Fused extend owns the recurrent seed. Standalone callers inherit the
    # ordinary MTP policy unless the integration configures the two separately.
    fused_extend_index_share: Optional[bool] = None

    @property
    def uses_fused_extend_index_share(self) -> bool:
        if self.fused_extend_index_share is not None:
            return self.fused_extend_index_share
        return self.index_share_for_mtp_iteration

    def __post_init__(self) -> None:
        """Create an instance-local rope parameter mapping."""
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_theta": 1000000, "rope_type": "default"}
        if self.num_hidden_layers <= 0 or self.tp_size <= 0 or not 0 <= self.tp_rank < self.tp_size:
            raise ValueError("invalid layer count or TP configuration")
        if self.ep_size <= 0 or not 0 <= self.ep_rank < self.ep_size:
            raise ValueError("invalid EP configuration")
        if self.n_routed_experts % self.ep_size:
            raise ValueError("routed expert count must divide EP size")
        if self.ep_size > 1 and self.tp_size > 1:
            raise NotImplementedError("EP expert parallelism currently requires TP1")
        for dimension in (self.num_attention_heads, self.intermediate_size,
                          self.moe_intermediate_size, self.vocab_size):
            if dimension % self.tp_size:
                raise ValueError("head, FFN and vocabulary dimensions must divide TP size")
        if self.index_topk_freq <= 0:
            raise ValueError("index_topk_freq must be positive")


@dataclass
class ForwardBatchInfo:
    """Runtime cache metadata accepted by the reference forward signature."""

    sin_cos_cache: Optional[ShapeTensor] = None
    batch_size: int = 1
    num_blocks: int = 0
    q_seq_len: Optional[ShapeTensor] = None
    kv_seq_len: Optional[ShapeTensor] = None
    block_tables: Optional[ShapeTensor] = None
    slot_mapping: Optional[ShapeTensor] = None
    num_tokens: int = 0
    mask: Optional[ShapeTensor] = None
    mask_type: int = 1
    k_cache: Optional[Sequence[ShapeTensor]] = None
    v_cache: Optional[Sequence[ShapeTensor]] = None
    mla_sin_cache: Optional[ShapeTensor] = None
    mla_cos_cache: Optional[ShapeTensor] = None
    index_cos_sin_cache: Optional[ShapeTensor] = None
    index_rope_positions: Optional[ShapeTensor] = None
    index_k_buffer: Optional[ShapeTensor] = None
    index_k_scale_buffer: Optional[ShapeTensor] = None
    # Optional boundary replacements used by BlockRT/SGLang accuracy probes.
    # Model stages validate and consume them only when explicitly supplied;
    # all defaults preserve the normal inference graph.
    attention_output_overrides: Optional[Dict[int, Any]] = None
    mlp_input_overrides: Optional[Dict[int, Any]] = None
    gate_up_output_overrides: Optional[Dict[int, Any]] = None
    swiglu_output_overrides: Optional[Dict[int, Any]] = None
    decoder_input_overrides: Optional[Dict[int, Any]] = None
    decoder_residual_overrides: Optional[Dict[int, Any]] = None
    moe_router_logits_overrides: Optional[Dict[int, Any]] = None
    moe_topk_ids_overrides: Optional[Dict[int, Any]] = None
    moe_topk_weights_overrides: Optional[Dict[int, Any]] = None
    moe_routed_output_overrides: Optional[Dict[int, Any]] = None
    moe_shared_output_overrides: Optional[Dict[int, Any]] = None
    moe_shared_gate_up_output_overrides: Optional[Dict[int, Any]] = None
    moe_shared_swiglu_output_overrides: Optional[Dict[int, Any]] = None
