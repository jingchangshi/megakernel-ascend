# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""GLM5.2 MLA/DSA attention graph wrappers."""
from __future__ import annotations

import torch

from .graph_builder import ShapeTensor, ReferenceModelBuilder, tensor, rows
from .layernorm import LayerNorm, RMSNormDynamicMxFp8, RMSNormRopeScatter
from .linear import Linear, MxFp8Linear
from .context import parameter, record
from .communicator import AllReduce


class DSAIndexer:
    """Dynamic sparse attention indexer with the reference call sequence."""

    def __init__(self, builder: ReferenceModelBuilder, args, layer_id: int):
        self.builder, self.args, self.layer_id = builder, args, layer_id
        self.prefix = f"model.layers.{layer_id}.self_attn.indexer"
        self.wq_b = MxFp8Linear(builder, args.q_lora_rank,
                                args.index_n_heads * args.index_head_dim, prefix=f"{self.prefix}.wq_b", trans_b=True)
        self.wk = Linear(builder, args.hidden_size, args.index_head_dim, major="col", prefix=f"{self.prefix}.wk",
                         total_tiles=8)
        self.weights_proj = Linear(builder, args.hidden_size, args.index_n_heads, major="col",
                                    prefix=f"{self.prefix}.weights_proj", total_tiles=4)
        self.k_norm = LayerNorm(builder, args.index_head_dim, prefix=f"{self.prefix}.k_norm")

    def __call__(self, info, hidden_state, q_lora_output, q_scale,
                 prev_topk_indices=None, is_skip_topK=True):
        """Build the indexer or reuse a preceding top-k result."""
        if is_skip_topK:
            if prev_topk_indices is None:
                raise ValueError("DSA top-k reuse requires a previous computed result")
            return prev_topk_indices
        idx_q = self.wq_b(q_lora_output, q_scale)
        idx_k = self.wk(hidden_state)
        idx_k, _, _ = self.k_norm(idx_k, self.args.rms_norm_eps)
        idx_q, idx_k = self.builder.make_indexer_rope(
            info.index_rope_positions,
            idx_q.reshape(rows(hidden_state), self.args.index_n_heads, self.args.index_head_dim),
            idx_k.reshape(rows(hidden_state), 1, self.args.index_head_dim), info.index_cos_sin_cache)
        record(f"{self.prefix}.rope_q", idx_q)
        record(f"{self.prefix}.rope_k", idx_k)
        idx_q, idx_q_scale = self.builder.make_dynamic_quant_v2(idx_q)
        idx_k = idx_k.reshape(rows(hidden_state), self.args.index_head_dim)
        idx_k, idx_k_scale = self.builder.make_dynamic_quant_v2(idx_k)
        key_cache = info.index_k_buffer[self.layer_id] if isinstance(info.index_k_buffer, (list, tuple)) else info.index_k_buffer
        scale_cache = info.index_k_scale_buffer[self.layer_id] if isinstance(info.index_k_scale_buffer, (list, tuple)) else info.index_k_scale_buffer
        idx_k = self.builder.make_scatter_update(
            key_cache, info.slot_mapping, idx_k)
        idx_k_scale = self.builder.make_scatter_update(
            scale_cache, info.slot_mapping, idx_k_scale)
        weights = self.weights_proj(hidden_state)
        return self.builder.make_quant_lightning_indexer(
            idx_q, idx_k.reshape(-1, 128, 1, self.args.index_head_dim), weights,
            idx_q_scale, idx_k_scale.reshape(-1, 128, 1),
            info.q_seq_len, info.kv_seq_len, info.block_tables,
            self.args.index_topk, 3)


class Glm52Attention:
    """MLA/DSA attention path; the default model can bypass it."""

    def __init__(self, builder: ReferenceModelBuilder, args, layer_id: int):
        self.builder, self.args, self.layer_id = builder, args, layer_id
        self.num_heads = args.num_attention_heads // args.tp_size
        self.prefix = f"model.layers.{layer_id}.self_attn"
        self.kv_a_dim = args.kv_lora_rank + args.qk_rope_head_dim
        self.q_a_proj = MxFp8Linear(builder, args.hidden_size, args.q_lora_rank, prefix=f"{self.prefix}.q_a_proj")
        self.q_a_layernorm = RMSNormDynamicMxFp8(builder, args.q_lora_rank, args.rms_norm_eps,
                                               prefix=f"{self.prefix}.q_a_layernorm")
        self.q_b_proj = MxFp8Linear(builder, args.q_lora_rank,
                                    self.num_heads * args.qk_head_dim, prefix=f"{self.prefix}.q_b_proj")
        self.kv_a_proj_with_mqa = MxFp8Linear(builder, args.hidden_size, self.kv_a_dim,
                                             prefix=f"{self.prefix}.kv_a_proj_with_mqa")
        self.kv_a_layernorm = RMSNormRopeScatter(builder, args.kv_lora_rank,
                                                  args.rms_norm_eps, prefix=f"{self.prefix}.kv_a_layernorm")
        self.o_proj = MxFp8Linear(builder, self.num_heads * args.v_head_dim,
                                  args.hidden_size, prefix=f"{self.prefix}.o_proj", trans_b=True,
                                  total_tiles=24)
        skip = ((layer_id - args.num_hidden_layers) != 0 if layer_id >= args.num_hidden_layers else
                max(layer_id - args.index_skip_topk_offset + 1, 0) % args.index_topk_freq != 0)
        self.indexer = None if skip else DSAIndexer(builder, args, layer_id)
        self.w_kc = parameter(f"{self.prefix}.w_kc", (self.num_heads, args.qk_nope_head_dim, args.kv_lora_rank),
                              layout="mla_kc")
        self.w_vc = parameter(f"{self.prefix}.w_vc", (self.num_heads, args.kv_lora_rank, args.v_head_dim),
                              layout="mla_vc")
        self.all_reduce = AllReduce(builder, args.tp_size)

    def __call__(self, info, hidden_state, prev_topk_indices=None, *, force_reuse_topk=False):
        """Build MLA projections, sparse attention, and output projection."""
        x, x_scale = self.builder.make_dynamic_mx_quant(hidden_state)
        q_a = self.q_a_proj(x, x_scale)
        record(f"{self.prefix}.q_a", q_a)
        q_a, q_scale = self.q_a_layernorm(q_a)
        record(f"{self.prefix}.q_a_quantized", q_a)
        # The AscendC ABI stores E8M0 scales as raw uint8 bytes.  Keep that
        # representation for q_b_proj, but expose the semantic boundary with
        # the reference project's float8 E8M0 dtype.
        q_scale_semantic = q_scale.view(torch.float8_e8m0fnu)
        record(f"{self.prefix}.q_a_scale", q_scale_semantic)
        q = self.q_b_proj(q_a, q_scale)
        q = self.builder.make_matmul_rope(q, self.w_kc,
                                         info.mla_sin_cache, info.mla_cos_cache)
        kv_a = self.kv_a_proj_with_mqa(x, x_scale)
        record(f"{self.prefix}.kv_a", kv_a)
        kv = self.kv_a_layernorm(kv_a, info.mla_sin_cache, info.mla_cos_cache,
                                 info.k_cache[self.layer_id], info.slot_mapping)
        if force_reuse_topk or self.indexer is None:
            if prev_topk_indices is None:
                raise ValueError("attention top-k reuse has no preceding result")
            topk = prev_topk_indices
        else:
            topk = self.indexer(info, hidden_state, q_a, q_scale, is_skip_topK=False)
        # The attention kernel consumes [tokens, 1, topk].  The reference
        # semantic boundary is [tokens, topk], so remove only the singleton
        # ABI dimension in the recorded alias.
        record(f"{self.prefix}.topk", topk.reshape(topk.shape[0], -1))
        record(f"{self.prefix}.q", q)
        attn = self.builder.make_kv_quant_sparse_flash_attention(
            q, kv, kv, topk, info.block_tables, info.q_seq_len,
            info.kv_seq_len, self.args.qk_head_dim ** -0.5, 3, self.args.qk_rope_head_dim)
        record(f"{self.prefix}.latent", attn)
        attn = self.builder.make_matmul_transpose(attn, self.w_vc)
        record(f"{self.prefix}.value_projection", attn)
        attn, attn_scale = self.builder.make_dynamic_mx_quant(attn)
        return self.all_reduce(self.o_proj(attn, attn_scale)), topk
