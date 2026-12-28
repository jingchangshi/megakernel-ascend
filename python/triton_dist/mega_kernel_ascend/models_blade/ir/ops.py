# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Two-tier operator primitive vocabulary for StageGraphIR."""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Tier-H: High-level frontend module semantic primitives
# ---------------------------------------------------------------------------
IR_EMBEDDING = "ir.embedding"
IR_RMS_NORM = "ir.rms_norm"
IR_LINEAR = "ir.linear"
IR_PAGED_SPARSE_LATENT_ATTN = "ir.paged_sparse_latent_attn"
IR_SWIGLU_MLP = "ir.swiglu_mlp"
IR_ROUTED_MOE = "ir.routed_moe"
IR_COLLECTIVE = "ir.collective"
IR_ADD = "ir.add"

# Zero-copy storage view / shape alias primitives shared across tiers
IR_VIEW = "ir.view"
IR_RESHAPE = "ir.reshape"

TIER_H_COMPUTE_OPS = frozenset({
    IR_EMBEDDING,
    IR_RMS_NORM,
    IR_LINEAR,
    IR_PAGED_SPARSE_LATENT_ATTN,
    IR_SWIGLU_MLP,
    IR_ROUTED_MOE,
    IR_COLLECTIVE,
    IR_ADD,
})

VIEW_OPS = frozenset({
    IR_VIEW,
    IR_RESHAPE,
})

TIER_H_OPS = TIER_H_COMPUTE_OPS | VIEW_OPS

COLLECTIVE_KINDS = frozenset({
    "all_reduce",
    "all_gather",
    "moe_ep_dispatch",
    "moe_ep_combine",
})

# ---------------------------------------------------------------------------
# Tier-L: Backend lowered execution primitives (1-to-1 with BladeGraphBuilder)
# ---------------------------------------------------------------------------
BLADE_GATHER_V2 = "blade.gather_v2"
BLADE_RMS_NORM = "blade.rms_norm"
BLADE_ADD_RMS_NORM = "blade.add_rms_norm"
BLADE_RMS_NORM_DYNAMIC_MXFP8 = "blade.rms_norm_dynamic_mxfp8"
BLADE_RMS_NORM_ROPE_SCATTER = "blade.rms_norm_rope_scatter"
BLADE_LAYER_NORM_V4 = "blade.layer_norm_v4"
BLADE_DYNAMIC_MX_QUANT = "blade.dynamic_mx_quant"
BLADE_DYNAMIC_QUANT_V2 = "blade.dynamic_quant_v2"
BLADE_MATMUL = "blade.matmul"
BLADE_MATMUL_COLMAJOR = "blade.matmul_colmajor"
BLADE_MATMUL_LMHEAD = "blade.matmul_lmhead"
BLADE_MATMUL_MXFP8 = "blade.matmul_mxfp8"
BLADE_MATMUL_MXFP8_COLMAJOR = "blade.matmul_mxfp8_colmajor"
BLADE_MATMUL_W4A8 = "blade.matmul_w4a8"
BLADE_MATMUL_ROPE = "blade.matmul_rope"
BLADE_MATMUL_TRANSPOSE = "blade.matmul_transpose"
BLADE_ROUTER_PROJECTION = "blade.router_projection"
BLADE_INDEXER_ROPE = "blade.indexer_rope"
BLADE_SCATTER_UPDATE = "blade.scatter_update"
BLADE_QUANT_LIGHTNING_INDEXER = "blade.quant_lightning_indexer"
BLADE_KV_QUANT_SPARSE_FLASH_ATTENTION = "blade.kv_quant_sparse_flash_attention"
BLADE_SWIGLU = "blade.swiglu"
BLADE_SILU_MUL_UP = "blade.silu_mul_up"
BLADE_SWIGLU_GROUP_QUANT = "blade.swiglu_group_quant"
BLADE_ADD = "blade.add"
BLADE_ABS = "blade.abs"
BLADE_MOE_GATING_TOPK = "blade.moe_gating_topk"
BLADE_MOE_SORT_EXPERTIDX_AND_TOKEN_COUNT = "blade.moe_sort_expertidx_and_token_count"
BLADE_MOE_INIT_ROUTING_V3 = "blade.moe_init_routing_v3"
BLADE_MOE_METADATA_EXCHANGE = "blade.moe_metadata_exchange"
BLADE_MOE_DISPATCH = "blade.moe_dispatch"
BLADE_MOE_COMBINE = "blade.moe_combine"
BLADE_GROUPED_MATMUL_W4A8 = "blade.grouped_matmul_w4a8"
BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_QUANT = "blade.grouped_matmul_gateup_swiglu_quant"
BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_UB = "blade.grouped_matmul_gateup_swiglu_ub"
BLADE_GROUPED_MATMUL_FINALIZE_UB = "blade.grouped_matmul_finalize_ub"
BLADE_MOE_FINALIZE_ROUTING_V2 = "blade.moe_finalize_routing_v2"
BLADE_ALLREDUCE = "blade.allreduce"
BLADE_ALL_GATHER = "blade.all_gather"
BLADE_EQUAL_SCALAR_1D = "blade.equal_scalar_1d"
BLADE_ZEROS_LIKE = "blade.zeros_like"
BLADE_SELECT_V2 = "blade.select_v2"
BLADE_CONCAT_D = "blade.concat_d"
BLADE_ARG_MAX_V2 = "blade.arg_max_v2"
BLADE_INDEX_ROWS = "blade.index_rows"
BLADE_INDEX_3D = "blade.index_3d"
BLADE_SCATTER_UPDATE_SCALAR = "blade.scatter_update_scalar"

TIER_L_COMPUTE_OPS = frozenset({
    BLADE_GATHER_V2,
    BLADE_RMS_NORM,
    BLADE_ADD_RMS_NORM,
    BLADE_RMS_NORM_DYNAMIC_MXFP8,
    BLADE_RMS_NORM_ROPE_SCATTER,
    BLADE_LAYER_NORM_V4,
    BLADE_DYNAMIC_MX_QUANT,
    BLADE_DYNAMIC_QUANT_V2,
    BLADE_MATMUL,
    BLADE_MATMUL_COLMAJOR,
    BLADE_MATMUL_LMHEAD,
    BLADE_MATMUL_MXFP8,
    BLADE_MATMUL_MXFP8_COLMAJOR,
    BLADE_MATMUL_W4A8,
    BLADE_MATMUL_ROPE,
    BLADE_MATMUL_TRANSPOSE,
    BLADE_ROUTER_PROJECTION,
    BLADE_INDEXER_ROPE,
    BLADE_SCATTER_UPDATE,
    BLADE_QUANT_LIGHTNING_INDEXER,
    BLADE_KV_QUANT_SPARSE_FLASH_ATTENTION,
    BLADE_SWIGLU,
    BLADE_SILU_MUL_UP,
    BLADE_SWIGLU_GROUP_QUANT,
    BLADE_ADD,
    BLADE_ABS,
    BLADE_MOE_GATING_TOPK,
    BLADE_MOE_SORT_EXPERTIDX_AND_TOKEN_COUNT,
    BLADE_MOE_INIT_ROUTING_V3,
    BLADE_MOE_METADATA_EXCHANGE,
    BLADE_MOE_DISPATCH,
    BLADE_MOE_COMBINE,
    BLADE_GROUPED_MATMUL_W4A8,
    BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_QUANT,
    BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_UB,
    BLADE_GROUPED_MATMUL_FINALIZE_UB,
    BLADE_MOE_FINALIZE_ROUTING_V2,
    BLADE_ALLREDUCE,
    BLADE_ALL_GATHER,
    BLADE_EQUAL_SCALAR_1D,
    BLADE_ZEROS_LIKE,
    BLADE_SELECT_V2,
    BLADE_CONCAT_D,
    BLADE_ARG_MAX_V2,
    BLADE_INDEX_ROWS,
    BLADE_INDEX_3D,
    BLADE_SCATTER_UPDATE_SCALAR,
})

TIER_L_OPS = TIER_L_COMPUTE_OPS | VIEW_OPS
ALL_IR_OPS = TIER_H_OPS | TIER_L_OPS

# Mapping from Tier-L op name -> RuntimeProviderBuilder provider policy key.
TIER_L_TO_PROVIDER_OP: dict[str, str] = {
    op: op.split(".", 1)[1] for op in TIER_L_COMPUTE_OPS
}

# Ops that perform an in-place update on a pre-existing cache/buffer tensor
# and return an SSA alias representing the updated buffer state.
INPLACE_BUFFER_OPS = frozenset({
    BLADE_RMS_NORM_ROPE_SCATTER,
    BLADE_SCATTER_UPDATE,
    BLADE_SCATTER_UPDATE_SCALAR,
})

__all__ = [
    "IR_EMBEDDING",
    "IR_RMS_NORM",
    "IR_LINEAR",
    "IR_PAGED_SPARSE_LATENT_ATTN",
    "IR_SWIGLU_MLP",
    "IR_ROUTED_MOE",
    "IR_COLLECTIVE",
    "IR_ADD",
    "IR_VIEW",
    "IR_RESHAPE",
    "TIER_H_COMPUTE_OPS",
    "TIER_H_OPS",
    "VIEW_OPS",
    "COLLECTIVE_KINDS",
    "TIER_L_COMPUTE_OPS",
    "TIER_L_OPS",
    "ALL_IR_OPS",
    "TIER_L_TO_PROVIDER_OP",
    "INPLACE_BUFFER_OPS",
    "BLADE_GATHER_V2",
    "BLADE_RMS_NORM",
    "BLADE_ADD_RMS_NORM",
    "BLADE_RMS_NORM_DYNAMIC_MXFP8",
    "BLADE_RMS_NORM_ROPE_SCATTER",
    "BLADE_LAYER_NORM_V4",
    "BLADE_DYNAMIC_MX_QUANT",
    "BLADE_DYNAMIC_QUANT_V2",
    "BLADE_MATMUL",
    "BLADE_MATMUL_COLMAJOR",
    "BLADE_MATMUL_LMHEAD",
    "BLADE_MATMUL_MXFP8",
    "BLADE_MATMUL_MXFP8_COLMAJOR",
    "BLADE_MATMUL_W4A8",
    "BLADE_MATMUL_ROPE",
    "BLADE_MATMUL_TRANSPOSE",
    "BLADE_ROUTER_PROJECTION",
    "BLADE_INDEXER_ROPE",
    "BLADE_SCATTER_UPDATE",
    "BLADE_QUANT_LIGHTNING_INDEXER",
    "BLADE_KV_QUANT_SPARSE_FLASH_ATTENTION",
    "BLADE_SWIGLU",
    "BLADE_SILU_MUL_UP",
    "BLADE_SWIGLU_GROUP_QUANT",
    "BLADE_ADD",
    "BLADE_ABS",
    "BLADE_MOE_GATING_TOPK",
    "BLADE_MOE_SORT_EXPERTIDX_AND_TOKEN_COUNT",
    "BLADE_MOE_INIT_ROUTING_V3",
    "BLADE_MOE_METADATA_EXCHANGE",
    "BLADE_MOE_DISPATCH",
    "BLADE_MOE_COMBINE",
    "BLADE_GROUPED_MATMUL_W4A8",
    "BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_QUANT",
    "BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_UB",
    "BLADE_GROUPED_MATMUL_FINALIZE_UB",
    "BLADE_MOE_FINALIZE_ROUTING_V2",
    "BLADE_ALLREDUCE",
    "BLADE_ALL_GATHER",
    "BLADE_EQUAL_SCALAR_1D",
    "BLADE_ZEROS_LIKE",
    "BLADE_SELECT_V2",
    "BLADE_CONCAT_D",
    "BLADE_ARG_MAX_V2",
    "BLADE_INDEX_ROWS",
    "BLADE_INDEX_3D",
    "BLADE_SCATTER_UPDATE_SCALAR",
]
