# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Operator provider contracts and TD ABI compatibility predicates."""
from __future__ import annotations

import torch

# An explicit fused provider takes precedence over the component choices.
MOE_UB_COMPONENTS = {
    "grouped_matmul_gateup_swiglu_ub": ("grouped_matmul_gateup_swiglu_quant",),
    "grouped_matmul_finalize_ub": ("grouped_matmul_w4a8", "moe_finalize_routing_v2"),
}


ASCENDC_DEBUG_BACKENDS = dict.fromkeys((
    "gather_v2", "add_rms_norm", "matmul", "matmul_colmajor",
    "matmul_lmhead", "matmul_mxfp8", "matmul_mxfp8_colmajor", "matmul_f32_bf16", "matmul_w4a8",
    "silu_mul_up", "dynamic_mx_quant", "dynamic_quant_v2", "rms_norm_dynamic_mxfp8",
    "rms_norm_rope_scatter", "rms_norm", "layer_norm_v4", "matmul_rope",
    "matmul_transpose", "router_projection", "scatter_update", "indexer_rope",
    "moe_gating_topk", "moe_init_routing_v3", "moe_sort_expertidx_and_token_count",
    "moe_metadata_exchange", "moe_dispatch", "moe_combine",
    "grouped_matmul_w4a8", "grouped_matmul_gateup_swiglu_quant", "swiglu_group_quant",
    "moe_finalize_routing_v2", "quant_lightning_indexer", "kv_quant_sparse_flash_attention",
    "add", "abs", "equal_scalar_1d", "select_v2", "concat_d", "arg_max_v2",
    "index_rows", "index_3d", "zeros_like", "swiglu", "scatter_update_scalar", "allreduce", "all_gather",
    *MOE_UB_COMPONENTS,
), "ascendc")

# Operators whose TD kernel ABI does not match the model stay here and raise
# on explicit TD selection. index_3d is connected: the model selects the
# leading axis, so the adapter views [D, H, W] as one row and uses index.
TD_CONTRACT_DEFERRED = {}

_NATIVE_MOE_EP_OPS = frozenset({
    "moe_metadata_exchange", "moe_dispatch", "moe_combine",
})


def _kv_sparse_td_compatible(
        q, key, value, indices, table, seq_q, seq_k, scale, mode, rope_dim):
    """Check the model ABI before selecting the TD fused attention task.

    The TD task consumes a 4-D query and packed PA-BSND KV records.  The
    public model boundary is 3-D and stores those records as FP8 bytes, so
    the adapter reshapes the former and makes an equal-width int8 view of
    the latter.  No conversion is allowed here.
    """
    try:
        scale = float(scale)
        mode = int(mode)
        rope_dim = int(rope_dim)
    except (TypeError, ValueError):
        return False
    if (q.ndim != 3 or key.ndim != 4 or value.ndim != 4
            or indices.ndim != 3 or table.ndim != 2):
        return False
    if q.dtype not in (torch.float16, torch.bfloat16):
        return False
    if key.dtype not in (torch.int8, torch.float8_e4m3fn):
        return False
    if (value.dtype != key.dtype or key.shape[2:] != (1, 656)
            or value.data_ptr() != key.data_ptr()):
        return False
    if indices.dtype != torch.int32 or table.dtype != torch.int32:
        return False
    if seq_q.dtype != torch.int32 or seq_k.dtype != torch.int32:
        return False
    if q.shape[-1] != 576 or rope_dim != 64:
        return False
    if q.shape[0] <= 0 or q.shape[1] <= 0 or indices.shape[:2] != (q.shape[0], 1):
        return False
    batches = int(seq_q.numel())
    if batches <= 0 or q.shape[0] % batches:
        return False
    # The runtime keeps a capacity-sized physical cache while block_table
    # describes only the active logical prefix for this graph.  The TD tiling
    # uses block_table for PA_BSND capacity, so a padded physical allocation
    # is valid as long as it contains at least the active block span.
    if indices.shape[-1] <= 0 or key.shape[0] < batches * table.shape[1]:
        return False
    if key.shape[1] <= 0 or mode not in (0, 3) or scale < 0:
        return False
    return True


def _grouped_matmul_w4a8_td_compatible(
        x, weight, group_list, xs, ws, *, active_experts, expert_depend,
        expert_tile_count=None):
    if expert_depend is active_experts:
        expert_depend = group_list
    return (x.ndim == 2 and weight.ndim == 5
            and expert_depend.dtype == torch.int64
            and expert_depend.shape == (weight.shape[0],)
            and expert_tile_count in (None, min(weight.shape[0], 32)))


def _swiglu_group_quant_td_compatible(x, group_list=None, expert_depend=None):
    if (x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[1] % 128
            or min(x.shape) <= 0
            or not x.is_contiguous()):
        return False
    if group_list is None:
        return expert_depend is None
    return (group_list.ndim == 1 and group_list.dtype == torch.int64
            and group_list.numel() > 0 and expert_depend is not None
            and expert_depend.dtype == torch.int64
            and expert_depend.shape == group_list.shape
            and group_list.is_contiguous() and expert_depend.is_contiguous())


__all__ = [
    "MOE_UB_COMPONENTS",
    "ASCENDC_DEBUG_BACKENDS",
    "TD_CONTRACT_DEFERRED",
    "_NATIVE_MOE_EP_OPS",
    "_kv_sparse_td_compatible",
    "_grouped_matmul_w4a8_td_compatible",
    "_swiglu_group_quant_td_compatible",
]
