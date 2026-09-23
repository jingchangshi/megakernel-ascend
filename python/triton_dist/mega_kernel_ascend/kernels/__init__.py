# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade compute kernels re-exported for megakernel template
# ``from triton_dist.mega_kernel_ascend.kernels import *``.

from .elementwise import add_compute, silu_mul_up_compute
from .equal import equal_scalar_1D_compute
from .select_v2 import select_v2_compute
from .matmul import linear_compute, matmul_compute, matmul_lmhead_compute
from .norm import add_rms_norm_compute
from .layer_norm_v4 import layer_norm_v4_compute
from .swiglu_group_quant import swiglu_group_quant_compute

# Planned operator slots: replace only the matching comment with a real import.
# Slot names are planning labels; use the implementation's actual module/symbol.
#
# OP_SLOT: abs

# OP_SLOT: all_gather

# OP_SLOT: allreduce

# OP_SLOT: argmax_v2

# OP_SLOT: batchmatmul

# OP_SLOT: compact_active_experts

# OP_SLOT: concat_D

# OP_SLOT: cumsum

# OP_SLOT: dynamic_mx_quant

# OP_SLOT: dynamic_quant_v2

# OP_SLOT: gather_v2

# OP_SLOT: grouped_matmul_w4a8

# OP_SLOT: grouped_matmul_w4a8_swiglu_quant

# OP_SLOT: index

# OP_SLOT: index_3d

# OP_SLOT: indexer_rope

# OP_SLOT: kv_quant_sparse_flash_attention

# OP_SLOT: matmul_colmajor

# OP_SLOT: matmul_f32_bf16

# OP_SLOT: matmul_mxfp8

# OP_SLOT: matmul_mxfp8_colmajor

# OP_SLOT: matmul_rope

# OP_SLOT: matmul_transpose

# OP_SLOT: moe_finalize_routing_v2

# OP_SLOT: moe_gating_topk

# OP_SLOT: moe_init_routing

# OP_SLOT: moe_sort_expertidx_and_token_count

# OP_SLOT: quant_lightning_indexer

# OP_SLOT: rms_norm

# OP_SLOT: rms_norm_dynamic_mxfp8

# OP_SLOT: rms_norm_rope_scatter

# OP_SLOT: scatter_update

# OP_SLOT: scatter_update_scalar

# OP_SLOT: shared_for_add

# OP_SLOT: swiglu

# OP_SLOT: zeros_like

__all__ = [
    "add_compute",
    "select_v2_compute",
    "add_rms_norm_compute",
    "layer_norm_v4_compute",
    "equal_scalar_1D_compute",
    "linear_compute",
    "matmul_compute",
    "matmul_lmhead_compute",
    "silu_mul_up_compute",
    "swiglu_group_quant_compute",
    # Replace only the matching slot with the exported compute symbol.
    #
    # OP_SLOT: abs

    # OP_SLOT: all_gather

    # OP_SLOT: allreduce

    # OP_SLOT: argmax_v2

    # OP_SLOT: batchmatmul

    # OP_SLOT: compact_active_experts

    # OP_SLOT: concat_D

    # OP_SLOT: cumsum

    # OP_SLOT: dynamic_mx_quant

    # OP_SLOT: dynamic_quant_v2

    # OP_SLOT: gather_v2

    # OP_SLOT: grouped_matmul_w4a8

    # OP_SLOT: grouped_matmul_w4a8_swiglu_quant

    # OP_SLOT: index

    # OP_SLOT: index_3d

    # OP_SLOT: indexer_rope

    # OP_SLOT: kv_quant_sparse_flash_attention

    # OP_SLOT: matmul_colmajor

    # OP_SLOT: matmul_f32_bf16

    # OP_SLOT: matmul_mxfp8

    # OP_SLOT: matmul_mxfp8_colmajor

    # OP_SLOT: matmul_rope

    # OP_SLOT: matmul_transpose

    # OP_SLOT: moe_finalize_routing_v2

    # OP_SLOT: moe_gating_topk

    # OP_SLOT: moe_init_routing

    # OP_SLOT: moe_sort_expertidx_and_token_count

    # OP_SLOT: quant_lightning_indexer

    # OP_SLOT: rms_norm

    # OP_SLOT: rms_norm_dynamic_mxfp8

    # OP_SLOT: rms_norm_rope_scatter

    # OP_SLOT: scatter_update

    # OP_SLOT: scatter_update_scalar

    # OP_SLOT: shared_for_add

    # OP_SLOT: swiglu

    # OP_SLOT: zeros_like

]
