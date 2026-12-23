# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade compute kernels re-exported for megakernel template
# ``from triton_dist.mega_kernel_ascend.kernels import *``.

from . import ascendc
from .ascendc import ascendc_add_compute
from .elementwise import (abs_compute, add_compute, concat_d_compute, silu_mul_up_compute,
                          zeros_like_compute)
from .compact_active_experts import compact_active_experts_compute
from .select_v2 import select_v2_compute
from .index import index_compute
from .all_gather import all_gather_compute
from .index_3d import index_3d_compute
from .shared_for_add import shared_for_add_compute
from .equal import equal_scalar_1d_compute
from .dynamic_mx_quant import dynamic_mx_quant_rows_compute
from .dynamic_quant_v2 import dynamic_quant_v2_compute, dynamic_quant_v2_indexer_compute
from .gather_v2 import gather_v2_compute
from .grouped_matmul_w4a8_swiglu_quant import grouped_matmul_w4a8_swiglu_quant_compute
from .grouped_matmul_gateup_swiglu_ub_w4a8 import grouped_matmul_gateup_swiglu_ub_w4a8_compute
from .matmul import (matmul_colmajor_compute, matmul_compute, matmul_lmhead_compute,
                     matmul_transpose_compute)
from .matmul_mxfp8 import (
    mxfp8_pipeline as matmul_mxfp8_compute,
    mxfp8_pipeline as matmul_mxfp8_colmajor_compute,
)
from .grouped_matmul_finalize_ub_w4a8 import grouped_matmul_finalize_ub_w4a8_compute
from .grouped_matmul_w4a8 import grouped_matmul_w4a8_compute
from .matmul_rope import matmul_rope_compute
from .matmul_f32_bf16 import matmul_f32_bf16_compute
from .moe_finalize_routing_v2 import moe_finalize_routing_v2_compute
from .norm import add_rms_norm_compute, indexer_rope_compute, rms_norm_compute, rms_norm_rope_scatter_compute
from .rms_norm_dynamic_mxfp8 import rms_norm_dynamic_mxfp8_compute
from .swiglu import swiglu_compute
from .moe_gating_topk import moe_gating_topk_compute
from .moe_init_routing import moe_init_routing_compute
from .moe_init_routing_v3 import moe_init_routing_v3_compute
from .layer_norm_v4 import layer_norm_v4_compute
from .kv_quant_sparse_flash_attention import (
    kv_quant_sparse_flash_attention_compute,
    kv_quant_sparse_prepare_compute,
    kv_quant_sparse_pv_cube_compute,
    kv_quant_sparse_qk_cube_compute,
    kv_quant_sparse_softmax_compute,
)
from .swiglu_group_quant import swiglu_group_quant_compute
from .reduction import arg_max_v2_compute, cumsum_compute
from .scatter_update import scatter_update_compute
from .scatter_update_scalar import scatter_update_scalar_compute
from .allreduce import allreduce_compute
from .moe_sort_expertidx_and_token_count import moe_sort_expertidx_and_token_count_compute
from .quant_lightning_indexer import quant_lightning_indexer_compute
from .batchmatmul import batchmatmul_compute


__all__ = [
    "ascendc",
    "ascendc_add_compute",
    "add_compute",
    "select_v2_compute",
    "add_rms_norm_compute",
    "layer_norm_v4_compute",
    "equal_scalar_1d_compute",
    "matmul_colmajor_compute",
    "allreduce_compute",
    "matmul_compute",
    "matmul_lmhead_compute",
    "matmul_rope_compute",
    "moe_finalize_routing_v2_compute",
    "silu_mul_up_compute",
    "swiglu_group_quant_compute",
    # Replace only the matching slot with the exported compute symbol.
    "abs_compute",
    "all_gather_compute",
    "arg_max_v2_compute",
    "batchmatmul_compute",
    "compact_active_experts_compute",
    "concat_d_compute",
    "cumsum_compute",
    # OP_SLOT: dynamic_mx_quant
    # OP_SLOT: concat_D
    # OP_SLOT: cumsum
    "dynamic_mx_quant_rows_compute",
    "dynamic_quant_v2_compute",
    "dynamic_quant_v2_indexer_compute",
    "gather_v2_compute",
    "grouped_matmul_w4a8_compute",
    "grouped_matmul_finalize_ub_w4a8_compute",
    "grouped_matmul_w4a8_swiglu_quant_compute",
    "grouped_matmul_gateup_swiglu_ub_w4a8_compute",
    "index_compute",
    "index_3d_compute",
    "indexer_rope_compute",
    "kv_quant_sparse_flash_attention_compute",
    "kv_quant_sparse_prepare_compute",
    "kv_quant_sparse_qk_cube_compute",
    "kv_quant_sparse_softmax_compute",
    "kv_quant_sparse_pv_cube_compute",
    # OP_SLOT: matmul_colmajor
    "matmul_f32_bf16_compute",
    "matmul_mxfp8_compute",
    "matmul_mxfp8_colmajor_compute",
    # OP_SLOT: matmul_rope
    "matmul_transpose_compute",
    "moe_gating_topk_compute",
    "moe_init_routing_compute",
    "moe_init_routing_v3_compute",
    "moe_sort_expertidx_and_token_count_compute",
    "quant_lightning_indexer_compute",
    "rms_norm_compute",
    "rms_norm_dynamic_mxfp8_compute",
    "rms_norm_rope_scatter_compute",
    "scatter_update_compute",
    "scatter_update_scalar_compute",
    "shared_for_add_compute",
    "swiglu_compute",
    "zeros_like_compute",
]
