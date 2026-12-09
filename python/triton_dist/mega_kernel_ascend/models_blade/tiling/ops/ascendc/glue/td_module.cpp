// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

void td_register_abs(pybind11::module_& m);

void td_register_add(pybind11::module_& m);

void td_register_add_rms_norm(pybind11::module_& m);

void td_register_dynamic_mx_quant(pybind11::module_& m);

void td_register_dynamic_quant_v2(pybind11::module_& m);

void td_register_gather_v2(pybind11::module_& m);

void td_register_grouped_matmul_gateup_swiglu_w4a8(pybind11::module_& m);

void td_register_grouped_matmul_w4a8(pybind11::module_& m);

void td_register_indexer_rope(pybind11::module_& m);

void td_register_kv_quant_sparse_flash_attention(pybind11::module_& m);

void td_register_layer_norm_v4_a5(pybind11::module_& m);

void td_register_matmulA5(pybind11::module_& m);

void td_register_matmulA5_f32_bf16(pybind11::module_& m);

void td_register_matmulA5_fp8_transB(pybind11::module_& m);

void td_register_matmul_lmheadA5(pybind11::module_& m);

void td_register_matmul_mxfp8(pybind11::module_& m);

void td_register_matmulA5_fp8(pybind11::module_& m);

void td_register_matmul_rope(pybind11::module_& m);

void td_register_matmul_transpose(pybind11::module_& m);

void td_register_moe_finalize_routing_v2(pybind11::module_& m);

void td_register_moe_gating_topk(pybind11::module_& m);

void td_register_moe_init_routing_v3(pybind11::module_& m);

void td_register_moe_sort_expertidx_and_token_count(pybind11::module_& m);

void td_register_quant_lightning_indexer(pybind11::module_& m);
void td_register_equal(pybind11::module_& m);
void td_register_zeros_like(pybind11::module_& m);
void td_register_select_v2(pybind11::module_& m);
void td_register_concat_d_2d(pybind11::module_& m);
void td_register_index(pybind11::module_& m);
void td_register_arg_max_v2(pybind11::module_& m);
void td_register_scatter_update_scalar(pybind11::module_& m);

void td_register_rms_norm(pybind11::module_& m);

void td_register_rms_norm_dynamic_mxfp8(pybind11::module_& m);

void td_register_rms_norm_rope_scatter(pybind11::module_& m);

void td_register_scatter_update(pybind11::module_& m);

void td_register_swiglu_forward_2d(pybind11::module_& m);

void td_register_swiglu_group_quant(pybind11::module_& m);

void td_register_all_gather(pybind11::module_& m);

void td_register_all_reduce(pybind11::module_& m);

void td_register_moe_dispatch(pybind11::module_& m);

void td_register_moe_combine(pybind11::module_& m);

void td_register_moe_metadata_exchange(pybind11::module_& m);


PYBIND11_MODULE(megakernel_ascendc_tiling, m) {
    m.doc() = "AscendC host tiling exts (pristine register sources + TD glue)";
    TRITON_DIST_BIND_TILING_TYPES(m)
    td_register_add(m);
    td_register_add_rms_norm(m);
    td_register_abs(m);
    td_register_rms_norm(m);
    td_register_gather_v2(m);
    td_register_layer_norm_v4_a5(m);
    td_register_dynamic_quant_v2(m);
    td_register_scatter_update(m);
    td_register_swiglu_forward_2d(m);
    td_register_indexer_rope(m);
    td_register_dynamic_mx_quant(m);
    td_register_swiglu_group_quant(m);
    td_register_moe_gating_topk(m);
    td_register_moe_sort_expertidx_and_token_count(m);
    td_register_moe_init_routing_v3(m);
    td_register_rms_norm_dynamic_mxfp8(m);
    td_register_rms_norm_rope_scatter(m);
    td_register_moe_finalize_routing_v2(m);
    td_register_all_gather(m);
    td_register_all_reduce(m);
    td_register_moe_dispatch(m);
    td_register_moe_combine(m);
    td_register_moe_metadata_exchange(m);
    td_register_matmul_mxfp8(m);
    td_register_matmulA5_fp8(m);
    td_register_matmulA5(m);
    td_register_matmul_lmheadA5(m);
    td_register_matmulA5_f32_bf16(m);
    td_register_matmulA5_fp8_transB(m);
    td_register_matmul_transpose(m);
    td_register_grouped_matmul_w4a8(m);
    td_register_grouped_matmul_gateup_swiglu_w4a8(m);
    td_register_matmul_rope(m);
    td_register_kv_quant_sparse_flash_attention(m);
    td_register_quant_lightning_indexer(m);
    td_register_equal(m);
    td_register_zeros_like(m);
    td_register_select_v2(m);
    td_register_concat_d_2d(m);
    td_register_index(m);
    td_register_arg_max_v2(m);
    td_register_scatter_update_scalar(m);
}

