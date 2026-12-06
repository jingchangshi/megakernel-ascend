////////////////////////////////////////////////////////////////////////////////
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining
// a copy of this software and associated documentation files
// (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge,
// publish, distribute, sublicense, and/or sell copies of the Software,
// and to permit persons to whom the Software is furnished to do so,
// subject to the following conditions:
//
// The above copyright notice and this permission notice shall be
// included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
// EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
// IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
// CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
// TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
// SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
////////////////////////////////////////////////////////////////////////////////

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "binding_helpers.h"
#include "blade.h"

using triton_dist::td_field;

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
    td_register_matmul_mxfp8(m);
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


// ==== add ============================================================
// The mk:: shim, included directly -- do not rely on the bundle header to
// pull it in transitively.
#include "register_add.h"
// The tiling ABI struct, included directly
#include "op_host/add_tiling.h"

// The tiling entry, declared directly: the real bundle's register_add.h
// (MK_DECLARE_OP-only per the blade convention) declares neither schema
// nor tiling function -- both live in register_add.cpp. A matching
// redeclaration from a fuller header is legal C++.
namespace mk::operators {

std::vector<mk::TileSize> AddTilingFunc(const mk::OpTilingContext &ctx,
                                        AddOpTilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_add(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::AddOpTilingData, "AddOpTilingData")
    td_field(tiling_data_cls, "numRow", &::AddOpTilingData::numRow);
    td_field(tiling_data_cls, "numCol", &::AddOpTilingData::numCol);
    td_field(tiling_data_cls, "blockRows", &::AddOpTilingData::blockRows);
    td_field(tiling_data_cls, "x2Broadcast", &::AddOpTilingData::x2Broadcast);
    td_field(tiling_data_cls, "dtypeKey", &::AddOpTilingData::dtypeKey);
    m.def("add_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::AddTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== add_rms_norm ============================================================
// The mk:: shim, included directly -- do not rely on the bundle header to
// pull it in transitively.
#include "register_add_rms_norm.h"
// The tiling ABI struct, included directly
#include "op_host/add_rms_norm_tiling.h"

// The tiling entry, declared directly: the real bundle's
// register_add_rms_norm.h (MK_DECLARE_OP-only per the blade convention)
// declares neither schema nor tiling function -- both live in
// register_add_rms_norm.cpp. A matching redeclaration from a fuller header
// is legal C++.
namespace mk::operators {

std::vector<mk::TileSize> AddRmsNormTilingFunc(const mk::OpTilingContext &ctx,
                                               AddRmsNormForwardTilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_add_rms_norm(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::AddRmsNormForwardTilingData,
                                 "AddRmsNormForwardTilingData")
    td_field(tiling_data_cls, "numRow", &::AddRmsNormForwardTilingData::numRow);
    td_field(tiling_data_cls, "numCol", &::AddRmsNormForwardTilingData::numCol);
    td_field(tiling_data_cls, "blockFactor", &::AddRmsNormForwardTilingData::blockFactor);
    td_field(tiling_data_cls, "rowFactor", &::AddRmsNormForwardTilingData::rowFactor);
    td_field(tiling_data_cls, "ubFactor", &::AddRmsNormForwardTilingData::ubFactor);
    // epsilon / avgFactor are native floats: td_field casts to int64_t, so
    // bind them as-is.
    tiling_data_cls.def_property_readonly(
        "epsilon", [](const ::AddRmsNormForwardTilingData &td) { return td.epsilon; });
    tiling_data_cls.def_property_readonly(
        "avgFactor", [](const ::AddRmsNormForwardTilingData &td) { return td.avgFactor; });
    td_field(tiling_data_cls, "tilingkey", &::AddRmsNormForwardTilingData::tilingkey);
    m.def("add_rms_norm_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::AddRmsNormTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== abs ============================================================
// Bundle headers: same-name files exist across bundles (e.g.
// rms_norm_tiling_data.h in add_rms_norm and rms_norm), so never rely on
// the -I order -- spell the repo-root relative path instead.
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "abs/register/register_abs.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "abs/register/op_host/abs_tiling.h"

// The tiling entry, declared directly: register_abs.h (MK_DECLARE_OP-only
// per the blade convention) declares neither schema nor tiling function.
namespace mk::operators {

std::vector<mk::TileSize> AbsTilingFunc(const OpTilingContext &ctx,
                                        AbsTilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_abs(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::mk::operators::AbsTilingData,
                                 "AbsTilingData")
    td_field(tiling_data_cls, "totalRows", &::mk::operators::AbsTilingData::totalRows);
    td_field(tiling_data_cls, "rowSize", &::mk::operators::AbsTilingData::rowSize);
    td_field(tiling_data_cls, "blockRows", &::mk::operators::AbsTilingData::blockRows);
    td_field(tiling_data_cls, "dtypeSize", &::mk::operators::AbsTilingData::dtypeSize);
    td_field(tiling_data_cls, "dtypeKey", &::mk::operators::AbsTilingData::dtypeKey);
    m.def("abs_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::AbsTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== rms_norm ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "rms_norm/register/register_rms_norm.h"
// add_rms_norm ships an older CANN copy of this header (AsdOps
// namespace) sharing the same include guard; drop the guard so the
// bundle's Mega-namespace header below is processed as well.
#ifdef ASCEND_OPS_RMSNORMFORWARD_TILING_DATA_H
#undef ASCEND_OPS_RMSNORMFORWARD_TILING_DATA_H
#endif
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "rms_norm/register/op_host/rms_norm_tiling_data.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> RmsNormTilingFunc(
    const OpTilingContext &ctx,
    Mega::RmsNormForwardTilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_rms_norm(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, Mega::RmsNormForwardTilingData, "RmsNormForwardTilingData")
    td_field(tiling_data_cls, "numRow", &Mega::RmsNormForwardTilingData::numRow);
    td_field(tiling_data_cls, "numCol", &Mega::RmsNormForwardTilingData::numCol);
    td_field(tiling_data_cls, "stride", &Mega::RmsNormForwardTilingData::stride);
    td_field(tiling_data_cls, "batchSize", &Mega::RmsNormForwardTilingData::batchSize);
    td_field(tiling_data_cls, "blockFactor", &Mega::RmsNormForwardTilingData::blockFactor);
    td_field(tiling_data_cls, "rowFactor", &Mega::RmsNormForwardTilingData::rowFactor);
    td_field(tiling_data_cls, "ubFactor", &Mega::RmsNormForwardTilingData::ubFactor);
    tiling_data_cls.def_property_readonly(
        "epsilon", [](const Mega::RmsNormForwardTilingData &td) { return td.epsilon; });
    tiling_data_cls.def_property_readonly(
        "avgFactor", [](const Mega::RmsNormForwardTilingData &td) { return td.avgFactor; });
    td_field(tiling_data_cls, "tilingkey", &Mega::RmsNormForwardTilingData::tilingkey);
    td_field(tiling_data_cls, "offset", &Mega::RmsNormForwardTilingData::offset);
    td_field(tiling_data_cls, "tileSize", &Mega::RmsNormForwardTilingData::tileSize);
    m.def("rms_norm_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::RmsNormTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== gather_v2 ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "gather_v2/register/register_gather_v2.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "gather_v2/register/op_host/tiling_data.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> GatherV2TilingFunc(
    const OpTilingContext &ctx,
    TileOps::GatherV2TilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_gather_v2(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, TileOps::GatherV2TilingData, "GatherV2TilingData")
    td_field(tiling_data_cls, "needCoreNum", &TileOps::GatherV2TilingData::needCoreNum);
    td_field(tiling_data_cls, "batchSize", &TileOps::GatherV2TilingData::batchSize);
    td_field(tiling_data_cls, "outerSize", &TileOps::GatherV2TilingData::outerSize);
    td_field(tiling_data_cls, "gatherDimSize", &TileOps::GatherV2TilingData::gatherDimSize);
    td_field(tiling_data_cls, "gatherSize", &TileOps::GatherV2TilingData::gatherSize);
    td_field(tiling_data_cls, "innerSize", &TileOps::GatherV2TilingData::innerSize);
    td_field(tiling_data_cls, "xSize", &TileOps::GatherV2TilingData::xSize);
    td_field(tiling_data_cls, "indicesSize", &TileOps::GatherV2TilingData::indicesSize);
    td_field(tiling_data_cls, "ySize", &TileOps::GatherV2TilingData::ySize);
    td_field(tiling_data_cls, "negativeIndexSupport", &TileOps::GatherV2TilingData::negativeIndexSupport);
    td_field(tiling_data_cls, "perCoreElements", &TileOps::GatherV2TilingData::perCoreElements);
    td_field(tiling_data_cls, "lastCoreElements", &TileOps::GatherV2TilingData::lastCoreElements);
    td_field(tiling_data_cls, "maxElement", &TileOps::GatherV2TilingData::maxElement);
    td_field(tiling_data_cls, "indiceUbSize", &TileOps::GatherV2TilingData::indiceUbSize);
    td_field(tiling_data_cls, "dtypeSize", &TileOps::GatherV2TilingData::dtypeSize);
    td_field(tiling_data_cls, "supportOutOfBoundIndex", &TileOps::GatherV2TilingData::supportOutOfBoundIndex);
    td_field(tiling_data_cls, "indicesDtypeSize", &TileOps::GatherV2TilingData::indicesDtypeSize);
    m.def("gather_v2_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::GatherV2TilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== layer_norm_v4_a5 =========================================================
// The A5 tiling header's host helpers are uniquely suffixed
// (LayerNormV4A5CeilDiv / LayerNormV4A5Key / MakeLayerNormV4A5Tiling)
// and it defines no object-like macros: no cross-bundle hygiene needed.
#include "layer_norm_v4_a5/register/register_layer_norm_v4_a5.h"
#include "layer_norm_v4_a5/register/op_host/layer_norm_v4_a5_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> LayerNormV4A5TilingFunc(
    const OpTilingContext &ctx,
    LayerNormV4A5TilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_layer_norm_v4_a5(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, LayerNormV4A5TilingData, "LayerNormV4A5TilingData")
    td_field(tiling_data_cls, "a", &LayerNormV4A5TilingData::a);
    td_field(tiling_data_cls, "aBlockFactor", &LayerNormV4A5TilingData::aBlockFactor);
    td_field(tiling_data_cls, "aUbFactor", &LayerNormV4A5TilingData::aUbFactor);
    td_field(tiling_data_cls, "aUbFactorAlignB32", &LayerNormV4A5TilingData::aUbFactorAlignB32);
    td_field(tiling_data_cls, "r", &LayerNormV4A5TilingData::r);
    td_field(tiling_data_cls, "rAlign", &LayerNormV4A5TilingData::rAlign);
    td_field(tiling_data_cls, "formerBlockUbLoops", &LayerNormV4A5TilingData::formerBlockUbLoops);
    td_field(tiling_data_cls, "tailBlockUbLoops", &LayerNormV4A5TilingData::tailBlockUbLoops);
    td_field(tiling_data_cls, "powerOfTwoForR", &LayerNormV4A5TilingData::powerOfTwoForR);
    tiling_data_cls.def_property_readonly(
        "epsilon", [](const LayerNormV4A5TilingData &td) { return td.epsilon; });
    td_field(tiling_data_cls, "nullptrGamma", &LayerNormV4A5TilingData::nullptrGamma);
    td_field(tiling_data_cls, "nullptrBeta", &LayerNormV4A5TilingData::nullptrBeta);
    td_field(tiling_data_cls, "reserved", &LayerNormV4A5TilingData::reserved);
    td_field(tiling_data_cls, "tilingKey", &LayerNormV4A5TilingData::tilingKey);
    m.def("layer_norm_v4_a5_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::LayerNormV4A5TilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== dynamic_quant_v2 ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "dynamic_quant_v2/register/register_dynamic_quant_v2.h"
#include "dynamic_quant_v2_tiling_data.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace TileOps {

std::vector<mk::TileSize> DynamicQuantV2Tiling(
    const mk::OpTilingContext &ctx,
    DynamicQuantV2TilingData &tilingData);

}  // namespace TileOps

using triton_dist::td_field;

void td_register_dynamic_quant_v2(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, TileOps::DynamicQuantV2TilingData, "DynamicQuantV2TilingData")
    td_field(tiling_data_cls, "coreNum", &TileOps::DynamicQuantV2TilingData::coreNum);
    td_field(tiling_data_cls, "rowLen", &TileOps::DynamicQuantV2TilingData::rowLen);
    td_field(tiling_data_cls, "headCoreNum", &TileOps::DynamicQuantV2TilingData::headCoreNum);
    td_field(tiling_data_cls, "rowPerHeadCore", &TileOps::DynamicQuantV2TilingData::rowPerHeadCore);
    td_field(tiling_data_cls, "rowPerTailCore", &TileOps::DynamicQuantV2TilingData::rowPerTailCore);
    td_field(tiling_data_cls, "multiRowNumHeadCore", &TileOps::DynamicQuantV2TilingData::multiRowNumHeadCore);
    td_field(tiling_data_cls, "multiRowNumTailCore", &TileOps::DynamicQuantV2TilingData::multiRowNumTailCore);
    td_field(tiling_data_cls, "totalRows", &TileOps::DynamicQuantV2TilingData::totalRows);
    td_field(tiling_data_cls, "ubSize", &TileOps::DynamicQuantV2TilingData::ubSize);
    td_field(tiling_data_cls, "isSymmetrical", &TileOps::DynamicQuantV2TilingData::isSymmetrical);
    tiling_data_cls.def_property_readonly(
        "dtypeMax", [](const TileOps::DynamicQuantV2TilingData &td) { return td.dtypeMax; });
    tiling_data_cls.def_property_readonly(
        "dtypeMin", [](const TileOps::DynamicQuantV2TilingData &td) { return td.dtypeMin; });
    m.def("dynamic_quant_v2_tiling",
          triton_dist::wrap_tiling_func(&::TileOps::DynamicQuantV2Tiling),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== scatter_update ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "scatter_update/register/register_scatter_update.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "scatter_update/register/op_host/scatter_update_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> ScatterUpdateTilingFunc(
    const OpTilingContext &ctx,
    ScatterUpdateTilingData &t);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_scatter_update(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::ScatterUpdateTilingData, "ScatterUpdateTilingData")
    td_field(tiling_data_cls, "totalRows", &mk::operators::ScatterUpdateTilingData::totalRows);
    td_field(tiling_data_cls, "rowSize", &mk::operators::ScatterUpdateTilingData::rowSize);
    td_field(tiling_data_cls, "updateRows", &mk::operators::ScatterUpdateTilingData::updateRows);
    td_field(tiling_data_cls, "indicesDim", &mk::operators::ScatterUpdateTilingData::indicesDim);
    td_field(tiling_data_cls, "dtypeSize", &mk::operators::ScatterUpdateTilingData::dtypeSize);
    td_field(tiling_data_cls, "dtypeKey", &mk::operators::ScatterUpdateTilingData::dtypeKey);
    td_field(tiling_data_cls, "updateBlockRows", &mk::operators::ScatterUpdateTilingData::updateBlockRows);
    td_field(tiling_data_cls, "numCores", &mk::operators::ScatterUpdateTilingData::numCores);
    td_field(tiling_data_cls, "isFp8", &mk::operators::ScatterUpdateTilingData::isFp8);
    m.def("scatter_update_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::ScatterUpdateTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== swiglu ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "swiglu/register/register_swiglu.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "swiglu/register/op_host/swiglu_forward_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> SwigluForwardTilingFunc(
    const OpTilingContext &ctx,
    TileOps::SwiGluForwardTilingData &opArgs);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_swiglu_forward_2d(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, TileOps::SwiGluForwardTilingData, "SwiGluForwardTilingData")
    td_field(tiling_data_cls, "rowLen", &TileOps::SwiGluForwardTilingData::rowLen);
    td_field(tiling_data_cls, "colLen", &TileOps::SwiGluForwardTilingData::colLen);
    td_field(tiling_data_cls, "rowLenPerTile", &TileOps::SwiGluForwardTilingData::rowLenPerTile);
    td_field(tiling_data_cls, "colLenPerTile", &TileOps::SwiGluForwardTilingData::colLenPerTile);
    td_field(tiling_data_cls, "tileNumPerLine", &TileOps::SwiGluForwardTilingData::tileNumPerLine);
    td_field(tiling_data_cls, "basicRowLen", &TileOps::SwiGluForwardTilingData::basicRowLen);
    td_field(tiling_data_cls, "basicColLen", &TileOps::SwiGluForwardTilingData::basicColLen);
    td_field(tiling_data_cls, "dataType", &TileOps::SwiGluForwardTilingData::dataType);
    m.def("swiglu_forward_2d_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::SwigluForwardTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== indexer_rope ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "indexer_rope/register/register_indexer_rope.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "indexer_rope/register/op_host/indexer_rope_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> IndexerRopeTilingFunc(
    const OpTilingContext &ctx,
    IndexerRopeTilingData &t);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_indexer_rope(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::IndexerRopeTilingData, "IndexerRopeTilingData")
    td_field(tiling_data_cls, "numTokens", &mk::operators::IndexerRopeTilingData::numTokens);
    td_field(tiling_data_cls, "numQHeads", &mk::operators::IndexerRopeTilingData::numQHeads);
    td_field(tiling_data_cls, "numKHeads", &mk::operators::IndexerRopeTilingData::numKHeads);
    td_field(tiling_data_cls, "headDim", &mk::operators::IndexerRopeTilingData::headDim);
    td_field(tiling_data_cls, "ropeDim", &mk::operators::IndexerRopeTilingData::ropeDim);
    td_field(tiling_data_cls, "queryStride", &mk::operators::IndexerRopeTilingData::queryStride);
    td_field(tiling_data_cls, "keyStride", &mk::operators::IndexerRopeTilingData::keyStride);
    td_field(tiling_data_cls, "cacheStride", &mk::operators::IndexerRopeTilingData::cacheStride);
    m.def("indexer_rope_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::IndexerRopeTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== dynamic_mx_quant ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "dynamic_mx_quant/register/register_dynamic_mx_quant.h"
#include "dynamic_mx_quant_tiling_data.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace TileOps {

std::vector<mk::TileSize> DynamicMxQuantTiling(
    const mk::OpTilingContext &ctx,
    DynamicMxQuantTilingData &tilingData);

}  // namespace TileOps

using triton_dist::td_field;

void td_register_dynamic_mx_quant(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, TileOps::DynamicMxQuantTilingData, "DynamicMxQuantTilingData")
    td_field(tiling_data_cls, "totalTiles", &TileOps::DynamicMxQuantTilingData::totalTiles);
    td_field(tiling_data_cls, "tilingKey", &TileOps::DynamicMxQuantTilingData::tilingKey);
    td_field(tiling_data_cls, "ubSize", &TileOps::DynamicMxQuantTilingData::ubSize);
    td_field(tiling_data_cls, "roundMode", &TileOps::DynamicMxQuantTilingData::roundMode);
    td_field(tiling_data_cls, "blockSize", &TileOps::DynamicMxQuantTilingData::blockSize);
    td_field(tiling_data_cls, "totalCoreNum", &TileOps::DynamicMxQuantTilingData::totalCoreNum);
    td_field(tiling_data_cls, "usedCoreNum", &TileOps::DynamicMxQuantTilingData::usedCoreNum);
    td_field(tiling_data_cls, "rowTileNum", &TileOps::DynamicMxQuantTilingData::rowTileNum);
    td_field(tiling_data_cls, "colTileNum", &TileOps::DynamicMxQuantTilingData::colTileNum);
    td_field(tiling_data_cls, "rowNum", &TileOps::DynamicMxQuantTilingData::rowNum);
    td_field(tiling_data_cls, "colNum", &TileOps::DynamicMxQuantTilingData::colNum);
    td_field(tiling_data_cls, "colNormalBlockNum", &TileOps::DynamicMxQuantTilingData::colNormalBlockNum);
    td_field(tiling_data_cls, "colTailLen", &TileOps::DynamicMxQuantTilingData::colTailLen);
    td_field(tiling_data_cls, "rowNormalBlockNum", &TileOps::DynamicMxQuantTilingData::rowNormalBlockNum);
    td_field(tiling_data_cls, "rowTailLen", &TileOps::DynamicMxQuantTilingData::rowTailLen);
    td_field(tiling_data_cls, "maxUbBlockNum", &TileOps::DynamicMxQuantTilingData::maxUbBlockNum);
    tiling_data_cls.def_property_readonly(
        "dstTypeMax", [](const TileOps::DynamicMxQuantTilingData &td) { return td.dstTypeMax; });
    tiling_data_cls.def_property_readonly(
        "invDstTypeMax", [](const TileOps::DynamicMxQuantTilingData &td) { return td.invDstTypeMax; });
    m.def("dynamic_mx_quant_tiling",
          triton_dist::wrap_tiling_func(&::TileOps::DynamicMxQuantTiling),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== swiglu_group_quant ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "swiglu_group_quant/register/register_swiglu_group_quant.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> SwigluGroupQuantTilingFunc(
    const OpTilingContext &ctx,
    SwigluGroupQuantOpArgs &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_swiglu_group_quant(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::SwigluGroupQuantOpArgs, "SwigluGroupQuantOpArgs")
    td_field(tiling_data_cls, "bs", &mk::operators::SwigluGroupQuantOpArgs::bs);
    td_field(tiling_data_cls, "d", &mk::operators::SwigluGroupQuantOpArgs::d);
    td_field(tiling_data_cls, "splitD", &mk::operators::SwigluGroupQuantOpArgs::splitD);
    td_field(tiling_data_cls, "scaleCol", &mk::operators::SwigluGroupQuantOpArgs::scaleCol);
    td_field(tiling_data_cls, "rowOfFormerBlock", &mk::operators::SwigluGroupQuantOpArgs::rowOfFormerBlock);
    td_field(tiling_data_cls, "rowOfTailBlock", &mk::operators::SwigluGroupQuantOpArgs::rowOfTailBlock);
    td_field(tiling_data_cls, "rowLoopOfFormerBlock", &mk::operators::SwigluGroupQuantOpArgs::rowLoopOfFormerBlock);
    td_field(tiling_data_cls, "rowLoopOfTailBlock", &mk::operators::SwigluGroupQuantOpArgs::rowLoopOfTailBlock);
    td_field(tiling_data_cls, "rowFactor", &mk::operators::SwigluGroupQuantOpArgs::rowFactor);
    td_field(tiling_data_cls, "tailRowFactorOfFormerBlock", &mk::operators::SwigluGroupQuantOpArgs::tailRowFactorOfFormerBlock);
    td_field(tiling_data_cls, "tailRowFactorOfTailBlock", &mk::operators::SwigluGroupQuantOpArgs::tailRowFactorOfTailBlock);
    td_field(tiling_data_cls, "dLoop", &mk::operators::SwigluGroupQuantOpArgs::dLoop);
    td_field(tiling_data_cls, "dFactor", &mk::operators::SwigluGroupQuantOpArgs::dFactor);
    td_field(tiling_data_cls, "tailDFactor", &mk::operators::SwigluGroupQuantOpArgs::tailDFactor);
    td_field(tiling_data_cls, "roundScale", &mk::operators::SwigluGroupQuantOpArgs::roundScale);
    td_field(tiling_data_cls, "outputOrigin", &mk::operators::SwigluGroupQuantOpArgs::outputOrigin);
    tiling_data_cls.def_property_readonly(
        "clampLimit", [](const mk::operators::SwigluGroupQuantOpArgs &td) { return td.clampLimit; });
    td_field(tiling_data_cls, "hasClampLimit", &mk::operators::SwigluGroupQuantOpArgs::hasClampLimit);
    td_field(tiling_data_cls, "g", &mk::operators::SwigluGroupQuantOpArgs::g);
    td_field(tiling_data_cls, "ubSize", &mk::operators::SwigluGroupQuantOpArgs::ubSize);
    td_field(tiling_data_cls, "gLoop", &mk::operators::SwigluGroupQuantOpArgs::gLoop);
    td_field(tiling_data_cls, "gFactor", &mk::operators::SwigluGroupQuantOpArgs::gFactor);
    td_field(tiling_data_cls, "tailGFactor", &mk::operators::SwigluGroupQuantOpArgs::tailGFactor);
    td_field(tiling_data_cls, "coreNum", &mk::operators::SwigluGroupQuantOpArgs::coreNum);
    td_field(tiling_data_cls, "expertTileCount", &mk::operators::SwigluGroupQuantOpArgs::expertTileCount);
    m.def("swiglu_group_quant_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::SwigluGroupQuantTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== moe_gating_topk ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "moe_gating_topk/register/register_moe_gating_topk.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "moe_gating_topk/register/op_host/moe_gating_top_k_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> MoeGatingTopKTilingFunc(
    const OpTilingContext &ctx,
    MoeGatingTopKOpArgs &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_moe_gating_topk(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::MoeGatingTopKOpArgs, "MoeGatingTopKOpArgs")
    td_field(tiling_data_cls, "needCoreNum", &mk::operators::MoeGatingTopKOpArgs::needCoreNum);
    td_field(tiling_data_cls, "rowCount", &mk::operators::MoeGatingTopKOpArgs::rowCount);
    td_field(tiling_data_cls, "perCoreRowCount", &mk::operators::MoeGatingTopKOpArgs::perCoreRowCount);
    td_field(tiling_data_cls, "lastCoreRowCount", &mk::operators::MoeGatingTopKOpArgs::lastCoreRowCount);
    td_field(tiling_data_cls, "expertCount", &mk::operators::MoeGatingTopKOpArgs::expertCount);
    td_field(tiling_data_cls, "addBias", &mk::operators::MoeGatingTopKOpArgs::addBias);
    td_field(tiling_data_cls, "k", &mk::operators::MoeGatingTopKOpArgs::k);
    td_field(tiling_data_cls, "kGroup", &mk::operators::MoeGatingTopKOpArgs::kGroup);
    td_field(tiling_data_cls, "groupCount", &mk::operators::MoeGatingTopKOpArgs::groupCount);
    td_field(tiling_data_cls, "perGroupExpertCount", &mk::operators::MoeGatingTopKOpArgs::perGroupExpertCount);
    td_field(tiling_data_cls, "perGroupExpertCountAlign", &mk::operators::MoeGatingTopKOpArgs::perGroupExpertCountAlign);
    td_field(tiling_data_cls, "groupSelectMode", &mk::operators::MoeGatingTopKOpArgs::groupSelectMode);
    td_field(tiling_data_cls, "renorm", &mk::operators::MoeGatingTopKOpArgs::renorm);
    td_field(tiling_data_cls, "normType", &mk::operators::MoeGatingTopKOpArgs::normType);
    td_field(tiling_data_cls, "outFlag", &mk::operators::MoeGatingTopKOpArgs::outFlag);
    td_field(tiling_data_cls, "vmsCount", &mk::operators::MoeGatingTopKOpArgs::vmsCount);
    tiling_data_cls.def_property_readonly(
        "routedScalingFactor", [](const mk::operators::MoeGatingTopKOpArgs &td) { return td.routedScalingFactor; });
    tiling_data_cls.def_property_readonly(
        "eps", [](const mk::operators::MoeGatingTopKOpArgs &td) { return td.eps; });
    td_field(tiling_data_cls, "hashFlag", &mk::operators::MoeGatingTopKOpArgs::hashFlag);
    m.def("moe_gating_topk_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::MoeGatingTopKTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== moe_sort_expertidx_and_token_count ============================================================
#define GatherOutComputeTilingData GatherOutComputeTilingData_unused
#define MoeV3Arch35GatherOutComputeTilingData \
    MoeV3Arch35GatherOutComputeTilingData_unused
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "moe_sort_expertidx_and_token_count/register/register_moe_sort_expertidx_and_token_count.h"
#undef GatherOutComputeTilingData
#undef MoeV3Arch35GatherOutComputeTilingData

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> MoeSortExpertIdxAndTokenCountTilingFunc(
    const OpTilingContext &ctx,
    MoeSortExpertIdxAndTokenCountOpArgs &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_moe_sort_expertidx_and_token_count(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::MoeSortExpertIdxAndTokenCountOpArgs, "MoeSortExpertIdxAndTokenCountOpArgs")
    td_field(tiling_data_cls, "coreNum", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::coreNum);
    td_field(tiling_data_cls, "n", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::n);
    td_field(tiling_data_cls, "cols", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::cols);
    td_field(tiling_data_cls, "k", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::k);
    td_field(tiling_data_cls, "expertEnd", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::expertEnd);
    td_field(tiling_data_cls, "expertStart", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::expertStart);
    td_field(tiling_data_cls, "actualExpertNum", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::actualExpertNum);
    td_field(tiling_data_cls, "expertNum", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::expertNum);
    td_field(tiling_data_cls, "expertTokensNumType", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::expertTokensNumType);
    td_field(tiling_data_cls, "expertTokensNumFlag", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::expertTokensNumFlag);
    td_field(tiling_data_cls, "dropPadMode", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::dropPadMode);
    td_field(tiling_data_cls, "rowIdxType", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::rowIdxType);
    td_field(tiling_data_cls, "quantMode", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::quantMode);
    td_field(tiling_data_cls, "isInputScale", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::isInputScale);
    td_field(tiling_data_cls, "isInputOffset", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::isInputOffset);
    td_field(tiling_data_cls, "gatherFirstFullload", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::gatherFirstFullload);
    td_field(tiling_data_cls, "activeNum", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::activeNum);
    td_field(tiling_data_cls, "expertCapacity", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::expertCapacity);
    tiling_data_cls.def_property_readonly(
        "vbs_needCoreNum", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.needCoreNum; });
    tiling_data_cls.def_property_readonly(
        "vbs_perCoreElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.perCoreElements; });
    tiling_data_cls.def_property_readonly(
        "vbs_perCoreLoops", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.perCoreLoops; });
    tiling_data_cls.def_property_readonly(
        "vbs_perCorePerLoopElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.perCorePerLoopElements; });
    tiling_data_cls.def_property_readonly(
        "vbs_perCoreLastLoopElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.perCoreLastLoopElements; });
    tiling_data_cls.def_property_readonly(
        "vbs_lastCoreElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.lastCoreElements; });
    tiling_data_cls.def_property_readonly(
        "vbs_lastCoreLoops", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.lastCoreLoops; });
    tiling_data_cls.def_property_readonly(
        "vbs_lastCorePerLoopElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.lastCorePerLoopElements; });
    tiling_data_cls.def_property_readonly(
        "vbs_lastCoreLastLoopElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.lastCoreLastLoopElements; });
    tiling_data_cls.def_property_readonly(
        "vbs_oneLoopMaxElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.oneLoopMaxElements; });
    tiling_data_cls.def_property_readonly(
        "vms_needCoreNum", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vmsMiddleComputeParamsOp.needCoreNum; });
    tiling_data_cls.def_property_readonly(
        "sortOut_oneLoopMaxElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.sortOutComputeParamsOp.oneLoopMaxElements; });
    tiling_data_cls.def_property_readonly(
        "etc_needCoreNum", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.expertTokensCountParamsOp.needCoreNum; });
    tiling_data_cls.def_property_readonly(
        "etc_perCoreElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.expertTokensCountParamsOp.perCoreElements; });
    tiling_data_cls.def_property_readonly(
        "etc_lastCoreElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.expertTokensCountParamsOp.lastCoreElements; });
    tiling_data_cls.def_property_readonly(
        "etc_perCoreLoops", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.expertTokensCountParamsOp.perCoreLoops; });
    tiling_data_cls.def_property_readonly(
        "etc_perCorePerLoopElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.expertTokensCountParamsOp.perCorePerLoopElements; });
    tiling_data_cls.def_property_readonly(
        "etc_perCoreLastLoopElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.expertTokensCountParamsOp.perCoreLastLoopElements; });
    tiling_data_cls.def_property_readonly(
        "etc_lastCoreLoops", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.expertTokensCountParamsOp.lastCoreLoops; });
    tiling_data_cls.def_property_readonly(
        "etc_lastCorePerLoopElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.expertTokensCountParamsOp.lastCorePerLoopElements; });
    tiling_data_cls.def_property_readonly(
        "etc_lastCoreLastLoopElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.expertTokensCountParamsOp.lastCoreLastLoopElements; });
    td_field(tiling_data_cls, "tilingkey", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::tilingkey);
    m.def("moe_sort_expertidx_and_token_count_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::MoeSortExpertIdxAndTokenCountTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== moe_init_routing_v3 ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "moe_init_routing_v3/register/register_moe_init_routing_v3.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> MoeInitRoutingV3TilingFunc(
    const OpTilingContext &ctx,
    MoeInitRoutingV3OpArgs &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_moe_init_routing_v3(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::MoeInitRoutingV3OpArgs, "MoeInitRoutingV3OpArgs")
    td_field(tiling_data_cls, "coreNum", &mk::operators::MoeInitRoutingV3OpArgs::coreNum);
    td_field(tiling_data_cls, "n", &mk::operators::MoeInitRoutingV3OpArgs::n);
    td_field(tiling_data_cls, "cols", &mk::operators::MoeInitRoutingV3OpArgs::cols);
    td_field(tiling_data_cls, "k", &mk::operators::MoeInitRoutingV3OpArgs::k);
    td_field(tiling_data_cls, "expertEnd", &mk::operators::MoeInitRoutingV3OpArgs::expertEnd);
    td_field(tiling_data_cls, "expertStart", &mk::operators::MoeInitRoutingV3OpArgs::expertStart);
    td_field(tiling_data_cls, "actualExpertNum", &mk::operators::MoeInitRoutingV3OpArgs::actualExpertNum);
    td_field(tiling_data_cls, "expertNum", &mk::operators::MoeInitRoutingV3OpArgs::expertNum);
    td_field(tiling_data_cls, "expertTokensNumType", &mk::operators::MoeInitRoutingV3OpArgs::expertTokensNumType);
    td_field(tiling_data_cls, "expertTokensNumFlag", &mk::operators::MoeInitRoutingV3OpArgs::expertTokensNumFlag);
    td_field(tiling_data_cls, "dropPadMode", &mk::operators::MoeInitRoutingV3OpArgs::dropPadMode);
    td_field(tiling_data_cls, "rowIdxType", &mk::operators::MoeInitRoutingV3OpArgs::rowIdxType);
    td_field(tiling_data_cls, "quantMode", &mk::operators::MoeInitRoutingV3OpArgs::quantMode);
    td_field(tiling_data_cls, "isInputScale", &mk::operators::MoeInitRoutingV3OpArgs::isInputScale);
    td_field(tiling_data_cls, "isInputOffset", &mk::operators::MoeInitRoutingV3OpArgs::isInputOffset);
    td_field(tiling_data_cls, "gatherFirstFullload", &mk::operators::MoeInitRoutingV3OpArgs::gatherFirstFullload);
    td_field(tiling_data_cls, "activeNum", &mk::operators::MoeInitRoutingV3OpArgs::activeNum);
    td_field(tiling_data_cls, "expertCapacity", &mk::operators::MoeInitRoutingV3OpArgs::expertCapacity);
    tiling_data_cls.def_property_readonly(
        "gor_needCoreNum", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.needCoreNum; });
    tiling_data_cls.def_property_readonly(
        "gor_perCoreIndicesElements", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.perCoreIndicesElements; });
    tiling_data_cls.def_property_readonly(
        "gor_lastCoreIndicesElements", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.lastCoreIndicesElements; });
    tiling_data_cls.def_property_readonly(
        "gor_perCoreIndicesLoops", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.perCoreIndicesLoops; });
    tiling_data_cls.def_property_readonly(
        "gor_perCorePerLoopIndicesElements", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.perCorePerLoopIndicesElements; });
    tiling_data_cls.def_property_readonly(
        "gor_perCoreLastLoopIndicesElements", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.perCoreLastLoopIndicesElements; });
    tiling_data_cls.def_property_readonly(
        "gor_lastCoreIndicesLoops", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.lastCoreIndicesLoops; });
    tiling_data_cls.def_property_readonly(
        "gor_lastCorePerLoopIndicesElements", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.lastCorePerLoopIndicesElements; });
    tiling_data_cls.def_property_readonly(
        "gor_lastCoreLastLoopIndicesElements", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.lastCoreLastLoopIndicesElements; });
    tiling_data_cls.def_property_readonly(
        "gor_colsLoops", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.colsLoops; });
    tiling_data_cls.def_property_readonly(
        "gor_perLoopCols", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.perLoopCols; });
    tiling_data_cls.def_property_readonly(
        "gor_lastLoopCols", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.lastLoopCols; });
    tiling_data_cls.def_property_readonly(
        "gor_activeNum", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.activeNum; });
    tiling_data_cls.def_property_readonly(
        "gor_xCopyInQueueBufferNum", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.xCopyInQueueBufferNum; });
    tiling_data_cls.def_property_readonly(
        "gor_useCompactGatherOutDropPad", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.useCompactGatherOutDropPad; });
    td_field(tiling_data_cls, "tilingkey", &mk::operators::MoeInitRoutingV3OpArgs::tilingkey);
    m.def("moe_init_routing_v3_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::MoeInitRoutingV3TilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== rms_norm_dynamic_mxfp8 ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "rms_norm_dynamic_mxfp8/register/register_rms_norm_dynamic_mxfp8.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "rms_norm_dynamic_mxfp8/register/op_host/rms_norm_dynamic_mxfp8_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> RmsNormDynamicMxfp8TilingFunc(
    const OpTilingContext &ctx,
    rmsNormDynamicMxQuant::RmsNormDynamicMxfp8TilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_rms_norm_dynamic_mxfp8(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, rmsNormDynamicMxQuant::RmsNormDynamicMxfp8TilingData, "RmsNormDynamicMxfp8TilingData")
    td_field(tiling_data_cls, "row", &rmsNormDynamicMxQuant::RmsNormDynamicMxfp8TilingData::row);
    td_field(tiling_data_cls, "col", &rmsNormDynamicMxQuant::RmsNormDynamicMxfp8TilingData::col);
    td_field(tiling_data_cls, "rowTile", &rmsNormDynamicMxQuant::RmsNormDynamicMxfp8TilingData::rowTile);
    td_field(tiling_data_cls, "colTile", &rmsNormDynamicMxQuant::RmsNormDynamicMxfp8TilingData::colTile);
    tiling_data_cls.def_property_readonly(
        "epsilon", [](const rmsNormDynamicMxQuant::RmsNormDynamicMxfp8TilingData &td) { return td.epsilon; });
    tiling_data_cls.def_property_readonly(
        "reciprocal", [](const rmsNormDynamicMxQuant::RmsNormDynamicMxfp8TilingData &td) { return td.reciprocal; });
    m.def("rms_norm_dynamic_mxfp8_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::RmsNormDynamicMxfp8TilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== rms_norm_rope_scatter ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "rms_norm_rope_scatter/register/register_rms_norm_rope_scatter.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "rms_norm_rope_scatter/register/op_host/rms_norm_rope_scatter_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> RmsNormRopeScatterTilingFunc(
    const OpTilingContext &ctx,
    rmsNormRope::RmsNormRopeSctterTilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_rms_norm_rope_scatter(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, rmsNormRope::RmsNormRopeSctterTilingData, "RmsNormRopeSctterTilingData")
    td_field(tiling_data_cls, "row", &rmsNormRope::RmsNormRopeSctterTilingData::row);
    td_field(tiling_data_cls, "rmsNormHeadSize", &rmsNormRope::RmsNormRopeSctterTilingData::rmsNormHeadSize);
    td_field(tiling_data_cls, "ropeHeadSize", &rmsNormRope::RmsNormRopeSctterTilingData::ropeHeadSize);
    td_field(tiling_data_cls, "rowTile", &rmsNormRope::RmsNormRopeSctterTilingData::rowTile);
    tiling_data_cls.def_property_readonly(
        "epsilon", [](const rmsNormRope::RmsNormRopeSctterTilingData &td) { return td.epsilon; });
    tiling_data_cls.def_property_readonly(
        "reciprocal", [](const rmsNormRope::RmsNormRopeSctterTilingData &td) { return td.reciprocal; });
    m.def("rms_norm_rope_scatter_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::RmsNormRopeScatterTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== moe_finalize_routing_v2 ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "moe_finalize_routing_v2/register/register_moe_finalize_routing_v2.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "moe_finalize_routing_v2/register/op_host/moe_finalize_routing_v2_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> MoeFinalizeRoutingV2TilingFunc(
    const OpTilingContext &ctx,
    MoeFinalizeRoutingV2OpArgs &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_moe_finalize_routing_v2(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::MoeFinalizeRoutingV2OpArgs, "MoeFinalizeRoutingV2OpArgs")
    td_field(tiling_data_cls, "totalCoreNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::totalCoreNum);
    td_field(tiling_data_cls, "usedCoreNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::usedCoreNum);
    td_field(tiling_data_cls, "skip2IsNull", &mk::operators::MoeFinalizeRoutingV2OpArgs::skip2IsNull);
    td_field(tiling_data_cls, "biasRowNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::biasRowNum);
    td_field(tiling_data_cls, "totalRowNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::totalRowNum);
    td_field(tiling_data_cls, "H", &mk::operators::MoeFinalizeRoutingV2OpArgs::H);
    td_field(tiling_data_cls, "normalH", &mk::operators::MoeFinalizeRoutingV2OpArgs::normalH);
    td_field(tiling_data_cls, "unnormalH", &mk::operators::MoeFinalizeRoutingV2OpArgs::unnormalH);
    td_field(tiling_data_cls, "hSliceNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::hSliceNum);
    td_field(tiling_data_cls, "normalK", &mk::operators::MoeFinalizeRoutingV2OpArgs::normalK);
    td_field(tiling_data_cls, "unnormalK", &mk::operators::MoeFinalizeRoutingV2OpArgs::unnormalK);
    td_field(tiling_data_cls, "kSliceNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::kSliceNum);
    td_field(tiling_data_cls, "K", &mk::operators::MoeFinalizeRoutingV2OpArgs::K);
    td_field(tiling_data_cls, "normalCoreHandleNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::normalCoreHandleNum);
    td_field(tiling_data_cls, "normalCoreLoopNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::normalCoreLoopNum);
    td_field(tiling_data_cls, "normalCoreHandleNumPerLoop", &mk::operators::MoeFinalizeRoutingV2OpArgs::normalCoreHandleNumPerLoop);
    td_field(tiling_data_cls, "normalCoreHandleNumTailLoop", &mk::operators::MoeFinalizeRoutingV2OpArgs::normalCoreHandleNumTailLoop);
    td_field(tiling_data_cls, "tailCoreHandleNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::tailCoreHandleNum);
    td_field(tiling_data_cls, "tailCoreLoopNum", &mk::operators::MoeFinalizeRoutingV2OpArgs::tailCoreLoopNum);
    td_field(tiling_data_cls, "tailCoreHandleNumPerLoop", &mk::operators::MoeFinalizeRoutingV2OpArgs::tailCoreHandleNumPerLoop);
    td_field(tiling_data_cls, "tailCoreHandleNumTailLoop", &mk::operators::MoeFinalizeRoutingV2OpArgs::tailCoreHandleNumTailLoop);
    td_field(tiling_data_cls, "tilingKey", &mk::operators::MoeFinalizeRoutingV2OpArgs::tilingKey);
    td_field(tiling_data_cls, "skip1IsNull", &mk::operators::MoeFinalizeRoutingV2OpArgs::skip1IsNull);
    td_field(tiling_data_cls, "dropPadMode", &mk::operators::MoeFinalizeRoutingV2OpArgs::dropPadMode);
    td_field(tiling_data_cls, "scalesIsNull", &mk::operators::MoeFinalizeRoutingV2OpArgs::scalesIsNull);
    td_field(tiling_data_cls, "workSpaceSize", &mk::operators::MoeFinalizeRoutingV2OpArgs::workSpaceSize);
    td_field(tiling_data_cls, "nHParallelMode", &mk::operators::MoeFinalizeRoutingV2OpArgs::nHParallelMode);
    td_field(tiling_data_cls, "scalesDataType", &mk::operators::MoeFinalizeRoutingV2OpArgs::scalesDataType);
    td_field(tiling_data_cls, "roundRoutedBeforeSkip", &mk::operators::MoeFinalizeRoutingV2OpArgs::roundRoutedBeforeSkip);
    m.def("moe_finalize_routing_v2_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::MoeFinalizeRoutingV2TilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== matmul_mxfp8 ============================================================
// The embedded register source defines a weak extern "C"
// __dso_handle, which conflicts with pybind11 headers already
// included in this TU: rename the vestigial definition away.
#define __dso_handle vendor_dso_handle_mxfp8
#define defineMatmulSchema defineMatmulSchema_mxfp8
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "matmul_mxfp8/register/register_matmul_mxfp8.cpp"
#undef defineMatmulSchema
#undef __dso_handle
// Embedded register TU: its tiling funcs are static (internal
// linkage), so the glue compiles the source itself and takes their
// addresses in this TU (the ext manifest skips the separate copy).
using triton_dist::td_field;

void td_register_matmul_mxfp8(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::mk::operators::MatmulQuantOpArgs,
                                 "MatmulQuantOpArgs")
    td_field(tiling_data_cls, "M", &::mk::operators::MatmulQuantOpArgs::M);
    td_field(tiling_data_cls, "N", &::mk::operators::MatmulQuantOpArgs::N);
    td_field(tiling_data_cls, "K", &::mk::operators::MatmulQuantOpArgs::K);
    td_field(tiling_data_cls, "TM", &::mk::operators::MatmulQuantOpArgs::TM);
    td_field(tiling_data_cls, "TN", &::mk::operators::MatmulQuantOpArgs::TN);
    m.def("matmul_mxfp8_tiling",
          triton_dist::wrap_tiling_func<mk::operators::MatmulQuantOpArgs>(
              &::mk::operators::MatmulTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== matmulA5 ============================================================
// The embedded register source defines a weak extern "C"
// __dso_handle, which conflicts with pybind11 headers already
// included in this TU: rename the vestigial definition away.
#define __dso_handle vendor_dso_handle_a5
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "common/matmul_dispatch_tiling.h"

namespace mk::operators::detail {

inline thread_local std::optional<uint64_t> g_td_matmul_dispatch_tile_limit;

struct ScopedMatmulDispatchTileLimit {
    std::optional<uint64_t> prev;
    explicit ScopedMatmulDispatchTileLimit(uint64_t limit)
        : prev(g_td_matmul_dispatch_tile_limit) {
        if (limit > 65535) {
            throw std::invalid_argument("max_tiles must be an integer in [0, 65535]");
        }
        g_td_matmul_dispatch_tile_limit = limit;
    }
    ~ScopedMatmulDispatchTileLimit() {
        g_td_matmul_dispatch_tile_limit = prev;
    }
    ScopedMatmulDispatchTileLimit(const ScopedMatmulDispatchTileLimit &) = delete;
    ScopedMatmulDispatchTileLimit &operator=(const ScopedMatmulDispatchTileLimit &) = delete;
};

inline uint64_t td_matmul_dispatch_tiles(
    uint64_t originalTiles,
    const char *op,
    uint64_t m,
    uint64_t n,
    uint64_t k) {
    if (g_td_matmul_dispatch_tile_limit.has_value()) {
        const uint64_t limit = *g_td_matmul_dispatch_tile_limit;
        return limit == 0 ? originalTiles : std::min(originalTiles, limit);
    }
    return matmulDispatchTiles(originalTiles, op, m, n, k);
}

inline std::optional<uint64_t> td_read_max_tiles_attr(
    const triton_dist::OpTilingContext &ctx) {
    auto it = ctx.attrs.items.find("max_tiles");
    if (it == ctx.attrs.items.end()) {
        return std::nullopt;
    }
    const auto *val = std::get_if<int64_t>(&it->second);
    if (val == nullptr || *val < 0 || *val > 65535) {
        throw std::invalid_argument("max_tiles must be an integer in [0, 65535]");
    }
    return static_cast<uint64_t>(*val);
}

}  // namespace mk::operators::detail

#define matmulDispatchTiles td_matmul_dispatch_tiles
#include "matmulA5/register/register_matmulA5.cpp"
#undef matmulDispatchTiles
#undef __dso_handle
// Embedded register TU (static tiling funcs, see
// _glue_matmul_mxfp8.cpp). Binds mk::operators::MatmulOpArgs for the
// whole module; matmulA5_fp8_2d's glue reuses it without re-binding.
using triton_dist::td_field;

void td_register_matmulA5(pybind11::module_& m);
void td_register_matmul_lmheadA5(pybind11::module_& m);
void td_register_matmulA5_f32_bf16(pybind11::module_& m);

void td_register_matmulA5(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::mk::operators::MatmulOpArgs,
                                 "MatmulOpArgs")
    td_field(tiling_data_cls, "M", &::mk::operators::MatmulOpArgs::M);
    td_field(tiling_data_cls, "N", &::mk::operators::MatmulOpArgs::N);
    td_field(tiling_data_cls, "K", &::mk::operators::MatmulOpArgs::K);
    td_field(tiling_data_cls, "TM", &::mk::operators::MatmulOpArgs::TM);
    td_field(tiling_data_cls, "TN", &::mk::operators::MatmulOpArgs::TN);
    m.def("matmulA5_tiling",
          triton_dist::wrap_tiling_func<mk::operators::MatmulOpArgs>(
              &::mk::operators::MatmulTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

static std::vector<triton_dist::TileSize> td_matmul_lmheadA5_tiling_with_budget(
    const triton_dist::OpTilingContext &ctx,
    ::mk::operators::MatmulOpArgs &tilingData) {
    auto limit = ::mk::operators::detail::td_read_max_tiles_attr(ctx);
    if (limit.has_value()) {
        ::mk::operators::detail::ScopedMatmulDispatchTileLimit scope(*limit);
        return ::mk::operators::MatmulLmHeadTilingFunc(ctx, tilingData);
    }
    return ::mk::operators::MatmulLmHeadTilingFunc(ctx, tilingData);
}

void td_register_matmul_lmheadA5(pybind11::module_& m) {
    m.def("matmul_lmheadA5_tiling",
          triton_dist::wrap_tiling_func(&td_matmul_lmheadA5_tiling_with_budget),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

void td_register_matmulA5_f32_bf16(pybind11::module_& m) {
    m.def("matmulA5_f32_bf16_tiling",
          triton_dist::wrap_tiling_func(
              &::mk::operators::MatmulF32Bf16TilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== matmulA5_fp8_2d ============================================================
// The embedded register source defines a weak extern "C"
// __dso_handle, which conflicts with pybind11 headers already
// included in this TU: rename the vestigial definition away.
#define __dso_handle vendor_dso_handle_fp8_2d
#define MatmulOpArgs MatmulOpArgsFp8_2d
#define TritonOperator TritonOperatorFp8_2d
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#define matmulDispatchTiles td_matmul_dispatch_tiles
#include "matmulA5_fp8_2d/register/register_matmulA5_fp8_2d.cpp"
#undef matmulDispatchTiles
#undef MatmulOpArgs
#undef TritonOperator
#undef __dso_handle
// Embedded register TU (static tiling funcs). mk::operators::
// MatmulOpArgs has the same layout as matmulA5's and is bound ONCE in
// _glue_matmulA5.cpp; this TU only adds the tiling entry.
using triton_dist::td_field;

static std::vector<triton_dist::TileSize> td_matmulA5_fp8_transB_tiling_with_budget(
    const triton_dist::OpTilingContext &ctx,
    ::mk::operators::MatmulOpArgsFp8_2d &tilingData) {
    auto limit = ::mk::operators::detail::td_read_max_tiles_attr(ctx);
    if (limit.has_value()) {
        ::mk::operators::detail::ScopedMatmulDispatchTileLimit scope(*limit);
        return ::mk::operators::MatmulFP8TransBTilingFunc(ctx, tilingData);
    }
    return ::mk::operators::MatmulFP8TransBTilingFunc(ctx, tilingData);
}

void td_register_matmulA5_fp8_transB(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::mk::operators::MatmulOpArgsFp8_2d,
                                 "MatmulOpArgsFp8_2d")
    td_field(tiling_data_cls, "M", &::mk::operators::MatmulOpArgsFp8_2d::M);
    td_field(tiling_data_cls, "N", &::mk::operators::MatmulOpArgsFp8_2d::N);
    td_field(tiling_data_cls, "K", &::mk::operators::MatmulOpArgsFp8_2d::K);
    td_field(tiling_data_cls, "TM", &::mk::operators::MatmulOpArgsFp8_2d::TM);
    td_field(tiling_data_cls, "TN", &::mk::operators::MatmulOpArgsFp8_2d::TN);
    m.def("matmulA5_fp8_transB_tiling",
          triton_dist::wrap_tiling_func(&td_matmulA5_fp8_transB_tiling_with_budget),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== matmul_transpose ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "matmul_transpose/register/register_matmul_transpose.h"
// Tiling entry redeclared directly (non-static in the register TU).
namespace mk::operators {

std::vector<mk::TileSize> MatmulTransposeTilingFunc(
    const OpTilingContext &ctx, MatmulTransposeOpArgs &opArgs);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_matmul_transpose(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::mk::operators::MatmulTransposeOpArgs,
                                 "MatmulTransposeOpArgs")
    td_field(tiling_data_cls, "M", &::mk::operators::MatmulTransposeOpArgs::M);
    td_field(tiling_data_cls, "N", &::mk::operators::MatmulTransposeOpArgs::N);
    td_field(tiling_data_cls, "K", &::mk::operators::MatmulTransposeOpArgs::K);
    td_field(tiling_data_cls, "numBatchs", &::mk::operators::MatmulTransposeOpArgs::numBatchs);
    m.def("matmul_transpose_tiling",
          triton_dist::wrap_tiling_func(
              &::mk::operators::MatmulTransposeTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== grouped_matmul_w4a8 ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "grouped_matmul_w4a8/register/register_grouped_matmul_w4a8.h"

SwigluGroupQuantTilingData DoOpTiling(
    int64_t row, int64_t col, int64_t hasWeight, float clampLimit,
    int64_t ubSize, int64_t quantMode, int64_t coreNum, int64_t numGroups);

// Tiling entries redeclared directly (non-static in the register TU).
namespace mk::operators {

std::vector<mk::TileSize> GroupedMatmulTilingFunc(
    const OpTilingContext &ctx, GroupedMatmulOpArgs &opArgs);

std::vector<mk::TileSize> GroupedMatmulGateUpSwigluTilingFunc(
    const OpTilingContext &ctx, GroupedMatmulSwigluOpArgs &opArgs);

struct GroupedMatmulNTilesOpArgs {
    uint64_t M = 0;
    uint64_t N = 0;
    uint64_t K = 0;
    uint64_t numGroups = 0;
    uint64_t dispatchWorkers = 0;
    uint64_t blockN = 256;
};

static std::vector<mk::TileSize> GroupedMatmulNTilesTilingFunc(
    const OpTilingContext &ctx,
    GroupedMatmulNTilesOpArgs &opArgs) {
    if (ctx.inputs.size() < 2 || ctx.inputs[0].shape.size() < 2 || ctx.inputs[1].shape.size() != 5) {
        throw std::invalid_argument("grouped_matmul_w4a8_n_tiles requires 2D X and 5D Weight4BitnZ weight");
    }
    const auto &xShape = ctx.inputs[0].shape;
    const auto &wShape = ctx.inputs[1].shape;
    if (wShape[3] != 16 || wShape[4] != 32) {
        throw std::invalid_argument("grouped_matmul_w4a8_n_tiles weight tail dims must be [16, 32]");
    }
    int64_t totalM = xShape[0];
    int64_t numGroups = wShape[0];
    int64_t k = wShape[1] * wShape[4];
    int64_t n = wShape[2] * wShape[3];
    if (totalM <= 0 || totalM > 64) {
        throw std::invalid_argument("grouped_matmul_w4a8_n_tiles supports small-M decode routing (0 < M <= 64)");
    }
    if (numGroups <= 0 || k <= 0 || (k % 32) != 0 || n <= 0 || (n % 16) != 0) {
        throw std::invalid_argument("grouped_matmul_w4a8_n_tiles requires positive numGroups, K % 32 == 0, N % 16 == 0");
    }
    int64_t dispatchWorkers = ctx.attrs.get<int64_t>("dispatch_workers", 0);
    int64_t blockN = ctx.attrs.get<int64_t>("block_n", 256);
    if (dispatchWorkers <= 0 || dispatchWorkers > 65535) {
        throw std::invalid_argument("dispatch_workers must be in [1, 65535]");
    }
    if (blockN <= 0 || (blockN % 16) != 0 || blockN > 65535) {
        throw std::invalid_argument("block_n must be a positive multiple of 16 in [16, 65535]");
    }
    opArgs.M = static_cast<uint64_t>(totalM);
    opArgs.N = static_cast<uint64_t>(n);
    opArgs.K = static_cast<uint64_t>(k);
    opArgs.numGroups = static_cast<uint64_t>(numGroups);
    opArgs.dispatchWorkers = static_cast<uint64_t>(dispatchWorkers);
    opArgs.blockN = static_cast<uint64_t>(blockN);

    std::vector<int64_t> expertSplits(
        static_cast<size_t>(dispatchWorkers), numGroups / dispatchWorkers);
    for (int64_t i = 0; i < numGroups % dispatchWorkers; ++i) {
        ++expertSplits[static_cast<size_t>(i)];
    }
    return {
        mk::repeatedTile("Y", {totalM, n}, dispatchWorkers),
        mk::TileSize{"expert", std::vector<std::vector<int64_t>>{expertSplits}},
    };
}

struct GroupedMatmulSwigluNTilesOpArgs {
    GroupedMatmulNTilesOpArgs matmul;
    SwigluGroupQuantTilingData swiglu;
};

static std::vector<mk::TileSize> GroupedMatmulGateUpSwigluNTilesTilingFunc(
    const OpTilingContext &ctx,
    GroupedMatmulSwigluNTilesOpArgs &opArgs) {
    static_assert(
        offsetof(GroupedMatmulSwigluNTilesOpArgs, swiglu) == sizeof(GroupedMatmulNTilesOpArgs),
        "fused N-tiles kernel tiling ABI must keep GroupedMatmulNTilesOpArgs first");
    if (ctx.inputs.size() < 2 || ctx.inputs[0].shape.size() < 2 || ctx.inputs[1].shape.size() != 5) {
        throw std::invalid_argument("grouped_matmul_w4a8_swiglu_n_tiles requires 2D X and 5D Weight4BitnZ weight");
    }
    const auto &xShape = ctx.inputs[0].shape;
    const auto &wShape = ctx.inputs[1].shape;
    if (wShape[3] != 16 || wShape[4] != 32) {
        throw std::invalid_argument("grouped_matmul_w4a8_swiglu_n_tiles weight tail dims must be [16, 32]");
    }
    int64_t totalM = xShape[0];
    int64_t numGroups = wShape[0];
    int64_t k = wShape[1] * wShape[4];
    int64_t gateUpN = wShape[2] * wShape[3];
    if (totalM <= 0 || totalM > 64) {
        throw std::invalid_argument("grouped_matmul_w4a8_swiglu_n_tiles supports small-M decode routing (0 < M <= 64)");
    }
    if (numGroups <= 0 || k <= 0 || (k % 32) != 0 || gateUpN <= 0 || (gateUpN % 2) != 0) {
        throw std::invalid_argument("grouped_matmul_w4a8_swiglu_n_tiles requires positive numGroups, K % 32 == 0, even N");
    }
    int64_t outputN = gateUpN / 2;
    if ((outputN % 64) != 0) {
        throw std::invalid_argument("grouped_matmul_w4a8_swiglu_n_tiles requires (N / 2) % 64 == 0");
    }
    int64_t dispatchWorkers = ctx.attrs.get<int64_t>("dispatch_workers", 0);
    int64_t blockN = ctx.attrs.get<int64_t>("block_n", 256);
    if (dispatchWorkers <= 0 || dispatchWorkers > 65535) {
        throw std::invalid_argument("dispatch_workers must be in [1, 65535]");
    }
    if (blockN < 128 || (blockN % 64) != 0 || blockN > 65535) {
        throw std::invalid_argument("block_n must be a multiple of 64 in [128, 65535]");
    }
    opArgs.matmul.M = static_cast<uint64_t>(totalM);
    opArgs.matmul.N = static_cast<uint64_t>(gateUpN);
    opArgs.matmul.K = static_cast<uint64_t>(k);
    opArgs.matmul.numGroups = static_cast<uint64_t>(numGroups);
    opArgs.matmul.dispatchWorkers = static_cast<uint64_t>(dispatchWorkers);
    opArgs.matmul.blockN = static_cast<uint64_t>(blockN);

    constexpr int64_t ubSize = 253952;
    constexpr int64_t mxQuantMode = 1;
    opArgs.swiglu = ::DoOpTiling(
        totalM, gateUpN, 0, 0.0f,
        ubSize, mxQuantMode, dispatchWorkers, numGroups);
    opArgs.swiglu.expertTileCount = dispatchWorkers;

    std::vector<int64_t> expertSplits(
        static_cast<size_t>(dispatchWorkers), numGroups / dispatchWorkers);
    for (int64_t i = 0; i < numGroups % dispatchWorkers; ++i) {
        ++expertSplits[static_cast<size_t>(i)];
    }
    return {
        mk::repeatedTile("gateUp", {totalM, gateUpN}, dispatchWorkers),
        mk::repeatedTile("Y", {totalM, outputN}, dispatchWorkers),
        mk::repeatedTile("YScale", {totalM, outputN / 64, 2}, dispatchWorkers),
        mk::repeatedTile("YOrigin", {totalM, outputN}, dispatchWorkers),
        mk::TileSize{"expert", std::vector<std::vector<int64_t>>{expertSplits}},
    };
}

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_grouped_matmul_w4a8(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::mk::operators::GroupedMatmulOpArgs,
                                 "GroupedMatmulOpArgs")
    td_field(tiling_data_cls, "M", &::mk::operators::GroupedMatmulOpArgs::M);
    td_field(tiling_data_cls, "N", &::mk::operators::GroupedMatmulOpArgs::N);
    td_field(tiling_data_cls, "K", &::mk::operators::GroupedMatmulOpArgs::K);
    td_field(tiling_data_cls, "numGroups", &::mk::operators::GroupedMatmulOpArgs::numGroups);
    td_field(tiling_data_cls, "expertTileCount", &::mk::operators::GroupedMatmulOpArgs::expertTileCount);
    m.def("tiled_grouped_matmul_gateup_w4a8_tiling",
          triton_dist::wrap_tiling_func(
              &::mk::operators::GroupedMatmulTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
    m.def("tiled_grouped_matmul_down_w4a8_tiling",
          triton_dist::wrap_tiling_func(
              &::mk::operators::GroupedMatmulTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
    {
        py::class_<::mk::operators::GroupedMatmulNTilesOpArgs> nt_cls(
            m, "GroupedMatmulNTilesOpArgs");
        nt_cls.def(py::init<>());
        td_field(nt_cls, "M", &::mk::operators::GroupedMatmulNTilesOpArgs::M);
        td_field(nt_cls, "N", &::mk::operators::GroupedMatmulNTilesOpArgs::N);
        td_field(nt_cls, "K", &::mk::operators::GroupedMatmulNTilesOpArgs::K);
        td_field(nt_cls, "numGroups", &::mk::operators::GroupedMatmulNTilesOpArgs::numGroups);
        td_field(nt_cls, "dispatchWorkers", &::mk::operators::GroupedMatmulNTilesOpArgs::dispatchWorkers);
        td_field(nt_cls, "blockN", &::mk::operators::GroupedMatmulNTilesOpArgs::blockN);
    }
    m.def("tiled_grouped_matmul_down_w4a8_n_tiles_tiling",
          triton_dist::wrap_tiling_func(
              &::mk::operators::GroupedMatmulNTilesTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

void td_register_grouped_matmul_gateup_swiglu_w4a8(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m,
        ::mk::operators::GroupedMatmulSwigluOpArgs,
        "GroupedMatmulSwigluOpArgs")
    tiling_data_cls.def_property_readonly(
        "M", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.matmul.M; });
    tiling_data_cls.def_property_readonly(
        "N", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.matmul.N; });
    tiling_data_cls.def_property_readonly(
        "K", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.matmul.K; });
    tiling_data_cls.def_property_readonly(
        "numGroups", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.matmul.numGroups; });
    tiling_data_cls.def_property_readonly(
        "matmul_expertTileCount", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.matmul.expertTileCount; });
    tiling_data_cls.def_property_readonly(
        "bs", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.bs; });
    tiling_data_cls.def_property_readonly(
        "d", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.d; });
    tiling_data_cls.def_property_readonly(
        "splitD", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.splitD; });
    tiling_data_cls.def_property_readonly(
        "scaleCol", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.scaleCol; });
    tiling_data_cls.def_property_readonly(
        "rowOfFormerBlock", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.rowOfFormerBlock; });
    tiling_data_cls.def_property_readonly(
        "rowOfTailBlock", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.rowOfTailBlock; });
    tiling_data_cls.def_property_readonly(
        "rowLoopOfFormerBlock", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.rowLoopOfFormerBlock; });
    tiling_data_cls.def_property_readonly(
        "rowLoopOfTailBlock", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.rowLoopOfTailBlock; });
    tiling_data_cls.def_property_readonly(
        "rowFactor", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.rowFactor; });
    tiling_data_cls.def_property_readonly(
        "tailRowFactorOfFormerBlock", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.tailRowFactorOfFormerBlock; });
    tiling_data_cls.def_property_readonly(
        "tailRowFactorOfTailBlock", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.tailRowFactorOfTailBlock; });
    tiling_data_cls.def_property_readonly(
        "dLoop", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.dLoop; });
    tiling_data_cls.def_property_readonly(
        "dFactor", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.dFactor; });
    tiling_data_cls.def_property_readonly(
        "tailDFactor", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.tailDFactor; });
    tiling_data_cls.def_property_readonly(
        "roundScale", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.roundScale; });
    tiling_data_cls.def_property_readonly(
        "outputOrigin", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.outputOrigin; });
    tiling_data_cls.def_property_readonly(
        "clampLimit", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return static_cast<double>(td.swiglu.clampLimit); });
    tiling_data_cls.def_property_readonly(
        "hasClampLimit", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.hasClampLimit; });
    tiling_data_cls.def_property_readonly(
        "g", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.g; });
    tiling_data_cls.def_property_readonly(
        "ubSize", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.ubSize; });
    tiling_data_cls.def_property_readonly(
        "gLoop", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.gLoop; });
    tiling_data_cls.def_property_readonly(
        "gFactor", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.gFactor; });
    tiling_data_cls.def_property_readonly(
        "tailGFactor", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.tailGFactor; });
    tiling_data_cls.def_property_readonly(
        "coreNum", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.coreNum; });
    tiling_data_cls.def_property_readonly(
        "expertTileCount", [](const ::mk::operators::GroupedMatmulSwigluOpArgs &td) { return (int64_t)td.swiglu.expertTileCount; });
    m.def("tiled_grouped_matmul_gateup_swiglu_w4a8_tiling",
          triton_dist::wrap_tiling_func(
              &::mk::operators::GroupedMatmulGateUpSwigluTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
    {
        py::class_<::mk::operators::GroupedMatmulSwigluNTilesOpArgs> snt_cls(
            m, "GroupedMatmulSwigluNTilesOpArgs");
        snt_cls.def(py::init<>());
        snt_cls.def_property_readonly("M", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.matmul.M; });
        snt_cls.def_property_readonly("N", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.matmul.N; });
        snt_cls.def_property_readonly("K", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.matmul.K; });
        snt_cls.def_property_readonly("numGroups", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.matmul.numGroups; });
        snt_cls.def_property_readonly("dispatchWorkers", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.matmul.dispatchWorkers; });
        snt_cls.def_property_readonly("blockN", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.matmul.blockN; });
        snt_cls.def_property_readonly("bs", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.bs; });
        snt_cls.def_property_readonly("d", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.d; });
        snt_cls.def_property_readonly("splitD", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.splitD; });
        snt_cls.def_property_readonly("scaleCol", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.scaleCol; });
        snt_cls.def_property_readonly("rowOfFormerBlock", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.rowOfFormerBlock; });
        snt_cls.def_property_readonly("rowOfTailBlock", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.rowOfTailBlock; });
        snt_cls.def_property_readonly("rowLoopOfFormerBlock", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.rowLoopOfFormerBlock; });
        snt_cls.def_property_readonly("rowLoopOfTailBlock", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.rowLoopOfTailBlock; });
        snt_cls.def_property_readonly("rowFactor", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.rowFactor; });
        snt_cls.def_property_readonly("tailRowFactorOfFormerBlock", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.tailRowFactorOfFormerBlock; });
        snt_cls.def_property_readonly("tailRowFactorOfTailBlock", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.tailRowFactorOfTailBlock; });
        snt_cls.def_property_readonly("dLoop", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.dLoop; });
        snt_cls.def_property_readonly("dFactor", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.dFactor; });
        snt_cls.def_property_readonly("tailDFactor", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.tailDFactor; });
        snt_cls.def_property_readonly("roundScale", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.roundScale; });
        snt_cls.def_property_readonly("outputOrigin", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.outputOrigin; });
        snt_cls.def_property_readonly("clampLimit", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return static_cast<double>(td.swiglu.clampLimit); });
        snt_cls.def_property_readonly("hasClampLimit", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.hasClampLimit; });
        snt_cls.def_property_readonly("g", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.g; });
        snt_cls.def_property_readonly("ubSize", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.ubSize; });
        snt_cls.def_property_readonly("gLoop", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.gLoop; });
        snt_cls.def_property_readonly("gFactor", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.gFactor; });
        snt_cls.def_property_readonly("tailGFactor", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.tailGFactor; });
        snt_cls.def_property_readonly("coreNum", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.coreNum; });
        snt_cls.def_property_readonly("expertTileCount", [](const ::mk::operators::GroupedMatmulSwigluNTilesOpArgs &td) { return (int64_t)td.swiglu.expertTileCount; });
    }
    m.def("tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles_tiling",
          triton_dist::wrap_tiling_func(
              &::mk::operators::GroupedMatmulGateUpSwigluNTilesTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== matmul_rope ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "matmul_rope/register/register_matmul_rope.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "matmul_rope/register/op_host/matmul_rope_tiling.h"
// Tiling entry redeclared directly (non-static in the register TU).
namespace mk::operators {

std::vector<mk::TileSize> MatmulRopeTilingFunc(
    const OpTilingContext &ctx,
    matmulRope::MatmulRopeTilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_matmul_rope(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::matmulRope::MatmulRopeTilingData,
                                 "MatmulRopeTilingData")
    td_field(tiling_data_cls, "bs", &::matmulRope::MatmulRopeTilingData::bs);
    td_field(tiling_data_cls, "numHead", &::matmulRope::MatmulRopeTilingData::numHead);
    td_field(tiling_data_cls, "matmulN", &::matmulRope::MatmulRopeTilingData::matmulN);
    td_field(tiling_data_cls, "matmulK", &::matmulRope::MatmulRopeTilingData::matmulK);
    td_field(tiling_data_cls, "ropeK", &::matmulRope::MatmulRopeTilingData::ropeK);
    td_field(tiling_data_cls, "tBs", &::matmulRope::MatmulRopeTilingData::tBs);
    td_field(tiling_data_cls, "tNumHead", &::matmulRope::MatmulRopeTilingData::tNumHead);
    td_field(tiling_data_cls, "tMatmulN", &::matmulRope::MatmulRopeTilingData::tMatmulN);
    m.def("matmul_rope_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::MatmulRopeTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== kv_quant_sparse_flash_attention ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "kv_quant_sparse_flash_attention/register/register_kv_quant_sparse_flash_attention.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "kv_quant_sparse_flash_attention/register/op_host/kv_quant_sparse_flash_attention_tiling_data.h"
// Tiling entry redeclared directly (non-static in the register TU).
namespace mk::operators {

std::vector<mk::TileSize> KvQuantSparseFlashAttentionTilingFunc(
    const OpTilingContext &ctx,
    Mega::KvQuantSparseFlashAttentionTilingDataMla &tiling);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_kv_quant_sparse_flash_attention(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(
        m, ::Mega::KvQuantSparseFlashAttentionTilingDataMla,
        "KvQuantSparseFlashAttentionTilingDataMla")
    tiling_data_cls.def_property_readonly(
        "batchSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.batchSize; });
    tiling_data_cls.def_property_readonly(
        "seqSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.seqSize; });
    tiling_data_cls.def_property_readonly(
        "qSeqSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.qSeqSize; });
    tiling_data_cls.def_property_readonly(
        "blockSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.blockSize; });
    tiling_data_cls.def_property_readonly(
        "maxBlockNumPerBatch", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.maxBlockNumPerBatch; });
    tiling_data_cls.def_property_readonly(
        "actualLenDimsQ", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.actualLenDimsQ; });
    tiling_data_cls.def_property_readonly(
        "actualLenDimsKV", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.actualLenDimsKV; });
    tiling_data_cls.def_property_readonly(
        "scaleValue", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return static_cast<double>(td.baseParams.scaleValue); });
    tiling_data_cls.def_property_readonly(
        "nNumOfQInOneGroup", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.nNumOfQInOneGroup; });
    tiling_data_cls.def_property_readonly(
        "outputLayout", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.outputLayout; });
    tiling_data_cls.def_property_readonly(
        "sparseMode", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.sparseMode; });
    tiling_data_cls.def_property_readonly(
        "sparseBlockSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.sparseBlockSize; });
    tiling_data_cls.def_property_readonly(
        "sparseBlockCount", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.sparseBlockCount; });
    tiling_data_cls.def_property_readonly(
        "dSizeVInput", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.dSizeVInput; });
    tiling_data_cls.def_property_readonly(
        "isActualLenDimsNull", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.isActualLenDimsNull; });
    tiling_data_cls.def_property_readonly(
        "isActualLenDimsKVNull", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.isActualLenDimsKVNull; });
    tiling_data_cls.def_property_readonly(
        "s2", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.splitKVParams.s2; });
    tiling_data_cls.def_property_readonly(
        "accumOutSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.splitKVParams.accumOutSize; });
    tiling_data_cls.def_property_readonly(
        "logSumExpSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.splitKVParams.logSumExpSize; });
    tiling_data_cls.def_property_readonly(
        "usedCoreNum", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.singleCoreParams.usedCoreNum; });
    tiling_data_cls.def_property_readonly(
        "mmResUbSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.singleCoreTensorSize.mmResUbSize; });
    tiling_data_cls.def_property_readonly(
        "bmm2ResUbSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.singleCoreTensorSize.bmm2ResUbSize; });
    tiling_data_cls.def_property_readonly(
        "mBaseSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.innerSplitParams.mBaseSize; });
    tiling_data_cls.def_property_readonly(
        "s2BaseSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.innerSplitParams.s2BaseSize; });
    td_field(tiling_data_cls, "queryDtype", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::queryDtype);
    td_field(tiling_data_cls, "keyDtype", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::keyDtype);
    td_field(tiling_data_cls, "outputDtype", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::outputDtype);
    td_field(tiling_data_cls, "queryLayout", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::queryLayout);
    td_field(tiling_data_cls, "keyLayout", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::keyLayout);
    td_field(tiling_data_cls, "originalHeadNum", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::originalHeadNum);
    td_field(tiling_data_cls, "headsPerTile", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::headsPerTile);
    td_field(tiling_data_cls, "headTilesPerBatch", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::headTilesPerBatch);
    td_field(tiling_data_cls, "totalTileNum", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::totalTileNum);
    td_field(tiling_data_cls, "mkBatchSize", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::mkBatchSize);
    td_field(tiling_data_cls, "mkDecodeOnly", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::mkDecodeOnly);
    td_field(tiling_data_cls, "originalQSeqSize", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::originalQSeqSize);
    td_field(tiling_data_cls, "reserved1", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::reserved1);
    m.def("kv_quant_sparse_flash_attention_tiling",
          triton_dist::wrap_tiling_func(
              &::mk::operators::KvQuantSparseFlashAttentionTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== quant_lightning_indexer ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "quant_lightning_indexer/register/register_quant_lightning_indexer.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "quant_lightning_indexer/register/op_host/quant_lightning_indexer_tiling_data.h"
// Tiling entry redeclared directly (non-static in the register TU).
// The two embedded uint32[4096] seq-length arrays are NOT bound: the
// device prefers the ios seq-length tensors and the arrays stay zero.
namespace mk::operators {

std::vector<mk::TileSize> QuantLightningIndexerTilingFunc(
    const OpTilingContext &ctx,
    Mega::QuantLightningIndexerTilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_quant_lightning_indexer(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(
        m, ::Mega::QuantLightningIndexerTilingData,
        "QuantLightningIndexerTilingData")
    td_field(tiling_data_cls, "bSize", &::Mega::QuantLightningIndexerTilingData::bSize);
    td_field(tiling_data_cls, "tSize", &::Mega::QuantLightningIndexerTilingData::tSize);
    td_field(tiling_data_cls, "n2Size", &::Mega::QuantLightningIndexerTilingData::n2Size);
    td_field(tiling_data_cls, "gSize", &::Mega::QuantLightningIndexerTilingData::gSize);
    td_field(tiling_data_cls, "s1Size", &::Mega::QuantLightningIndexerTilingData::s1Size);
    td_field(tiling_data_cls, "s2Size", &::Mega::QuantLightningIndexerTilingData::s2Size);
    td_field(tiling_data_cls, "sparseCount", &::Mega::QuantLightningIndexerTilingData::sparseCount);
    td_field(tiling_data_cls, "keyStride0", &::Mega::QuantLightningIndexerTilingData::keyStride0);
    td_field(tiling_data_cls, "keyDequantScaleStride0", &::Mega::QuantLightningIndexerTilingData::keyDequantScaleStride0);
    td_field(tiling_data_cls, "usedCoreNum", &::Mega::QuantLightningIndexerTilingData::usedCoreNum);
    td_field(tiling_data_cls, "blockSize", &::Mega::QuantLightningIndexerTilingData::blockSize);
    td_field(tiling_data_cls, "maxBlockNumPerBatch", &::Mega::QuantLightningIndexerTilingData::maxBlockNumPerBatch);
    td_field(tiling_data_cls, "sparseMode", &::Mega::QuantLightningIndexerTilingData::sparseMode);
    td_field(tiling_data_cls, "queryLayout", &::Mega::QuantLightningIndexerTilingData::queryLayout);
    td_field(tiling_data_cls, "keyLayout", &::Mega::QuantLightningIndexerTilingData::keyLayout);
    td_field(tiling_data_cls, "mkTileMode", &::Mega::QuantLightningIndexerTilingData::mkTileMode);
    td_field(tiling_data_cls, "s1BaseSize", &::Mega::QuantLightningIndexerTilingData::s1BaseSize);
    td_field(tiling_data_cls, "s2BaseSize", &::Mega::QuantLightningIndexerTilingData::s2BaseSize);
    td_field(tiling_data_cls, "mBaseSize", &::Mega::QuantLightningIndexerTilingData::mBaseSize);
    td_field(tiling_data_cls, "totalTileNum", &::Mega::QuantLightningIndexerTilingData::totalTileNum);
    td_field(tiling_data_cls, "actualSeqQNum", &::Mega::QuantLightningIndexerTilingData::actualSeqQNum);
    td_field(tiling_data_cls, "actualSeqKNum", &::Mega::QuantLightningIndexerTilingData::actualSeqKNum);
    td_field(tiling_data_cls, "actualSeqQIsPrefix", &::Mega::QuantLightningIndexerTilingData::actualSeqQIsPrefix);
    td_field(tiling_data_cls, "actualSeqKIsPrefix", &::Mega::QuantLightningIndexerTilingData::actualSeqKIsPrefix);
    td_field(tiling_data_cls, "queryDtype", &::Mega::QuantLightningIndexerTilingData::queryDtype);
    td_field(tiling_data_cls, "keyDtype", &::Mega::QuantLightningIndexerTilingData::keyDtype);
    td_field(tiling_data_cls, "weightsDtype", &::Mega::QuantLightningIndexerTilingData::weightsDtype);
    td_field(tiling_data_cls, "queryScaleDtype", &::Mega::QuantLightningIndexerTilingData::queryScaleDtype);
    td_field(tiling_data_cls, "keyScaleDtype", &::Mega::QuantLightningIndexerTilingData::keyScaleDtype);
    td_field(tiling_data_cls, "outputDtype", &::Mega::QuantLightningIndexerTilingData::outputDtype);
    m.def("quant_lightning_indexer_tiling",
          triton_dist::wrap_tiling_func(
              &::mk::operators::QuantLightningIndexerTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== all_gather =========================================================
// ios: [x, allgather_ranks, y, shmem_buf]; the kernel reads slots 0/2/3 only,
// slot 1 is a schema shape-carrier. One tile per rank: tile i gathers
// rank i's chunk and scatters it into the token-major y column slice.
// len counts BYTES of one rank's data.
#include "all_gather/register/register_all_gather.h"

namespace mk::operators {
std::vector<mk::TileSize> AllGatherTilingFunc(
    const OpTilingContext &ctx,
    AllGatherOpArgs &opArgs);

}  // namespace mk::operators

namespace {

std::vector<mk::TileSize> AllGatherTilingFuncFlat(
    const mk::OpTilingContext &ctx, AllGatherTilingData &td) {
    mk::operators::AllGatherOpArgs args{};
    args.tilingData = td;
    std::vector<mk::TileSize> tiles =
        mk::operators::AllGatherTilingFunc(ctx, args);
    td = args.tilingData;
    return tiles;
}

}  // namespace

void td_register_all_gather(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, AllGatherTilingData, "AllGatherTilingData")
    td_field(tiling_data_cls, "len", &AllGatherTilingData::len);
    td_field(tiling_data_cls, "rank", &AllGatherTilingData::rank);
    td_field(tiling_data_cls, "rankSize", &AllGatherTilingData::rankSize);
    td_field(tiling_data_cls, "numTokens", &AllGatherTilingData::numTokens);
    m.def("all_gather_tiling",
          triton_dist::wrap_tiling_func(&AllGatherTilingFuncFlat),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== all_reduce =========================================================
// ios: [x, y, stage_shmem, sync_shmem]; tile i reduces chunk i of the
// row-split. len counts ELEMENTS (bf16-only kernel).
#include "all_reduce/register/register_all_reduce.h"

namespace mk::operators {

std::vector<mk::TileSize> AllReduceTilingFunc(
    const OpTilingContext &ctx,
    AllReduceOpArgs &opArgs);

}  // namespace mk::operators

namespace {

std::vector<mk::TileSize> AllReduceTilingFuncFlat(
    const mk::OpTilingContext &ctx, AllReduceTilingData &td) {
    mk::operators::AllReduceOpArgs args{};
    args.tilingData = td;
    std::vector<mk::TileSize> tiles =
        mk::operators::AllReduceTilingFunc(ctx, args);
    td = args.tilingData;
    return tiles;
}

}  // namespace

void td_register_all_reduce(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, AllReduceTilingData, "AllReduceTilingData")
    td_field(tiling_data_cls, "len", &AllReduceTilingData::len);
    td_field(tiling_data_cls, "rowSize", &AllReduceTilingData::rowSize);
    td_field(tiling_data_cls, "rank", &AllReduceTilingData::rank);
    td_field(tiling_data_cls, "rankSize", &AllReduceTilingData::rankSize);
    m.def("all_reduce_tiling",
          triton_dist::wrap_tiling_func(&AllReduceTilingFuncFlat),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== equal ============================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "equal/register/register_equal.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "equal/register/op_host/equal_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> EqualTilingFunc(
    const OpTilingContext &ctx,
    EqualTilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_equal(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::EqualTilingData, "EqualTilingData")
    td_field(tiling_data_cls, "scalarValue", &mk::operators::EqualTilingData::scalarValue);
    td_field(tiling_data_cls, "numElement", &mk::operators::EqualTilingData::numElement);
    td_field(tiling_data_cls, "blockSize", &mk::operators::EqualTilingData::blockSize);
    td_field(tiling_data_cls, "numCore", &mk::operators::EqualTilingData::numCore);
    m.def("equal_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::EqualTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== zeros_like =======================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "zeros_like/register/register_zeros_like.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "zeros_like/register/op_host/zeros_like_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> ZerosLikeTilingFunc(
    const OpTilingContext &ctx,
    ZerosLikeTilingData &tilingData);

}  // namespace mk::operators

void td_register_zeros_like(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::ZerosLikeTilingData, "ZerosLikeTilingData")
    td_field(tiling_data_cls, "numElement", &mk::operators::ZerosLikeTilingData::numElement);
    td_field(tiling_data_cls, "rows", &mk::operators::ZerosLikeTilingData::rows);
    td_field(tiling_data_cls, "inner", &mk::operators::ZerosLikeTilingData::inner);
    td_field(tiling_data_cls, "blockRows", &mk::operators::ZerosLikeTilingData::blockRows);
    td_field(tiling_data_cls, "numCore", &mk::operators::ZerosLikeTilingData::numCore);
    m.def("zeros_like_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::ZerosLikeTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== select_v2 ========================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "select_v2/register/register_select_v2.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "select_v2/register/op_host/select_v2_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> SelectV2TilingFunc(
    const OpTilingContext &ctx,
    SelectV2TilingData &tilingData);

}  // namespace mk::operators

void td_register_select_v2(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::SelectV2TilingData, "SelectV2TilingData")
    td_field(tiling_data_cls, "m", &mk::operators::SelectV2TilingData::m);
    td_field(tiling_data_cls, "inner", &mk::operators::SelectV2TilingData::inner);
    td_field(tiling_data_cls, "rowBlock", &mk::operators::SelectV2TilingData::rowBlock);
    td_field(tiling_data_cls, "numCore", &mk::operators::SelectV2TilingData::numCore);
    td_field(tiling_data_cls, "maxChunk", &mk::operators::SelectV2TilingData::maxChunk);
    td_field(tiling_data_cls, "dtypeKey", &mk::operators::SelectV2TilingData::dtypeKey);
    td_field(tiling_data_cls, "elementSize", &mk::operators::SelectV2TilingData::elementSize);
    m.def("select_v2_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::SelectV2TilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== concat_D (2-D schema; the bundle also registers concat_D_3d) =====
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "concat_D/register/register_concat_D.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "concat_D/register/op_host/concat_D_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention. ConcatOpTilingData is at
// global scope in the vendor header.
namespace mk::operators {

std::vector<mk::TileSize> Concat2dTilingFunc(
    const OpTilingContext &ctx,
    ::ConcatOpTilingData &tilingData);

}  // namespace mk::operators

void td_register_concat_d_2d(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::ConcatOpTilingData, "ConcatOpTilingData")
    td_field(tiling_data_cls, "totalRows", &::ConcatOpTilingData::totalRows);
    td_field(tiling_data_cls, "x1Col", &::ConcatOpTilingData::x1Col);
    td_field(tiling_data_cls, "x2Col", &::ConcatOpTilingData::x2Col);
    td_field(tiling_data_cls, "yCol", &::ConcatOpTilingData::yCol);
    td_field(tiling_data_cls, "blockRows", &::ConcatOpTilingData::blockRows);
    m.def("concat_d_2d_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::Concat2dTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== index / index_3d (one bundle, two schemas, one kernel) ===========
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "index/register/register_index.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "index/register/op_host/index_tiling.h"

// Tiling entries redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> IndexTilingFunc(
    const OpTilingContext &ctx,
    IndexTilingData &tilingData);

std::vector<mk::TileSize> Index3dTilingFunc(
    const OpTilingContext &ctx,
    IndexTilingData &tilingData);

}  // namespace mk::operators

void td_register_index(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::IndexTilingData, "IndexTilingData")
    td_field(tiling_data_cls, "xSize", &mk::operators::IndexTilingData::xSize);
    td_field(tiling_data_cls, "dimSize", &mk::operators::IndexTilingData::dimSize);
    td_field(tiling_data_cls, "inner", &mk::operators::IndexTilingData::inner);
    td_field(tiling_data_cls, "mSize", &mk::operators::IndexTilingData::mSize);
    td_field(tiling_data_cls, "numCore", &mk::operators::IndexTilingData::numCore);
    td_field(tiling_data_cls, "perCoreElements", &mk::operators::IndexTilingData::perCoreElements);
    td_field(tiling_data_cls, "lastCoreElements", &mk::operators::IndexTilingData::lastCoreElements);
    td_field(tiling_data_cls, "maxChunk", &mk::operators::IndexTilingData::maxChunk);
    td_field(tiling_data_cls, "indicesDtypeSize", &mk::operators::IndexTilingData::indicesDtypeSize);
    td_field(tiling_data_cls, "inputDtypeKey", &mk::operators::IndexTilingData::inputDtypeKey);
    td_field(tiling_data_cls, "supportNegative", &mk::operators::IndexTilingData::supportNegative);
    m.def("index_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::IndexTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
    m.def("index_3d_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::Index3dTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== arg_max_v2 =======================================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "arg_max_v2/register/register_arg_max_v2.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "arg_max_v2/register/op_host/arg_max_v2_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention. ArgMaxV2OpArgs is a
// pack(1) struct at global scope; the func lives in mk::operators.
namespace mk::operators {

std::vector<mk::TileSize> ArgMaxV2TilingFunc(
    const OpTilingContext &ctx,
    ::ArgMaxV2OpArgs &tilingData);

}  // namespace mk::operators

void td_register_arg_max_v2(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::ArgMaxV2OpArgs, "ArgMaxV2OpArgs")
    td_field(tiling_data_cls, "aSize", &::ArgMaxV2OpArgs::aSize);
    td_field(tiling_data_cls, "cutASize", &::ArgMaxV2OpArgs::cutASize);
    td_field(tiling_data_cls, "rSize", &::ArgMaxV2OpArgs::rSize);
    td_field(tiling_data_cls, "cutRSize", &::ArgMaxV2OpArgs::cutRSize);
    td_field(tiling_data_cls, "nextASize", &::ArgMaxV2OpArgs::nextASize);
    td_field(tiling_data_cls, "cutNextASize", &::ArgMaxV2OpArgs::cutNextASize);
    td_field(tiling_data_cls, "realCoreNum", &::ArgMaxV2OpArgs::realCoreNum);
    td_field(tiling_data_cls, "blkFactor", &::ArgMaxV2OpArgs::blkFactor);
    td_field(tiling_data_cls, "blkTailFactor", &::ArgMaxV2OpArgs::blkTailFactor);
    td_field(tiling_data_cls, "tilingMode", &::ArgMaxV2OpArgs::tilingMode);
    td_field(tiling_data_cls, "aRaMode", &::ArgMaxV2OpArgs::aRaMode);
    td_field(tiling_data_cls, "workspaceSize", &::ArgMaxV2OpArgs::workspaceSize);
    td_field(tiling_data_cls, "batch", &::ArgMaxV2OpArgs::batch);
    td_field(tiling_data_cls, "vocabSize", &::ArgMaxV2OpArgs::vocabSize);
    td_field(tiling_data_cls, "dim", &::ArgMaxV2OpArgs::dim);
    td_field(tiling_data_cls, "keepdim", &::ArgMaxV2OpArgs::keepdim);
    td_field(tiling_data_cls, "strideBatch", &::ArgMaxV2OpArgs::strideBatch);
    td_field(tiling_data_cls, "inputDtype", &::ArgMaxV2OpArgs::inputDtype);
    td_field(tiling_data_cls, "outputDtype", &::ArgMaxV2OpArgs::outputDtype);
    td_field(tiling_data_cls, "elementSize", &::ArgMaxV2OpArgs::elementSize);
    m.def("arg_max_v2_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::ArgMaxV2TilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}

// ==== scatter_update_scalar ============================================
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "scatter_update_scalar/register/register_scatter_update_scalar.h"
// Cross-bundle macro hygiene: earlier sections may have defined these
// object-like macros; later enum-based headers reuse the names.
#undef TENSOR_DTYPE_FLOAT16
#undef TENSOR_DTYPE_FLOAT
#undef TENSOR_DTYPE_BF16
#undef TENSOR_DTYPE_FP16
#undef UB_FACTOR_B16
#undef UB_FACTOR_B32
#undef GAMMA_INDEX
#undef WRONG_STATUS
#undef OK_STATUS
#undef MAX_CORE_NUMBER
#undef UB_RESERVED_BUFF
#undef RMS_UB_SIZE
#include "scatter_update_scalar/register/op_host/scatter_update_scalar_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> ScatterUpdateScalarTilingFunc(
    const OpTilingContext &ctx,
    ScatterUpdateScalarTilingData &t);

}  // namespace mk::operators

void td_register_scatter_update_scalar(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::ScatterUpdateScalarTilingData, "ScatterUpdateScalarTilingData")
    td_field(tiling_data_cls, "totalRows", &mk::operators::ScatterUpdateScalarTilingData::totalRows);
    td_field(tiling_data_cls, "rowSize", &mk::operators::ScatterUpdateScalarTilingData::rowSize);
    td_field(tiling_data_cls, "dtypeSize", &mk::operators::ScatterUpdateScalarTilingData::dtypeSize);
    td_field(tiling_data_cls, "dtypeKey", &mk::operators::ScatterUpdateScalarTilingData::dtypeKey);
    td_field(tiling_data_cls, "isFp8", &mk::operators::ScatterUpdateScalarTilingData::isFp8);
    td_field(tiling_data_cls, "numCores", &mk::operators::ScatterUpdateScalarTilingData::numCores);
    td_field(tiling_data_cls, "index", &mk::operators::ScatterUpdateScalarTilingData::index);
    m.def("scatter_update_scalar_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::ScatterUpdateScalarTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
