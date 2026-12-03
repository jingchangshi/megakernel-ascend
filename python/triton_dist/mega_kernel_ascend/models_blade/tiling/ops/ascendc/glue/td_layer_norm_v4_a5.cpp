// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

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
