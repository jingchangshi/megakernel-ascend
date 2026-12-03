// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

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
