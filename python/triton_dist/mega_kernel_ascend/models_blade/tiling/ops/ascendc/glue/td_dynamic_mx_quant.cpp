// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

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
