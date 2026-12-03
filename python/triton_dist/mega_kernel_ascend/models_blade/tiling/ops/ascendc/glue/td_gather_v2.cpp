// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "gather_v2/register/register_gather_v2.h"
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
