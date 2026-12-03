// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "index/register/register_index.h"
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
