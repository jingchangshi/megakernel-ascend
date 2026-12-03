// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "indexer_rope/register/register_indexer_rope.h"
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
