// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "matmul_rope/register/register_matmul_rope.h"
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
