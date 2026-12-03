// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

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
