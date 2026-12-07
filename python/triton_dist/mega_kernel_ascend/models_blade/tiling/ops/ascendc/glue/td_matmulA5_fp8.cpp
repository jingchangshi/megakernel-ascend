// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"
#include "td_matmul_budget.h"

#define __dso_handle vendor_dso_handle_fp8
#define MatmulOpArgs MatmulOpArgsFp8
#define TritonOperator TritonOperatorFp8
#include "matmulA5_fp8/register/register_matmulA5_fp8.cpp"
#undef TritonOperator
#undef MatmulOpArgs
#undef __dso_handle

using triton_dist::td_field;

static std::vector<triton_dist::TileSize> td_matmulA5_fp8_tiling_with_budget(
    const triton_dist::OpTilingContext &ctx,
    ::mk::operators::MatmulOpArgsFp8 &tilingData) {
    auto limit = ::mk::operators::detail::td_read_max_tiles_attr(ctx);
    if (limit.has_value()) {
        triton_dist::OpTilingContext adapted = ctx;
        if (adapted.attrs.items.find("tile_count") == adapted.attrs.items.end() && *limit > 0) {
            adapted.attrs.items["tile_count"] = static_cast<int64_t>(*limit);
        }
        return ::mk::operators::MatmulTilingFunc(adapted, tilingData);
    }
    return ::mk::operators::MatmulTilingFunc(ctx, tilingData);
}

void td_register_matmulA5_fp8(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::mk::operators::MatmulOpArgsFp8,
                                 "MatmulOpArgsFp8")
    td_field(tiling_data_cls, "M", &::mk::operators::MatmulOpArgsFp8::M);
    td_field(tiling_data_cls, "N", &::mk::operators::MatmulOpArgsFp8::N);
    td_field(tiling_data_cls, "K", &::mk::operators::MatmulOpArgsFp8::K);
    td_field(tiling_data_cls, "batchCount", &::mk::operators::MatmulOpArgsFp8::batchCount);
    td_field(tiling_data_cls, "TM", &::mk::operators::MatmulOpArgsFp8::TM);
    td_field(tiling_data_cls, "TN", &::mk::operators::MatmulOpArgsFp8::TN);
    m.def("matmulA5_fp8_tiling",
          triton_dist::wrap_tiling_func(&td_matmulA5_fp8_tiling_with_budget),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
