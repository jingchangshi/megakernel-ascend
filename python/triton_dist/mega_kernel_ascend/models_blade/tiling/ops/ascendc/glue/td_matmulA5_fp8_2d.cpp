// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

// The embedded register source defines a weak extern "C"
// __dso_handle, which conflicts with pybind11 headers already
// included in this TU: rename the vestigial definition away.
#define __dso_handle vendor_dso_handle_fp8_2d
#define MatmulOpArgs MatmulOpArgsFp8_2d
#define TritonOperator TritonOperatorFp8_2d
#define clampToSupportedTN clampToSupportedTN_matmulA5_fp8_2d
#include "matmulA5_fp8_2d/register/register_matmulA5_fp8_2d.cpp"
#undef clampToSupportedTN
#undef MatmulOpArgs
#undef TritonOperator
#undef __dso_handle
// Embedded register TU (static tiling funcs). mk::operators::
// MatmulOpArgs has the same layout as matmulA5's and is bound ONCE in
// _glue_matmulA5.cpp; this TU only adds the tiling entry.
using triton_dist::td_field;

void td_register_matmulA5_fp8_transB(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::mk::operators::MatmulOpArgsFp8_2d,
                                 "MatmulOpArgsFp8_2d")
    td_field(tiling_data_cls, "M", &::mk::operators::MatmulOpArgsFp8_2d::M);
    td_field(tiling_data_cls, "N", &::mk::operators::MatmulOpArgsFp8_2d::N);
    td_field(tiling_data_cls, "K", &::mk::operators::MatmulOpArgsFp8_2d::K);
    td_field(tiling_data_cls, "TM", &::mk::operators::MatmulOpArgsFp8_2d::TM);
    td_field(tiling_data_cls, "TN", &::mk::operators::MatmulOpArgsFp8_2d::TN);
    m.def("matmulA5_fp8_transB_tiling",
          triton_dist::wrap_tiling_func(
              &::mk::operators::MatmulFP8TransBTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
