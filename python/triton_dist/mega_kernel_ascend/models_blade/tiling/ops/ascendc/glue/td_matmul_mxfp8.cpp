// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

// The embedded register source defines a weak extern "C"
// __dso_handle, which conflicts with pybind11 headers already
// included in this TU: rename the vestigial definition away.
#define __dso_handle vendor_dso_handle_mxfp8
#include "matmul_mxfp8/register/register_matmul_mxfp8.cpp"
#undef __dso_handle
// Embedded register TU: its tiling funcs are static (internal
// linkage), so the glue compiles the source itself and takes their
// addresses in this TU (the ext manifest skips the separate copy).
using triton_dist::td_field;

void td_register_matmul_mxfp8(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::mk::operators::MatmulQuantOpArgs,
                                 "MatmulQuantOpArgs")
    td_field(tiling_data_cls, "M", &::mk::operators::MatmulQuantOpArgs::M);
    td_field(tiling_data_cls, "N", &::mk::operators::MatmulQuantOpArgs::N);
    td_field(tiling_data_cls, "K", &::mk::operators::MatmulQuantOpArgs::K);
    td_field(tiling_data_cls, "TM", &::mk::operators::MatmulQuantOpArgs::TM);
    td_field(tiling_data_cls, "TN", &::mk::operators::MatmulQuantOpArgs::TN);
    td_field(tiling_data_cls, "baseN", &::mk::operators::MatmulQuantOpArgs::baseN);
    m.def("matmul_mxfp8_tiling",
          triton_dist::wrap_tiling_func<mk::operators::MatmulQuantOpArgs>(
              &::mk::operators::MatmulTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
