// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "arg_max_v2/register/register_arg_max_v2.h"
#include "arg_max_v2/register/op_host/arg_max_v2_tiling.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention. ArgMaxV2OpArgs is a
// pack(1) struct at global scope; the func lives in mk::operators.
namespace mk::operators {

std::vector<mk::TileSize> ArgMaxV2TilingFunc(
    const OpTilingContext &ctx,
    ::ArgMaxV2OpArgs &tilingData);

}  // namespace mk::operators

void td_register_arg_max_v2(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::ArgMaxV2OpArgs, "ArgMaxV2OpArgs")
    td_field(tiling_data_cls, "aSize", &::ArgMaxV2OpArgs::aSize);
    td_field(tiling_data_cls, "cutASize", &::ArgMaxV2OpArgs::cutASize);
    td_field(tiling_data_cls, "rSize", &::ArgMaxV2OpArgs::rSize);
    td_field(tiling_data_cls, "cutRSize", &::ArgMaxV2OpArgs::cutRSize);
    td_field(tiling_data_cls, "nextASize", &::ArgMaxV2OpArgs::nextASize);
    td_field(tiling_data_cls, "cutNextASize", &::ArgMaxV2OpArgs::cutNextASize);
    td_field(tiling_data_cls, "realCoreNum", &::ArgMaxV2OpArgs::realCoreNum);
    td_field(tiling_data_cls, "blkFactor", &::ArgMaxV2OpArgs::blkFactor);
    td_field(tiling_data_cls, "blkTailFactor", &::ArgMaxV2OpArgs::blkTailFactor);
    td_field(tiling_data_cls, "tilingMode", &::ArgMaxV2OpArgs::tilingMode);
    td_field(tiling_data_cls, "aRaMode", &::ArgMaxV2OpArgs::aRaMode);
    td_field(tiling_data_cls, "workspaceSize", &::ArgMaxV2OpArgs::workspaceSize);
    td_field(tiling_data_cls, "batch", &::ArgMaxV2OpArgs::batch);
    td_field(tiling_data_cls, "vocabSize", &::ArgMaxV2OpArgs::vocabSize);
    td_field(tiling_data_cls, "dim", &::ArgMaxV2OpArgs::dim);
    td_field(tiling_data_cls, "keepdim", &::ArgMaxV2OpArgs::keepdim);
    td_field(tiling_data_cls, "strideBatch", &::ArgMaxV2OpArgs::strideBatch);
    td_field(tiling_data_cls, "inputDtype", &::ArgMaxV2OpArgs::inputDtype);
    td_field(tiling_data_cls, "outputDtype", &::ArgMaxV2OpArgs::outputDtype);
    td_field(tiling_data_cls, "elementSize", &::ArgMaxV2OpArgs::elementSize);
    m.def("arg_max_v2_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::ArgMaxV2TilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
