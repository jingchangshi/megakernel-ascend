// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

// Bundle headers: same-name files exist across bundles (e.g.
// rms_norm_tiling_data.h in add_rms_norm and rms_norm), so never rely on
// the -I order -- spell the repo-root relative path instead.
#include "abs/register/register_abs.h"
#include "abs/register/op_host/abs_tiling.h"

// The tiling entry, declared directly: register_abs.h (MK_DECLARE_OP-only
// per the blade convention) declares neither schema nor tiling function.
namespace mk::operators {

std::vector<mk::TileSize> AbsTilingFunc(const OpTilingContext &ctx,
                                        AbsTilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_abs(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::mk::operators::AbsTilingData,
                                 "AbsTilingData")
    td_field(tiling_data_cls, "totalRows", &::mk::operators::AbsTilingData::totalRows);
    td_field(tiling_data_cls, "rowSize", &::mk::operators::AbsTilingData::rowSize);
    td_field(tiling_data_cls, "blockRows", &::mk::operators::AbsTilingData::blockRows);
    td_field(tiling_data_cls, "dtypeSize", &::mk::operators::AbsTilingData::dtypeSize);
    td_field(tiling_data_cls, "dtypeKey", &::mk::operators::AbsTilingData::dtypeKey);
    m.def("abs_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::AbsTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
