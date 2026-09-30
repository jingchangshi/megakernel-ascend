////////////////////////////////////////////////////////////////////////////////
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining
// a copy of this software and associated documentation files
// (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge,
// publish, distribute, sublicense, and/or sell copies of the Software,
// and to permit persons to whom the Software is furnished to do so,
// subject to the following conditions:
//
// The above copyright notice and this permission notice shall be
// included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
// EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
// IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
// CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
// TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
// SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
////////////////////////////////////////////////////////////////////////////////

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "binding_helpers.h"
// The mk:: shim, included directly -- do not rely on the bundle header to
// pull it in transitively.
#include "blade.h"
#include "register_add.h"
// The tiling ABI struct, included directly
#include "op_host/add_tiling.h"

// The tiling entry, declared directly: the real bundle's register_add.h
// (MK_DECLARE_OP-only per the blade convention) declares neither schema
// nor tiling function -- both live in register_add.cpp. A matching
// redeclaration from a fuller header is legal C++.
namespace mk::operators {

std::vector<mk::TileSize> AddTilingFunc(const mk::OpTilingContext &ctx,
                                        AddOpTilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_add(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, ::AddOpTilingData, "AddOpTilingData")
    td_field(tiling_data_cls, "numRow", &::AddOpTilingData::numRow);
    td_field(tiling_data_cls, "numCol", &::AddOpTilingData::numCol);
    td_field(tiling_data_cls, "blockRows", &::AddOpTilingData::blockRows);
    td_field(tiling_data_cls, "x2Broadcast", &::AddOpTilingData::x2Broadcast);
    td_field(tiling_data_cls, "dtypeKey", &::AddOpTilingData::dtypeKey);
    m.def("add_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::AddTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
