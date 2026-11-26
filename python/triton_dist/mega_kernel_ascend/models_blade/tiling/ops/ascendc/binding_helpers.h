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

#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "OpTiling.h"

namespace py = pybind11;

namespace triton_dist {

// Common tiling binding layer (op-agnostic). The ext is ONE module for all
// ops (see CMakeLists.txt): the framework types are bound exactly once by
// the master TU (_glue_main.cpp). Adding a new op means writing:
//   1. XxxTilingFunc(ctx, XxxOpTilingData&)  -- the tiling logic itself
//   2. Xxx_tiling.h                          -- the op's ABI struct + decl
//   3. _glue_<op>.cpp: td_register_<op>(py::module_&) with
//      TRITON_DIST_BIND_TILING_DATA, per-field def_readonly, and one def
//      via wrap_tiling_func (types are NOT re-bound here).

// Pack any POD tiling ABI struct into a little-endian byte string: the
// tiling_data wire format. Field order == struct declaration order; the
// kernel side unpacks in the same order.
template <typename TD>
py::bytes pack_tiling_data(const TD &td) {
    static_assert(std::is_trivially_copyable_v<TD>,
                  "tiling ABI struct must be trivially copyable");
    return py::bytes(
        std::string(reinterpret_cast<const char *>(&td), sizeof(TD)));
}

// std::vector<TileSize> -> Python list; each variant alternative becomes
// its own dict shape.
inline py::list tiles_to_list(const std::vector<TileSize> &tiles) {
    py::list out;
    for (const auto &tile : tiles) {
        py::dict entry;
        entry["outputName"] = tile.outputName;
        if (std::holds_alternative<std::vector<int64_t>>(tile.sizes)) {
            entry["sizes"] = std::get<std::vector<int64_t>>(tile.sizes);
        } else if (std::holds_alternative<std::vector<std::vector<int64_t>>>(
                       tile.sizes)) {
            entry["sizes"] =
                std::get<std::vector<std::vector<int64_t>>>(tile.sizes);
        } else {
            const auto &rep = std::get<RepeatedTile>(tile.sizes);
            entry["tileSizes"] = rep.tileSizes;
            entry["repeat"] = rep.repeat;
        }
        out.append(entry);
    }
    return out;
}

// Raw tiling functions all share the signature
//   std::vector<TileSize> XxxTilingFunc(const OpTilingContext &, XxxOpTilingData &)
// Wrap one into a Python callable taking (ctx, tiling_data=) and returning
// (td, tiles). tiling_data accepts a previous td object or its pack() bytes
// to preserve earlier fields.
template <typename TilingData>
auto wrap_tiling_func(std::vector<TileSize> (*func)(const OpTilingContext &,
                                                    TilingData &)) {
    return [func](const OpTilingContext &ctx, py::object tiling_obj) {
        TilingData td{};
        if (!tiling_obj.is_none()) {
            if (py::isinstance<TilingData>(tiling_obj)) {
                td = tiling_obj.cast<TilingData>();
            } else {
                std::string buf = tiling_obj.cast<py::bytes>();
                if (!buf.empty()) {
                    if (buf.size() != sizeof(TilingData)) {
                        throw std::runtime_error(
                            "tiling_data size mismatch: expected " +
                            std::to_string(sizeof(TilingData)) + " bytes, got " +
                            std::to_string(buf.size()));
                    }
                    std::memcpy(&td, buf.data(), sizeof(TilingData));
                }
            }
        }
        std::vector<TileSize> tiles = func(ctx, td);
        return py::make_tuple(td, tiles_to_list(tiles));
    };
}

// Bind an op's POD tiling ABI struct with pack() (wire bytes) and sizeof;
// add named fields right after the macro with td_field() per member.
// Field accessors must mirror the struct declaration order in <op>_tiling.h
// -- that layout is the launch-side ABI.
template <typename Cls, typename Member>
pybind11::class_<Cls> &td_field(pybind11::class_<Cls> &cls,
                                const char *name, Member member) {
    return cls.def_property_readonly(
        name, [member](const Cls &td) { return static_cast<int64_t>(td.*member); });
}

#define TRITON_DIST_BIND_TILING_DATA(m, cls, pyname)                         \
    auto tiling_data_cls = py::class_<cls>(m, pyname)                        \
        .def(py::init<>())                                                   \
        .def("pack", [](const cls &td) {                                     \
            return triton_dist::pack_tiling_data(td);                        \
        })                                                                   \
        .def_property_readonly(                                              \
            "sizeof", [](const cls &) { return sizeof(cls); });

// The module registers the framework types exactly once (master
// TU): the std::variant caster resolves TileSize::sizes alternatives at
// registration time, and RepeatedTile is the only one without a built-in
// caster, so it must come before TileSize. Binding TensorDesc lets Python
// fill the vector<TensorDesc> members of OpTilingContext directly.
#define TRITON_DIST_BIND_TILING_TYPES(m)                              \
    py::class_<triton_dist::TensorDesc>(m, "TensorDesc")              \
        .def(py::init<>())                                            \
        .def_readwrite("shape", &triton_dist::TensorDesc::shape)      \
        .def_readwrite("stride", &triton_dist::TensorDesc::stride)    \
        .def("set_layout", [](triton_dist::TensorDesc &d, int layout) { \
            d.layout = static_cast<triton_dist::LayoutTag>(layout);  \
        })                                                          \
        .def("set_dtype", [](triton_dist::TensorDesc &d, int dtype) { \
            d.dtype = static_cast<triton_dist::DType>(dtype);         \
        })                                                            \
        .def("get_dtype", [](const triton_dist::TensorDesc &d) {      \
            return static_cast<int>(d.dtype);                         \
        });                                                           \
    py::class_<triton_dist::OpTilingContext>(m, "OpTilingContext")    \
        .def(py::init<>())                                            \
        .def_readwrite("type", &triton_dist::OpTilingContext::type)   \
        .def_readwrite("inputs", &triton_dist::OpTilingContext::inputs) \
        .def_readwrite("outputs", &triton_dist::OpTilingContext::outputs) \
        /* attrs: OpAttributes is a custom struct pybind cannot cast  */ \
        /* from a dict, so expose per-key setters instead. The variant */ \
        /* getter is exact-typed: ints must land in the int64_t slot.  */ \
        .def("set_attr",                                              \
            [](triton_dist::OpTilingContext &c,                       \
               const std::string &key, double value) {                \
                c.attrs.items[key] = value;                           \
            })                                                        \
        .def("set_attr_i64",                                          \
            [](triton_dist::OpTilingContext &c,                       \
               const std::string &key, int64_t value) {               \
                c.attrs.items[key] = value;                           \
            })                                                        \
        .def("set_attr_str",                                          \
            [](triton_dist::OpTilingContext &c,                       \
               const std::string &key, const std::string &value) {    \
                c.attrs.items[key] = value;                           \
            });                                                       \
    py::class_<triton_dist::RepeatedTile>(m, "RepeatedTile")          \
        .def_readonly("tileSizes",                                    \
                      &triton_dist::RepeatedTile::tileSizes)          \
        .def_readonly("repeat", &triton_dist::RepeatedTile::repeat);  \
    py::class_<triton_dist::TileSize>(m, "TileSize")                  \
        .def_readonly("outputName",                                   \
                      &triton_dist::TileSize::outputName)             \
        .def_readonly("sizes", &triton_dist::TileSize::sizes);

}  // namespace triton_dist
