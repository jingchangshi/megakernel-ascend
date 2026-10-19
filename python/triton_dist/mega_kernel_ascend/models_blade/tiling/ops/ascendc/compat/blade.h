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
// blade.h shim: lets pristine mk-flavored op sources (register_<op>.cpp from
// 3rdparty/ascendc-ops) compile inside the TD host tiling ext.
//
// Two layers:
//  - Tiling types are REAL: aliased to triton_dist:: (OpTiling.h), so
//    XxxTilingFunc logic executes for real against the ext's context.
//  - Schema DSL is a no-op: chainable stubs, so defineXxxSchema compiles to
//    nothing (the ext never calls it; it exists for the blade runtime).
//
// Treadmill: a new op whose schema uses a stub method we lack fails to
// compile -- add the one-line method below. Braced initializer arguments
// (.shape({...}), .reads(name, {...})) need initializer_list overloads
// (template packs cannot deduce braced lists); plain arguments are absorbed
// by the variadic templates. Same rule for registration macros (see the
// MK_ stubs below).
#pragma once

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "OpTiling.h"

namespace mk {

// ---- Tiling types: REAL (AddTilingFunc runs against these) ----
using TensorDesc = ::triton_dist::TensorDesc;
using DType = ::triton_dist::DType;
using TileSize = ::triton_dist::TileSize;
using OpTilingContext = ::triton_dist::OpTilingContext;
using MemoryPool = ::triton_dist::MemoryPool;
using LayoutTag = ::triton_dist::LayoutTag;
using OpAttributes = ::triton_dist::OpAttributes;

// ---- Graph-op helper surface: declarations only ---------------------------
// Some register headers (matmulA5, matmulA5_fp8_2d) carry a TritonOperator
// template glue block for the blade graph runtime. The ext never calls it;
// these stubs only satisfy the template definitions at compile time.
namespace detail {
template <typename T> struct IsGraphOpNameArg : std::false_type {};
template <typename T>
struct IsOpAttributes : std::is_same<T, OpAttributes> {};
template <std::size_t N, typename... A>
inline int callGraphTensorOp(A &&...) {
    return 0;
}
template <typename T> inline std::string_view toOpNameView(T &&) {
    return {};
}
}  // namespace detail

namespace op_defs {
// Instantiated by the glue blocks; never used at runtime in the ext.
}  // namespace op_defs

// ---- Logging macros: no-ops (the real blade.h logs through its runtime) --
#define mk_info(...)
#define mk_warn(...)
#define mk_err(...)
#define mk_debug(...)

// ---- Registration macros: no-ops ----
// The ext needs neither registration nor harness call glue: the glue
// calls the tiling func directly, and the schema is dead code (see
// SchemaStub below). The bundle's functions are plain C++ definitions,
// so emptying the macros drops only the wiring.
//
// Both stubs MUST stay fully variadic (...), never fixed-arity: the
// kernel descriptor argument is a braced list with top-level commas, and
// the preprocessor splits those into extra arguments. The trailing ';'
// after the invocation then expands to a valid empty declaration
// (C++11+).
#define MK_DECLARE_OP(...)
#define MK_DEFINE_OP(...)

// ---- Schema DSL: no-op chainable stubs (defineXxxSchema is dead code) ----

struct DimExpr;

struct SchemaStub {
    template <typename... A> SchemaStub &inputs(A &&...) { return *this; }
    template <typename... A> SchemaStub &outputs(A &&...) { return *this; }
    template <typename... A> SchemaStub &workspaces(A &&...) { return *this; }
    template <typename... A> SchemaStub &input(A &&...) { return *this; }
    template <typename... A> SchemaStub &output(A &&...) { return *this; }
    template <typename... A> SchemaStub &outputTile(A &&...) { return *this; }
    template <typename... A> SchemaStub &like(A &&...) { return *this; }
    template <typename... A> SchemaStub &dtype(A &&...) { return *this; }
    // .shape({dim("x1", 0), dim("x1", 1)}) -- braced DimExpr list
    SchemaStub &shape(std::initializer_list<DimExpr>) { return *this; }
    template <typename... A> SchemaStub &shape(A &&...) { return *this; }
    template <typename... A> SchemaStub &poolHint(A &&...) { return *this; }
    template <typename... A> SchemaStub &tileDims(A &&...) { return *this; }
    // .reads("x1", {axismap::dim("m"), axismap::all()}) -- braced AxisExpr list
    SchemaStub &reads(std::string, std::initializer_list<DimExpr>) { return *this; }
    template <typename... A> SchemaStub &reads(A &&...) { return *this; }
    template <typename... A> SchemaStub &workspace(A &&...) { return *this; }
    template <typename... A> SchemaStub &layout(A &&...) { return *this; }
    template <typename... A> SchemaStub &shapeLike(A &&...) { return *this; }
    SchemaStub &coarse() { return *this; }
    SchemaStub &skipPreDispatch() { return *this; }
};

using SchemaBuilder = SchemaStub;

inline SchemaBuilder schemaBuilder(std::string) { return SchemaBuilder{}; }

struct DimExpr {};
inline DimExpr dim(std::string, std::int64_t) { return DimExpr{}; }
// .shape({dim("x1", 0), cst(1)}) -- constant axis expression
inline DimExpr cst(std::int64_t) { return DimExpr{}; }
// .shape({... , attr("sparse_count")}) -- attribute axis expression
inline DimExpr attr(std::string) { return DimExpr{}; }

// dtype_size(DType) -- REAL implementation (verbatim from the blade tree,
// builder/include/common/types.h): tiling funcs call it to compute byte
// sizes, and its result lands in the packed tiling struct the device
// reads, so this is NOT a no-op stub.
inline std::int64_t dtype_size(DType dt) {
    switch (dt) {
    case DType::FP16:
    case DType::BF16:
        return 2;
    case DType::F32:
    case DType::I32:
        return 4;
    case DType::I64:
        return 8;
    case DType::FP8_E4M3:
    case DType::FP8_E8M0:
    case DType::I8:
    case DType::U8:
        return 1;
    default:
        return 0;
    }
}
// Schema arithmetic like (dim("X", 1) + 31) / 32 and
// dim("a", 0) * dim("a", 1) stays inside the stub.
inline DimExpr operator+(DimExpr, std::int64_t) { return DimExpr{}; }
inline DimExpr operator+(std::int64_t, DimExpr) { return DimExpr{}; }
inline DimExpr operator+(DimExpr, DimExpr) { return DimExpr{}; }
inline DimExpr operator-(DimExpr, std::int64_t) { return DimExpr{}; }
inline DimExpr operator-(DimExpr, DimExpr) { return DimExpr{}; }
inline DimExpr operator*(DimExpr, std::int64_t) { return DimExpr{}; }
inline DimExpr operator*(DimExpr, DimExpr) { return DimExpr{}; }
inline DimExpr operator/(DimExpr, std::int64_t) { return DimExpr{}; }
inline DimExpr operator/(DimExpr, DimExpr) { return DimExpr{}; }

namespace axismap {
inline DimExpr dim(std::string) { return DimExpr{}; }
inline DimExpr all() { return DimExpr{}; }
inline DimExpr offset(std::string, DimExpr) { return DimExpr{}; }
}  // namespace axismap

// mk::repeatedTile("y", {m, n}, repeat) / ("y", sizes, repeat) -- returns
// the real TileSize (registers build their return lists from it).
inline triton_dist::TileSize repeatedTile(
    std::string name, std::initializer_list<std::int64_t> sizes,
    std::int64_t repeat) {
    return triton_dist::repeatedTile(name,
                                     std::vector<std::int64_t>(sizes),
                                     repeat);
}
inline triton_dist::TileSize repeatedTile(
    std::string name, std::vector<std::int64_t> sizes, std::int64_t repeat) {
    return triton_dist::repeatedTile(name, std::move(sizes), repeat);
}

}  // namespace mk
