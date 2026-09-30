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

#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

#include "OpTiling.h"

namespace mk {

// ---- Tiling types: REAL (AddTilingFunc runs against these) ----
using TensorDesc = ::triton_dist::TensorDesc;
using DType = ::triton_dist::DType;
using TileSize = ::triton_dist::TileSize;
using OpTilingContext = ::triton_dist::OpTilingContext;
using MemoryPool = ::triton_dist::MemoryPool;

// ---- Registration macros: no-ops ----
// The TD ext never registers with the blade runtime; the glue calls the
// tiling function directly. Per the blade contract (docs/blade开发.md 2.2),
// the tiling/schema functions are PLAIN C++ functions in the bundle and
// MK_DEFINE_OP only references them for registration -- so emptying the
// macro removes the registration, not the code the ext needs.
//
// Both stubs MUST be fully variadic AND empty, never fixed-arity:
// MK_DEFINE_OP's trailing kernel descriptor is a braced list with top-level
// commas ({ "tiled_xxx", "xxx", "./...", mk::TileOpTypeCube, }) -- the
// preprocessor does not treat braces as comma-protecting, so the arguments
// split; only a fully variadic macro absorbs every shape. The trailing ';'
// the bundles write after the invocation expands to a valid empty
// declaration (C++11+). The real MK_DECLARE_OP expansion references
// defineXxxSchema (as a type in current blade) -- stubbed empty, that
// reference (and its "no type named defineXxxSchema" error) vanishes.
#define MK_DECLARE_OP(...)
#define MK_DEFINE_OP(...)

// ---- Schema DSL: no-op chainable stubs (defineXxxSchema is dead code) ----

struct DimExpr;

struct SchemaStub {
    template <typename... A> SchemaStub &inputs(A &&...) { return *this; }
    template <typename... A> SchemaStub &outputs(A &&...) { return *this; }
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
};

using SchemaBuilder = SchemaStub;

inline SchemaBuilder schemaBuilder(std::string) { return SchemaBuilder{}; }

struct DimExpr {};
inline DimExpr dim(std::string, std::int64_t) { return DimExpr{}; }
// .shape({dim("x1", 0), cst(1)}) -- constant axis expression
inline DimExpr cst(std::int64_t) { return DimExpr{}; }

namespace axismap {
inline DimExpr dim(std::string) { return DimExpr{}; }
inline DimExpr all() { return DimExpr{}; }
}  // namespace axismap

}  // namespace mk
