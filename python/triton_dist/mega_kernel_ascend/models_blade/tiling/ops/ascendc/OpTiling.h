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
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "TritonDistributed/OpGraph.h"  // TensorDesc, OpAttributes, DType

namespace triton_dist {

struct RepeatedTile {
    std::vector<int64_t> tileSizes;  // physical output partition tile sizes
    uint32_t repeat{1};              // logical tiles per physical tile
};

struct TileSize {
    std::string outputName;
    std::variant<
        std::vector<int64_t>,              // Regular: one size per tileDim
        std::vector<std::vector<int64_t>>,  // Irregular: per-tile sizes per tileDim
        RepeatedTile                       // Repeated: repeat every physical tile
    > sizes;
};

inline TileSize repeatedTile(
    std::string_view outputName,
    std::vector<int64_t> tileSizes,
    int64_t repeat)
{
    if (repeat <= 0) {
        throw std::runtime_error("repeatedTile repeat must be positive");
    }
    return TileSize{
        std::string(outputName),
        RepeatedTile{std::move(tileSizes), static_cast<uint32_t>(repeat)},
    };
}

// Members are held by value: reference members would dangle when the struct
// is constructed/bound directly through pybind.
struct OpTilingContext {
    std::string type;
    std::vector<TensorDesc> inputs;
    std::vector<TensorDesc> outputs;
    OpAttributes attrs;
};

}  // namespace triton_dist
