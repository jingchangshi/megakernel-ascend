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
// Master TU of the single AscendC tiling ext (megakernel_ascendc_tiling):
// binds the framework types EXACTLY ONCE (pybind11 forbids double
// registration within a module) and calls each op's td_register_<op>().
//
// Adding an op: two lines here (declare + call td_register_<op>), next to
// the manifest entry in CMakeLists.txt and the op's _glue_<op>.cpp. If an
// entry is forgotten, the loader fails loudly at runtime with the list of
// available entries (_ext_loader.load_op_tiling_ext).
#include <pybind11/pybind11.h>

#include "binding_helpers.h"

void td_register_add(pybind11::module_& m);
void td_register_add_rms_norm(pybind11::module_& m);

PYBIND11_MODULE(megakernel_ascendc_tiling, m) {
    m.doc() = "AscendC host tiling exts (pristine register sources + TD glue)";
    TRITON_DIST_BIND_TILING_TYPES(m)
    td_register_add(m);
    td_register_add_rms_norm(m);
}
