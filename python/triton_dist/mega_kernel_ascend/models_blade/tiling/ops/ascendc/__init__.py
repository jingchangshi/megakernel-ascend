# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""AscendC extern-op tiling: ext loader, mk compat shim, per-op glue+specs.

One home for the whole mechanism (mirrors the device side's
kernels/ascendc/ namespace):

    _ext_loader.py        loads the cmake prebuilts from _prebuilt/
    OpTiling.h            core tiling ABI (OpTilingContext, TensorDesc)
    binding_helpers.h     pybind binding macros
    compat/blade.h        mk-flavored shim (real triton_dist:: aliases,
                          no-op schema-DSL stubs)
    _contracts.py         device-ABI tiling contracts (dtypeKey-last packing)
    <op>.py               Python tiling spec, one per extern op
    _glue_<op>.cpp        TD-side pybind glue (td_register_<op>), one per op
    CMakeLists.txt        prebuilds the single megakernel_ascendc_tiling
                          ext (master TU generated from the manifest) into
                          _prebuilt/
"""
from ._ext_loader import load_op_tiling_ext, make_ctx
from . import ascendc_add
from . import ascendc_add_rms_norm

# Catalog contract (tiling/catalog.py): every plugin module discovered by
# ops.discover_modules must export TILING_SPECS as a tuple. This package is
# discovered as ONE plugin module (discovery scans only the ops/ level), so
# the per-op spec modules are aggregated here. Adding an op: import its spec
# module and extend the tuple.
TILING_SPECS = ascendc_add.TILING_SPECS + ascendc_add_rms_norm.TILING_SPECS

__all__ = ["load_op_tiling_ext", "make_ctx", "TILING_SPECS"]
