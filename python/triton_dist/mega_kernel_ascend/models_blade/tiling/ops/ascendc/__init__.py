# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""AscendC extern-op tiling: ext loader, mk compat shim, per-op glue+specs.

One home for the whole mechanism (mirrors the device side's
kernels/ascendc/ namespace):

    _ext_loader.py        loads the cmake prebuilts from _prebuilt/
    OpTiling.h            core tiling ABI (OpTilingContext, TensorDesc)
    binding_helpers.h     pybind binding macros
    compat/blade.h        mk-flavored shim (real triton_dist:: aliases,
                          no-op schema-DSL stubs)
    compat/megakernel.h   stub for the unused blade runtime header
    (the ext links the real CANN runtime: libascendcl, see CMakeLists)
    _contracts.py         device-ABI tiling contracts (probe-verified layouts)
    <op>.py               Python tiling spec, one per extern op
    _glue_<op>.cpp        TD-side pybind glue (td_register_<op>), one per op
    CMakeLists.txt        prebuilds the single megakernel_ascendc_tiling
                          ext (manifest: _ascendc_tiling_ops) into
                          _prebuilt/
"""
from ._ext_loader import load_op_tiling_ext, make_ctx
from . import ascendc_add
from . import ascendc_add_rms_norm
from . import ascendc_abs
from . import ascendc_rms_norm
from . import ascendc_gather_v2
from . import ascendc_layer_norm_v4_a5
from . import ascendc_dynamic_quant_v2
from . import ascendc_scatter_update
from . import ascendc_swiglu_forward_2d
from . import ascendc_indexer_rope
from . import ascendc_dynamic_mx_quant
from . import ascendc_swiglu_group_quant
from . import ascendc_moe_gating_topk
from . import ascendc_moe_sort_expertidx_and_token_count
from . import ascendc_moe_init_routing_v3
from . import ascendc_rms_norm_dynamic_mxfp8
from . import ascendc_rms_norm_rope_scatter
from . import ascendc_moe_finalize_routing_v2
from . import ascendc_matmul_mxfp8
from . import ascendc_matmulA5_fp8
from . import ascendc_matmulA5
from . import ascendc_matmul_lmheadA5
from . import ascendc_matmulA5_f32_bf16
from . import ascendc_matmulA5_fp8_transB
from . import ascendc_matmul_transpose
from . import ascendc_grouped_matmul_w4a8
from . import ascendc_grouped_matmul_w4a8_n_tiles
from . import ascendc_grouped_matmul_gateup_swiglu_w4a8
from . import ascendc_grouped_matmul_ub
from . import ascendc_grouped_matmul_gateup_swiglu_w4a8_n_tiles
from . import ascendc_matmul_rope
from . import ascendc_kv_quant_sparse_flash_attention as ascendc_kvfa
from . import ascendc_quant_lightning_indexer
from . import ascendc_all_gather
from . import ascendc_all_reduce
from . import ascendc_moe_dispatch
from . import ascendc_moe_combine
from . import ascendc_moe_metadata_exchange
from . import ascendc_equal
from . import ascendc_zeros_like
from . import ascendc_select_v2
from . import ascendc_concat_d
from . import ascendc_index
from . import ascendc_index_3d
from . import ascendc_arg_max_v2
from . import ascendc_scatter_update_scalar

# Catalog contract (tiling/catalog.py): every plugin module discovered by
# ops.discover_modules must export TILING_SPECS as a tuple. This package is
# discovered as ONE plugin module (discovery scans only the ops/ level), so
# the per-op spec modules are aggregated here. Adding an op: import its spec
# module and extend the tuple.
TILING_SPECS = (
    ascendc_add.TILING_SPECS
    + ascendc_add_rms_norm.TILING_SPECS
    + ascendc_abs.TILING_SPECS
    + ascendc_rms_norm.TILING_SPECS
    + ascendc_gather_v2.TILING_SPECS
    + ascendc_layer_norm_v4_a5.TILING_SPECS
    + ascendc_dynamic_quant_v2.TILING_SPECS
    + ascendc_scatter_update.TILING_SPECS
    + ascendc_swiglu_forward_2d.TILING_SPECS
    + ascendc_indexer_rope.TILING_SPECS
    + ascendc_dynamic_mx_quant.TILING_SPECS
    + ascendc_swiglu_group_quant.TILING_SPECS
    + ascendc_moe_gating_topk.TILING_SPECS
    + ascendc_moe_sort_expertidx_and_token_count.TILING_SPECS
    + ascendc_moe_init_routing_v3.TILING_SPECS
    + ascendc_rms_norm_dynamic_mxfp8.TILING_SPECS
    + ascendc_rms_norm_rope_scatter.TILING_SPECS
    + ascendc_moe_finalize_routing_v2.TILING_SPECS
    + ascendc_matmul_mxfp8.TILING_SPECS
    + ascendc_matmulA5_fp8.TILING_SPECS
    + ascendc_matmulA5.TILING_SPECS
    + ascendc_matmul_lmheadA5.TILING_SPECS
    + ascendc_matmulA5_f32_bf16.TILING_SPECS
    + ascendc_matmulA5_fp8_transB.TILING_SPECS
    + ascendc_matmul_transpose.TILING_SPECS
    + ascendc_grouped_matmul_w4a8.TILING_SPECS
    + ascendc_grouped_matmul_w4a8_n_tiles.TILING_SPECS
    + ascendc_grouped_matmul_gateup_swiglu_w4a8.TILING_SPECS
    + ascendc_grouped_matmul_ub.TILING_SPECS
    + ascendc_grouped_matmul_gateup_swiglu_w4a8_n_tiles.TILING_SPECS
    + ascendc_matmul_rope.TILING_SPECS
    + ascendc_kvfa.TILING_SPECS
    + ascendc_quant_lightning_indexer.TILING_SPECS
    + ascendc_all_gather.TILING_SPECS
    + ascendc_all_reduce.TILING_SPECS
    + ascendc_moe_dispatch.TILING_SPECS
    + ascendc_moe_combine.TILING_SPECS
    + ascendc_moe_metadata_exchange.TILING_SPECS
    + ascendc_equal.TILING_SPECS
    + ascendc_zeros_like.TILING_SPECS
    + ascendc_select_v2.TILING_SPECS
    + ascendc_concat_d.TILING_SPECS
    + ascendc_index.TILING_SPECS
    + ascendc_index_3d.TILING_SPECS
    + ascendc_arg_max_v2.TILING_SPECS
    + ascendc_scatter_update_scalar.TILING_SPECS
)

__all__ = ["load_op_tiling_ext", "make_ctx", "TILING_SPECS"]
