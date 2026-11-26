# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# AscendC device-function bindings -- the ``ascendc`` namespace.
#
# Thin @builtin sugar over distributed::ExternCallOp: symbols resolve to
# _mlir_ciface_<symbol> in the megakernel bitcode (megakernel_op.*.bc),
# assembled from 3rdparty/ascendc-ops sources plus the wrappers in
# lib/Template/Megakernel/MegakernelExtra.cpp (the shmem pattern: this file
# pairs with MegakernelExtra.cpp the same way libaclshmem_device.py pairs
# with bishengir's Shmem.cpp).
#
# JIT kernels call Python builtin bindings, e.g. the task wrappers in ops.py:
#     from .device import add
#     add(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)
from triton.language import core as tlc
from triton.language.core import builtin

CORE_TYPE = {
    # Per-worker diagnostics must execute on both halves of a mixed kernel.
    "dtile_profile_begin": "cube_or_vector",
    "dtile_profile_end": "cube_or_vector",
    "dtile_profile_finish": "cube_or_vector",
    "td_mk_fusion_wait_v1": "cube_and_vector",
    "td_mk_fusion_notify_v1": "cube_and_vector",
    "td_mk_all_gather_v4": "vector",
    "td_mk_all_reduce_v4": "vector",
    "td_mk_allreduce_tiles_v4": "vector",
    "td_mk_allgather_rows_v4": "vector",
    # __DAV_VEC__ wrappers -- aiv / mix.aiv halves only.
    "dtile_ascendc_abs": "vector",
    "dtile_ascendc_add": "vector",
    "dtile_ascendc_add_rms_norm": "vector",
    "dtile_ascendc_all_gather": "vector",
    "dtile_ascendc_all_reduce": "vector",
    "dtile_ascendc_dynamic_mx_quant": "vector",
    "dtile_ascendc_dynamic_quant_v2": "vector",
    "dtile_ascendc_gather_v2": "vector",
    "dtile_ascendc_indexer_rope": "vector",
    "dtile_ascendc_layer_norm_v4_a5": "vector",
    "dtile_ascendc_moe_finalize_routing_v2": "vector",
    "dtile_ascendc_moe_gating_topk": "vector",
    "dtile_ascendc_moe_init_routing_v3": "vector",
    "dtile_ascendc_moe_sort_expertidx_and_token_count": "vector",
    "dtile_ascendc_rms_norm": "vector",
    "dtile_ascendc_rms_norm_dynamic_mxfp8": "vector",
    "dtile_ascendc_rms_norm_rope_scatter": "vector",
    "dtile_ascendc_scatter_update": "vector",
    "dtile_ascendc_swiglu_forward_2d": "vector",
    "dtile_ascendc_swiglu_group_quant": "vector",
    # MTP op set: index serves index/index_3d, concat_D serves 2d/3d.
    "dtile_ascendc_equal": "vector",
    "dtile_ascendc_zeros_like": "vector",
    "dtile_ascendc_select_v2": "vector",
    "dtile_ascendc_concat_D": "vector",
    "dtile_ascendc_index": "vector",
    "dtile_ascendc_arg_max_v2": "vector",
    "dtile_ascendc_scatter_update_scalar": "vector",
    # __DAV_CUBE__ wrappers -- aic / mix.aic halves only.
    "dtile_ascendc_matmulA5": "cube",
    "dtile_ascendc_matmulA5_f32_bf16": "cube",
    "dtile_ascendc_matmulA5_fp8_transB": "cube",
    "dtile_ascendc_matmul_lmheadA5": "cube",
    "dtile_ascendc_matmul_mxfp8": "cube",
    "dtile_ascendc_matmul_transpose": "cube",
    # __CCE_AICORE_ENABLE_MIX__ wrappers -- both mix halves.
    "dtile_ascendc_grouped_matmul_w4a8": "cube_and_vector",
    "dtile_ascendc_grouped_matmul_w4a8_swiglu": "cube_and_vector",
    "dtile_ascendc_kv_quant_sparse_flash_attention": "cube_and_vector",
    "dtile_ascendc_matmul_rope": "cube_and_vector",
    "dtile_ascendc_quant_lightning_indexer": "cube_and_vector",
}


@builtin
def call(symbol, args, ret_dtype=None, is_pure=False, core_type=None, _semantic=None):
    """Extern entry for AscendC device functions in megakernel_op.*.bc.

    Goes through distributed::ExternCallOp -> hivm.custom with `symbol`, so
    no per-op C++ (td / ir.cc / lowering) is needed: porting only requires
    the device cpp plus an extern "C" wrapper named _mlir_ciface_<symbol>
    (scalar ABI) in MegakernelExtra.cpp.

    Python builtin bindings supply the symbol and placement as Python metadata;
    JIT kernels pass only runtime scalar arguments through those bindings.

    All args must be scalars (ExternCallOp restriction). is_pure must stay
    False for anything reading/writing GM.

    Core-type placement is table-driven: every symbol must be registered in
    CORE_TYPE above, with the placement matching its wrapper's segment in
    MegakernelExtra.cpp. Unregistered symbols fail loudly instead of
    silently defaulting onto the wrong core.
    """
    dispatch_args = [_semantic.to_tensor(a) for a in args]
    for a in dispatch_args:
        assert not a.type.is_block(), "only support scalar args"
    ret_types = [] if ret_dtype is None else [ret_dtype]
    call_op = _semantic.builder.create_extern_call(
        "megakernel_op", "", symbol,
        [a.handle for a in dispatch_args],
        [t.to_ir(_semantic.builder) for t in ret_types],
        is_pure)
    registered = CORE_TYPE.get(symbol)
    assert core_type is None or (symbol.startswith("td_mk_fused_") and core_type in ("cube", "vector")), (
        "explicit placement is reserved for independently compiled pure-core fusion entries")
    core_type = registered if core_type is None else core_type
    assert core_type is not None, (
        f"{symbol!r} is not registered in CORE_TYPE (device.py); add it with "
        "the placement matching its MegakernelExtra.cpp wrapper segment")
    call_op.set_attr("distributed.core_type",
                     _semantic.builder.get_string_attr(core_type))
    if ret_dtype is None:
        return None
    return tlc.tensor(call_op.get_result(0), ret_dtype)


@builtin
def profile_begin(metrics, index, op_id, tile_id, _semantic=None):
    """Record the start of a tile task in this worker's GM metrics buffer."""
    return call("dtile_profile_begin", [metrics, index, op_id, tile_id],
                _semantic=_semantic)


@builtin
def profile_end(metrics, index, _semantic=None):
    """Record the tile's end after the worker's completion synchronization."""
    return call("dtile_profile_end", [metrics, index], _semantic=_semantic)


@builtin
def profile_finish(metrics, count, _semantic=None):
    """Flush the worker's profiling records and publish their completion."""
    return call("dtile_profile_finish", [metrics, count], _semantic=_semantic)


@builtin
def add(ios, args, tile_id, tile_cnt, _semantic=None):
    """AscendC add, assembled in the Template from add_impl.

    ios/args are GM buffer addresses (uint64); tile ids are int32.
    Thin sugar over call (route B: ExternCallOp -> hivm.custom).
    """
    return call("dtile_ascendc_add",
                [ios, args, tile_id, tile_cnt],
                _semantic=_semantic)


@builtin
def add_rms_norm(ios, args, tile_id, tile_cnt, _semantic=None):
    """AscendC fused add + RMSNorm, assembled from add_rms_norm_impl.

    ios holds GM addresses [x, residual, gamma, y]; args holds the tiling
    struct (AddRmsNormOpTilingData). ios/args are uint64, tile ids int32.
    Thin sugar over call (route B: ExternCallOp -> hivm.custom).
    """
    return call("dtile_ascendc_add_rms_norm",
                [ios, args, tile_id, tile_cnt],
                _semantic=_semantic)


def _extern_op(symbol, *, core_type=None):
    """Build the standard 4-arg sugar for one extern AscendC entry.

    Fixed entries use CORE_TYPE; compiled fusion entries bind their placement
    in Python. Both routes share call()'s scalar ABI and placement checks.
    """
    @builtin
    def op(ios, args, tile_id, tile_cnt, _semantic=None):
        return call(symbol, [ios, args, tile_id, tile_cnt],
                    core_type=core_type, _semantic=_semantic)
    op.__name__ = symbol.removeprefix("dtile_ascendc_")
    op.__qualname__ = op.__name__
    op.__doc__ = f"AscendC {op.__name__} ({symbol}); ios/args uint64."
    return op


def bind_fusion(symbol, core_type):
    """Bind a compiled fusion entry before the generated JIT kernel is parsed."""
    if (not isinstance(symbol, str) or not symbol.isidentifier() or
            not symbol.startswith("td_mk_fused_") or core_type not in ("cube", "vector")):
        raise ValueError("fusion binding requires a td_mk_fused_ symbol and cube/vector placement")
    return _extern_op(symbol, core_type=core_type)


@builtin
def fusion_wait(sync, inner, _semantic=None):
    return call("td_mk_fusion_wait_v1", [sync, inner], _semantic=_semantic)


@builtin
def fusion_notify(sync, inner, _semantic=None):
    return call("td_mk_fusion_notify_v1", [sync, inner], _semantic=_semantic)


@builtin
def planned_allreduce_tiles(ios, args, tile, tiles, rank, ranks, _semantic=None):
    return call("td_mk_allreduce_tiles_v4", [ios, args, tile, tiles, rank, ranks],
                _semantic=_semantic)


@builtin
def planned_allgather_rows(ios, args, tile, tiles, rank, ranks, elem_bytes, _semantic=None):
    return call("td_mk_allgather_rows_v4", [ios, args, tile, tiles, rank, ranks, elem_bytes],
                _semantic=_semantic)


planned_all_gather = _extern_op("td_mk_all_gather_v4")
planned_all_reduce = _extern_op("td_mk_all_reduce_v4")


abs = _extern_op("dtile_ascendc_abs")
rms_norm = _extern_op("dtile_ascendc_rms_norm")
gather_v2 = _extern_op("dtile_ascendc_gather_v2")
layer_norm_v4_a5 = _extern_op("dtile_ascendc_layer_norm_v4_a5")
dynamic_quant_v2 = _extern_op("dtile_ascendc_dynamic_quant_v2")
scatter_update = _extern_op("dtile_ascendc_scatter_update")
swiglu_forward_2d = _extern_op("dtile_ascendc_swiglu_forward_2d")
indexer_rope = _extern_op("dtile_ascendc_indexer_rope")
dynamic_mx_quant = _extern_op("dtile_ascendc_dynamic_mx_quant")
swiglu_group_quant = _extern_op("dtile_ascendc_swiglu_group_quant")
moe_gating_topk = _extern_op("dtile_ascendc_moe_gating_topk")
moe_sort_expertidx_and_token_count = _extern_op(
    "dtile_ascendc_moe_sort_expertidx_and_token_count")
moe_init_routing_v3 = _extern_op("dtile_ascendc_moe_init_routing_v3")
rms_norm_dynamic_mxfp8 = _extern_op("dtile_ascendc_rms_norm_dynamic_mxfp8")
rms_norm_rope_scatter = _extern_op("dtile_ascendc_rms_norm_rope_scatter")
moe_finalize_routing_v2 = _extern_op("dtile_ascendc_moe_finalize_routing_v2")
all_gather = _extern_op("dtile_ascendc_all_gather")
all_reduce = _extern_op("dtile_ascendc_all_reduce")

equal = _extern_op("dtile_ascendc_equal")
zeros_like = _extern_op("dtile_ascendc_zeros_like")
select_v2 = _extern_op("dtile_ascendc_select_v2")
concat_D = _extern_op("dtile_ascendc_concat_D")
index = _extern_op("dtile_ascendc_index")
arg_max_v2 = _extern_op("dtile_ascendc_arg_max_v2")
scatter_update_scalar = _extern_op("dtile_ascendc_scatter_update_scalar")


matmul_mxfp8 = _extern_op("dtile_ascendc_matmul_mxfp8")
matmulA5 = _extern_op("dtile_ascendc_matmulA5")
matmul_lmheadA5 = _extern_op("dtile_ascendc_matmul_lmheadA5")
matmulA5_f32_bf16 = _extern_op("dtile_ascendc_matmulA5_f32_bf16")
matmulA5_fp8_transB = _extern_op("dtile_ascendc_matmulA5_fp8_transB")
matmul_transpose = _extern_op("dtile_ascendc_matmul_transpose")
grouped_matmul_w4a8 = _extern_op("dtile_ascendc_grouped_matmul_w4a8")
grouped_matmul_w4a8_swiglu = _extern_op("dtile_ascendc_grouped_matmul_w4a8_swiglu")
matmul_rope = _extern_op("dtile_ascendc_matmul_rope")
kv_quant_sparse_flash_attention = _extern_op("dtile_ascendc_kv_quant_sparse_flash_attention")
quant_lightning_indexer = _extern_op("dtile_ascendc_quant_lightning_indexer")

__all__ = [
    "add",
    "add_rms_norm",
    "call",
    "abs",
    "rms_norm",
    "gather_v2",
    "layer_norm_v4_a5",
    "dynamic_quant_v2",
    "scatter_update",
    "swiglu_forward_2d",
    "indexer_rope",
    "dynamic_mx_quant",
    "swiglu_group_quant",
    "moe_gating_topk",
    "moe_sort_expertidx_and_token_count",
    "moe_init_routing_v3",
    "rms_norm_dynamic_mxfp8",
    "rms_norm_rope_scatter",
    "moe_finalize_routing_v2",
    "all_gather",
    "all_reduce",
    "equal",
    "zeros_like",
    "select_v2",
    "concat_D",
    "index",
    "arg_max_v2",
    "scatter_update_scalar",
    "matmul_mxfp8",
    "matmulA5",
    "matmul_lmheadA5",
    "matmulA5_f32_bf16",
    "matmulA5_fp8_transB",
    "matmul_transpose",
    "grouped_matmul_w4a8",
    "grouped_matmul_w4a8_swiglu",
    "matmul_rope",
    "kv_quant_sparse_flash_attention",
    "quant_lightning_indexer",
]
