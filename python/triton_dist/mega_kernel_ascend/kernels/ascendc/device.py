# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Bindings for separately compiled AscendC device helpers and TD profiling calls."""
from pathlib import Path

import triton.language.extra.cann.extension as al
from triton.backends.ascend.compiler import get_libdevice
from triton.language import core as tlc
from triton.language.core import builtin
from triton.runtime.driver import driver

CORE_TYPE = {
    # Pre-dispatch protocol runs on every worker half.
    "dtile_mk_sync_wait": "cube_or_vector",
    "dtile_notify_downstream": "cube_or_vector",
    "dtile_dc_preload": "cube_or_vector",
    # Per-worker diagnostics must execute on both halves of a mixed kernel.
    "dtile_profile_begin": "cube_or_vector",
    "dtile_profile_end": "cube_or_vector",
    "dtile_profile_clock": "cube_or_vector",
    "dtile_profile_record": "cube_or_vector",
    "dtile_profile_finish": "cube_or_vector",
    "dtile_ld_dev_u32": "cube_or_vector",
    "dtile_st_dev_u32": "cube_or_vector",
    "dtile_ld_dev_u64": "cube_or_vector",
    "dtile_st_dev_u64": "cube_or_vector",
    "td_mk_fusion_wait_v1": "cube_and_vector",
    "td_mk_fusion_notify_v1": "cube_and_vector",
    # __DAV_VEC__ wrappers -- aiv / mix.aiv halves only.
    "dtile_ascendc_abs": "vector",
    "dtile_ascendc_add": "vector",
    "dtile_ascendc_add_rms_norm": "vector",
    "dtile_ascendc_all_gather": "vector",
    "dtile_ascendc_all_reduce": "vector",
    "dtile_ascendc_moe_dispatch": "vector",
    "dtile_ascendc_moe_combine": "vector",
    "dtile_ascendc_moe_metadata_exchange": "vector",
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
    "dtile_ascendc_grouped_matmul_w4a8_swiglu_ub": "cube_and_vector",
    "dtile_ascendc_grouped_matmul_w4a8_finalize_ub": "cube_and_vector",
    "dtile_ascendc_kv_quant_sparse_flash_attention": "cube_and_vector",
    "dtile_ascendc_matmul_rope": "cube_and_vector",
    "dtile_ascendc_quant_lightning_indexer": "cube_and_vector",
}


_REGISTERED_ARCH: str | None = None


def ensure_device_helpers_registered(arch: str | None = None) -> str:
    """Register AscendC device custom ops lazily on first device compilation.

    Never invoked at module import time so pure-Host compilation/IR paths do
    not probe the active NPU driver.
    """
    global _REGISTERED_ARCH
    resolved_arch = arch if arch else driver.active.get_current_target().arch
    if _REGISTERED_ARCH == resolved_arch:
        return resolved_arch
    directory = Path(get_libdevice(resolved_arch)).parent
    for symbol, placement in CORE_TYPE.items():
        if symbol.startswith("dtile_ascendc_"):
            # A single declaration also covers MIX. BiSheng adds .cube or
            # .vector to the reference in each half of the compiled caller.
            al.register_custom_op(type(symbol, (), {
                "core": al.CORE[placement.upper()], "pipe": al.PIPE.PIPE_S, "mode": al.MODE.SIMD,
                "symbol": symbol, "object_file": directory / f"{symbol}.c310.o",
            }))
    _REGISTERED_ARCH = resolved_arch
    return resolved_arch


@builtin
def call(symbol, args, ret_dtype=None, is_pure=False, core_type=None, _semantic=None):
    """Call a registered scalar helper. AscendC tile helpers take four arguments."""
    # Literal metadata passed directly from a JIT kernel arrives wrapped in
    # constexpr. The pybind builder and the placement table require Python values.
    symbol = tlc._unwrap_if_constexpr(symbol)
    ret_dtype = tlc._unwrap_if_constexpr(ret_dtype)
    is_pure = tlc._unwrap_if_constexpr(is_pure)
    dispatch_args = [_semantic.to_tensor(a) for a in args]
    for a in dispatch_args:
        assert not a.type.is_block(), "only support scalar args"
    core_type = tlc._unwrap_if_constexpr(core_type)
    if core_type is None:
        core_type = CORE_TYPE.get(symbol)
    elif not symbol.startswith("td_mk_fused_") or core_type not in ("cube", "vector"):
        raise ValueError("explicit core placement requires a native fusion entry")
    assert core_type is not None, f"Unknown TD device symbol {symbol!r}"
    if symbol.startswith("dtile_ascendc_"):
        if ret_dtype is not None or is_pure or len(dispatch_args) != 4:
            raise ValueError(f"{symbol} requires four scalar arguments and has side effects and no return value")
        ensure_device_helpers_registered()
        return al.custom_semantic(symbol, *dispatch_args, _semantic=_semantic)

    ret_types = [] if ret_dtype is None else [ret_dtype]
    call_op = _semantic.builder.create_extern_call(
        "megakernel_op", "", symbol,
        [a.handle for a in dispatch_args],
        [t.to_ir(_semantic.builder) for t in ret_types],
        is_pure)
    call_op.set_attr("distributed.core_type",
                     _semantic.builder.get_string_attr(core_type))
    if ret_dtype is None:
        return None
    return tlc.tensor(call_op.get_result(0), ret_dtype)


@builtin
def mk_sync_wait(counters, info, sync_meta, _semantic=None):
    """Wait until all dependency counters for this tile reach zero."""
    return call("dtile_mk_sync_wait", [counters, info, sync_meta],
                _semantic=_semantic)


@builtin
def grouped_matmul_w4a8_swiglu_ub(ios, args, tile_id, tile_cnt, _semantic=None):
    return call("dtile_ascendc_grouped_matmul_w4a8_swiglu_ub",
                [ios, args, tile_id, tile_cnt], _semantic=_semantic)


@builtin
def grouped_matmul_w4a8_finalize_ub(ios, args, tile_id, tile_cnt, _semantic=None):
    return call("dtile_ascendc_grouped_matmul_w4a8_finalize_ub",
                [ios, args, tile_id, tile_cnt], _semantic=_semantic)


@builtin
def notify_downstream(info, dep_count, counters, _semantic=None):
    """Decrement downstream dependency counters after this tile finishes."""
    return call("dtile_notify_downstream", [info, dep_count, counters],
                _semantic=_semantic)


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
def profile_clock(_semantic=None):
    """Read the same counter on each worker. The read is deliberately impure."""
    return call("dtile_profile_clock", [], ret_dtype=tlc.int64, _semantic=_semantic)


@builtin
def profile_record(metrics, index, op_id, tile_id, begin, end, _semantic=None):
    """Store both timestamps after the scheduler and dependent workers are notified."""
    return call("dtile_profile_record", [metrics, index, op_id, tile_id, begin, end],
                _semantic=_semantic)


@builtin
def profile_finish(metrics, count, _semantic=None):
    """Flush the worker's profiling records and publish their completion."""
    return call("dtile_profile_finish", [metrics, count], _semantic=_semantic)


@builtin
def add(ios, args, tile_id, tile_cnt, _semantic=None):
    """AscendC add, assembled in the Template from add_impl.

    ios/args are GM buffer addresses (uint64); tile ids are int32.
    """
    return call("dtile_ascendc_add",
                [ios, args, tile_id, tile_cnt],
                _semantic=_semantic)


@builtin
def add_rms_norm(ios, args, tile_id, tile_cnt, _semantic=None):
    """AscendC fused add + RMSNorm, assembled from add_rms_norm_impl.

    ios holds GM addresses [x, residual, gamma, y]; args holds the tiling
    struct (AddRmsNormOpTilingData). ios/args are uint64, tile ids int32.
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
moe_dispatch = _extern_op("dtile_ascendc_moe_dispatch")
moe_combine = _extern_op("dtile_ascendc_moe_combine")
moe_metadata_exchange = _extern_op("dtile_ascendc_moe_metadata_exchange")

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
