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
# Call sites inside @triton.jit kernels, e.g. the task wrappers in ops.py:
#     from .device import add
#     add(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)
from triton.language import core as tlc
from triton.language.core import builtin

CORE_TYPE = {
    "dtile_ascendc_add": "vector",
    "dtile_ascendc_add_rms_norm": "vector",
}


@builtin
def call(symbol, args, ret_dtype=None, is_pure=False, _semantic=None):
    """Extern entry for AscendC device functions in megakernel_op.*.bc.

    Goes through distributed::ExternCallOp -> hivm.custom with `symbol`, so
    no per-op C++ (td / ir.cc / lowering) is needed: porting only requires
    the device cpp plus an extern "C" wrapper named _mlir_ciface_<symbol>
    (scalar ABI) in MegakernelExtra.cpp.

    Example:
        ascendc.call("dtile_ascendc_add", [ios_u64, args_u64, t_id_i32, t_cnt_i32])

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
    core_type = CORE_TYPE.get(symbol)
    assert core_type is not None, (
        f"{symbol!r} is not registered in CORE_TYPE (device.py); add it with "
        "the placement matching its MegakernelExtra.cpp wrapper segment")
    call_op.set_attr("distributed.core_type",
                     _semantic.builder.get_string_attr(core_type))
    if ret_dtype is None:
        return None
    return tlc.tensor(call_op.get_result(0), ret_dtype)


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


__all__ = [
    "add",
    "add_rms_norm",
    "call",
]
