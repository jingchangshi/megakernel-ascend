# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Megakernel customOps. Exposed under `dl.ascend.*` (e.g. dl.ascend.wait_deps,
# dl.ascend.set_cond, dl.ascend.query_ts_condition).
#
# All megakernel-specific customOps live here:
#   - wait_deps / notify_tile_done: scoreboard synchronization
#   - query_ts_condition: AICPU task scheduler condition (DATA_MAIN_BASE)
#   - set_cond: AICore→AICPU completion signal
#   - global_block_idx_mix: mix-mode global block index
#   - dcci: cacheline invalidation
#
# C++ side:
#   - td:           include/TritonDistributed/Dialect/Distributed/IR/DistributedOps.td
#   - builder:      python/src/ir.cc (TritonOpBuilder.create_*)
#   - lowering:     lib/Conversion/TritonDistributedToHIVM/ASCEND/DistributedOpToHIVM.cpp
#   - device impl:  3rdparty/AscendNPU-IR/.../Mega.cpp (linked as bitcode)
from triton.language import core as tlc
from triton.language.core import builtin


@builtin
def wait_deps(depend_info_ptr, _semantic=None):
    assert not depend_info_ptr.type.is_block() and depend_info_ptr.type.is_ptr(), "only support scalar pointer"
    _semantic.builder.create_wait_deps(depend_info_ptr.handle)


@builtin
def notify_tile_done(scoreboard_ptr, tile_id, _semantic=None):
    assert not scoreboard_ptr.type.is_block() and scoreboard_ptr.type.is_ptr(), "only support scalar pointer"
    tile_id = _semantic.to_tensor(tile_id)
    _semantic.builder.create_notify_tile_done(scoreboard_ptr.handle, tile_id.handle)


@builtin
def query_ts_condition(_semantic=None):
    return tlc.tensor(_semantic.builder.create_query_ts_condition(), tlc.int64)


@builtin
def global_block_idx_mix(_semantic=None):
    return tlc.tensor(_semantic.builder.create_global_block_idx_mix(), tlc.int32)


@builtin
def dcci(ptr, mode, data_cache_kind, _semantic=None):
    assert not ptr.type.is_block() and ptr.type.is_ptr(), \
        "only support scalar pointer"
    mode = mode.value if isinstance(mode, tlc.constexpr) else mode
    data_cache_kind = (data_cache_kind.value
                       if isinstance(data_cache_kind, tlc.constexpr)
                       else data_cache_kind)
    assert isinstance(mode, int) and isinstance(data_cache_kind, int), \
        "dcci mode/data_cache_kind must be compile-time int constants"
    _semantic.builder.create_dcci_dtile(ptr.handle, mode, data_cache_kind)


@builtin
def set_status(addr, val, _semantic=None):
    addr = _semantic.to_tensor(addr)
    val = _semantic.to_tensor(val)
    _semantic.builder.create_set_status(addr.handle, val.handle)

@builtin
def st_dev(ptr, val, _semantic=None):
    ptr = _semantic.to_tensor(ptr)
    val = _semantic.to_tensor(val)
    _semantic.builder.create_st_dev(ptr.handle, val.handle)

@builtin
def ld_dev(ptr, _semantic=None):
    ptr = _semantic.to_tensor(ptr)
    result = _semantic.builder.create_ld_dev(ptr.handle)
    return tlc.tensor(result, ptr.type.element_ty)


@builtin
def atomic_add_s32(addr, val, _semantic=None):
    """Native scalar atomicAdd on GM int32 (dtile_atomic_add_s32 wrapper).

    The vendor MK_ATOMIC_ADD_S32 A5 branch: no set_flag pipe-event sync, so
    it cannot collide with the HardEvent IDs the AscendC bitcode ops use
    internally. addr is the raw GM address (uint64 scalar).
    """
    addr = _semantic.to_tensor(addr)
    val = _semantic.to_tensor(val)
    call_op = _semantic.builder.create_extern_call(
        "megakernel_op", "", "dtile_atomic_add_s32",
        [addr.handle, val.handle], [], False)
    # cube_or_vector defers to the pass's existDot inference -- the same
    # rule the dtile control ops get: VECTOR in pure-vector kernels,
    # CUBE_AND_VECTOR in mix kernels where the loop also runs on cube
    # cores. The symbol deliberately avoids the dtile_ascendc_ prefix so
    # it cannot promote a pure-vector kernel to a mix kernel by itself.
    call_op.set_attr("distributed.core_type",
                     _semantic.builder.get_string_attr("cube_or_vector"))


@builtin
def dc_preload(addr, offset=0, _semantic=None):
    """Guarded GM data-cache preload (dtile_dc_preload wrapper)."""
    addr = _semantic.cast(_semantic.to_tensor(addr), tlc.uint64)
    offset = _semantic.cast(_semantic.to_tensor(offset), tlc.int64)
    call_op = _semantic.builder.create_extern_call(
        "megakernel_op", "", "dtile_dc_preload",
        [addr.handle, offset.handle], [], False)
    call_op.set_attr("distributed.core_type",
                     _semantic.builder.get_string_attr("cube_or_vector"))

__all__ = [
    "wait_deps",
    "notify_tile_done",
    "query_ts_condition",
    "global_block_idx_mix",
    "dcci",
    "set_status",
    "st_dev",
    "ld_dev",
    "atomic_add_s32",
    "dc_preload",
]
