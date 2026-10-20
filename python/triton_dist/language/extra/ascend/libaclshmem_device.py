# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

from triton.language import core
import triton.language as tl
from triton_dist.language.core import extern_call
from triton_dist.language.extra.ascend.aclshmem_constants import (
    ACLSHMEMCmpOp,
    ACLSHMEMSignalOp,
)

pi_u64_t = tl.core.pointer_type(tl.core.dtype("uint64"))
pi_i32_t = tl.core.pointer_type(tl.core.dtype("int32"))

void_ptr = core.pointer_type(core.void)

def _check_enum_value(value, enum_cls: type, param_name: str, op_name: str) -> None:
    # Triton's `constexpr` wraps the actual Python value;
    # dict lookup would miss it. if constexpr, unwrap first.
    raw = value.value if isinstance(value, core.constexpr) else value
    try:
        enum_cls(raw)
    except ValueError:
        valid = ", ".join(f"{m.name}={m.value}" for m in enum_cls)
        raise ValueError(
            f"{op_name}: parameter '{param_name}' got invalid value {raw!r} "
            f"(type {type(raw).__name__}). Valid values are: {valid}."
        ) from None

# The subset of dtypes supported by Ascend SHMEM RMA ops.
RMA_DTYPES = [
    "fp16",
    "fp32",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "bf16",
]

DTYPE_TO_KERNEL_SUFFIX = {
    "fp16": "half",
    "fp32": "float",
    "int8": "int8",
    "int16": "int16",
    "int32": "int32",
    "int64": "int64",
    "uint8": "uint8",
    "uint16": "uint16",
    "uint32": "uint32",
    "uint64": "uint64",
    "bf16": "bfloat16",
}


def _pointer_type_hash(self):
    return hash((self.name, self.element_ty, "tt_ptr"))


def patch_hash_method_for_pointer_type():
    elem_dtype_list = (
        tl.core.dtype.SINT_TYPES
        + tl.core.dtype.UINT_TYPES
        + tl.core.dtype.FP_TYPES
        + tl.core.dtype.OTHER_TYPES
    )
    for elem_dtype in elem_dtype_list:
        ptr_ty = type(tl.core.pointer_type(tl.core.dtype(elem_dtype)))
        ptr_ty.__hash__ = _pointer_type_hash


# Keep pointer_type hashable for Triton extern signature dict keys.
patch_hash_method_for_pointer_type()


def _set_attr(call, attrs: dict[str, str], _semantic=None):
    for key, value in attrs.items():
        handle_attr = _semantic.builder.get_string_attr(value)
        call.handle.set_attr(key, handle_attr)
    return call


def _mark_core_type(call, core_type: str, _semantic=None):
    return _set_attr(call, {"distributed.core_type": core_type}, _semantic)


@core.extern
def my_pe(_semantic=None):
    call = extern_call(
        "libshmem_device",
        "",
        [],
        {
            (): ("aclshmem_my_pe", core.dtype("int32")),
        },
        is_pure=True,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "cube_or_vector", _semantic)


@core.extern
def n_pes(_semantic=None):
    call = extern_call(
        "libshmem_device",
        "",
        [],
        {
            (): ("aclshmem_n_pes", core.dtype("int32")),
        },
        is_pure=True,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "cube_or_vector", _semantic)


@core.extern
def team_my_pe(team, _semantic=None):
    call = extern_call(
        "libshmem_device",
        "",
        [tl.cast(team, tl.int32, _semantic=_semantic)],
        {
            (tl.int32,): ("aclshmem_team_my_pe", core.dtype("int32")),
        },
        is_pure=True,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "cube_or_vector", _semantic)


@core.extern
def team_n_pes(team, _semantic=None):
    call = extern_call(
        "libshmem_device",
        "",
        [tl.cast(team, tl.int32, _semantic=_semantic)],
        {
            (tl.int32,): ("aclshmem_team_n_pes", core.dtype("int32")),
        },
        is_pure=True,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "cube_or_vector", _semantic)


@core.extern
def team_translate_pe(src_team, pe_in_src_team, dest_team, _semantic=None):
    call = extern_call(
        "libshmem_device",
        "",
        [
            tl.cast(src_team, tl.int32, _semantic=_semantic),
            tl.cast(pe_in_src_team, tl.int32, _semantic=_semantic),
            tl.cast(dest_team, tl.int32, _semantic=_semantic),
        ],
        {
            (tl.int32, tl.int32, tl.int32): (
                "aclshmem_team_translate_pe",
                core.dtype("int32"),
            ),
        },
        is_pure=True,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "cube_or_vector", _semantic)


@core.extern
def team_pe_mapping(team, pe, _semantic=None):
    call = extern_call(
        "libshmem_device",
        "",
        [
            tl.cast(team, tl.int32, _semantic=_semantic),
            tl.cast(pe, tl.int32, _semantic=_semantic),
        ],
        {
            (tl.int32, tl.int32): (
                "aclshmem_team_pe_mapping",
                core.dtype("int32"),
            ),
        },
        is_pure=True,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "cube_or_vector", _semantic)


@core.extern
def int_p(dest, value, pe, _semantic=None):
    # force have a return value, even not used.
    call = extern_call(
        "libshmem_device",
        "",
        [dest, value, pe],
        {
            (
                core.pointer_type(core.dtype("int32")),
                core.dtype("int32"),
                core.dtype("int32"),
            ): (
                "aclshmem_int32_p",
                (),
            ),  # void return type
        },
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "cube_or_vector", _semantic)


# Integer types instantiated by the scalar atomic template wrappers.
ATOMIC_DTYPES = ("int32", "uint32", "int64", "uint64")
ATOMIC_ADD_DTYPES = ("int8", "int16", "bf16", "fp16", "int32", "fp32")


@core.extern
def g(source, pe, _semantic=None):
    """Read a scalar from symmetric memory on the source PE."""
    call = extern_call(
        "libshmem_device",
        "",
        [source, tl.cast(pe, tl.int32, _semantic=_semantic)],
        {
            (core.pointer_type(core.dtype(dtype)), tl.int32): (
                f"aclshmem_g_{DTYPE_TO_KERNEL_SUFFIX[dtype]}",
                core.dtype(dtype),
            )
            for dtype in RMA_DTYPES
        },
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "cube_or_vector", _semantic)


def _atomic_impl(
    dest, values, pe, op, dtypes=ATOMIC_DTYPES, returns_value=True, _semantic=None
):
    # Cast scalar operands to the pointee type so Python literals also select
    # the correct signedness and width. The signature map rejects unsupported
    # pointee types before emitting a call to a nonexistent wrapper.
    dtype = dest.dtype.element_ty
    call = extern_call(
        "libshmem_device",
        "",
        [dest]
        + [tl.cast(value, dtype, _semantic=_semantic) for value in values]
        + [tl.cast(pe, tl.int32, _semantic=_semantic)],
        {
            (core.pointer_type(core.dtype(dtype)),)
            + (core.dtype(dtype),) * len(values)
            + (tl.int32,): (
                f"{op}_{DTYPE_TO_KERNEL_SUFFIX[dtype]}",
                core.dtype(dtype) if returns_value else (),
            )
            for dtype in dtypes
        },
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "vector", _semantic)


@core.extern
def atomic_add(dest, value, pe, _semantic=None):
    return _atomic_impl(
        dest,
        (value,),
        pe,
        "aclshmem_atomic_add",
        dtypes=ATOMIC_ADD_DTYPES,
        returns_value=False,
        _semantic=_semantic,
    )


@core.extern
def atomic_fetch_add(dest, value, pe, _semantic=None):
    return _atomic_impl(
        dest, (value,), pe, "aclshmem_atomic_fetch_add", _semantic=_semantic
    )


@core.extern
def atomic_inc(dest, pe, _semantic=None):
    return _atomic_impl(
        dest, (), pe, "aclshmem_atomic_inc", returns_value=False, _semantic=_semantic
    )


@core.extern
def atomic_fetch_inc(dest, pe, _semantic=None):
    return _atomic_impl(dest, (), pe, "aclshmem_atomic_fetch_inc", _semantic=_semantic)


@core.extern
def atomic_and(dest, value, pe, _semantic=None):
    return _atomic_impl(
        dest,
        (value,),
        pe,
        "aclshmem_atomic_and",
        returns_value=False,
        _semantic=_semantic,
    )


@core.extern
def atomic_or(dest, value, pe, _semantic=None):
    return _atomic_impl(
        dest,
        (value,),
        pe,
        "aclshmem_atomic_or",
        returns_value=False,
        _semantic=_semantic,
    )


@core.extern
def atomic_xor(dest, value, pe, _semantic=None):
    return _atomic_impl(
        dest,
        (value,),
        pe,
        "aclshmem_atomic_xor",
        returns_value=False,
        _semantic=_semantic,
    )


@core.extern
def atomic_fetch_and(dest, value, pe, _semantic=None):
    return _atomic_impl(
        dest, (value,), pe, "aclshmem_atomic_fetch_and", _semantic=_semantic
    )


@core.extern
def atomic_fetch_or(dest, value, pe, _semantic=None):
    return _atomic_impl(
        dest, (value,), pe, "aclshmem_atomic_fetch_or", _semantic=_semantic
    )


@core.extern
def atomic_fetch_xor(dest, value, pe, _semantic=None):
    return _atomic_impl(
        dest, (value,), pe, "aclshmem_atomic_fetch_xor", _semantic=_semantic
    )


@core.extern
def atomic_fetch(dest, pe, _semantic=None):
    return _atomic_impl(dest, (), pe, "aclshmem_atomic_fetch", _semantic=_semantic)


@core.extern
def atomic_set(dest, value, pe, _semantic=None):
    return _atomic_impl(
        dest,
        (value,),
        pe,
        "aclshmem_atomic_set",
        dtypes=ATOMIC_DTYPES + ("fp32",),
        returns_value=False,
        _semantic=_semantic,
    )


@core.extern
def atomic_swap(dest, value, pe, _semantic=None):
    return _atomic_impl(
        dest,
        (value,),
        pe,
        "aclshmem_atomic_swap",
        dtypes=ATOMIC_DTYPES + ("fp32",),
        _semantic=_semantic,
    )


@core.extern
def atomic_compare_swap(dest, cond, value, pe, _semantic=None):
    return _atomic_impl(
        dest, (cond, value), pe, "aclshmem_atomic_compare_swap", _semantic=_semantic
    )


@core.extern
def remote_ptr(local_ptr, pe, _semantic=None):
    call = extern_call(
        "libshmem_device",
        "",
        [local_ptr, pe],
        {
            (core.pointer_type(core.dtype(core_dtype)), core.dtype(pe_dtype)): (
                "aclshmem_ptr",
                core.pointer_type(core.dtype(core_dtype)),  # of the same dtype
            )
            for core_dtype in core.dtype.SINT_TYPES
            + core.dtype.UINT_TYPES
            + core.dtype.FP_TYPES
            + core.dtype.OTHER_TYPES
            for pe_dtype in ["int32", "uint32"]
        },
        is_pure=True,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "cube_or_vector", _semantic)


@core.extern
def barrier_all(_semantic=None):
    call = extern_call(
        "libshmem_device",
        "",
        [],
        {
            (): ("aclshmem_barrier_all", ()),
        },
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "cube_and_vector", _semantic)


@core.extern
def barrier_all_vec(_semantic=None):
    call = extern_call(
        "libshmem_device",
        "",
        [],
        {
            (): ("aclshmemx_barrier_all_vec", ()),
        },
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "vector", _semantic)


@core.extern
def barrier(team, _semantic=None):
    call = extern_call(
        "libshmem_device",
        "",
        [tl.cast(team, tl.int32, _semantic=_semantic)],
        {
            (tl.int32,): ("aclshmem_barrier", ()),
        },
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "cube_and_vector", _semantic)


@core.extern
def barrier_vec(team, _semantic=None):
    call = extern_call(
        "libshmem_device",
        "",
        [tl.cast(team, tl.int32, _semantic=_semantic)],
        {
            (tl.int32,): ("aclshmemx_barrier_vec", ()),
        },
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "vector", _semantic)


@core.extern
def sync(team, _semantic=None):
    call = extern_call(
        "libshmem_device",
        "",
        [tl.cast(team, tl.int32, _semantic=_semantic)],
        {(tl.int32,): ("aclshmem_sync", ())},
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "cube_and_vector", _semantic)


@core.extern
def sync_all(_semantic=None):
    call = extern_call(
        "libshmem_device",
        "",
        [],
        {(): ("aclshmem_sync_all", ())},
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "cube_and_vector", _semantic)


@core.extern
def sync_vec(team, _semantic=None):
    call = extern_call(
        "libshmem_device",
        "",
        [tl.cast(team, tl.int32, _semantic=_semantic)],
        {(tl.int32,): ("aclshmemx_sync_vec", ())},
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "vector", _semantic)


@core.extern
def sync_vec_all(_semantic=None):
    call = extern_call(
        "libshmem_device",
        "",
        [],
        {(): ("aclshmemx_sync_vec_all", ())},
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "vector", _semantic)


@core.extern
def _rma_mem_impl(dest, source, elem_size, pe, op: core.constexpr, _semantic=None):
    call = extern_call(
        "libshmem_device",
        "",
        [
            dest,
            source,
            tl.cast(elem_size, tl.uint32, _semantic=_semantic),
            tl.cast(pe, tl.int32, _semantic=_semantic),
        ],
        {
            (
                core.pointer_type(core.dtype(core_dtype)),
                core.pointer_type(core.dtype(core_dtype)),
                tl.uint32,
                tl.int32,
            ): (
                f"aclshmem_{op.value}_{DTYPE_TO_KERNEL_SUFFIX[core_dtype]}",
                (),
            )
            for core_dtype in RMA_DTYPES
        },
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "vector", _semantic)


@core.extern
def getmem(dest, source, bytes, pe, _semantic=None):
    return _rma_mem_impl(dest, source, bytes, pe, core.constexpr("getmem"), _semantic=_semantic)


@core.extern
def putmem(dest, source, bytes, pe, _semantic=None):
    return _rma_mem_impl(dest, source, bytes, pe, core.constexpr("putmem"), _semantic=_semantic)


@core.extern
def getmem_nbi(dest, source, bytes, pe, qp_id=0, _semantic=None):
    return _rma_mem_impl(dest, source, bytes, pe, core.constexpr("getmem_nbi"), _semantic=_semantic)


@core.extern
def putmem_nbi(dest, source, bytes, pe, qp_id=0, _semantic=None):
    return _rma_mem_impl(dest, source, bytes, pe, core.constexpr("putmem_nbi"), _semantic=_semantic)


@core.extern
def udma_put_nbi(dest, source, num_elements, pe, _semantic=None):
    """Submit an element-counted PIPE_S UDMA put without a UB buffer."""
    call = extern_call(
        "libshmem_device",
        "",
        [
            dest,
            source,
            tl.cast(num_elements, tl.uint32, _semantic=_semantic),
            tl.cast(pe, tl.int32, _semantic=_semantic),
        ],
        {
            (
                core.pointer_type(core.dtype(core_dtype)),
                core.pointer_type(core.dtype(core_dtype)),
                tl.uint32,
                tl.int32,
            ): (
                f"aclshmemi_udma_put_nbi_{DTYPE_TO_KERNEL_SUFFIX[core_dtype]}",
                (),
            )
            for core_dtype in RMA_DTYPES
        },
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "vector", _semantic)


@core.extern
def udma_put_signal_nbi(
    dest,
    source,
    num_elements,
    sig_addr,
    signal,
    pe,
    _semantic=None,
):
    """Submit a PIPE_S UDMA request with a uint64 signal address and value."""
    call = extern_call(
        "libshmem_device",
        "",
        [
            dest,
            source,
            tl.cast(num_elements, tl.uint32, _semantic=_semantic),
            sig_addr,
            tl.cast(signal, tl.uint64, _semantic=_semantic),
            tl.cast(pe, tl.int32, _semantic=_semantic),
        ],
        {
            (
                core.pointer_type(core.dtype(core_dtype)),
                core.pointer_type(core.dtype(core_dtype)),
                tl.uint32,
                pi_u64_t,
                tl.uint64,
                tl.int32,
            ): (
                f"aclshmemx_udma_put_signal_nbi_{DTYPE_TO_KERNEL_SUFFIX[core_dtype]}",
                (),
            )
            for core_dtype in RMA_DTYPES
        },
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "vector", _semantic)


@core.extern
def _putmem_signal_impl(dest, source, nbytes, sig_addr, signal, sig_op, pe, op: core.constexpr, _semantic=None):
    _check_enum_value(sig_op, ACLSHMEMSignalOp, "sig_op", op.value)
    call = extern_call(
        "libshmem_device",
        "",
        [
            dest,
            source,
            tl.cast(nbytes, tl.uint32, _semantic=_semantic),
            sig_addr,
            tl.cast(signal, tl.int32, _semantic=_semantic),
            tl.cast(sig_op, tl.int32, _semantic=_semantic),
            tl.cast(pe, tl.int32, _semantic=_semantic),
        ],
        {
            (
                core.pointer_type(core.dtype(core_dtype)),
                core.pointer_type(core.dtype(core_dtype)),
                tl.uint32,
                core.pointer_type(core.dtype("int32")),
                tl.int32,
                tl.int32,
                tl.int32,
            ): (
                f"aclshmem_{op.value}_{DTYPE_TO_KERNEL_SUFFIX[core_dtype]}",
                (),
            )
            for core_dtype in RMA_DTYPES
        },
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "vector", _semantic)


@core.extern
def putmem_signal(dest, source, nbytes, sig_addr, signal, sig_op, pe, _semantic=None):
    return _putmem_signal_impl(
        dest,
        source,
        nbytes,
        sig_addr,
        signal,
        sig_op,
        pe,
        core.constexpr("putmem_signal"),
        _semantic=_semantic,
    )


@core.extern
def putmem_signal_nbi(dest, source, nbytes, sig_addr, signal, sig_op, pe, _semantic=None):
    return _putmem_signal_impl(
        dest,
        source,
        nbytes,
        sig_addr,
        signal,
        sig_op,
        pe,
        core.constexpr("putmem_signal_nbi"),
        _semantic=_semantic,
    )


@core.extern
def signal_op(sig_addr, signal, sig_op, pe, _semantic=None):
    _check_enum_value(sig_op, ACLSHMEMSignalOp, "sig_op", "signal_op")
    call = extern_call(
        "libshmem_device",
        "",
        [
            sig_addr,
            tl.cast(signal, tl.int32, _semantic=_semantic),
            tl.cast(sig_op, tl.int32, _semantic=_semantic),
            tl.cast(pe, tl.int32, _semantic=_semantic),
        ],
        {
            (pi_i32_t, tl.int32, tl.int32, tl.int32): (
                "aclshmemx_signal_op",
                (),
            ),
        },
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "cube_or_vector", _semantic)


@core.extern
def signal_wait_until(sig_addr, cmp_, cmp_val, _semantic=None):
    _check_enum_value(cmp_, ACLSHMEMCmpOp, "cmp_", "signal_wait_until")
    call = extern_call(
        "libshmem_device",
        "",
        [
            sig_addr,
            tl.cast(cmp_, tl.int32, _semantic=_semantic),
            tl.cast(cmp_val, tl.int32, _semantic=_semantic),
        ],
        {
            (pi_i32_t, tl.int32, tl.int32): (
                "aclshmem_signal_wait_until",
                tl.int32,
            ),
        },
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "cube_or_vector", _semantic)


@core.extern
def quiet(_semantic=None):
    call = extern_call(
        "libshmem_device",
        "",
        [],
        {
            (): ("aclshmem_quiet", ()),
        },
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "cube_or_vector", _semantic)


@core.extern
def udma_quiet(pe, _semantic=None):
    """Wait for UDMA work previously submitted to one destination PE."""
    call = extern_call(
        "libshmem_device",
        "",
        [tl.cast(pe, tl.int32, _semantic=_semantic)],
        {
            (tl.int32,): ("aclshmemx_udma_quiet", ()),
        },
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "vector", _semantic)


@core.extern
def fence(_semantic=None):
    call = extern_call(
        "libshmem_device",
        "",
        [],
        {
            (): ("aclshmem_fence", ()),
        },
        is_pure=False,
        _semantic=_semantic,
    )
    return _mark_core_type(call, "cube_or_vector", _semantic)
