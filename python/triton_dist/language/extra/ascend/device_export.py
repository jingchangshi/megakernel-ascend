"""Calls to prebuilt TA device functions."""

from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING
import hashlib

from triton.language import core as tlc, str_to_ty
from triton.language.core import builtin

if TYPE_CHECKING:
    from triton.backends.ascend.device_object import DeviceObject


@dataclass(frozen=True)
class DeviceFunction:
    """A callable TA object pinned to the bytes used by the dispatch cache."""

    library: "DeviceObject"
    mode: str  # Registered placement: "aic", "aiv" or "mix".
    arch: str  # Ascend architecture the export was compiled for. Must match the caller.
    content_hash: str = field(init=False)

    def __post_init__(self):
        from triton.backends.ascend.device_object import cache_import

        expected = ("aic", "aiv") if self.mode == "mix" else (self.mode,)
        cores = tuple(v.core for v in self.library.variants)
        if cores != expected:
            raise ValueError(f"{self.symbol}: object has cores {cores}, expected {expected}")
        digest, path = cache_import(self.library)
        object.__setattr__(self, "library", replace(self.library, object_file=Path(path)))
        object.__setattr__(self, "content_hash", digest)

    @property
    def symbol(self):
        return self.library.symbol


@cache
def register_mk_op(function):
    """Register each core variant."""
    import triton.language.extra.cann.extension as al

    identity = hashlib.sha256(repr(function).encode()).hexdigest()[:20]
    names = []
    for variant in function.library.variants:
        core, symbol = variant.core, variant.symbol
        if not symbol.startswith("_mlir_ciface_"):
            raise ValueError(f"Unsupported scalar custom-op symbol: {symbol}")
        name = f"ta_export_{identity}_{core}"
        op = type(name, (), {
            "core": al.CORE.CUBE if core == "aic" else al.CORE.VECTOR,
            "pipe": al.PIPE.PIPE_S,
            "mode": al.MODE.SIMD,
            "symbol": symbol.removeprefix("_mlir_ciface_"),
            "object_file": function.library.object_file,
            "auto_bind_sub_block": False,
        })
        al.register_custom_op(op)
        names.append(name)
    return tuple(names)


@builtin
def mk_dispatch_arm_call(function, args, bind_sub_block=-1, _semantic=None):
    """Call the TA core variants for one MK dispatch arm with scalars or GM addresses.

    The caller handles pipeline completion and joins the cores after a mixed call.
    """
    import triton.language.extra.cann.extension as al
    function = tlc._unwrap_if_constexpr(function)
    bind_sub_block = tlc._unwrap_if_constexpr(bind_sub_block)
    if not isinstance(function, DeviceFunction):
        raise TypeError(f"Expected a DeviceFunction, got {type(function).__name__}")
    if function.arch != _semantic.builder.options.target_arch:
        raise ValueError(f"{function.symbol} targets {function.arch}, caller targets "
                         f"{_semantic.builder.options.target_arch}")
    if type(bind_sub_block) is not int or bind_sub_block not in (-1, 0, 1):
        raise ValueError("bind_sub_block must be -1, 0 or 1")
    if function.mode != "aiv" and bind_sub_block != -1:
        raise ValueError("Cube and mixed exports require bind_sub_block=-1")
    signature = function.library.signature
    if len(args) != len(signature):
        raise ValueError(f"{function.symbol} expects {len(signature)} arguments, got {len(args)}")
    operands = []
    for arg, ty in zip(args, signature):
        value = _semantic.to_tensor(arg)
        if value.type.is_block():
            raise ValueError("Cannot pass a tensor tile to a prebuilt TA function; pass a scalar value or GM pointer")
        operands.append(_semantic.cast(value, str_to_ty(ty, None)))

    def emit():
        for name in register_mk_op(function):
            al.custom_semantic(name, *operands, _semantic=_semantic)

    # -1 runs on every subblock that reaches the call. Values 0 and 1
    # restrict a vector call to the selected subblock.
    if bind_sub_block == -1:
        emit()
        return
    builder = _semantic.builder
    subblock = tlc.tensor(builder.create_get_sub_vec_id(), tlc.int64)
    condition = _semantic.equal(subblock, _semantic.to_tensor(bind_sub_block))
    branch = builder.create_if_op([], condition.handle, False)
    insertion_point = builder.get_insertion_point()
    builder.set_insertion_point_to_start(branch.get_then_block())
    try:
        emit()
    finally:
        builder.restore_insertion_point(insertion_point)
