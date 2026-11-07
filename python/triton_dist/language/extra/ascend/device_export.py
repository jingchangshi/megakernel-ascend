"""Calls to prebuilt TA device functions."""

from triton.language import core as tlc, str_to_ty
from triton.language.core import builtin


@builtin
def extern_call_prebuilt_ta(function, args, bind_sub_block=-1, _semantic=None):
    """Generate an external call with scalar arguments and no return value.

    bind_sub_block=-1 adds no caller-side binding; 0/1 runs the call only on
    Vector subblock 0/1. Cube and mixed exports require -1 so all participating
    cores reach the call.
    Use 1 to restrict a pure-vector call to subblock 1.

    """
    from triton_dist.tools.ascend_exports import DeviceFunction

    function = tlc._unwrap_if_constexpr(function)
    bind_sub_block = tlc._unwrap_if_constexpr(bind_sub_block)
    if not isinstance(function, DeviceFunction):
        raise TypeError(f"Expected a DeviceFunction, got {type(function).__name__}")
    if type(bind_sub_block) is not int or bind_sub_block not in (-1, 0, 1):
        raise ValueError("bind_sub_block must be -1, 0 or 1")
    if function.mode != "aiv" and bind_sub_block != -1:
        raise ValueError("Cube and mixed exports require bind_sub_block=-1")
    if len(args) != len(function.signature):
        raise ValueError(f"{function.symbol} expects {len(function.signature)} arguments, got {len(args)}")
    operands = []
    for arg, ty in zip(args, function.signature):
        value = _semantic.to_tensor(arg)
        # A block is a tensor tile (e.g. tl.arange), which the scalar ABI cannot pass.
        if value.type.is_block():
            raise ValueError("Cannot pass a tensor tile to a prebuilt TA function; pass a scalar value or GM pointer")
        operands.append(_semantic.cast(value, str_to_ty(ty, None)).handle)
    builder = _semantic.builder

    def emit():
        op = builder.create_extern_call("megakernel_op", "", function.symbol, operands, [], False)
        # The exported mode determines which cores execute the call.
        core = {"mix": "cube_and_vector", "aic": "cube", "aiv": "vector"}[function.mode]
        op.set_attr("distributed.core_type", builder.get_string_attr(core))
        op.set_attr("distributed.prebuilt_compute", builder.get_unit_attr())
        op.set_attr("already_sub_block_bound", builder.get_unit_attr())

    if bind_sub_block == -1:
        emit()
        return
    # bind the required subblock
    subblock = tlc.tensor(builder.create_get_sub_vec_id(), tlc.int64)
    condition = _semantic.equal(subblock, _semantic.to_tensor(bind_sub_block))
    branch = builder.create_if_op([], condition.handle, False)
    insertion_point = builder.get_insertion_point()
    builder.set_insertion_point_to_start(branch.get_then_block())
    try:
        emit()
    finally:
        builder.restore_insertion_point(insertion_point)
