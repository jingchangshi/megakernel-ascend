# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tail-axis OCP MX quantization of contiguous BF16 rows on Ascend 950."""

import triton
import triton.language as tl
import triton.extension.buffer.language as bl
import triton.language.extra.cann.extension as al
import triton.language.extra.tla as tla
from triton.language.core import builtin

from ..dynamic_mx_quant_config import MAX_UB_GROUPS


# OCP MX (scaleAlg=0) on bf16 / FP8-E4M3FN geometry and bit patterns.
MX_BLOCK_SIZE = tl.constexpr(32)  # elements per MX block == per scale byte
MX_EMAX = tl.constexpr(8)  # FP8 E4M3FN emax; shared_exp = exp - bias - emax
MX_SCALE_BYTE_BIAS = tl.constexpr(127)  # E8M0 byte = shared_exp + bias
MX_SCALE_BYTE_NAN = tl.constexpr(255)  # E8M0 invalid marker (all-ones byte)
MX_EXP_MIN = tl.constexpr(-127)  # E8M0 shared_exp clamp bounds
MX_EXP_MAX = tl.constexpr(127)
MX_PAIR_ELEMS = tl.constexpr(64)  # elems per pair-packed scale pair (2 bytes)
MX_UB_GROUP_LIMIT = tl.constexpr(MAX_UB_GROUPS)
MX_SCALE_PAIR_DIM = tl.constexpr(2)  # scale schema {.., scaleDim, 2}
BF16_MANT_BITS = tl.constexpr(7)  # bf16 mantissa bits == exp-field shift
BF16_EXP_BIAS = tl.constexpr(127)  # bf16 exponent bias
BF16_EXP_ALL_ONES = tl.constexpr(0xFF)  # exponent field all ones: NaN/Inf
FP8_E4M3FN_MAX = tl.constexpr(448.0)  # E4M3FN max finite (saturation bound)
BF16_ONE_BITS = tl.constexpr(0x7F00)  # reciprocal exponent subtraction base
BF16_2POW_M127_BITS = tl.constexpr(0x0040)  # bf16 bits of 2^-127
BF16_NAN_BITS = tl.constexpr(0x7F81)  # bf16 NaN recipScale (ops-nn 0x7F81)


@builtin
def _mx_init_tla(anchor, _semantic=None):
    from triton._C.libtriton.ascend import ir
    from triton.language.extra.tla.builder import setup_unified_builder

    builder = _semantic.builder
    if not hasattr(builder, "create_simd_group_reduce"):
        setup_unified_builder(builder, ir.tla_builder(anchor.handle.get_context(), builder.options.arch))


@builtin
def _mx_ub(buf, _semantic=None):
    return tla.buffer(buf.handle, tla.buffer_type(tuple(buf.shape), buf.dtype, "ub"))


@triton.jit
def _mx_quant_tile(x, y, scales, count, groups, WIDTH: tl.constexpr, PAD: tl.constexpr):
    _mx_init_tla(x)
    slots: tl.constexpr = max(128, WIDTH // MX_BLOCK_SIZE)
    elems = tl.arange(0, WIDTH)
    scale_ids = tl.arange(0, slots)
    if PAD:
        data = tl.load(x + elems, elems < count, other=0)
    else:
        data = tl.load(x + elems, elems < count)
    source = _mx_ub(bl.to_buffer(data, al.ascend_address_space.UB))
    output_buf = bl.alloc(tl.uint8, [WIDTH], al.ascend_address_space.UB)
    scale_buf = bl.alloc(tl.uint8, [slots], al.ascend_address_space.UB)
    output = _mx_ub(output_buf)
    scale_ub = _mx_ub(scale_buf)
    maxima_ub = tla.alloc((slots,), tl.uint16)
    inverse_ub = tla.alloc((slots,), tl.uint32)

    ids_ub = _mx_ub(bl.to_buffer(tl.arange(0, 128).to(tl.uint16), al.ascend_address_space.UB))
    with tla.scope.simd():
        exp_mask = tla.simd.vdup(0x7F80, tl.uint16)
        low_eight = tla.simd.pset(16, "VL8")
        store_sixteen = tla.simd.pset(16, "VL16")
        lanes = tla.simd.vlds(ids_ub[0])
        even_ids = tla.simd.vshls(lanes, 1)
        odd_ids = tla.simd.vadds(even_ids, 1)
        repeat_eight = tla.simd.vand(lanes, tla.simd.vdup(7, tl.uint16))
        for strip in range(tl.cdiv(groups, 16)):
            first_eight = tla.simd.vdup(0, tl.uint16)
            for half in tl.static_range(2):
                offset = strip * 512 + half * 256
                # Gather the same even and odd values as DINTLV_B16.
                left = tla.simd.vgather(source[offset], even_ids)
                right = tla.simd.vgather(source[offset], odd_ids)
                even = tla.simd.vand(tla.simd.vbitcast(left, "uint16"), exp_mask)
                odd = tla.simd.vand(tla.simd.vbitcast(right, "uint16"), exp_mask)
                reduced = tla.simd.vcgmax(tla.simd.vmax(even, odd))
                if half == 0:
                    first_eight = reduced
                else:
                    high_eight = tla.simd.vselr(reduced, repeat_eight)
                    packed = tla.simd.vsel(low_eight, first_eight, high_eight)
                    tla.simd.vsts(maxima_ub[strip * 16], packed, dist="NORM_B16", mask=store_sixteen)

    with tla.scope.simd():
        zero = tla.simd.vdup(0, tl.uint32)
        emax = tla.simd.vdup(MX_EMAX << BF16_MANT_BITS, tl.uint32)
        bias = tla.simd.vdup(BF16_ONE_BITS, tl.uint32)
        nan = tla.simd.vdup(BF16_NAN_BITS, tl.uint32)
        for strip in range(tl.cdiv(groups, 64)):
            offset = strip * 64
            packed = tla.simd.vlds(maxima_ub[offset], dist="UNPK_B16")
            maxima = tla.simd.vunpack(packed, tl.uint32)
            shared = tla.simd.vsub(tla.simd.vmax(maxima, emax), emax)
            invalid = tla.simd.vcmps(maxima, 0x7F80, op=tla.simd.CMP.EQ)
            scale = tla.simd.vsel(
                invalid, tla.simd.vdup(MX_SCALE_BYTE_NAN, tl.uint32), tla.simd.vshrs(shared, BF16_MANT_BITS))
            inverse = tla.simd.vsel(invalid, nan, tla.simd.vsub(bias, shared))
            inverse = tla.simd.vsel(tla.simd.vcmp(maxima, zero, op=tla.simd.CMP.EQ), zero, inverse)
            tla.simd.vsts(scale_ub[offset], scale, dist="PK4_B32")
            tla.simd.vsts(inverse_ub[offset], tla.simd.vshls(inverse, 16), dist="NORM_B32")

    with tla.scope.simd():
        lanes = tla.simd.vbitcast(tla.simd.vci(0), "uint32")
        group_lanes = tla.simd.vshls(tla.simd.vshrs(lanes, 5), 3)
        for segment in range(tl.cdiv(groups, 8)):
            reciprocals = tla.simd.vlds(inverse_ub[segment * 8], dist="E2B_B32")
            for part in tl.static_range(4):
                pos = segment * 256 + part * 64
                inverse = tla.simd.vselr(reciprocals, tla.simd.vadds(group_lanes, part * 16))
                values = tla.simd.vlds(source[pos], dist="UNPK_B16")
                # Multiplying by a power of two preserves a BF16 significand.
                # BF16 underflow can only change values that round to FP8 zero.
                scaled = tla.simd.vmul(tla.simd.vcvt(values, tl.float32), tla.simd.vbitcast(inverse, "fp32"))
                fp8 = tla.simd.vcvt(scaled, tl.float8e4nv, sat=True)
                invalid = tla.simd.vcmps(inverse, BF16_NAN_BITS << 16, op=tla.simd.CMP.EQ)
                bits = tla.simd.vsel(invalid, tla.simd.vdup(0x7F, tl.uint32), tla.simd.vbitcast(fp8, "uint32"))
                tla.simd.vsts(output[pos], bits, dist="PK4_B32")

    tl.store(y + elems, bl.to_tensor(output_buf), elems < count)
    tl.store(scales + scale_ids, bl.to_tensor(scale_buf), scale_ids < groups)


@triton.jit
def dynamic_mx_quant_rows_compute(ios, args, tileid, tilecnt, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Quantize the row window assigned to this 2D or 3D task."""
    with al.scope(core_mode="vector"):
        _mx_init_tla(args)
        tla.set_ctrl(False, 60)
        params = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        m = tl.load(params)
        n = tl.load(params + 1).to(tl.int64)
        tile_rows = tl.load(params + 2)
        pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        x = tl.load(pointers).to(tl.pointer_type(tl.bfloat16))
        y = tl.load(pointers + 1).to(tl.pointer_type(tl.uint8))
        scales = tl.load(pointers + 2).to(tl.pointer_type(tl.uint8))
        first = tileid.to(tl.int64) * tile_rows
        rows = tl.minimum(m - first, tile_rows).to(tl.int32)
        stride = (MX_SCALE_PAIR_DIM * tl.cdiv(n, MX_PAIR_ELEMS)).to(tl.int32)
        width: tl.constexpr = BLOCK_M * BLOCK_N
        capacity: tl.constexpr = min(MX_UB_GROUP_LIMIT, width // MX_BLOCK_SIZE)
        if rows > 0 and n > 0:
            if n % MX_PAIR_ELEMS == 0 and stride <= capacity:
                # Consecutive complete rows fit the same compact UB layout.
                row_loops = tl.cdiv(rows, capacity // stride)
                rows_per_chunk = tl.cdiv(rows, row_loops)
                for chunk in range(row_loops):
                    row = chunk * rows_per_chunk
                    live_rows = tl.minimum(rows - row, rows_per_chunk)
                    data_offset = (first + row) * n
                    scale_offset = (first + row) * stride
                    _mx_quant_tile(x + data_offset, y + data_offset, scales + scale_offset,
                                   live_rows * stride * MX_BLOCK_SIZE, live_rows * stride, width, False)
            else:
                # Balance column windows and start each on a scale pair.
                # A row's padding may only contribute to that row's scales.
                col_loops = tl.cdiv(stride, capacity)
                groups_per_chunk = 2 * tl.cdiv(stride, 2 * col_loops)
                for row in range(rows):
                    for chunk in range(col_loops):
                        start = chunk.to(tl.int64) * groups_per_chunk
                        live = tl.minimum(stride - start, groups_per_chunk).to(tl.int32)
                        count = tl.minimum(n - start * MX_BLOCK_SIZE, live * MX_BLOCK_SIZE).to(tl.int32)
                        data_offset = (first + row) * n + start * MX_BLOCK_SIZE
                        scale_offset = (first + row) * stride + start
                        _mx_quant_tile(x + data_offset, y + data_offset, scales + scale_offset,
                                       count, live, width, True)
