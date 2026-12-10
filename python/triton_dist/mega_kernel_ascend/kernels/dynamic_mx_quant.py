# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tail-axis OCP MX quantization of contiguous BF16 rows on Ascend 950."""

import triton.language as tl
import triton.language.extra.tla as tla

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


@tla.jit
def dynamic_mx_quant_rows_compute(ios, args, tileid, tilecnt, BLOCK_M: tl.constexpr,
                                  BLOCK_N: tl.constexpr, COLS: tl.constexpr = 0):
    """Quantize the row window assigned to this 2D or 3D task."""
    with tla.scope.vector():
        tla.set_ctrl(False, 60)
        params = args.to(tl.pointer_type(tl.int32))
        m = tla.load_scalar(tla.view(params, (1,)))
        n = COLS if COLS else tla.load_scalar(tla.view(params + 1, (1,))).to(tl.int64)
        tile_rows = tla.load_scalar(tla.view(params + 2, (1,)))
        pointers = ios.to(tl.pointer_type(tl.int64))
        x_base = tla.load_scalar(tla.view(pointers, (1,))).to(tl.pointer_type(tl.uint16))
        y_address = tla.load_scalar(tla.view(pointers + 1, (1,)))
        scale_base = tla.load_scalar(tla.view(pointers + 2, (1,))).to(tl.pointer_type(tl.uint8))
        first = tileid.to(tl.int64) * tile_rows
        rows = tl.minimum(m - first, tile_rows).to(tl.int32)
        stride = MX_SCALE_PAIR_DIM * tl.cdiv(n, MX_PAIR_ELEMS)
        width: tl.constexpr = BLOCK_M * BLOCK_N
        capacity: tl.constexpr = min(MX_UB_GROUP_LIMIT, width // MX_BLOCK_SIZE)
        slots: tl.constexpr = max(128, width // MX_BLOCK_SIZE)
        source = tla.alloc((width,), tl.uint16)
        maxima = tla.alloc((slots // 2,), tl.uint32)
        inverse = tla.alloc((slots,), tl.uint16)
        scale_bytes = tla.alloc((slots,), tl.uint8)
        packed = tla.alloc((width // 4,), tl.uint32)
        tla.annotate_multi_buffer(source, 2)
        tla.annotate_multi_buffer(packed, 2)
        tla.annotate_multi_buffer(scale_bytes, 2)

        if rows > 0 and n > 0:
            packed_rows = n % MX_PAIR_ELEMS == 0 and stride <= capacity
            if packed_rows:
                windows = tl.cdiv(rows, capacity // stride)
                rows_per_window = tl.cdiv(rows, windows)
                col_windows = 1
                groups_per_window = stride
            else:
                col_windows = tl.cdiv(stride, capacity)
                groups_per_window = 2 * tl.cdiv(stride, 2 * col_windows)
                windows = rows * col_windows
                rows_per_window = 1
            for window in range(windows):
                if packed_rows:
                    row = window * rows_per_window
                    groups = tl.minimum(rows - row, rows_per_window) * stride
                    count = groups * MX_BLOCK_SIZE
                    col_group = 0
                else:
                    row = window // col_windows
                    col_group = (window % col_windows) * groups_per_window
                    groups = tl.minimum(stride - col_group, groups_per_window)
                    count = tl.minimum(n - col_group * MX_BLOCK_SIZE, groups * MX_BLOCK_SIZE)
                x = x_base + (first + row) * n + col_group * MX_BLOCK_SIZE
                out_address = y_address + (first + row) * n + col_group * MX_BLOCK_SIZE
                scales = scale_base + (first + row) * stride + col_group
                # Zero the partial vector before copying the live input, including the
                # padding scale of a row containing an odd number of MX groups.
                if count % 256:
                    end = count // 256 * 256
                    with tla.scope.simd():
                        zero16 = tla.simd.vdup(0, tl.uint16)
                        tla.simd.vsts(source[end], zero16, dist="NORM_B16")
                        tla.simd.vsts(source[end + 128], zero16, dist="NORM_B16")
                if groups % 128:
                    with tla.scope.simd():
                        tla.simd.vsts(maxima[groups // 128 * 64], tla.simd.vdup(0, tl.uint32), dist="NORM_B32")
                tla.load_gm_to_ub(tla.view(x, (count,)), tla.subview(source, (0,), (count,)))

                with tla.scope.simd():
                    exp_mask = tla.simd.vdup(0x7F80, tl.uint16)
                    first_four = tla.simd.pset(32, tla.simd.PAT.VL4)
                    for tile in range(tl.cdiv(groups, 8)):
                        pos = tile * 256
                        even, odd = tla.simd.vdintlv(tla.simd.vlds(source[pos]), tla.simd.vlds(source[pos + 128]))
                        fields = tla.simd.vmax(tla.simd.vand(even, exp_mask), tla.simd.vand(odd, exp_mask))
                        group_max = tla.simd.vcgmax(fields)
                        # Eight uint16 exponents occupy four consecutive uint32 words.
                        dst = tla.simd.vbitcast(tla.simd.vci(tile * 4), "uint32")
                        tla.simd.vscatter(tla.simd.vbitcast(group_max, "uint32"), maxima, dst, mask=first_four)
                    tla.simd.membar("VST_VLD")

                with tla.scope.simd():
                    zero = tla.simd.vdup(0, tl.uint16)
                    limit = tla.simd.vdup(MX_EMAX << BF16_MANT_BITS, tl.uint16)
                    bias = tla.simd.vdup(BF16_ONE_BITS, tl.uint16)
                    for tile in range(tl.cdiv(groups, 128)):
                        field = tla.simd.vbitcast(tla.simd.vlds(maxima[tile * 64]), "uint16")
                        shared = tla.simd.vsub(tla.simd.vmax(field, limit), limit)
                        invalid = tla.simd.vcmps(field, BF16_EXP_ALL_ONES << BF16_MANT_BITS, op=tla.simd.CMP.EQ)
                        scale = tla.simd.vsel(invalid, tla.simd.vdup(MX_SCALE_BYTE_NAN, tl.uint16),
                                              tla.simd.vshrs(shared, BF16_MANT_BITS))
                        recip = tla.simd.vsub(bias, shared)
                        recip = tla.simd.vsel(tla.simd.vcmp(field, zero, op=tla.simd.CMP.EQ), zero, recip)
                        recip = tla.simd.vsel(invalid, tla.simd.vdup(BF16_NAN_BITS, tl.uint16), recip)
                        tla.simd.vsts(scale_bytes[tile * 128], scale, dist="PK_B16")
                        tla.simd.vsts(inverse[tile * 128], recip, dist="NORM_B16")

                with tla.scope.simd():
                    high16 = tla.simd.vshls(tla.simd.vdup(65535, tl.uint32), 16)
                    byte = tla.simd.vdup(255, tl.uint32)
                    next_byte = tla.simd.vdup(0xff00, tl.uint32)
                    for tile in range(tl.cdiv(groups, 8)):
                        pos = tile * 256
                        even, odd = tla.simd.vdintlv(tla.simd.vlds(source[pos]), tla.simd.vlds(source[pos + 128]))
                        # Each BF16 register holds 16 lanes from each of eight groups.
                        inv_bits = tla.simd.vlds(inverse[tile * 8], dist="E2B_B16")
                        multiplier = tla.simd.vbitcast(inv_bits, "bf16")
                        ev = tla.simd.vbitcast(tla.simd.vmul(tla.simd.vbitcast(even, "bf16"), multiplier), "uint32")
                        od = tla.simd.vbitcast(tla.simd.vmul(tla.simd.vbitcast(odd, "bf16"), multiplier), "uint32")
                        f0 = tla.simd.vbitcast(tla.simd.vshls(ev, 16), "fp32")
                        f1 = tla.simd.vbitcast(tla.simd.vshls(od, 16), "fp32")
                        f2 = tla.simd.vbitcast(tla.simd.vand(ev, high16), "fp32")
                        f3 = tla.simd.vbitcast(tla.simd.vand(od, high16), "fp32")
                        q0 = tla.simd.vcvt(f0, tl.float8e4nv, round=tla.simd.ROUND.R, sat=True)
                        q1 = tla.simd.vcvt(f1, tl.float8e4nv, round=tla.simd.ROUND.R, sat=True)
                        q2 = tla.simd.vcvt(f2, tl.float8e4nv, round=tla.simd.ROUND.R, sat=True)
                        q3 = tla.simd.vcvt(f3, tl.float8e4nv, round=tla.simd.ROUND.R, sat=True)
                        # A word contains consecutive inputs in even/odd/even/odd order.
                        b0 = tla.simd.vand(tla.simd.vbitcast(q0, "uint32"), byte)
                        b1 = tla.simd.vand(tla.simd.vshls(tla.simd.vbitcast(q1, "uint32"), 8), next_byte)
                        b2 = tla.simd.vshls(tla.simd.vand(tla.simd.vbitcast(q2, "uint32"), byte), 16)
                        b3 = tla.simd.vshls(tla.simd.vbitcast(q3, "uint32"), 24)
                        word = tla.simd.vor(tla.simd.vor(b0, b1), tla.simd.vor(b2, b3))
                        # All four elements in a word have the same group multiplier.
                        invalid = tla.simd.vcmp(f0, f0, op=tla.simd.CMP.NE)
                        word = tla.simd.vsel(invalid, tla.simd.vdup(0x7f7f7f7f, tl.uint32), word)
                        tla.simd.vsts(packed[tile * 64], word, dist="NORM_B32")

                if out_address % 4 == 0 and count % 4 == 0:
                    words = count // 4
                    tla.store_ub_to_gm(tla.subview(packed, (0,), (words,)),
                                       tla.view(out_address.to(tl.pointer_type(tl.uint32)), (words,)))
                else:
                    # Byte-granular DMA preserves adjacent rows at unaligned boundaries.
                    staging = tla.alloc((width,), tl.uint8)
                    with tla.scope.simd():
                        for tile in range(tl.cdiv(count, 256)):
                            word = tla.simd.vlds(packed[tile * 64])
                            tla.simd.vsts(staging[tile * 256], tla.simd.vbitcast(word, "uint8"), dist="NORM_B8")
                    tla.store_ub_to_gm(tla.subview(staging, (0,), (count,)), tla.view(out_address.to(tl.pointer_type(tl.uint8)), (count,)))
                tla.store_ub_to_gm(tla.subview(scale_bytes, (0,), (groups,)), tla.view(scales, (groups,)))
