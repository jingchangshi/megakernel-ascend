# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named dynamic MX quant compute for Blade megakernel. Runtime shape/geometry
# values are loaded from ``args``; only inner block sizes stay compile-time
# constexprs filled in by the matching ``codegen_dynamic_mx_quant(3d)`` in
# models_blade/tasks. Keep the two in sync.
#
# Semantics (aclnn dynamic_mx_quant, OCP MX spec, scaleAlg=0):
#   per 32-element block along the last dim:
#     amax       = max_i(|V_i|)
#     shared_exp = floor(log2(amax)) - emax        (emax = 8 for FP8_E4M3FN)
#     mxscale    = 2^shared_exp                    (E8M0 byte = shared_exp+127)
#     y_i        = cast_fp8(sat(V_i * recip(mxscale)))  (saturate to +-448,
#                  round to nearest even; the NPU fp8 cast emits NaN on
#                  overflow, so the saturate must happen pre-cast)
#
# Mirrors the AscendC design: ONE kernel entry serves 2D
# and 3D. Tiling flattens [E, M, K] into rows E*M of a 2D image and hands the
# coarse TILE_EXPERTS*M rows to the same row-window dispatch; the pair-packed
# scale row stride 2*S falls out of N = K. The quant math lives in the
# inlined ``_mx_quant_row_loop``; the entry adds ~15 lines of decoding.
#
# v1 assumptions:
#   - arbitrary last dim (matching the AscendC tiling, any colNum): the
#     32-block tail may be partial (zero-filled lanes do not affect amax)
#     and the block count may be odd -- the pair-packed scale row stays
#     2*S bytes (S = ceil(N/64), the matmul_mxfp8 compact layout) with the
#     trailing pad byte of an odd block count written 0
#   - amax is a normal bf16 number; exponent is extracted via the bit field
#     (subnormal amax is not special-cased)
#   - NaN/Inf blocks (exponent field 0xFF) follow ops-nn: scale byte 0xFF
#     plus a NaN reciprocal, so y quantizes to the E4M3FN NaN marker
#   - amax == 0 degenerates to scale byte 0 and y = 0
#   - E8M0 scale is stored as uint8; y is stored as fp8 e4m3

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

# OCP MX (scaleAlg=0) on bf16 / FP8-E4M3FN geometry and bit patterns.
MX_BLOCK_SIZE = tl.constexpr(32)  # elements per MX block == per scale byte
MX_EMAX = tl.constexpr(8)  # FP8 E4M3FN emax; shared_exp = exp - bias - emax
MX_SCALE_BYTE_BIAS = tl.constexpr(127)  # E8M0 byte = shared_exp + bias
MX_SCALE_BYTE_NAN = tl.constexpr(255)  # E8M0 invalid marker (all-ones byte)
MX_EXP_MIN = tl.constexpr(-127)  # E8M0 shared_exp clamp bounds
MX_EXP_MAX = tl.constexpr(127)
MX_PAIR_ELEMS = tl.constexpr(64)  # elems per pair-packed scale pair (2 bytes)
MX_SCALE_PAIR_DIM = tl.constexpr(2)  # scale schema {.., scaleDim, 2}
BF16_MANT_BITS = tl.constexpr(7)  # bf16 mantissa bits == exp-field shift
BF16_EXP_BIAS = tl.constexpr(127)  # bf16 exponent bias
BF16_EXP_ALL_ONES = tl.constexpr(0xFF)  # exponent field all ones: NaN/Inf
FP8_E4M3FN_MAX = tl.constexpr(448.0)  # E4M3FN max finite (saturation bound)
BF16_ONE_BITS = tl.constexpr(0x7F00)  # bf16 bits of 1.0 (recipScale base)
BF16_2POW_M127_BITS = tl.constexpr(0x0040)  # bf16 bits of 2^-127
BF16_NAN_BITS = tl.constexpr(0x7F81)  # bf16 NaN recipScale (ops-nn 0x7F81)


@triton.jit
def _mx_quant_row_loop(
    x_ptr,
    y_ptr,
    scale_ptr,
    row_start,
    row_end,
    N,
    scale_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Block-quant the rows [row_start, row_end) of a contiguous 2D image.

    One 32-element block per scale byte; block b of row r lands at
    scale_ptr + r * scale_stride + b. Callers pass the even-aligned,
    pair-packed row stride (2*S bytes, S = ceil(nb/2)), matching the
    design-doc scale schema {.., scaleDim, 2}.
    """
    lanes = tl.arange(0, MX_BLOCK_SIZE)
    NB: tl.constexpr = BLOCK_N // MX_BLOCK_SIZE

    for row_base in tl.range(row_start, row_end, BLOCK_M):
        rows = row_base + tl.arange(0, BLOCK_M)
        row_mask = rows < row_end
        row_offsets = rows[:, None] * N
        for start in tl.range(0, N, BLOCK_N):
            for b in tl.static_range(NB):
                blk = start // MX_BLOCK_SIZE + b
                cols = blk * MX_BLOCK_SIZE + lanes
                col_mask = cols < N
                x = tl.load(
                    x_ptr + row_offsets + cols[None, :],
                    mask=row_mask[:, None] & col_mask[None, :],
                    other=0.0,
                )  # [BLOCK_M, 32] bf16
                amax = tl.max(tl.abs(x), axis=1)  # [BLOCK_M] bf16 (may promote to fp32)
                bits = amax.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
                exp_field = (bits >> BF16_MANT_BITS) & BF16_EXP_ALL_ONES
                # All-ones exponent field == ops-nn NaN/Inf predicate
                # ((bits & 0x7F80) == 0x7F80); sign/mantissa carry no info.
                is_nan_blk = exp_field == BF16_EXP_ALL_ONES
                shared_exp = tl.minimum(
                    tl.maximum(exp_field - (BF16_EXP_BIAS + MX_EMAX),
                               MX_EXP_MIN), MX_EXP_MAX)
                # NaN/Inf block: scale byte is the E8M0 invalid marker and
                # the reciprocal is NaN, so y quantizes to the E4M3FN NaN
                # encoding.
                scale_byte = tl.where(is_nan_blk, MX_SCALE_BYTE_NAN,
                                      shared_exp + MX_SCALE_BYTE_BIAS)
                # Scale-store mask: the loop iterates every NB block even
                # when the last ones start past N. blk < scale_stride (2*S
                # bytes) covers the trailing pad byte of an odd block count
                # -- an all-masked block degenerates to amax == 0, hence
                # scale_byte 0 (the deterministic pad value) -- and masks
                # out blocks past the pad byte, so the store never spills
                # into the next row's scale bytes.
                tl.store(
                    scale_ptr + rows * scale_stride + blk,
                    scale_byte.to(tl.uint8),
                    mask=row_mask & (blk < scale_stride),
                )
                # recipScale via bf16 bit arithmetic, mirroring C++
                # ComputeScaleOCP: bf16 bits of 2^(-shared_exp). Note
                # shared_exp == -127 yields 2**127 (not 0), so amax == 0
                # still quantizes to y == 0 and tiny amax does not collapse.
                shared_exp_u16 = (shared_exp + MX_SCALE_BYTE_BIAS) << BF16_MANT_BITS
                recip_bits = BF16_ONE_BITS - shared_exp_u16
                # C++ parity: shared_exp == 127 would bitcast to bf16 0;
                # select the subnormal 2^-127 instead (unreachable for bf16).
                recip_bits = tl.where(shared_exp_u16 == BF16_ONE_BITS,
                                      BF16_2POW_M127_BITS, recip_bits)
                recip_bits = tl.where(is_nan_blk, BF16_NAN_BITS, recip_bits)
                recip = recip_bits.to(tl.uint16).to(
                    tl.bfloat16, bitcast=True).to(tl.float32)
                # Saturate pre-cast (amax/scale can reach (448, 512); the NPU
                # fp8 cast emits NaN on overflow). tl.where not clamp: NaN
                # compares false, so the NaN reciprocal still propagates.
                yv = x.to(tl.float32) * recip[:, None]
                yv = tl.where(yv > FP8_E4M3FN_MAX, FP8_E4M3FN_MAX, yv)
                yv = tl.where(yv < -FP8_E4M3FN_MAX, -FP8_E4M3FN_MAX, yv)
                y = yv.to(tl.float8e4nv)
                tl.store(
                    y_ptr + row_offsets + cols[None, :],
                    y,
                    mask=row_mask[:, None] & col_mask[None, :],
                )


@triton.jit
def dynamic_mx_quant_rows_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Quantize rows [tileid*TILE_ROWS, ...) of a 2D [M, N] tensor.

    ios: [x (bf16 [M, N]), y (fp8 e4m3 [M, N]), scale (uint8 [M, S, 2])],
    where S = ceil(N / 64) and each scale row is an even-aligned 2*S-byte
    pair-packed run (design-doc schema: {M, scaleDim, 2}).
    args: int32 [M, N, TILE_ROWS], from the row tiling contract.
    """
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        TILE_ROWS = tl.load(arg_ptr + 2)

        pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        x_ptr = tl.load(pointers + 0).to(tl.pointer_type(tl.bfloat16))
        y_ptr = tl.load(pointers + 1).to(tl.pointer_type(tl.float8e4nv))
        scale_ptr = tl.load(pointers + 2).to(tl.pointer_type(tl.uint8))

        row_start = tileid.to(tl.int64) * TILE_ROWS
        row_end = tl.minimum(row_start + TILE_ROWS, M)
        _mx_quant_row_loop(
            x_ptr, y_ptr, scale_ptr,
            row_start, row_end,
            N=N,
            scale_stride=MX_SCALE_PAIR_DIM * tl.cdiv(N, MX_PAIR_ELEMS),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )