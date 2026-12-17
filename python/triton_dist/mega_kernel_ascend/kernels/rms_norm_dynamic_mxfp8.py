# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named RMSNorm + OCP MXFP8 dynamic quantization compute for blade megakernel
# (one Graph node -> one op_id branch). Constexpr params are filled in by the
# matching ``codegen_rms_norm_dynamic_mxfp8`` in
# ``models_blade/tasks/rms_norm_dynamic_mxfp8.py``; keep the two in sync.

import triton.language as tl
import triton.language.extra.tla as tla
from triton.language.extra.tla.sync import PIPE, barrier, set_flag, wait_flag

from .dynamic_mx_quant import (
    BF16_EXP_ALL_ONES,
    BF16_EXP_BIAS,
    FP8_E4M3FN_MAX,
    MX_BLOCK_SIZE,
    MX_EMAX,
    MX_SCALE_BYTE_NAN,
)


@tla.jit
def rms_norm_dynamic_mxfp8_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EPSILON: tl.constexpr,
    CACHE_N: tl.constexpr = 0,
):
    """Fused RMSNorm and MXFP8 quantization for Blade row tiles."""
    if CACHE_N == 2048:
        tl.static_assert(BLOCK_M == 1 and CACHE_N == 2048)
        lanes: tl.constexpr = 64
        groups: tl.constexpr = CACHE_N // MX_BLOCK_SIZE
        with tla.scope.vector():
            tla.set_ctrl(False, 60)
            params = args.to(tl.pointer_type(tl.int32))
            rows = tla.load_scalar(tla.view(params, (1,)))
            tile_rows = tla.load_scalar(tla.view(params + 2, (1,)))
            pointers = ios.to(tl.pointer_type(tl.int64))
            x = tla.load_scalar(tla.view(pointers, (1,))).to(tl.pointer_type(tl.float32))
            gamma = tla.load_scalar(tla.view(pointers + 1, (1,))).to(tl.pointer_type(tl.bfloat16))
            y = tla.load_scalar(tla.view(pointers + 2, (1,))).to(tl.pointer_type(tl.uint8))
            scales = tla.load_scalar(tla.view(pointers + 3, (1,))).to(tl.pointer_type(tl.uint8))
            source = tla.alloc((CACHE_N,), tl.float32)
            rounded = tla.alloc((CACHE_N,), tl.bfloat16)
            weights = tla.alloc((CACHE_N,), tl.bfloat16)
            output = tla.alloc((CACHE_N,), tl.uint8)
            scale_words = tla.alloc((groups,), tl.uint32)
            scale_bytes = tla.alloc((groups,), tl.uint8)

            start = tileid.to(tl.int64) * tile_rows
            end = tl.minimum(start + tile_rows, rows)
            tla.load_gm_to_ub(tla.view(gamma, (CACHE_N,)), weights)
            set_flag(PIPE.MTE2, PIPE.V, 0)
            wait_flag(PIPE.MTE2, PIPE.V, 0)
            for row in range(start, end):
                base = row * CACHE_N
                tla.load_gm_to_ub(tla.view(x + base, (CACHE_N,)), source)
                set_flag(PIPE.MTE2, PIPE.V, 0)
                wait_flag(PIPE.MTE2, PIPE.V, 0)
                with tla.scope.simd():
                    lane_sum = tla.simd.vdup(0.0, tl.float32)
                    # Keep the AscendC accumulation order and both BF16 boundaries.
                    for chunk in tla.range(CACHE_N // lanes):
                        col = chunk * lanes
                        value = tla.simd.vlds(source[col])
                        bf16 = tla.simd.vcvt(value, tl.bfloat16, round=tla.simd.ROUND.R, sat=False)
                        tla.simd.vsts(rounded[col], bf16, dist="PK_B32")
                        value = tla.simd.vcvt(bf16, tl.float32)
                        lane_sum = tla.simd.vadd(lane_sum, tla.simd.vmul(value, value))
                    mean = tla.simd.vmuls(tla.simd.vcadd(lane_sum), 1.0 / CACHE_N)
                    denominator = tla.simd.vdupv(tla.simd.vsqrt(tla.simd.vadds(mean, EPSILON)))
                    tla.simd.membar("VST_VLD")

                    indexes = tla.simd.vbitcast(tla.simd.vci(0), "uint32")
                    first_half = tla.simd.pset(32, tla.simd.PAT.VL32)
                    last_half = tla.simd.vcmps(indexes, MX_BLOCK_SIZE, op=tla.simd.CMP.GE)
                    first_two = tla.simd.pset(32, tla.simd.PAT.VL2)
                    pair_indexes = tla.simd.vshls(tla.simd.vand(indexes, tla.simd.vdup(1, tl.uint32)), 5)
                    exp_mask = tla.simd.vdup(BF16_EXP_ALL_ONES << 23, tl.uint32)
                    exp_bias = tla.simd.vdup(MX_EMAX, tl.uint32)
                    invalid_byte = tla.simd.vdup(MX_SCALE_BYTE_NAN, tl.uint32)
                    fp8_max = tla.simd.vdup(FP8_E4M3FN_MAX, tl.float32)
                    fp8_min = tla.simd.vdup(-FP8_E4M3FN_MAX, tl.float32)
                    for chunk in tla.range(CACHE_N // lanes):
                        col = chunk * lanes
                        value = tla.simd.vcvt(tla.simd.vlds(rounded[col], dist="UNPK_B16"), tl.float32)
                        weight = tla.simd.vcvt(tla.simd.vlds(weights[col], dist="UNPK_B16"), tl.float32)
                        normalized = tla.simd.vmul(tla.simd.vdiv(value, denominator), weight)
                        bf16 = tla.simd.vcvt(normalized, tl.bfloat16, round=tla.simd.ROUND.A, sat=False)
                        value = tla.simd.vcvt(bf16, tl.float32)

                        # Reduce each 32-element MX group with one masked maximum.
                        exponents = tla.simd.vand(tla.simd.vbitcast(value, "uint32"), exp_mask)
                        low = tla.simd.vcmax(exponents, mask=first_half)
                        high = tla.simd.vcmax(exponents, mask=last_half)
                        maxima = tla.simd.vsel(first_half, tla.simd.vdupv(low), tla.simd.vdupv(high))
                        exponents = tla.simd.vshrs(maxima, 23)
                        scale = tla.simd.vsub(tla.simd.vmax(exponents, exp_bias), exp_bias)

                        # Stage two aligned words per vector. Pack the scale
                        # bytes only after all 64 groups have been processed.
                        invalid = tla.simd.vcmps(exponents, BF16_EXP_ALL_ONES, op=tla.simd.CMP.EQ)
                        bytes_ = tla.simd.vsel(invalid, invalid_byte, scale)
                        pair = tla.simd.vselr(bytes_, pair_indexes)
                        offsets = tla.simd.vbitcast(tla.simd.vci(chunk * 2), "uint32")
                        tla.simd.vscatter(pair, scale_words, offsets, mask=first_two)

                        inverse_bits = tla.simd.vshls(
                            tla.simd.vsub(tla.simd.vdup(2 * BF16_EXP_BIAS, tl.uint32), scale), 23
                        )
                        quant = tla.simd.vmul(value, tla.simd.vbitcast(inverse_bits, "fp32"))
                        quant = tla.simd.vmin(tla.simd.vmax(quant, fp8_min), fp8_max)
                        fp8 = tla.simd.vcvt(quant, tl.float8e4nv, round=tla.simd.ROUND.R, sat=True)
                        bits = tla.simd.vsel(invalid, tla.simd.vdup(0x7F, tl.uint32),
                                            tla.simd.vbitcast(fp8, "uint32"))
                        tla.simd.vsts(output[col], bits, dist="PK4_B32")
                    tla.simd.membar("VST_VLD")
                    tla.simd.vsts(scale_bytes[0], tla.simd.vlds(scale_words[0]), dist="PK4_B32")
                set_flag(PIPE.V, PIPE.MTE3, 0)
                wait_flag(PIPE.V, PIPE.MTE3, 0)
                tla.store_ub_to_gm(output, tla.view(y + base, (CACHE_N,)))
                tla.store_ub_to_gm(scale_bytes, tla.view(scales + row * groups, (groups,)))
                # Finish the row before reusing the same UB buffers.
                barrier(PIPE.ALL)
    else:
        with tla.scope.vector():
            # Saturate E4M3 overflow to +/-448.0 instead of emitting NaN.
            tla.set_ctrl(False, 60)

            params = args.to(tl.pointer_type(tl.int32))
            m = tla.load_scalar(tla.view(params + 0, (1,))).to(tl.int64)
            n = tla.load_scalar(tla.view(params + 1, (1,))).to(tl.int64)
            tile_rows = tla.load_scalar(tla.view(params + 2, (1,))).to(tl.int64)

            pointers = ios.to(tl.pointer_type(tl.int64))
            x_ptr = tla.load_scalar(tla.view(pointers + 0, (1,))).to(tl.pointer_type(tl.float32))
            gamma_ptr_bf16 = tla.load_scalar(tla.view(pointers + 1, (1,))).to(tl.pointer_type(tl.bfloat16))
            y_ptr_u8 = tla.load_scalar(tla.view(pointers + 2, (1,))).to(tl.pointer_type(tl.uint8))
            scale_ptr = tla.load_scalar(tla.view(pointers + 3, (1,))).to(tl.pointer_type(tl.uint8))

            row_start = tileid.to(tl.int64) * tile_rows
            row_end = tl.minimum(row_start + tile_rows, m)
            total_rows = row_end - row_start
            scale_stride = (n + 31) // 32

            x_chunk = tla.alloc((256,), tl.float32)
            y_words = tla.alloc((64,), tl.uint32)
            gamma_bf16_ub = tla.alloc((256,), tl.bfloat16)
            norm_bf = tla.alloc((256,), tl.uint16)
            inverse = tla.alloc((128,), tl.uint16)
            denom_ub = tla.alloc((64,), tl.float32)
            y_fallback_u8 = tla.alloc((256,), tl.uint8)
            s_tmp = tla.alloc((128,), tl.uint8)

            if m > 0 and n > 0:
                # General fallback for non-cached BLOCK_M > 1 or arbitrary N (including tails).
                # When row strides are not 32-byte aligned, run single-core (tileid == 0) so
                # adjacent rows never collide across shared 32-byte DMA bursts.
                unaligned = (n % 32 != 0) or (scale_stride % 32 != 0)
                if (not unaligned) or (tileid == 0):
                    eff_rows = m if unaligned else total_rows
                    eff_base = tl.full((), 0, tl.int64) if unaligned else row_start
                    n_col_chunks = (n + 255) // 256
                    n_f32_denom = n.to(tl.float32)

                    for r in range(eff_rows):
                        cur_row_idx = eff_base + r
                        row_x_base = cur_row_idx * n
                        row_s_base = cur_row_idx * scale_stride
                        sum_sq_acc = tl.full((), 0.0, tl.float32)

                        # Pass 1: accumulate boundary-BF16 sum of squares across 256-elem chunks.
                        for cc in range(n_col_chunks):
                            col_base = cc.to(tl.int64) * 256
                            chunk_n = tl.minimum(256, n - col_base).to(tl.int32)
                            with tla.scope.simd():
                                zero_v = tla.simd.vdup(0.0, tl.float32)
                                for h in tl.static_range(4):
                                    tla.simd.vsts(x_chunk[h * 64], zero_v, dist="NORM_B32")
                            set_flag(PIPE.V, PIPE.MTE2, 0)
                            wait_flag(PIPE.V, PIPE.MTE2, 0)
                            tla.load_gm_to_ub(
                                tla.view(x_ptr + row_x_base + col_base, (chunk_n,)),
                                tla.subview(x_chunk, (0,), (chunk_n,)),
                            )
                            set_flag(PIPE.MTE2, PIPE.V, 0)
                            wait_flag(PIPE.MTE2, PIPE.V, 0)
                            with tla.scope.simd():
                                zero_v = tla.simd.vdup(0.0, tl.float32)
                                sc0_idx = tla.simd.vbitcast(tla.simd.vci(0), "uint32")
                                vl1 = tla.simd.pset(32, tla.simd.PAT.VL1)
                                sum_chunk = zero_v
                                for h in tl.static_range(4):
                                    off = h * 64
                                    rem = tl.maximum(0, chunk_n - off).to(tl.int32)
                                    vmask = tla.simd.tail_mask(rem, 32)
                                    xf = tla.simd.vlds(x_chunk[off])
                                    bf = tla.simd.vcvt(
                                        xf, tl.bfloat16, round=tla.simd.ROUND.R, sat=False, part=tla.simd.PART.EVEN,
                                    )
                                    xq = tla.simd.vbitcast(tla.simd.vshls(tla.simd.vbitcast(bf, "uint32"), 16), "fp32")
                                    xq_m = tla.simd.vsel(vmask, xq, zero_v)
                                    sum_chunk = tla.simd.vmadd(sum_chunk, xq_m, xq_m)
                                tla.simd.vscatter(
                                    tla.simd.vdupv(tla.simd.vcadd(sum_chunk)), denom_ub, sc0_idx, mask=vl1,
                                )
                                tla.simd.membar("VST_LD")
                            set_flag(PIPE.V, PIPE.S, 0)
                            wait_flag(PIPE.V, PIPE.S, 0)
                            sum_sq_acc = sum_sq_acc + tla.load_scalar(tla.subview(denom_ub, (0,), (1,)))
                            barrier(PIPE.ALL)

                        var_eps_s = sum_sq_acc / n_f32_denom + EPSILON
                        tla.store_scalar(tla.subview(denom_ub, (0,), (1,)), var_eps_s)
                        barrier(PIPE.ALL)

                        # Pass 2 + Pass 3 per 256-elem chunk (always <= 8 MX blocks).
                        for cc in range(n_col_chunks):
                            col_base = cc.to(tl.int64) * 256
                            chunk_n = tl.minimum(256, n - col_base).to(tl.int32)
                            n_groups = (chunk_n + 31) // 32
                            with tla.scope.simd():
                                zero_v = tla.simd.vdup(0.0, tl.float32)
                                zero16 = tla.simd.vdup(0, tl.uint16)
                                for h in tl.static_range(4):
                                    tla.simd.vsts(x_chunk[h * 64], zero_v, dist="NORM_B32")
                                tla.simd.vsts(gamma_bf16_ub[0], tla.simd.vbitcast(zero16, "bf16"), dist="NORM_B16")
                                tla.simd.vsts(gamma_bf16_ub[128], tla.simd.vbitcast(zero16, "bf16"), dist="NORM_B16")
                            set_flag(PIPE.V, PIPE.MTE2, 0)
                            wait_flag(PIPE.V, PIPE.MTE2, 0)
                            tla.load_gm_to_ub(
                                tla.view(x_ptr + row_x_base + col_base, (chunk_n,)),
                                tla.subview(x_chunk, (0,), (chunk_n,)),
                            )
                            tla.load_gm_to_ub(
                                tla.view(gamma_ptr_bf16 + col_base, (chunk_n,)),
                                tla.subview(gamma_bf16_ub, (0,), (chunk_n,)),
                            )
                            set_flag(PIPE.MTE2, PIPE.V, 0)
                            wait_flag(PIPE.MTE2, PIPE.V, 0)

                            with tla.scope.simd():
                                zero_v = tla.simd.vdup(0.0, tl.float32)
                                pos_inf_v = tla.simd.vbitcast(tla.simd.vdup(0x7F800000, tl.uint32), "fp32")
                                var_v = tla.simd.vlds(denom_ub[0], dist="BRC_B32")
                                denom_raw = tla.simd.vsqrt(var_v)
                                denom_nr = tla.simd.vmuls(
                                    tla.simd.vadd(denom_raw, tla.simd.vdiv(var_v, denom_raw, precision=tla.simd.PRECISION.EXACT)),
                                    0.5,
                                )
                                denom_v = tla.simd.vsel(
                                    tla.simd.vcmp(var_v, pos_inf_v, op=tla.simd.CMP.NE),
                                    tla.simd.vsel(tla.simd.vcmp(var_v, zero_v, op=tla.simd.CMP.GT), denom_nr, denom_raw),
                                    denom_raw,
                                )
                                low16 = tla.simd.vdup(65535, tl.uint32)
                                high16 = tla.simd.vshls(low16, 16)
                                exp_mask = tla.simd.vdup(0x7F80, tl.uint16)
                                zero16 = tla.simd.vdup(0, tl.uint16)
                                limit16 = tla.simd.vdup(0x0400, tl.uint16)
                                bias16 = tla.simd.vdup(0x7F00, tl.uint16)
                                sub_min16 = tla.simd.vdup(0x0040, tl.uint16)
                                nan_scale16 = tla.simd.vdup(255, tl.uint16)
                                nan_recip16 = tla.simd.vdup(0x7F81, tl.uint16)
                                byte_u32 = tla.simd.vdup(255, tl.uint32)
                                next_byte_u32 = tla.simd.vdup(0xFF00, tl.uint32)
                                nan_b0 = tla.simd.vdup(0x007F, tl.uint32)
                                nan_b1 = tla.simd.vdup(0x7F00, tl.uint32)

                                for h in tl.static_range(4):
                                    off = h * 64
                                    xf = tla.simd.vlds(x_chunk[off])
                                    bf_x = tla.simd.vcvt(
                                        xf, tl.bfloat16, round=tla.simd.ROUND.R, sat=False, part=tla.simd.PART.EVEN,
                                    )
                                    xq = tla.simd.vbitcast(tla.simd.vshls(tla.simd.vbitcast(bf_x, "uint32"), 16), "fp32")
                                    gf = tla.simd.vcvt(
                                        tla.simd.vlds(gamma_bf16_ub[off], dist="UNPK_B16"),
                                        tl.float32,
                                    )
                                    norm_v = tla.simd.vmul(tla.simd.vdiv(xq, denom_v, precision=tla.simd.PRECISION.EXACT), gf)
                                    rem = tl.maximum(0, chunk_n - off).to(tl.int32)
                                    vmask = tla.simd.tail_mask(rem, 32)
                                    norm_v = tla.simd.vsel(vmask, norm_v, zero_v)
                                    n_bf = tla.simd.vcvt(
                                        norm_v, tl.bfloat16, round=tla.simd.ROUND.A, sat=False, part=tla.simd.PART.EVEN,
                                    )
                                    tla.simd.vsts(norm_bf[off], tla.simd.vbitcast(n_bf, "uint16"), dist="PK_B32")
                                tla.simd.membar("VST_VLD")

                                bf_lo = tla.simd.vlds(norm_bf[0])
                                bf_hi = tla.simd.vlds(norm_bf[128])
                                even, odd = tla.simd.vdintlv(bf_lo, bf_hi)
                                fields = tla.simd.vmax(
                                    tla.simd.vand(even, exp_mask),
                                    tla.simd.vand(odd, exp_mask),
                                )
                                gmax = tla.simd.vcgmax(fields)
                                shared = tla.simd.vsub(tla.simd.vmax(gmax, limit16), limit16)
                                invalid = tla.simd.vcmps(gmax, 0x7F80, op=tla.simd.CMP.EQ)
                                is_zero = tla.simd.vcmps(gmax, 0, op=tla.simd.CMP.EQ)
                                scale = tla.simd.vsel(invalid, nan_scale16, tla.simd.vshrs(shared, 7))
                                recip = tla.simd.vsub(bias16, shared)
                                recip = tla.simd.vsel(tla.simd.vcmp(shared, bias16, op=tla.simd.CMP.EQ), sub_min16, recip)
                                recip = tla.simd.vsel(is_zero, zero16, recip)
                                recip = tla.simd.vsel(invalid, nan_recip16, recip)
                                tla.simd.vsts(s_tmp[0], scale, dist="PK_B16")
                                tla.simd.vsts(inverse[0], recip, dist="NORM_B16")
                                tla.simd.membar("VST_VLD")

                                bc = tla.simd.vlds(inverse[0], dist="E2B_B16")
                                invlo, invhi = tla.simd.vintlv(bc, bc)
                                lo_m = tla.simd.vmul(tla.simd.vbitcast(bf_lo, "bf16"), tla.simd.vbitcast(invlo, "bf16"))
                                hi_m = tla.simd.vmul(tla.simd.vbitcast(bf_hi, "bf16"), tla.simd.vbitcast(invhi, "bf16"))
                                lw = tla.simd.vbitcast(lo_m, "uint32")
                                hw = tla.simd.vbitcast(hi_m, "uint32")
                                fa = tla.simd.vbitcast(tla.simd.vshls(lw, 16), "fp32")
                                fb = tla.simd.vbitcast(tla.simd.vand(lw, high16), "fp32")
                                fc = tla.simd.vbitcast(tla.simd.vshls(hw, 16), "fp32")
                                fd = tla.simd.vbitcast(tla.simd.vand(hw, high16), "fp32")
                                qa = tla.simd.vcvt(
                                    fa, tl.float8e4nv, round=tla.simd.ROUND.R, sat=True, part=tla.simd.PART.EVEN,
                                )
                                qb = tla.simd.vcvt(
                                    fb, tl.float8e4nv, round=tla.simd.ROUND.R, sat=True, part=tla.simd.PART.ODD,
                                )
                                qc = tla.simd.vcvt(
                                    fc, tl.float8e4nv, round=tla.simd.ROUND.R, sat=True, part=tla.simd.PART.EVEN,
                                )
                                qd = tla.simd.vcvt(
                                    fd, tl.float8e4nv, round=tla.simd.ROUND.R, sat=True, part=tla.simd.PART.ODD,
                                )
                                low_w = tla.simd.vor(
                                    tla.simd.vand(tla.simd.vbitcast(qa, "uint32"), byte_u32),
                                    tla.simd.vand(tla.simd.vbitcast(qb, "uint32"), next_byte_u32),
                                )
                                high_w = tla.simd.vor(
                                    tla.simd.vand(tla.simd.vbitcast(qc, "uint32"), byte_u32),
                                    tla.simd.vand(tla.simd.vbitcast(qd, "uint32"), next_byte_u32),
                                )
                                low_w = tla.simd.vsel(
                                    tla.simd.vcmp(fa, fa, op=tla.simd.CMP.NE),
                                    tla.simd.vor(tla.simd.vand(low_w, next_byte_u32), nan_b0),
                                    low_w,
                                )
                                low_w = tla.simd.vsel(
                                    tla.simd.vcmp(fb, fb, op=tla.simd.CMP.NE),
                                    tla.simd.vor(tla.simd.vand(low_w, byte_u32), nan_b1),
                                    low_w,
                                )
                                high_w = tla.simd.vsel(
                                    tla.simd.vcmp(fc, fc, op=tla.simd.CMP.NE),
                                    tla.simd.vor(tla.simd.vand(high_w, next_byte_u32), nan_b0),
                                    high_w,
                                )
                                high_w = tla.simd.vsel(
                                    tla.simd.vcmp(fd, fd, op=tla.simd.CMP.NE),
                                    tla.simd.vor(tla.simd.vand(high_w, byte_u32), nan_b1),
                                    high_w,
                                )
                                tla.simd.vsts(y_words[0], low_w, dist="PK_B32")
                                tla.simd.vsts(y_words[32], high_w, dist="PK_B32")
                                tla.simd.membar("VST_VLD")
                                y_b = tla.simd.vlds(y_words[0])
                                tla.simd.vsts(y_fallback_u8[0], tla.simd.vbitcast(y_b, "uint8"), dist="NORM_B8")
                                tla.simd.membar("VST_VLD")

                            set_flag(PIPE.V, PIPE.MTE3, 0)
                            wait_flag(PIPE.V, PIPE.MTE3, 0)
                            tla.store_ub_to_gm(
                                tla.subview(y_fallback_u8, (0,), (chunk_n,)),
                                tla.view(y_ptr_u8 + row_x_base + col_base, (chunk_n,)),
                            )
                            tla.store_ub_to_gm(
                                tla.subview(s_tmp, (0,), (n_groups,)),
                                tla.view(scale_ptr + row_s_base + col_base // 32, (n_groups,)),
                            )
                            barrier(PIPE.ALL)
            barrier(PIPE.ALL)
