# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton.language.extra.tla as tla


@tla.jit
def add_rms_norm_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EPSILON: tl.constexpr,
    REDUCTION_MODE: tl.constexpr,
    RESIDENT_GROUPS: tl.constexpr = 0,
):
    """Normalize the FP32 sum and write the rounded residual independently.

    Ordered reductions keep a complete row in UB. The general reduction
    traverses bounded windows twice and obtains its logical width at runtime.
    """
    tl.static_assert(BLOCK_M > 0)
    lanes: tl.constexpr = 64
    tl.static_assert(BLOCK_N > 0 and BLOCK_N % lanes == 0)
    with tla.scope.vector():
        params = args.to(tl.pointer_type(tl.int32))
        rows = tla.load_scalar(tla.view(params, (1,)))
        tile_rows = tla.load_scalar(tla.view(params + 2, (1,)))
        start = tileid.to(tl.int32) * tile_rows
        end = tl.minimum(start + tile_rows, rows)

        table = ios.to(tl.pointer_type(tl.int64))
        x1 = tla.load_scalar(tla.view(table, (1,))).to(tl.pointer_type(tl.bfloat16))
        x2 = tla.load_scalar(tla.view(table + 1, (1,))).to(tl.pointer_type(tl.bfloat16))
        gamma = tla.load_scalar(tla.view(table + 2, (1,))).to(tl.pointer_type(tl.bfloat16))
        y = tla.load_scalar(tla.view(table + 3, (1,))).to(tl.pointer_type(tl.bfloat16))
        residual = tla.load_scalar(tla.view(table + 4, (1,))).to(tl.pointer_type(tl.bfloat16))
        rstd = tla.load_scalar(tla.view(table + 5, (1,))).to(tl.pointer_type(tl.float32))

        if REDUCTION_MODE == 0:
            tl.static_assert(BLOCK_N == 128)
            n = tla.load_scalar(tla.view(params + 1, (1,)))
            reciprocal = 1.0 / n.to(tl.float32)
            lhs = tla.alloc((BLOCK_N,), tl.bfloat16)
            rhs = tla.alloc((BLOCK_N,), tl.bfloat16)
            weight = tla.alloc((BLOCK_N,), tl.bfloat16)
            output = tla.alloc((BLOCK_N,), tl.bfloat16)
            partials = tla.alloc((BLOCK_N,), tl.float32)
            inverse = tla.alloc((lanes,), tl.float32)
            for row in range(start, end):
                base = row.to(tl.int64) * n
                tla.fill(partials, 0.0)
                for block in range(tl.cdiv(n, BLOCK_N)):
                    col = block * BLOCK_N
                    count = tl.minimum(n - col, BLOCK_N)
                    tla.load_gm_to_ub(tla.view(x1 + base + col, (count,)), tla.subview(lhs, (0,), (count,)))
                    tla.load_gm_to_ub(tla.view(x2 + base + col, (count,)), tla.subview(rhs, (0,), (count,)))
                    with tla.scope.simd():
                        for part in tla.range(BLOCK_N // lanes):
                            pos = part * lanes
                            a = tla.simd.vcvt(tla.simd.vlds(lhs[pos], dist="UNPK_B16"), tl.float32)
                            b = tla.simd.vcvt(tla.simd.vlds(rhs[pos], dist="UNPK_B16"), tl.float32)
                            live = tla.simd.vcmps(tla.simd.vci(pos), count, op=tla.simd.CMP.LT)
                            value = tla.simd.vadd(a, b, mask=live)
                            rounded = tla.simd.vcvt(value, tl.bfloat16, round=tla.simd.ROUND.R, sat=False)
                            tla.simd.vsts(output[pos], rounded, dist="PK_B32")
                            sums = tla.simd.vadd(tla.simd.vlds(partials[pos]), tla.simd.vmul(value, value))
                            tla.simd.vsts(partials[pos], sums, dist="NORM_B32")
                    tla.store_ub_to_gm(tla.subview(output, (0,), (count,)), tla.view(residual + base + col, (count,)))
                with tla.scope.simd():
                    both = tla.simd.vadd(tla.simd.vlds(partials[0]), tla.simd.vlds(partials[lanes]))
                    total = tla.simd.vdupv(tla.simd.vcadd(both))
                    mean = tla.simd.vmuls(total, reciprocal)
                    root = tla.simd.vsqrt(tla.simd.vadds(mean, EPSILON))
                    scale = tla.simd.vdiv(tla.simd.vdup(1.0, tl.float32), root)
                    tla.simd.vsts(inverse[0], scale, dist="NORM_B32")
                tla.store_ub_to_gm(tla.subview(inverse, (0,), (1,)), tla.view(rstd + row, (1,)))
                for block in range(tl.cdiv(n, BLOCK_N)):
                    col = block * BLOCK_N
                    count = tl.minimum(n - col, BLOCK_N)
                    tla.load_gm_to_ub(tla.view(x1 + base + col, (count,)), tla.subview(lhs, (0,), (count,)))
                    tla.load_gm_to_ub(tla.view(x2 + base + col, (count,)), tla.subview(rhs, (0,), (count,)))
                    tla.load_gm_to_ub(tla.view(gamma + col, (count,)), tla.subview(weight, (0,), (count,)))
                    with tla.scope.simd():
                        inv = tla.simd.vlds(inverse[0])
                        for part in tla.range(BLOCK_N // lanes):
                            pos = part * lanes
                            a = tla.simd.vcvt(tla.simd.vlds(lhs[pos], dist="UNPK_B16"), tl.float32)
                            b = tla.simd.vcvt(tla.simd.vlds(rhs[pos], dist="UNPK_B16"), tl.float32)
                            g = tla.simd.vcvt(tla.simd.vlds(weight[pos], dist="UNPK_B16"), tl.float32)
                            norm = tla.simd.vmul(tla.simd.vadd(a, b), inv)
                            result = tla.simd.vcvt(tla.simd.vmul(norm, g), tl.bfloat16,
                                                   round=tla.simd.ROUND.R, sat=False)
                            tla.simd.vsts(output[pos], result, dist="PK_B32")
                    tla.store_ub_to_gm(tla.subview(output, (0,), (count,)), tla.view(y + base + col, (count,)))
        else:
            tl.static_assert(REDUCTION_MODE == 1 or REDUCTION_MODE == 2)
            tl.static_assert(RESIDENT_GROUPS > 0)
            groups: tl.constexpr = RESIDENT_GROUPS
            WIDTH: tl.constexpr = groups * lanes
            tl.static_assert(14 * WIDTH + 4 * lanes <= 191 * 1024)
            lhs = tla.alloc((WIDTH,), tl.bfloat16)
            rhs = tla.alloc((WIDTH,), tl.bfloat16)
            weight = tla.alloc((WIDTH,), tl.bfloat16)
            added = tla.alloc((WIDTH,), tl.bfloat16)
            output = tla.alloc((WIDTH,), tl.bfloat16)
            z = tla.alloc((WIDTH,), tl.float32)
            inverse = tla.alloc((lanes,), tl.float32)
            tla.load_gm_to_ub(tla.view(gamma, (WIDTH,)), tla.subview(weight, (0,), (WIDTH,)))
            for row in range(start, end):
                offset = row.to(tl.int64) * WIDTH
                tla.load_gm_to_ub(tla.view(x1 + offset, (WIDTH,)), tla.subview(lhs, (0,), (WIDTH,)))
                tla.load_gm_to_ub(tla.view(x2 + offset, (WIDTH,)), tla.subview(rhs, (0,), (WIDTH,)))
                with tla.scope.simd():
                    first = tla.simd.pset(32, tla.simd.PAT.VL1)
                    total = tla.simd.vdup(0.0, tl.float32)
                    for group in tla.range(groups):
                        pos = group * lanes
                        a = tla.simd.vcvt(tla.simd.vlds(lhs[pos], dist="UNPK_B16"), tl.float32)
                        b = tla.simd.vcvt(tla.simd.vlds(rhs[pos], dist="UNPK_B16"), tl.float32)
                        value = tla.simd.vadd(a, b)
                        tla.simd.vsts(z[pos], value, dist="NORM_B32")
                        rounded = tla.simd.vcvt(value, tl.bfloat16, round=tla.simd.ROUND.R, sat=False)
                        tla.simd.vsts(added[pos], rounded, dist="PK_B32")
                        square = tla.simd.vmul(value, value)
                        if REDUCTION_MODE == 1:
                            # SINGLE_N: add the horizontal sums in column order.
                            partial = tla.simd.vcadd(square)
                            total = tla.simd.vadd(total, partial, mask=first)
                        else:
                            # NORMAL: scale after squaring, then accumulate each
                            # lane in column order before the horizontal sum.
                            scaled = tla.simd.vmuls(square, 1.0 / WIDTH)
                            total = tla.simd.vadd(total, scaled)

                    if REDUCTION_MODE == 1:
                        summed = tla.simd.vdupv(total)
                        mean = tla.simd.vdiv(summed, tla.simd.vdup(WIDTH, tl.float32), precision=tla.simd.PRECISION.EXACT)
                    else:
                        mean = tla.simd.vdupv(tla.simd.vcadd(total))
                    root = tla.simd.vsqrt(tla.simd.vadds(mean, EPSILON))
                    one = tla.simd.vdup(1.0, tl.float32)
                    if REDUCTION_MODE == 1:
                        # Model the scalar reciprocal with the FP32 0-ULP FTZ path.
                        scale = tla.simd.vdiv(one, root, precision=tla.simd.PRECISION.EXACT)
                    else:
                        # NORMAL uses vector Div after vector Sqrt.
                        scale = tla.simd.vdiv(one, root)
                    tla.simd.vsts(inverse[0], scale, dist="NORM_B32")
                    tla.simd.membar("VST_VLD")
                    for block in tla.range(groups):
                        col = block * lanes
                        # Normalize the FP32 sum, never the rounded BF16 residual.
                        normalized = tla.simd.vmul(tla.simd.vlds(z[col]), scale)
                        g = tla.simd.vcvt(tla.simd.vlds(weight[col], dist="UNPK_B16"), tl.float32)
                        result = tla.simd.vcvt(
                            tla.simd.vmul(normalized, g), tl.bfloat16, round=tla.simd.ROUND.R, sat=False
                        )
                        tla.simd.vsts(output[col], result, dist="PK_B32")
                tla.store_ub_to_gm(tla.subview(added, (0,), (WIDTH,)), tla.view(residual + offset, (WIDTH,)))
                tla.store_ub_to_gm(tla.subview(inverse, (0,), (1,)), tla.view(rstd + row, (1,)))
                tla.store_ub_to_gm(tla.subview(output, (0,), (WIDTH,)), tla.view(y + offset, (WIDTH,)))


@tla.jit
def rms_norm_rope_scatter_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_T: tl.constexpr,
    EPSILON: tl.constexpr,
    KV_SIZE: tl.constexpr,
    ROPE_SIZE: tl.constexpr,
):
    """Write one paired KV and RoPE window, preserving live cache bytes only."""
    tl.static_assert(BLOCK_N == 128)
    tl.static_assert(BLOCK_R == 64)
    tl.static_assert(KV_SIZE > 0)
    tl.static_assert(ROPE_SIZE > 0 and ROPE_SIZE <= BLOCK_R and ROPE_SIZE % 2 == 0)
    tl.static_assert(KV_SIZE <= BLOCK_N * BLOCK_T)
    tl.static_assert(BLOCK_T <= 8)
    kv: tl.constexpr = KV_SIZE
    width: tl.constexpr = kv + ROPE_SIZE
    groups: tl.constexpr = (kv + BLOCK_N - 1) // BLOCK_N
    padded: tl.constexpr = groups * BLOCK_N
    reciprocal: tl.constexpr = 1.0 / kv
    with tla.scope.vector():
        # Only immutable dispatch metadata is cached. Slots change on replay.
        params = args.to(tl.pointer_type(tl.int32))
        rows = tla.load_scalar(tla.view(params, (1,)), bypass_dcache=False)
        tile_rows = tla.load_scalar(tla.view(params + 3, (1,)), bypass_dcache=False)
        pitch = tla.load_scalar(tla.view(params + 4, (1,)), bypass_dcache=False)
        start = (tileid.to(tl.int32) // 2) * tile_rows
        end = tl.minimum(start + tile_rows, rows)

        table = ios.to(tl.pointer_type(tl.int64))
        x = tla.load_scalar(tla.view(table, (1,)), bypass_dcache=False).to(tl.pointer_type(tl.float32))
        slots = tla.load_scalar(tla.view(table + 5, (1,)), bypass_dcache=False).to(tl.pointer_type(tl.int64))
        cache = tla.load_scalar(tla.view(table + 6, (1,)), bypass_dcache=False)

        if tileid % 2 == 0:
            gamma = tla.load_scalar(tla.view(table + 1, (1,)), bypass_dcache=False).to(tl.pointer_type(tl.bfloat16))
            # 11 * padded + 256 B of UB. Keep the full activation in UB for both
            # passes and stage gamma once per window, independent of slot order.
            weight = tla.alloc((padded,), tl.bfloat16)
            source = tla.alloc((padded,), tl.float32)
            if kv != 512:
                rounded = tla.alloc((padded,), tl.float32)
            quant = tla.alloc((padded,), tl.float8e4nv)
            scales = tla.alloc((64,), tl.float32)
            if kv != padded:
                tla.fill(weight, 0)
                tla.fill(source, 0.0)
            tla.load_gm_to_ub(tla.view(gamma, (kv,)), weight if kv == padded else tla.subview(weight, (0,), (kv,)))
            for row in range(start, end):
                slot = tla.load_scalar(tla.view(slots + row, (1,)))
                address = cache + slot * pitch
                tla.load_gm_to_ub(tla.view(x + row.to(tl.int64) * width, (kv,)),
                                  source if kv == padded else tla.subview(source, (0,), (kv,)))
                with tla.scope.simd():
                    first = tla.simd.pset(32, tla.simd.PAT.VL1)
                    total = tla.simd.vdup(0.0, tl.float32)
                    # Match the 64-lane AscendC accumulation before ReduceSum.
                    fragments = ()
                    for part in tl.static_range(padded // 64):
                        col = part * 64
                        raw = tla.simd.vlds(source[col])
                        if kv != padded:
                            live = tla.simd.vcmps(tla.simd.vci(col), kv, op=tla.simd.CMP.LT)
                            raw = tla.simd.vsel(live, raw, tla.simd.vdup(0.0, tl.float32))
                        bf = tla.simd.vcvt(raw, tl.bfloat16, round=tla.simd.ROUND.R, sat=False)
                        value = tla.simd.vcvt(bf, tl.float32)
                        if kv == 512:
                            fragments += (value,)
                        else:
                            tla.simd.vsts(rounded[col], value, dist="NORM_B32")
                        total = tla.simd.vadd(total, tla.simd.vmul(value, value))
                    mean = tla.simd.vmuls(tla.simd.vcadd(total), reciprocal, mask=first)
                    root = tla.simd.vsqrt(tla.simd.vadds(mean, EPSILON, mask=first), mask=first)
                    denom = tla.simd.vdupv(root)
                    if kv != 512:
                        tla.simd.membar("VST_VLD")
                    for group in tl.static_range(groups):
                        offset = group * BLOCK_N
                        g0 = tla.simd.vcvt(tla.simd.vlds(weight[offset], dist="UNPK_B16"), tl.float32)
                        g1 = tla.simd.vcvt(tla.simd.vlds(weight[offset + 64], dist="UNPK_B16"), tl.float32)
                        if kv == 512:
                            x0, x1 = fragments[2 * group], fragments[2 * group + 1]
                        else:
                            x0, x1 = tla.simd.vlds(rounded[offset]), tla.simd.vlds(rounded[offset + 64])
                        y0 = tla.simd.vmul(tla.simd.vdiv(x0, denom), g0)
                        y1 = tla.simd.vmul(tla.simd.vdiv(x1, denom), g1)
                        # The second BF16 boundary precedes both amax and FP8 conversion.
                        b0 = tla.simd.vcvt(y0, tl.bfloat16, round=tla.simd.ROUND.R, sat=False)
                        b1 = tla.simd.vcvt(y1, tl.bfloat16, round=tla.simd.ROUND.R, sat=False)
                        f0 = tla.simd.vcvt(b0, tl.float32)
                        f1 = tla.simd.vcvt(b1, tl.float32)
                        if kv != padded:
                            zero = tla.simd.vdup(0.0, tl.float32)
                            mask0 = tla.simd.vcmps(tla.simd.vci(offset), kv, op=tla.simd.CMP.LT)
                            mask1 = tla.simd.vcmps(tla.simd.vci(offset + 64), kv, op=tla.simd.CMP.LT)
                            f0 = tla.simd.vsel(mask0, f0, zero)
                            f1 = tla.simd.vsel(mask1, f1, zero)
                        maxima = tla.simd.vmax(tla.simd.vabs(f0), tla.simd.vabs(f1))
                        peak = tla.simd.vmaxs(tla.simd.vcmax(maxima), 1.0e-4)
                        scale = tla.simd.vmuls(peak, 0.0022321429569274187)
                        index = tla.simd.vbitcast(tla.simd.vdup(group, tl.int32), "uint32")
                        tla.simd.vscatter(scale, scales, index, mask=first)
                        factor = tla.simd.vdupv(scale)
                        q0 = tla.simd.vcvt(tla.simd.vdiv(f0, factor), tl.float8e4nv,
                                           round=tla.simd.ROUND.R, sat=True)
                        q1 = tla.simd.vcvt(tla.simd.vdiv(f1, factor), tl.float8e4nv,
                                           round=tla.simd.ROUND.R, sat=True)
                        tla.simd.vsts(quant[offset], q0, dist="PK4_B32")
                        tla.simd.vsts(quant[offset + 64], q1, dist="PK4_B32")
                kv_dst = address.to(tl.pointer_type(tl.float8e4nv))
                scale_dst = (address + kv + ROPE_SIZE * 2).to(tl.pointer_type(tl.float32))
                tla.store_ub_to_gm(quant if kv == padded else tla.subview(quant, (0,), (kv,)), tla.view(kv_dst, (kv,)))
                # Only live scale bytes belong to the slot. Never write UB padding.
                tla.store_ub_to_gm(tla.subview(scales, (0,), (groups,)), tla.view(scale_dst, (groups,)))
        else:
            sin = tla.load_scalar(tla.view(table + 2, (1,)), bypass_dcache=False).to(tl.pointer_type(tl.bfloat16))
            cos = tla.load_scalar(tla.view(table + 3, (1,)), bypass_dcache=False).to(tl.pointer_type(tl.bfloat16))
            tail = tla.alloc((BLOCK_R,), tl.float32)
            sine = tla.alloc((BLOCK_R,), tl.bfloat16)
            cosine = tla.alloc((BLOCK_R,), tl.bfloat16)
            rotated = tla.alloc((BLOCK_R,), tl.bfloat16)
            if ROPE_SIZE != BLOCK_R:
                tla.fill(tail, 0.0)
                tla.fill(sine, 0)
                tla.fill(cosine, 0)
            for row in range(start, end):
                slot = tla.load_scalar(tla.view(slots + row, (1,)))
                kr_dst = (cache + slot * pitch + kv).to(tl.pointer_type(tl.bfloat16))
                pos = row.to(tl.int64)
                tla.load_gm_to_ub(tla.view(x + pos * width + kv, (ROPE_SIZE,)),
                                  tail if ROPE_SIZE == BLOCK_R else tla.subview(tail, (0,), (ROPE_SIZE,)))
                tla.load_gm_to_ub(tla.view(sin + pos * ROPE_SIZE, (ROPE_SIZE,)),
                                  sine if ROPE_SIZE == BLOCK_R else tla.subview(sine, (0,), (ROPE_SIZE,)))
                tla.load_gm_to_ub(tla.view(cos + pos * ROPE_SIZE, (ROPE_SIZE,)),
                                  cosine if ROPE_SIZE == BLOCK_R else tla.subview(cosine, (0,), (ROPE_SIZE,)))
                with tla.scope.simd():
                    raw_tail = tla.simd.vlds(tail[0])
                    tail_bf = tla.simd.vcvt(raw_tail, tl.bfloat16, round=tla.simd.ROUND.R, sat=False)
                    values = tla.simd.vcvt(tail_bf, tl.float32)
                    sin_f = tla.simd.vcvt(tla.simd.vlds(sine[0], dist="UNPK_B16"), tl.float32)
                    cos_f = tla.simd.vcvt(tla.simd.vlds(cosine[0], dist="UNPK_B16"), tl.float32)
                    # Keep X interleaved. Lanes 2i and 2i+1 use coefficients i
                    # and ROPE_SIZE/2+i respectively; only the low half of sin is negated.
                    lanes = tla.simd.vbitcast(tla.simd.vci(0), "uint32")
                    one = tla.simd.vdup(1, tl.uint32)
                    if ROPE_SIZE == BLOCK_R:
                        half = tla.simd.vshls(tla.simd.vand(lanes, one), 5)
                        coeff = tla.simd.vor(tla.simd.vshrs(lanes, 1), half)
                        partner = tla.simd.vselr(values, tla.simd.vxor(lanes, one))
                        lo = tla.simd.pset(32, tla.simd.PAT.VL32)
                        signed_sin = tla.simd.vsel(lo, tla.simd.vneg(sin_f), sin_f)
                        direct = tla.simd.vmul(values, tla.simd.vselr(cos_f, coeff))
                        cross = tla.simd.vmul(partner, tla.simd.vselr(signed_sin, coeff))
                    else:
                        even = tla.simd.vcmps(tla.simd.vand(lanes, one), 0, op=tla.simd.CMP.EQ)
                        idx = tla.simd.vshrs(lanes, 1)
                        coeff = tla.simd.vsel(even, idx, tla.simd.vadds(idx, ROPE_SIZE // 2))
                        partner = tla.simd.vselr(values, tla.simd.vxor(lanes, one))
                        sine_coeff = tla.simd.vselr(sin_f, coeff)
                        signed_sin = tla.simd.vsel(even, tla.simd.vneg(sine_coeff), sine_coeff)
                        direct = tla.simd.vmul(values, tla.simd.vselr(cos_f, coeff))
                        cross = tla.simd.vmul(partner, signed_sin)
                    result = tla.simd.vcvt(tla.simd.vadd(direct, cross), tl.bfloat16,
                                           round=tla.simd.ROUND.R, sat=False)
                    tla.simd.vsts(rotated[0], result, dist="PK_B32")
                tla.store_ub_to_gm(rotated if ROPE_SIZE == BLOCK_R else tla.subview(rotated, (0,), (ROPE_SIZE,)),
                                   tla.view(kr_dst, (ROPE_SIZE,)))


@triton.jit
def _rotate_heads(src, dst, cos, sin, heads, BLOCK_HEADS: tl.constexpr):
    offsets = tl.arange(0, BLOCK_HEADS)[:, None] * 128 + tl.arange(0, 64)[None, :]
    for first in tl.range(0, heads, BLOCK_HEADS):
        active = (first + tl.arange(0, BLOCK_HEADS))[:, None] < heads
        x = tl.load(src + first * 128 + offsets, active, other=0)
        tail = tl.load(src + first * 128 + offsets + 64, active, other=0)
        even, odd = tl.split(tl.reshape(x.to(tl.float32), (BLOCK_HEADS, 32, 2)))
        lo = even * cos[None, :] - odd * sin[None, :]
        hi = odd * cos[None, :] + even * sin[None, :]
        output = tl.reshape(tl.join(lo, hi), (BLOCK_HEADS, 64)).to(tl.bfloat16)
        tl.store(dst + first * 128 + offsets, output, active)
        tl.store(dst + first * 128 + offsets + 64, tail, active)


@triton.jit
def indexer_rope_compute(ios, args, tileid, tilecnt, BLOCK_N: tl.constexpr):
    """Interleaved BF16 RoPE: head=128, rotary prefix=64, compact cache=64.

    ABI: M,QH,KH,QS,KS,CS,QOS,KOS,P,TILE_ROWS (int32 element strides).
    Load contiguous ranges and rearrange pairs on chip. Repeated cache
    indices and XOR partner addresses lower to SIMT indirect loads, which
    faulted in the A5 mixed megakernel reproducer.
    """
    tl.static_assert(BLOCK_N == 128)
    with al.scope(core_mode="vector"):
        ap = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(ap + 0)
        QH = tl.load(ap + 1)
        KH = tl.load(ap + 2)
        QS = tl.load(ap + 3).to(tl.int64)
        KS = tl.load(ap + 4).to(tl.int64)
        CS = tl.load(ap + 5).to(tl.int64)
        QOS = tl.load(ap + 6).to(tl.int64)
        KOS = tl.load(ap + 7).to(tl.int64)
        P = tl.load(ap + 8)
        TILE_ROWS = tl.load(ap + 9)
        ip = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        pos_ptr = tl.load(ip + 0).to(tl.pointer_type(tl.int64))
        q_ptr = tl.load(ip + 1).to(tl.pointer_type(tl.bfloat16))
        k_ptr = tl.load(ip + 2).to(tl.pointer_type(tl.bfloat16))
        cache_ptr = tl.load(ip + 3).to(tl.pointer_type(tl.bfloat16))
        qo_ptr = tl.load(ip + 4).to(tl.pointer_type(tl.bfloat16))
        ko_ptr = tl.load(ip + 5).to(tl.pointer_type(tl.bfloat16))
        lanes = tl.arange(0, 32)
        start = tileid.to(tl.int64) * TILE_ROWS
        for row in tl.range(start, tl.minimum(start + TILE_ROWS, M)):
            position = tl.load(pos_ptr + row)
            if (position >= 0) & (position < P):
                cos = tl.load(cache_ptr + position * CS + lanes).to(tl.float32)
                sin = tl.load(cache_ptr + position * CS + lanes + 32).to(tl.float32)
                _rotate_heads(q_ptr + row * QS, qo_ptr + row * QOS, cos, sin, QH, 8)
                _rotate_heads(k_ptr + row * KS, ko_ptr + row * KOS, cos, sin, KH, 1)


@triton.jit
def _rms_ptr(ios, slot: tl.constexpr, dtype: tl.constexpr):
    return tl.load((ios.to(tl.uint64) + slot * 8).to(tl.pointer_type(tl.int64))).to(
        tl.pointer_type(dtype)
    )


@triton.jit
def _rms_mean_segment(src, avg, SIZE: tl.constexpr, LANES: tl.constexpr):
    cols = tl.arange(0, LANES)
    if src.dtype.element_ty == tl.bfloat16 and SIZE > 256 and SIZE <= LANES and LANES <= 8192:
        # AscendC ReduceSum on A5 reduces each 64-element FP32 vector,
        # then reduces the partial sums in groups of 64 before merging them.
        values = tl.load(src + cols, cols < SIZE, other=0).to(tl.float32)
        scaled_squares = (values * values) * avg
        partials = tl.sum(tl.reshape(scaled_squares, (LANES // 64, 64)), 1)
        if LANES > 4096:
            group = tl.arange(0, LANES // 64)
            lower = tl.sum(tl.where(group < 64, partials, 0.0), 0)
            upper = tl.sum(tl.where(group >= 64, partials, 0.0), 0)
            total = lower + upper
        else:
            total = tl.sum(partials, 0)
    else:
        total = tl.full((), 0, tl.float32)
        for part in range(tl.cdiv(SIZE, LANES)):
            idx = part * LANES + cols
            values = tl.load(src + idx, idx < SIZE, other=0).to(tl.float32)
            total += tl.sum((values * values) * avg, 0)
    return total


@triton.jit
def _rms_store_segment(src, gamma, dst, inv, SIZE: tl.constexpr, LANES: tl.constexpr, DTYPE: tl.constexpr):
    cols = tl.arange(0, LANES)
    for part in range(tl.cdiv(SIZE, LANES)):
        idx = part * LANES + cols
        values = tl.load(src + idx, idx < SIZE, other=0).to(tl.float32) * inv
        weight = tl.load(gamma + idx, idx < SIZE, other=0)
        if DTYPE.is_fp16():
            values = values.to(tl.float16)
        tl.store(dst + idx, values * weight, idx < SIZE)


@triton.jit
def rms_norm_compute(
    ios, args, tileid, tilecnt, DTYPE: tl.constexpr, WRITE_RSTD: tl.constexpr,
    BLOCK_N: tl.constexpr, N: tl.constexpr, HEADS: tl.constexpr,
):
    with al.scope(core_mode="vector"):
        # Packed RmsNormForwardTilingData from the AscendC host tiler.
        p = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        rows, stride, block_rows = tl.load(p), tl.load(p + 2), tl.load(p + 4)
        eps = tl.load(p + 7).to(tl.float32, bitcast=True)
        avg = tl.load(p + 8).to(tl.float32, bitcast=True)
        offset = tl.load(p + 10).to(tl.int64)
        x, gamma, y = _rms_ptr(ios, 0, DTYPE), _rms_ptr(ios, 1, DTYPE), _rms_ptr(ios, 2, DTYPE)
        if WRITE_RSTD:
            rstd_out = _rms_ptr(ios, 3, tl.float32)
        # Limit live vectors within a native column segment for wider dtypes
        # and multi-head/rstd kernels. Native task and segment boundaries stay fixed.
        limit: tl.constexpr = 4096 if DTYPE == tl.float32 or HEADS > 1 or WRITE_RSTD else BLOCK_N
        lanes: tl.constexpr = triton.next_power_of_2(min(BLOCK_N, limit))
        tail_size: tl.constexpr = N % BLOCK_N
        tail_lanes: tl.constexpr = triton.next_power_of_2(max(1, min(tail_size, limit)))
        first = tileid.to(tl.int64) * block_rows
        for row in tl.range(first, tl.minimum(first + block_rows, rows)):
            src = x + offset + (row // HEADS) * stride + (row % HEADS) * N
            dst = y + row * N
            mean_square = tl.full((), 0, tl.float32)
            for chunk in range(N // BLOCK_N):
                mean_square += _rms_mean_segment(src + chunk * BLOCK_N, avg, BLOCK_N, lanes)
            if tail_size:
                mean_square += _rms_mean_segment(src + N - tail_size, avg, tail_size, tail_lanes)
            inv = tl.rsqrt(mean_square + eps)
            if WRITE_RSTD:
                tl.store(rstd_out + row, inv)
            for chunk in range(N // BLOCK_N):
                start = chunk * BLOCK_N
                _rms_store_segment(src + start, gamma + start, dst + start, inv, BLOCK_N, lanes, DTYPE)
            if tail_size:
                start = N - tail_size
                _rms_store_segment(src + start, gamma + start, dst + start, inv, tail_size, tail_lanes, DTYPE)
