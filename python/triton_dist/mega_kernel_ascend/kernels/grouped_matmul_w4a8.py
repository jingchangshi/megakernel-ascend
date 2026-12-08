# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""MX W4A8 grouped matmul. AIV expands packed FP4, AIC accumulates into FP32."""
import triton.language as tl
import triton.language.extra.tla as tla
from triton.language.extra.tla.sync import MODE, PIPE, block_set_flag, block_wait_flag, set_flag, wait_flag


@tla.jit
def grouped_matmul_w4a8_compute(ios, args, tileid, tilecnt, BM: tla.constexpr, BN: tla.constexpr,
                                BK: tla.constexpr, L0_K: tla.constexpr, N: tla.constexpr, K: tla.constexpr):
    # MK passes device addresses as uint64 in the grouped-matmul ABI.
    ptr = ios.to(tl.pointer_type(tl.uint64))
    x = tla.load_scalar(tla.view(ptr, (1,))).to(tl.pointer_type(tl.float8e4nv))
    w = tla.load_scalar(tla.view(ptr + 1, (1,))).to(tl.pointer_type(tl.uint8))
    ends = tla.load_scalar(tla.view(ptr + 2, (1,))).to(tl.pointer_type(tl.int64))
    xs = tla.load_scalar(tla.view(ptr + 3, (1,))).to(tl.pointer_type(tl.uint8))
    ws = tla.load_scalar(tla.view(ptr + 4, (1,))).to(tl.pointer_type(tl.uint8))
    active = tla.load_scalar(tla.view(ptr + 5, (1,))).to(tl.pointer_type(tl.int32))
    y = tla.load_scalar(tla.view(ptr + 7, (1,))).to(tl.pointer_type(tl.bfloat16))
    params = args.to(tl.pointer_type(tl.uint64))
    m = tla.load_scalar(tla.view(params, (1,))).to(tl.int64)
    groups = tla.load_scalar(tla.view(params + 3, (1,))).to(tl.int64)
    count = min(tla.load_scalar(tla.view(active, (1,))).to(tl.int64), groups)
    scale_stride: tla.constexpr = (K + 63) // 64 * 2
    columns: tla.constexpr = (N + BN - 1) // BN
    # Two AIVs split a K panel in packed NZ order and publish each stage to AIC.
    half_k32: tla.constexpr = BK // 64
    packed_banks = tla.alloc((2 * half_k32 * BN * 16,), tl.uint8, space="ub")
    decoded_banks = tla.alloc((2 * half_k32 * BN * 32,), tl.float8e4nv, space="ub")
    activations = tla.alloc((2 * BK * BM,), tl.float8e4nv, space="l1")
    # Each L0A/L0B bank holds 32 KiB. An MX call can consume the entire L1
    # panel when splitting at that capacity yields the selected L0_K. For
    # narrower tiles, limit the call to L0_K explicitly.
    mx_k: tla.constexpr = BK if max(BM, BN) * L0_K == 32768 else L0_K
    weights = tla.alloc((2 * BK * BN,), tl.float8e4nv, space="l1")
    scales_a = tla.alloc((2 * BM * (mx_k // 32),), tl.uint8, space="l1")
    scales_b = tla.alloc((2 * BN * (mx_k // 32),), tl.uint8, space="l1")
    paired_k: tla.constexpr = K // 64 * 64
    if K % 64:
        # MX instructions consume pairs of K32 groups. The stored spare
        # exponent is unspecified and may be 255 (NaN).
        sa_tail = tla.alloc((BM // 16, 1, 16, 2), tl.uint8, space="l1")
        sb_tail = tla.alloc((BN // 16, 1, 16, 2), tl.uint8, space="l1")
        scale_rows: tla.constexpr = max(128, BM, BN)
        tail_pairs = tla.alloc((scale_rows, 2), tl.uint8, space="ub")
        zero_b = tla.alloc((BN * 32,), tl.float8e4nv, space="ub")
        with tla.scope.vector():
            with tla.scope.simd():
                for t in tla.range(BN // 8):
                    tla.simd.vsts(zero_b[t * 256], tla.simd.vbitcast(tla.simd.vdup(0, "u8"), "fp8e4nv"),
                                  dist="NORM_B8")
    # Each AIV owns two packed/decoded UB banks. Cube owns the matching L1 banks.
    with tla.scope.vector():
        for stage in tl.static_range(2):
            set_flag(PIPE.V, PIPE.MTE2, stage + 2)
            set_flag(PIPE.MTE3, PIPE.V, stage + 2)
        if K % 64:
            tla.sync.barrier(PIPE.ALL)
    with tla.scope.cube():
        set_flag(PIPE.F, PIPE.M, 2)
        set_flag(PIPE.F, PIPE.M, 3)
        for bank in tl.static_range(2):
            # Manual sync owns the two release events. The MX calls share one
            # L0 bank index so MTE1 can fill one bank while M reads the other.
            set_flag(PIPE.M, PIPE.MTE1, bank)
            set_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
            block_set_flag(MODE.BLOCK, PIPE.MTE1, bank + 4)
    # Alternate outputs so Fixpipe can finish one while Cube computes the next.
    acc_pair = tla.alloc((2 * BM * BN,), tl.float32, space="l0c")
    for ordinal in tla.range(tileid.to(tl.int64), count, tilecnt.to(tl.int64)):
        expert = tla.load_scalar(tla.view(active + ordinal + 1, (1,))).to(tl.int64)
        if (expert >= 0) & (expert < groups):
            end = min(tla.load_scalar(tla.view(ends + expert, (1,))), m)
            prev = tla.load_scalar(tla.view(ends + max(expert - 1, 0), (1,)))
            start = max(prev * (expert > 0), 0)
            group_m = end - start
            if group_m > 0:
                # AscendC GetTileM balances expert rows on 16-row boundaries.
                blocks = (group_m + BM - 1) // BM
                tile_m = tl.cast(BM, tl.int64) if group_m <= BM else ((group_m // blocks + 15) // 16) * 16
                row_blocks = (group_m + tile_m - 1) // tile_m
                for idx in tla.range(row_blocks * columns):
                    # GemmIdentityBlockSwizzle<3, 0>: traverse groups of three row tiles.
                    band = idx // (3 * columns)
                    within = idx % (3 * columns)
                    height = min(3, row_blocks - 3 * band)
                    row_offset = (3 * band + within % height) * tile_m
                    row = start + row_offset
                    column = within // height
                    col = (column if band % 2 == 0 else columns - column - 1) * BN
                    rows = min(group_m - row_offset, tile_m)
                    wa = w + expert * (N * K // 2) + col * 16
                    xb = x + row * K
                    sx = xs + row * scale_stride
                    sw = ws + (expert * N + col) * scale_stride
                    out = y + row * N + col
                    cols = BN if N % BN == 0 else min(N - col, BN)
                    acc_buf = tla.subview(acc_pair, offsets=((idx % 2) * BM * BN,), sizes=(BM * BN,))
                    for pair in tla.range((K + 2 * BK - 1) // (2 * BK)):
                        for stage in tl.static_range(2):
                            panel = pair * 2 + stage
                            if not ((K + BK - 1) // BK % 2) or panel < (K + BK - 1) // BK:
                                depth = BK if K % BK == 0 else min(K - panel * BK, BK)
                                with tla.scope.vector():
                                    packed = tla.reshape(
                                        tla.subview(packed_banks, offsets=(stage * half_k32 * BN * 16,), sizes=(half_k32 * BN * 16,)),
                                        (half_k32, BN * 16))
                                    decoded = tla.subview(decoded_banks, offsets=(stage * half_k32 * BN * 32,), sizes=(half_k32 * BN * 32,))
                                    half = tla.sub_block_id()
                                    first = half * half_k32
                                    k32 = half_k32 if K % BK == 0 else min(max(depth // 32 - first, 0), half_k32)
                                    if k32 > 0:
                                        wait_flag(PIPE.V, PIPE.MTE2, stage + 2)
                                        src = wa + (panel * (BK // 32) + first) * N * 16
                                        if N % BN or (K % BK):
                                            part = tla.subview(packed, offsets=(0, 0), sizes=(k32, cols * 16))
                                            tla.load_gm_to_ub(tla.view(src, (k32, cols * 16), strides=(N * 16, 1)), part)
                                        else:
                                            tla.load_gm_to_ub(tla.view(src, (half_k32, BN * 16), strides=(N * 16, 1)), packed)
                                        set_flag(PIPE.MTE2, PIPE.V, stage + 2)
                                        wait_flag(PIPE.MTE2, PIPE.V, stage + 2)
                                        wait_flag(PIPE.MTE3, PIPE.V, stage + 2)
                                        flat = tla.reshape(packed, (half_k32 * BN * 16,))
                                        with tla.scope.simd():
                                            # US_B8 duplicates a packed byte. The shifts place its two FP4
                                            # nibbles into E4M3 bytes at 1/64 scale, including signed zero.
                                            pattern = tla.simd.vbitcast(tla.simd.vdup(1, "u16"), "u8")
                                            even = tla.simd.vcmp(pattern, tla.simd.vdup(0, "u8"), op=tla.simd.CMP.NE)
                                            for chunk in tla.range(k32 * BN // 8):
                                                raw = tla.simd.vbitcast(tla.simd.vlds(flat[chunk * 128], dist="US_B8"), "i8")
                                                high = tla.simd.vshrs(raw, 2)
                                                low = tla.simd.vshrs(tla.simd.vshls(raw, 4), 2)
                                                lanes = tla.simd.vbitcast(tla.simd.vsel(even, low, high), "u8")
                                                bits = tla.simd.vand(lanes, tla.simd.vdup(0x9c, "u8"))
                                                tla.simd.vsts(decoded[chunk * 256], tla.simd.vbitcast(bits, "fp8e4nv"), dist="NORM_B8")
                                    if k32 > 0:
                                        set_flag(PIPE.V, PIPE.MTE3, stage + 2)
                                        set_flag(PIPE.V, PIPE.MTE2, stage + 2)
                                    block_wait_flag(MODE.BLOCK, PIPE.MTE3, stage + 4)
                                    if k32 > 0:
                                        wait_flag(PIPE.V, PIPE.MTE3, stage + 2)
                                        dst = tla.subview(weights, offsets=((2 * stage + half) * (BK * BN // 2),),
                                                          sizes=(BK * BN // 2,))
                                        tla.copy_ub_to_l1(decoded, dst)
                                        set_flag(PIPE.MTE3, PIPE.V, stage + 2)
                                    if K % 64 and panel == (K - 1) // BK:
                                        pad_k32: tla.constexpr = (K % BK) // 32
                                        if half == pad_k32 // half_k32:
                                            pad = tla.subview(weights, offsets=(stage * BK * BN + pad_k32 * BN * 32,),
                                                              sizes=(BN * 32,))
                                            tla.copy_ub_to_l1(zero_b, pad)
                                        tla.sync.barrier(PIPE.ALL)
                                        # One AIV prepares A scales, its sibling prepares B scales.
                                        num_rows = rows if half == 0 else tl.cast(cols, tl.int64)
                                        take = tla.subview(tail_pairs, offsets=(0, 0), sizes=(num_rows, 2))
                                        if half == 0:
                                            tla.load_gm_to_ub(tla.view(sx + paired_k // 32, (num_rows, 2), strides=(scale_stride, 1)), take)
                                        else:
                                            tla.load_gm_to_ub(tla.view(sw + paired_k // 32, (num_rows, 2), strides=(scale_stride, 1)), take)
                                        tla.sync.barrier(PIPE.ALL)
                                        flat_scales = tla.reshape(tail_pairs, (scale_rows * 2,))
                                        with tla.scope.simd():
                                            mask = tla.simd.vbitcast(tla.simd.vdup(0xff, "u16"), "u8")
                                            for t in tla.range(scale_rows // 128):
                                                vals = tla.simd.vlds(flat_scales[t * 256])
                                                tla.simd.vsts(flat_scales[t * 256], tla.simd.vand(vals, mask), dist="NORM_B8")
                                        tla.sync.barrier(PIPE.ALL)
                                        if half == 0:
                                            tla.copy_ub_to_l1(tla.subview(flat_scales, offsets=(0,), sizes=(BM * 2,)),
                                                              tla.reshape(sa_tail, (BM * 2,)))
                                        else:
                                            tla.copy_ub_to_l1(tla.subview(flat_scales, offsets=(0,), sizes=(BN * 2,)),
                                                              tla.reshape(sb_tail, (BN * 2,)))
                                    if K % 64:
                                        tla.sync.barrier(PIPE.ALL)
                                    block_set_flag(MODE.BLOCK, PIPE.MTE3, stage)
                                with tla.scope.cube():
                                    wait_flag(PIPE.MTE1, PIPE.MTE2, stage + 2)
                                    a = tla.reshape(tla.subview(activations, offsets=(stage * BK * BM,), sizes=(BK * BM,)),
                                                    (BK // 32, BM // 16, 16, 32))
                                    tla.load_gm_to_l1(tla.view(xb + panel * BK, (rows, depth), strides=(K, 1)), a)
                                    b = tla.reshape(tla.subview(weights, offsets=(stage * BK * BN,), sizes=(BK * BN,)),
                                                    (BK // 32, BN // 16, 16, 32))
                                    paired_depth = depth // 64 * 64
                                    for s in tla.range((paired_depth + mx_k - 1) // mx_k):
                                        if s > 0:
                                            set_flag(PIPE.MTE1, PIPE.MTE2, stage + 2)
                                            wait_flag(PIPE.MTE1, PIPE.MTE2, stage + 2)
                                        ka = s * (mx_k // 32)
                                        ks = panel * (BK // 32) + ka
                                        live = min(paired_depth - s * mx_k, mx_k)
                                        a0 = tla.subview(a, offsets=(ka, 0, 0, 0), sizes=(mx_k // 32, BM // 16, 16, 32))
                                        b0 = tla.subview(b, offsets=(ka, 0, 0, 0), sizes=(mx_k // 32, BN // 16, 16, 32))
                                        sa = tla.reshape(
                                            tla.subview(scales_a, offsets=(stage * BM * (mx_k // 32),), sizes=(BM * (mx_k // 32),)),
                                            (BM // 16, mx_k // 64, 16, 2))
                                        sb = tla.reshape(
                                            tla.subview(scales_b, offsets=(stage * BN * (mx_k // 32),), sizes=(BN * (mx_k // 32),)),
                                            (BN // 16, mx_k // 64, 16, 2))
                                        tla.load_gm_to_l1_mx_scale(tla.view(sx + ks, (rows, live // 32), strides=(scale_stride, 1)), sa)
                                        tla.load_gm_to_l1_mx_scale(tla.view(sw + ks, (cols, live // 32), strides=(scale_stride, 1)), sb)
                                        if s == 0:
                                            block_wait_flag(MODE.BLOCK, PIPE.MTE1, stage)
                                        set_flag(PIPE.MTE2, PIPE.MTE1, stage + 2)
                                        wait_flag(PIPE.MTE2, PIPE.MTE1, stage + 2)
                                        if panel == 0 and s == 0:
                                            wait_flag(PIPE.F, PIPE.M, 2 + idx % 2)
                                        for cap in tl.static_range(16, BM + 1, 16):
                                            if BM == 16 or (rows <= cap and rows > cap - 16):
                                                acc = tla.reshape(tla.subview(acc_buf, offsets=(0,), sizes=(cap * BN,)),
                                                                  (BN // 16, cap // 16, 16, 16))
                                                if paired_k % mx_k and live < mx_k:
                                                    if panel == 0 and s == 0:
                                                        tla.cube.mmad_mx(
                                                            a0, b0, sa, sb, acc, real_m=cap,
                                                            transpose_b=True, l0_double_buffer=True,
                                                            clear_accum=True, real_k=paired_k % mx_k)
                                                    else:
                                                        tla.cube.mmad_mx(
                                                            a0, b0, sa, sb, acc, real_m=cap,
                                                            transpose_b=True, l0_double_buffer=True,
                                                            real_k=paired_k % mx_k)
                                                elif panel == 0 and s == 0:
                                                    tla.cube.mmad_mx(
                                                        a0, b0, sa, sb, acc, real_m=cap,
                                                        transpose_b=True, l0_double_buffer=True,
                                                        clear_accum=True)
                                                else:
                                                    tla.cube.mmad_mx(
                                                        a0, b0, sa, sb, acc, real_m=cap,
                                                        transpose_b=True, l0_double_buffer=True)
                                    if K % 64 and panel == (K - 1) // BK:
                                        if paired_depth == 0:
                                            block_wait_flag(MODE.BLOCK, PIPE.MTE1, stage)
                                        tail_k32: tla.constexpr = (paired_k % BK) // 32
                                        pad_a = tla.subview(a, offsets=(tail_k32 + 1, 0, 0, 0), sizes=(1, BM // 16, 16, 32))
                                        tla.load_gm_to_l1(tla.view(xb + paired_k, (rows, 32), strides=(K, 1)), pad_a)
                                        set_flag(PIPE.MTE2, PIPE.MTE1, stage + 2)
                                        wait_flag(PIPE.MTE2, PIPE.MTE1, stage + 2)
                                        if paired_k == 0:
                                            wait_flag(PIPE.F, PIPE.M, 2 + idx % 2)
                                        at = tla.subview(a, offsets=(tail_k32, 0, 0, 0), sizes=(2, BM // 16, 16, 32))
                                        bt = tla.subview(b, offsets=(tail_k32, 0, 0, 0), sizes=(2, BN // 16, 16, 32))
                                        for cap in tl.static_range(16, BM + 1, 16):
                                            if BM == 16 or (rows <= cap and rows > cap - 16):
                                                acc = tla.reshape(tla.subview(acc_buf, offsets=(0,), sizes=(cap * BN,)),
                                                                  (BN // 16, cap // 16, 16, 16))
                                                tla.cube.mmad_mx(
                                                    at, bt, sa_tail, sb_tail, acc, real_m=cap,
                                                    transpose_b=True, l0_double_buffer=True, clear_accum=paired_k == 0)
                                    set_flag(PIPE.MTE1, PIPE.MTE2, stage + 2)
                                    block_set_flag(MODE.BLOCK, PIPE.MTE1, stage + 4)
                    with tla.scope.cube():
                        set_flag(PIPE.M, PIPE.F, 2)
                        wait_flag(PIPE.M, PIPE.F, 2)
                        # Restore the unpack scale in Fixpipe before the one BF16 rounding.
                        for cap in tl.static_range(16, BM + 1, 16):
                            if BM == 16 or (rows <= cap and rows > cap - 16):
                                acc = tla.reshape(tla.subview(acc_buf, offsets=(0,), sizes=(cap * BN,)),
                                                  (BN // 16, cap // 16, 16, 16))
                                tla.store_l0c_to_gm(acc, tla.view(out, (rows, cols), strides=(N, 1)),
                                            tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                                pre_quant=tla.FixpipePreQuantMode.QF322BF16_PRE, quant_scale=64.0))
                        set_flag(PIPE.F, PIPE.M, 2 + idx % 2)
    with tla.scope.cube():
        wait_flag(PIPE.F, PIPE.M, 2)
        wait_flag(PIPE.F, PIPE.M, 3)
        for bank in tl.static_range(2):
            wait_flag(PIPE.M, PIPE.MTE1, bank)
            wait_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
    with tla.scope.vector():
        for stage in tl.static_range(2):
            wait_flag(PIPE.V, PIPE.MTE2, stage + 2)
            wait_flag(PIPE.MTE3, PIPE.V, stage + 2)
        for bank in tl.static_range(2):
            block_wait_flag(MODE.BLOCK, PIPE.MTE3, bank + 4)
