# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""TLA fused gate/up, SwiGLU and MX quantization for physical K32/K64.

The GLM K32 route retains resident activations and compact K512 scale batches.
The general route supports physical K64 fractals and K32/N tails without
changing BF16 rounding or MX32 quantization boundaries.
"""
import triton.language as tl
import triton.language.extra.tla as tla
from triton.language.extra.tla.sync import MODE, PIPE, block_set_flag, block_wait_flag, set_flag, wait_flag

@tla.jit
def grouped_matmul_w4a8_swiglu_quant_compute(ios, args, tileid, tilecnt,
        BLOCK_SIZE_M: tla.constexpr, BLOCK_SIZE_N: tla.constexpr,
        BLOCK_SIZE_K: tla.constexpr, N: tla.constexpr, K: tla.constexpr,
        L0_K: tla.constexpr, weight_layout: tla.constexpr="k32"):
    tl.static_assert(weight_layout == "k32" or weight_layout == "k64")
    tl.static_assert(K % 32 == 0 and N % 32 == 0)
    tl.static_assert(weight_layout != "k64" or K % 64 == 0)
    if weight_layout == "k32" and K % 128 == 0 and N % 128 == 0:
        BM: tla.constexpr = BLOCK_SIZE_M
        BN: tla.constexpr = BLOCK_SIZE_N
        BK: tla.constexpr = BLOCK_SIZE_K
        tl.static_assert(BM == 16 and (BK == 128 or BK == 256) and L0_K == 128
                         and BK % L0_K == 0 and K % BK == 0 and N % 128 == 0)
        ptr = ios.to(tl.pointer_type(tl.uint64))
        x = tla.load_scalar(tla.view(ptr, (1,))).to(tl.pointer_type(tl.float8e4nv))
        w = tla.load_scalar(tla.view(ptr + 1, (1,))).to(tl.pointer_type(tl.uint8))
        ends = tla.load_scalar(tla.view(ptr + 2, (1,))).to(tl.pointer_type(tl.int64))
        xs = tla.load_scalar(tla.view(ptr + 3, (1,))).to(tl.pointer_type(tl.uint8))
        ws = tla.load_scalar(tla.view(ptr + 4, (1,))).to(tl.pointer_type(tl.uint8))
        active = tla.load_scalar(tla.view(ptr + 5, (1,))).to(tl.pointer_type(tl.int32))
        gate_up = tla.load_scalar(tla.view(ptr + 7, (1,))).to(tl.pointer_type(tl.bfloat16))
        y = tla.load_scalar(tla.view(ptr + 8, (1,))).to(tl.pointer_type(tl.float8e4nv))
        ys = tla.load_scalar(tla.view(ptr + 9, (1,))).to(tl.pointer_type(tl.uint8))
        yo = tla.load_scalar(tla.view(ptr + 10, (1,))).to(tl.pointer_type(tl.bfloat16))
        params = args.to(tl.pointer_type(tl.uint64))
        m = tla.load_scalar(tla.view(params, (1,))).to(tl.int64)
        groups = tla.load_scalar(tla.view(params + 3, (1,))).to(tl.int64)
        count = min(tla.load_scalar(tla.view(active, (1,))).to(tl.int64), groups)
        half_n: tla.constexpr = N // 2
        scale_stride: tla.constexpr = K // 32
        out_stride: tla.constexpr = (half_n + 63) // 64 * 2
        half_k32: tla.constexpr = BK // 64
        packed_banks = tla.alloc((2 * half_k32 * BN * 16,), tl.uint8, space='ub')
        decoded_banks = tla.alloc((2 * half_k32 * BN * 32,), tl.float8e4nv, space='ub')
        activations = tla.alloc((K * BM,), tl.float8e4nv, space='l1')
        weights = tla.alloc((2 * BK * BN,), tl.float8e4nv, space='l1')
        scales_a = tla.alloc((BM * (K // 32),), tl.uint8, space='l1')
        # A compact K512 call splits into four K128 steps at BN256 with two
        # 32-KiB L0B banks. Other shapes retain the exact-tested K128 route.
        BATCH_SCALES: tla.constexpr = BN == 256 and BK == 256 and K % (2 * BK) == 0
        SCALE_K: tla.constexpr = 2 * BK if BATCH_SCALES else 2 * L0_K
        scales_b = tla.alloc((BN * (SCALE_K // 32),), tl.uint8, space='l1')
        accumulators = tla.alloc((2 * BM * BN,), tl.float32, space='l0c')
        # UNPK_B16 reads 64 BF16 values for each 32-value MX group. A final
        # 32-element pad keeps the last full-width read inside allocated UB.
        gate_storage = tla.alloc((BM // 2 * BN + 32,), tl.bfloat16, space='ub')
        up_storage = tla.alloc((BM // 2 * BN + 32,), tl.bfloat16, space='ub')
        gate = tla.reshape(tla.subview(gate_storage, offsets=(0,), sizes=(BM // 2 * BN,)), (BM // 2, BN))
        up = tla.reshape(tla.subview(up_storage, offsets=(0,), sizes=(BM // 2 * BN,)), (BM // 2, BN))
        # Keep GM output staging separate from the Fixpipe destinations. The
        # projections must survive the remaining epilogue until MTE3 stores them.
        gate_bf16 = tla.alloc((BM // 2, BN), tl.bfloat16, space='ub')
        up_bf16 = tla.alloc((BM // 2, BN), tl.bfloat16, space='ub')
        origin = tla.alloc((BM // 2, BN), tl.bfloat16, space='ub')
        quant = tla.alloc((BM // 2, BN), tl.float8e4nv, space='ub')
        # MTE3 reads a 32-byte-aligned UB row even when GM stores only two scales.
        scales = tla.alloc((BM // 2, 32), tl.uint8, space='ub')
        with tla.scope.vector():
            block_set_flag(MODE.BLOCK, PIPE.V, 3)
            for stage in tl.static_range(2):
                set_flag(PIPE.V, PIPE.MTE2, stage + 2)
                set_flag(PIPE.MTE3, PIPE.V, stage + 2)
        with tla.scope.cube():
            set_flag(PIPE.MTE1, PIPE.MTE2, 4)
            if BATCH_SCALES:
                set_flag(PIPE.MTE1, PIPE.MTE2, 5)
            for bank in tl.static_range(2):
                set_flag(PIPE.F, PIPE.M, bank + 2)
                set_flag(PIPE.M, PIPE.MTE1, bank)
                set_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
                block_set_flag(MODE.BLOCK, PIPE.MTE1, bank + 4)
        for ordinal in tla.range(tileid.to(tl.int64), count, tilecnt.to(tl.int64)):
            expert = tla.load_scalar(tla.view(active + ordinal + 1, (1,))).to(tl.int64)
            if (expert >= 0) & (expert < groups):
                end = min(tla.load_scalar(tla.view(ends + expert, (1,))), m)
                prev = tla.load_scalar(tla.view(ends + max(expert - 1, 0), (1,)))
                start = max(prev * (expert > 0), 0)
                for block in tla.range((end - start + BM - 1) // BM * ((half_n + BN - 1) // BN)):
                    row = start + block // ((half_n + BN - 1) // BN) * BM
                    col = block % ((half_n + BN - 1) // BN) * BN
                    rows = min(end - row, BM)
                    cols = min(half_n - col, BN)
                    with tla.scope.cube():
                        # Keep the full row tile resident through both K reductions.
                        # Event 4 protects it from the preceding tile's L1 readers.
                        wait_flag(PIPE.MTE1, PIPE.MTE2, 4)
                        a_all = tla.reshape(activations, (K // 32, BM // 16, 16, 32))
                        sa_all = tla.reshape(scales_a, (BM // 16, K // 64, 16, 2))
                        tla.load_gm_to_l1(tla.view(x + row * K, (rows, K), strides=(K, 1)), a_all)
                        tla.load_gm_to_l1_mx_scale(tla.view(xs + row * scale_stride, (rows, K // 32), strides=(scale_stride, 1)), sa_all)
                    for projection in tl.static_range(2):
                        acc = tla.reshape(tla.subview(accumulators, offsets=(projection * BM * BN,), sizes=(BM * BN,)), (BN // 16, BM // 16, 16, 16))
                        if BATCH_SCALES:
                            for pair in tla.range(K // (2 * BK)):
                                for stage in tl.static_range(2):
                                    panel = pair * 2 + stage
                                    with tla.scope.vector():
                                        packed = tla.reshape(tla.subview(packed_banks, offsets=(stage * half_k32 * BN * 16,), sizes=(half_k32 * BN * 16,)), (half_k32, BN * 16))
                                        decoded = tla.subview(decoded_banks, offsets=(stage * half_k32 * BN * 32,), sizes=(half_k32 * BN * 32,))
                                        half = tla.sub_block_id()
                                        src = w + expert * (N * K // 2) + (col + projection * half_n) * 16 + (panel * (BK // 32) + half * half_k32) * N * 16
                                        part = tla.subview(packed, offsets=(0, 0), sizes=(half_k32, cols * 16))
                                        wait_flag(PIPE.V, PIPE.MTE2, stage + 2)
                                        tla.load_gm_to_ub(tla.view(src, (half_k32, cols * 16), strides=(N * 16, 1)), part)
                                        set_flag(PIPE.MTE2, PIPE.V, stage + 2)
                                        wait_flag(PIPE.MTE2, PIPE.V, stage + 2)
                                        wait_flag(PIPE.MTE3, PIPE.V, stage + 2)
                                        with tla.scope.simd():
                                            # E2M1 -> E4M3 at 1/64 scale, matching grouped_matmul_w4a8.
                                            _decode_pattern = tla.simd.vbitcast(tla.simd.vdup(1, 'u16'), 'u8')
                                            _decode_even = tla.simd.vcmp(_decode_pattern, tla.simd.vdup(0, 'u8'), op=tla.simd.CMP.NE)
                                            for _decode_chunk in tla.range(half_k32 * BN // 8):
                                                _decode_raw = tla.simd.vbitcast(tla.simd.vlds(tla.reshape(packed, (half_k32 * BN * 16,))[_decode_chunk * 128], dist='US_B8'), 'i8')
                                                _decode_high = tla.simd.vshrs(_decode_raw, 2)
                                                _decode_low = tla.simd.vshrs(tla.simd.vshls(_decode_raw, 4), 2)
                                                _decode_expanded = tla.simd.vbitcast(tla.simd.vsel(_decode_even, _decode_low, _decode_high), 'u8')
                                                _decode_bits = tla.simd.vand(_decode_expanded, tla.simd.vdup(0x9c, 'u8'))
                                                tla.simd.vsts(decoded[_decode_chunk * 256], tla.simd.vbitcast(_decode_bits, 'fp8e4nv'), dist='NORM_B8')
                                        set_flag(PIPE.V, PIPE.MTE3, stage + 2)
                                        set_flag(PIPE.V, PIPE.MTE2, stage + 2)
                                        block_wait_flag(MODE.BLOCK, PIPE.MTE3, stage + 4)
                                        wait_flag(PIPE.V, PIPE.MTE3, stage + 2)
                                        dst = tla.subview(weights, offsets=((2 * stage + half) * BK * BN // 2,), sizes=(BK * BN // 2,))
                                        tla.copy_ub_to_l1(decoded, dst)
                                        set_flag(PIPE.MTE3, PIPE.V, stage + 2)
                                        block_set_flag(MODE.BLOCK, PIPE.MTE3, stage)
                                with tla.scope.cube():
                                    # Compact scale storage spans the same K512 as both weight banks.
                                    wait_flag(PIPE.MTE1, PIPE.MTE2, 5)
                                    sb_pair = tla.reshape(scales_b, (BN // 16, 2 * BK // 64, 16, 2))
                                    scale_k0 = pair * (2 * BK // 32)
                                    tla.load_gm_to_l1_mx_scale(tla.view(ws + (expert * N + col + projection * half_n) * scale_stride + scale_k0, (cols, 2 * BK // 32), strides=(scale_stride, 1)), sb_pair)
                                    for stage in tl.static_range(2):
                                        block_wait_flag(MODE.BLOCK, PIPE.MTE1, stage)
                                    set_flag(PIPE.MTE2, PIPE.MTE1, 2)
                                    wait_flag(PIPE.MTE2, PIPE.MTE1, 2)
                                    a_pair = tla.reshape(tla.subview(activations, offsets=(pair * 2 * BK * BM,), sizes=(2 * BK * BM,)), (2 * BK // 32, BM // 16, 16, 32))
                                    b_pair = tla.reshape(weights, (2 * BK // 32, BN // 16, 16, 32))
                                    sa_pair = tla.reshape(tla.subview(scales_a, offsets=(scale_k0 * BM,), sizes=(BM * (2 * BK // 32),)), (BM // 16, 2 * BK // 64, 16, 2))
                                    if pair == 0:
                                        wait_flag(PIPE.F, PIPE.M, projection + 2)
                                        tla.cube.mmad_mx(a_pair, b_pair, sa_pair, sb_pair, acc, real_m=BM, transpose_b=True, l0_double_buffer=True, clear_accum=True)
                                    else:
                                        tla.cube.mmad_mx(a_pair, b_pair, sa_pair, sb_pair, acc, real_m=BM, transpose_b=True, l0_double_buffer=True)
                                    set_flag(PIPE.MTE1, PIPE.MTE2, 5)
                                    for stage in tl.static_range(2):
                                        block_set_flag(MODE.BLOCK, PIPE.MTE1, stage + 4)
                        else:
                            for pair in tla.range((K // BK + 1) // 2):
                                for stage in tl.static_range(2):
                                    panel = pair * 2 + stage
                                    if K // BK % 2 == 0 or panel < K // BK:
                                        with tla.scope.vector():
                                            packed = tla.reshape(tla.subview(packed_banks, offsets=(stage * half_k32 * BN * 16,), sizes=(half_k32 * BN * 16,)), (half_k32, BN * 16))
                                            decoded = tla.subview(decoded_banks, offsets=(stage * half_k32 * BN * 32,), sizes=(half_k32 * BN * 32,))
                                            half = tla.sub_block_id()
                                            src = w + expert * (N * K // 2) + (col + projection * half_n) * 16 + (panel * (BK // 32) + half * half_k32) * N * 16
                                            part = tla.subview(packed, offsets=(0, 0), sizes=(half_k32, cols * 16))
                                            wait_flag(PIPE.V, PIPE.MTE2, stage + 2)
                                            tla.load_gm_to_ub(tla.view(src, (half_k32, cols * 16), strides=(N * 16, 1)), part)
                                            set_flag(PIPE.MTE2, PIPE.V, stage + 2)
                                            wait_flag(PIPE.MTE2, PIPE.V, stage + 2)
                                            wait_flag(PIPE.MTE3, PIPE.V, stage + 2)
                                            with tla.scope.simd():
                                                # E2M1 -> E4M3 at 1/64 scale, matching grouped_matmul_w4a8.
                                                _decode_pattern = tla.simd.vbitcast(tla.simd.vdup(1, 'u16'), 'u8')
                                                _decode_even = tla.simd.vcmp(_decode_pattern, tla.simd.vdup(0, 'u8'), op=tla.simd.CMP.NE)
                                                for _decode_chunk in tla.range(half_k32 * BN // 8):
                                                    _decode_raw = tla.simd.vbitcast(tla.simd.vlds(tla.reshape(packed, (half_k32 * BN * 16,))[_decode_chunk * 128], dist='US_B8'), 'i8')
                                                    _decode_high = tla.simd.vshrs(_decode_raw, 2)
                                                    _decode_low = tla.simd.vshrs(tla.simd.vshls(_decode_raw, 4), 2)
                                                    _decode_expanded = tla.simd.vbitcast(tla.simd.vsel(_decode_even, _decode_low, _decode_high), 'u8')
                                                    _decode_bits = tla.simd.vand(_decode_expanded, tla.simd.vdup(0x9c, 'u8'))
                                                    tla.simd.vsts(decoded[_decode_chunk * 256], tla.simd.vbitcast(_decode_bits, 'fp8e4nv'), dist='NORM_B8')
                                            set_flag(PIPE.V, PIPE.MTE3, stage + 2)
                                            set_flag(PIPE.V, PIPE.MTE2, stage + 2)
                                            block_wait_flag(MODE.BLOCK, PIPE.MTE3, stage + 4)
                                            wait_flag(PIPE.V, PIPE.MTE3, stage + 2)
                                            dst = tla.subview(weights, offsets=((2 * stage + half) * BK * BN // 2,), sizes=(BK * BN // 2,))
                                            tla.copy_ub_to_l1(decoded, dst)
                                            set_flag(PIPE.MTE3, PIPE.V, stage + 2)
                                            block_set_flag(MODE.BLOCK, PIPE.MTE3, stage)
                                        with tla.scope.cube():
                                            wait_flag(PIPE.MTE1, PIPE.MTE2, stage + 2)
                                            a = tla.reshape(tla.subview(activations, offsets=(panel * BK * BM,), sizes=(BK * BM,)), (BK // 32, BM // 16, 16, 32))
                                            b = tla.reshape(tla.subview(weights, offsets=(stage * BK * BN,), sizes=(BK * BN,)), (BK // 32, BN // 16, 16, 32))
                                            # One L1 DMA/ready handshake serves multiple L0 K128 slices.
                                            # Keep the original K128 accumulation sequence and rounding.
                                            for inner in tla.range(BK // L0_K):
                                                if inner > 0:
                                                    set_flag(PIPE.MTE1, PIPE.MTE2, stage + 2)
                                                    wait_flag(PIPE.MTE1, PIPE.MTE2, stage + 2)
                                                ka = inner * (L0_K // 32)
                                                ks = panel * (BK // 32) + inner * (L0_K // 32)
                                                a0 = tla.subview(a, offsets=(ka, 0, 0, 0), sizes=(L0_K // 32, BM // 16, 16, 32))
                                                b0 = tla.subview(b, offsets=(ka, 0, 0, 0), sizes=(L0_K // 32, BN // 16, 16, 32))
                                                # Dense K128 views into the full retained A-scale tile.
                                                sa0 = tla.reshape(tla.subview(scales_a, offsets=(ks * BM,), sizes=(BM * (L0_K // 32),)), (BM // 16, L0_K // 64, 16, 2))
                                                sb0 = tla.reshape(tla.subview(scales_b, offsets=(stage * BN * (L0_K // 32),), sizes=(BN * (L0_K // 32),)), (BN // 16, L0_K // 64, 16, 2))
                                                tla.load_gm_to_l1_mx_scale(tla.view(ws + (expert * N + col + projection * half_n) * scale_stride + ks, (cols, L0_K // 32), strides=(scale_stride, 1)), sb0)
                                                if inner == 0:
                                                    block_wait_flag(MODE.BLOCK, PIPE.MTE1, stage)
                                                set_flag(PIPE.MTE2, PIPE.MTE1, stage + 2)
                                                wait_flag(PIPE.MTE2, PIPE.MTE1, stage + 2)
                                                if panel == 0 and inner == 0:
                                                    wait_flag(PIPE.F, PIPE.M, projection + 2)
                                                if panel == 0 and inner == 0:
                                                    tla.cube.mmad_mx(a0, b0, sa0, sb0, acc, real_m=BM, transpose_b=True, l0_double_buffer=True, clear_accum=True)
                                                else:
                                                    tla.cube.mmad_mx(a0, b0, sa0, sb0, acc, real_m=BM, transpose_b=True, l0_double_buffer=True)
                                            set_flag(PIPE.MTE1, PIPE.MTE2, stage + 2)
                                            block_set_flag(MODE.BLOCK, PIPE.MTE1, stage + 4)
                        with tla.scope.cube():
                            set_flag(PIPE.M, PIPE.F, 2)
                            wait_flag(PIPE.M, PIPE.F, 2)
                            if projection == 0:
                                block_wait_flag(MODE.BLOCK, PIPE.F, 3)
                            tla.copy_l0c_to_ub(acc, gate if projection == 0 else up, tla.FixpipeL0C2UBParams(dma_mode=tla.FixpipeDMAMode.NZ2ND, dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT, sub_block_idx=None, pre_quant=tla.FixpipePreQuantMode.QF322BF16_PRE, quant_scale=64.0))
                            set_flag(PIPE.F, PIPE.M, projection + 2)
                    with tla.scope.cube():
                        set_flag(PIPE.MTE1, PIPE.MTE2, 4)
                        block_set_flag(MODE.BLOCK, PIPE.F, 2)
                    with tla.scope.vector():
                        block_wait_flag(MODE.BLOCK, PIPE.V, 2)
                        local_rows = min(max(rows - tla.sub_block_id() * (BM // 2), 0), BM // 2)
                        if local_rows > 0:
                            _ep_gate_flat = gate_storage
                            _ep_up_flat = up_storage
                            with tla.scope.simd():
                                _ep_lane = tla.simd.vci(0)
                                _ep_store16 = tla.simd.pset(16, 'VL64')
                                _ep_store8 = tla.simd.pset(8, 'VL128')
                                for _ep_r in tla.range(local_rows):
                                    for _ep_block in tla.range(BN // 32):
                                        _ep_col = _ep_block * 32
                                        _ep_valid = tla.simd.vcmp(_ep_lane, tla.simd.vdup(32, 'i32'), op=tla.simd.CMP.LT)
                                        _ep_tail = tla.simd.vcmp(_ep_lane, tla.simd.vdup(cols - _ep_col, 'i32'), op=tla.simd.CMP.LT)
                                        _ep_mask = tla.simd.pand(_ep_valid, _ep_tail)
                                        # Fixpipe already restored x64 and rounded to BF16.
                                        # Widen even lanes from UNPK_B16 without another rounding.
                                        _ep_gb = tla.simd.vlds(_ep_gate_flat[_ep_r * BN + _ep_col], dist='UNPK_B16')
                                        _ep_ub = tla.simd.vlds(_ep_up_flat[_ep_r * BN + _ep_col], dist='UNPK_B16')
                                        tla.simd.vsts(gate_bf16[_ep_r, _ep_col], _ep_gb, dist='PK_B32', mask=_ep_store16)
                                        tla.simd.vsts(up_bf16[_ep_r, _ep_col], _ep_ub, dist='PK_B32', mask=_ep_store16)
                                        _ep_g = tla.simd.vcvt(_ep_gb, tl.float32)
                                        _ep_u = tla.simd.vcvt(_ep_ub, tl.float32)
                                        _ep_sigmoid = tla.simd.vadd(tla.simd.vexp(tla.simd.vneg(_ep_g)), tla.simd.vdup(1.0, 'f32'))
                                        # Match AscendC default division at BF16 rounding midpoints.
                                        _ep_value = tla.simd.vmul(tla.simd.vdiv(_ep_g, _ep_sigmoid), _ep_u)
                                        _ep_value = tla.simd.vsel(_ep_mask, _ep_value, tla.simd.vdup(0.0, 'f32'))
                                        # Preserve BF16 SwiGLU output before scale extraction.
                                        _ep_rounded = tla.simd.vcvt(_ep_value, tl.bfloat16)
                                        _ep_value = tla.simd.vcvt(_ep_rounded, tl.float32)
                                        # AscendC emits positive zero for rounded SwiGLU zeros.
                                        # Normalize after BF16 rounding, including underflow to zero,
                                        # before both Y_origin storage and MX quantization.
                                        _ep_value = tla.simd.vsel(
                                            tla.simd.vcmp(_ep_value, tla.simd.vdup(0.0, 'f32'), op=tla.simd.CMP.EQ),
                                            tla.simd.vdup(0.0, 'f32'), _ep_value)
                                        _ep_rounded = tla.simd.vcvt(_ep_value, tl.bfloat16)
                                        tla.simd.vsts(origin[_ep_r, _ep_col], _ep_rounded, dist='PK_B32', mask=_ep_store16)
                                        _ep_bits = tla.simd.vbitcast(_ep_value, 'u32')
                                        _ep_exponent = tla.simd.vand(tla.simd.vshrs(_ep_bits, 23), tla.simd.vdup(255, 'u32'))
                                        _ep_exponent = tla.simd.vdupv(tla.simd.vcmax(_ep_exponent, mask=_ep_valid))
                                        _ep_zero = tla.simd.vdup(0, 'u32')
                                        _ep_special = tla.simd.vcmp(_ep_exponent, tla.simd.vdup(255, 'u32'), op=tla.simd.CMP.EQ)
                                        _ep_scale = tla.simd.vsel(tla.simd.vcmp(_ep_exponent, tla.simd.vdup(8, 'u32'), op=tla.simd.CMP.UGT), tla.simd.vsub(_ep_exponent, tla.simd.vdup(8, 'u32')), _ep_zero)
                                        _ep_scale = tla.simd.vsel(_ep_special, tla.simd.vdup(255, 'u32'), _ep_scale)
                                        _ep_inverse = tla.simd.vshls(tla.simd.vsub(tla.simd.vdup(254, 'u32'), _ep_scale), 23)
                                        _ep_inverse = tla.simd.vsel(_ep_special, tla.simd.vdup(2143289344, 'u32'), _ep_inverse)
                                        _ep_inverse = tla.simd.vsel(tla.simd.vcmp(_ep_exponent, _ep_zero, op=tla.simd.CMP.EQ), _ep_zero, _ep_inverse)
                                        _ep_scaled = tla.simd.vmul(_ep_value, tla.simd.vbitcast(_ep_inverse, 'f32'))
                                        _ep_scaled = tla.simd.vcvt(tla.simd.vcvt(_ep_scaled, tl.bfloat16), tl.float32)
                                        _ep_clipped = tla.simd.vmaxs(tla.simd.vmins(_ep_scaled, 448.0), -448.0)
                                        _ep_clipped = tla.simd.vsel(tla.simd.vcmp(_ep_scaled, _ep_scaled, op=tla.simd.CMP.EQ), _ep_clipped, _ep_scaled)
                                        _ep_q = tla.simd.vcvt(_ep_clipped, tl.float8e4nv, mask=_ep_valid)
                                        tla.simd.vsts(quant[_ep_r, _ep_col], _ep_q, dist='PK4_B32', mask=_ep_store8)
                                        _ep_scale8 = tla.simd.vpack(tla.simd.vpack(_ep_scale))
                                        tla.simd.vsts(scales[_ep_r, _ep_block], _ep_scale8, dist='ONEPT_B8')
                            tla.sync.barrier(PIPE.ALL)
                            out_row = row + tla.sub_block_id() * (BM // 2)
                            tla.store_ub_to_gm(tla.subview(gate_bf16, offsets=(0, 0), sizes=(local_rows, cols)), tla.view(gate_up + out_row * N + col, (local_rows, cols), strides=(N, 1)))
                            tla.store_ub_to_gm(tla.subview(up_bf16, offsets=(0, 0), sizes=(local_rows, cols)), tla.view(gate_up + out_row * N + half_n + col, (local_rows, cols), strides=(N, 1)))
                            tla.store_ub_to_gm(tla.subview(origin, offsets=(0, 0), sizes=(local_rows, cols)), tla.view(yo + out_row * half_n + col, (local_rows, cols), strides=(half_n, 1)))
                            tla.store_ub_to_gm(tla.subview(quant, offsets=(0, 0), sizes=(local_rows, cols)), tla.view(y + out_row * half_n + col, (local_rows, cols), strides=(half_n, 1)))
                            tla.store_ub_to_gm(tla.subview(scales, offsets=(0, 0), sizes=(local_rows, cols // 32)), tla.view(ys + out_row * out_stride + col // 32, (local_rows, cols // 32), strides=(out_stride, 1)))
                        # Complete SIMD stores and all five GM writes before reusing UB.
                        tla.sync.barrier(PIPE.ALL)
                        block_set_flag(MODE.BLOCK, PIPE.MTE3, 3)
        with tla.scope.cube():
            block_wait_flag(MODE.BLOCK, PIPE.F, 3)
            wait_flag(PIPE.MTE1, PIPE.MTE2, 4)
            if BATCH_SCALES:
                wait_flag(PIPE.MTE1, PIPE.MTE2, 5)
            for bank in tl.static_range(2):
                wait_flag(PIPE.F, PIPE.M, bank + 2)
                wait_flag(PIPE.M, PIPE.MTE1, bank)
                wait_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
        with tla.scope.vector():
            for bank in tl.static_range(2):
                wait_flag(PIPE.V, PIPE.MTE2, bank + 2)
                wait_flag(PIPE.MTE3, PIPE.V, bank + 2)
                block_wait_flag(MODE.BLOCK, PIPE.MTE3, bank + 4)
    else:
        BM: tla.constexpr = BLOCK_SIZE_M
        BN: tla.constexpr = BLOCK_SIZE_N
        BK: tla.constexpr = BLOCK_SIZE_K
        ptr = ios.to(tl.pointer_type(tl.uint64))
        x = tla.load_scalar(tla.view(ptr, (1,))).to(tl.pointer_type(tl.float8e4nv))
        w = tla.load_scalar(tla.view(ptr + 1, (1,))).to(tl.pointer_type(tl.uint8))
        ends = tla.load_scalar(tla.view(ptr + 2, (1,))).to(tl.pointer_type(tl.int64))
        xs = tla.load_scalar(tla.view(ptr + 3, (1,))).to(tl.pointer_type(tl.uint8))
        ws = tla.load_scalar(tla.view(ptr + 4, (1,))).to(tl.pointer_type(tl.uint8))
        active = tla.load_scalar(tla.view(ptr + 5, (1,))).to(tl.pointer_type(tl.int32))
        gate_up = tla.load_scalar(tla.view(ptr + 7, (1,))).to(tl.pointer_type(tl.bfloat16))
        y = tla.load_scalar(tla.view(ptr + 8, (1,))).to(tl.pointer_type(tl.float8e4nv))
        ys = tla.load_scalar(tla.view(ptr + 9, (1,))).to(tl.pointer_type(tl.uint8))
        yo = tla.load_scalar(tla.view(ptr + 10, (1,))).to(tl.pointer_type(tl.bfloat16))
        half_n: tla.constexpr = N // 2
        out_stride: tla.constexpr = (half_n + 63) // 64 * 2
        params = args.to(tl.pointer_type(tl.uint64))
        m = tla.load_scalar(tla.view(params, (1,))).to(tl.int64)
        groups = tla.load_scalar(tla.view(params + 3, (1,))).to(tl.int64)
        count = min(tla.load_scalar(tla.view(active, (1,))).to(tl.int64), groups)
        scale_stride: tla.constexpr = (K + 63) // 64 * 2
        columns: tla.constexpr = (half_n + BN - 1) // BN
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
        # UNPK_B16 reads 64 BF16 values for each 32-value MX group. A final
        # 32-element pad keeps the last full-width read inside allocated UB.
        gate_storage = tla.alloc((BM // 2 * BN + 32,), tl.bfloat16, space='ub')
        up_storage = tla.alloc((BM // 2 * BN + 32,), tl.bfloat16, space='ub')
        gate = tla.reshape(tla.subview(gate_storage, offsets=(0,), sizes=(BM // 2 * BN,)), (BM // 2, BN))
        up = tla.reshape(tla.subview(up_storage, offsets=(0,), sizes=(BM // 2 * BN,)), (BM // 2, BN))
        # Keep GM output staging separate from the Fixpipe destinations. The
        # projections must survive the remaining epilogue until MTE3 stores them.
        gate_bf16 = tla.alloc((BM // 2, BN), tl.bfloat16, space='ub')
        up_bf16 = tla.alloc((BM // 2, BN), tl.bfloat16, space='ub')
        origin = tla.alloc((BM // 2, BN), tl.bfloat16, space='ub')
        quant = tla.alloc((BM // 2, BN), tl.float8e4nv, space='ub')
        # MTE3 reads a 32-byte-aligned UB row even when GM stores only two scales.
        scales = tla.alloc((BM // 2, 32), tl.uint8, space='ub')
        # Each AIV owns two packed/decoded UB banks. Cube owns the matching L1 banks.
        with tla.scope.vector():
            block_set_flag(MODE.BLOCK, PIPE.V, 3)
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
                        xb = x + row * K
                        sx = xs + row * scale_stride
                        cols = min(half_n - col, BN)
                        for projection in tl.static_range(2):
                            wa = w + expert * (N * K // 2) + (col + projection * half_n) * 16
                            sw = ws + (expert * N + col + projection * half_n) * scale_stride
                            acc_buf = tla.subview(acc_pair, offsets=(projection * BM * BN,), sizes=(BM * BN,))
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
                                                if weight_layout == "k64":
                                                    for q in tla.range(k32):
                                                        physical_k32 = panel * (BK // 32) + first + q
                                                        src = w + expert * (N * K // 2) + physical_k32 // 2 * N * 32 + (col + projection * half_n) * 32 + physical_k32 % 2 * 16
                                                        dst_packed = tla.reshape(tla.subview(packed, offsets=(q, 0), sizes=(1, BN * 16)), (BN, 16))
                                                        tla.load_gm_to_ub(tla.view(src, (cols, 16), strides=(32, 1)), tla.subview(dst_packed, offsets=(0, 0), sizes=(cols, 16)))
                                                else:
                                                    src = wa + (panel * (BK // 32) + first) * N * 16
                                                    if half_n % BN or (K % BK):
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
                                                    wait_flag(PIPE.F, PIPE.M, 2 + projection)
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
                                                    wait_flag(PIPE.F, PIPE.M, 2 + projection)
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
                                acc = tla.reshape(acc_buf, (BN // 16, BM // 16, 16, 16))
                                if projection == 0:
                                    block_wait_flag(MODE.BLOCK, PIPE.F, 3)
                                tla.copy_l0c_to_ub(acc, gate if projection == 0 else up,
                                    tla.FixpipeL0C2UBParams(dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                        dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                        sub_block_idx=None, pre_quant=tla.FixpipePreQuantMode.QF322BF16_PRE,
                                        quant_scale=64.0))
                                set_flag(PIPE.F, PIPE.M, 2 + projection)
                        with tla.scope.cube():
                            block_set_flag(MODE.BLOCK, PIPE.F, 2)
                        with tla.scope.vector():
                            block_wait_flag(MODE.BLOCK, PIPE.V, 2)
                            local_rows = min(max(rows - tla.sub_block_id() * (BM // 2), 0), BM // 2)
                            if local_rows > 0:
                                _ep_gate_flat = gate_storage
                                _ep_up_flat = up_storage
                                with tla.scope.simd():
                                    _ep_lane = tla.simd.vci(0)
                                    _ep_store16 = tla.simd.pset(16, 'VL64')
                                    _ep_store8 = tla.simd.pset(8, 'VL128')
                                    for _ep_r in tla.range(local_rows):
                                        for _ep_block in tla.range(BN // 32):
                                            _ep_col = _ep_block * 32
                                            _ep_valid = tla.simd.vcmp(_ep_lane, tla.simd.vdup(32, 'i32'), op=tla.simd.CMP.LT)
                                            _ep_tail = tla.simd.vcmp(_ep_lane, tla.simd.vdup(cols - _ep_col, 'i32'), op=tla.simd.CMP.LT)
                                            _ep_mask = tla.simd.pand(_ep_valid, _ep_tail)
                                            # Fixpipe already restored x64 and rounded to BF16.
                                            # Widen even lanes from UNPK_B16 without another rounding.
                                            _ep_gb = tla.simd.vlds(_ep_gate_flat[_ep_r * BN + _ep_col], dist='UNPK_B16')
                                            _ep_ub = tla.simd.vlds(_ep_up_flat[_ep_r * BN + _ep_col], dist='UNPK_B16')
                                            tla.simd.vsts(gate_bf16[_ep_r, _ep_col], _ep_gb, dist='PK_B32', mask=_ep_store16)
                                            tla.simd.vsts(up_bf16[_ep_r, _ep_col], _ep_ub, dist='PK_B32', mask=_ep_store16)
                                            _ep_g = tla.simd.vcvt(_ep_gb, tl.float32)
                                            _ep_u = tla.simd.vcvt(_ep_ub, tl.float32)
                                            _ep_sigmoid = tla.simd.vadd(tla.simd.vexp(tla.simd.vneg(_ep_g)), tla.simd.vdup(1.0, 'f32'))
                                            # Match AscendC default division at BF16 rounding midpoints.
                                            _ep_value = tla.simd.vmul(tla.simd.vdiv(_ep_g, _ep_sigmoid), _ep_u)
                                            _ep_value = tla.simd.vsel(_ep_mask, _ep_value, tla.simd.vdup(0.0, 'f32'))
                                            # Preserve BF16 SwiGLU output before scale extraction.
                                            _ep_rounded = tla.simd.vcvt(_ep_value, tl.bfloat16)
                                            _ep_value = tla.simd.vcvt(_ep_rounded, tl.float32)
                                            # AscendC emits positive zero for rounded SwiGLU zeros.
                                            # Normalize after BF16 rounding, including underflow to zero,
                                            # before both Y_origin storage and MX quantization.
                                            _ep_value = tla.simd.vsel(
                                                tla.simd.vcmp(_ep_value, tla.simd.vdup(0.0, 'f32'), op=tla.simd.CMP.EQ),
                                                tla.simd.vdup(0.0, 'f32'), _ep_value)
                                            _ep_rounded = tla.simd.vcvt(_ep_value, tl.bfloat16)
                                            tla.simd.vsts(origin[_ep_r, _ep_col], _ep_rounded, dist='PK_B32', mask=_ep_store16)
                                            _ep_bits = tla.simd.vbitcast(_ep_value, 'u32')
                                            _ep_exponent = tla.simd.vand(tla.simd.vshrs(_ep_bits, 23), tla.simd.vdup(255, 'u32'))
                                            _ep_exponent = tla.simd.vdupv(tla.simd.vcmax(_ep_exponent, mask=_ep_valid))
                                            _ep_zero = tla.simd.vdup(0, 'u32')
                                            _ep_special = tla.simd.vcmp(_ep_exponent, tla.simd.vdup(255, 'u32'), op=tla.simd.CMP.EQ)
                                            _ep_scale = tla.simd.vsel(tla.simd.vcmp(_ep_exponent, tla.simd.vdup(8, 'u32'), op=tla.simd.CMP.UGT), tla.simd.vsub(_ep_exponent, tla.simd.vdup(8, 'u32')), _ep_zero)
                                            _ep_scale = tla.simd.vsel(_ep_special, tla.simd.vdup(255, 'u32'), _ep_scale)
                                            _ep_inverse = tla.simd.vshls(tla.simd.vsub(tla.simd.vdup(254, 'u32'), _ep_scale), 23)
                                            _ep_inverse = tla.simd.vsel(_ep_special, tla.simd.vdup(2143289344, 'u32'), _ep_inverse)
                                            _ep_inverse = tla.simd.vsel(tla.simd.vcmp(_ep_exponent, _ep_zero, op=tla.simd.CMP.EQ), _ep_zero, _ep_inverse)
                                            _ep_scaled = tla.simd.vmul(_ep_value, tla.simd.vbitcast(_ep_inverse, 'f32'))
                                            _ep_scaled = tla.simd.vcvt(tla.simd.vcvt(_ep_scaled, tl.bfloat16), tl.float32)
                                            _ep_clipped = tla.simd.vmaxs(tla.simd.vmins(_ep_scaled, 448.0), -448.0)
                                            _ep_clipped = tla.simd.vsel(tla.simd.vcmp(_ep_scaled, _ep_scaled, op=tla.simd.CMP.EQ), _ep_clipped, _ep_scaled)
                                            _ep_q = tla.simd.vcvt(_ep_clipped, tl.float8e4nv, mask=_ep_valid)
                                            tla.simd.vsts(quant[_ep_r, _ep_col], _ep_q, dist='PK4_B32', mask=_ep_store8)
                                            _ep_scale8 = tla.simd.vpack(tla.simd.vpack(_ep_scale))
                                            tla.simd.vsts(scales[_ep_r, _ep_block], _ep_scale8, dist='ONEPT_B8')
                                tla.sync.barrier(PIPE.ALL)
                                out_row = row + tla.sub_block_id() * (BM // 2)
                                tla.store_ub_to_gm(tla.subview(gate_bf16, offsets=(0, 0), sizes=(local_rows, cols)), tla.view(gate_up + out_row * N + col, (local_rows, cols), strides=(N, 1)))
                                tla.store_ub_to_gm(tla.subview(up_bf16, offsets=(0, 0), sizes=(local_rows, cols)), tla.view(gate_up + out_row * N + half_n + col, (local_rows, cols), strides=(N, 1)))
                                tla.store_ub_to_gm(tla.subview(origin, offsets=(0, 0), sizes=(local_rows, cols)), tla.view(yo + out_row * half_n + col, (local_rows, cols), strides=(half_n, 1)))
                                tla.store_ub_to_gm(tla.subview(quant, offsets=(0, 0), sizes=(local_rows, cols)), tla.view(y + out_row * half_n + col, (local_rows, cols), strides=(half_n, 1)))
                                tla.store_ub_to_gm(tla.subview(scales, offsets=(0, 0), sizes=(local_rows, min(BN // 32, out_stride - col // 32))), tla.view(ys + out_row * out_stride + col // 32, (local_rows, min(BN // 32, out_stride - col // 32)), strides=(out_stride, 1)))
                            # Complete SIMD stores and all five GM writes before reusing UB.
                            tla.sync.barrier(PIPE.ALL)
                            block_set_flag(MODE.BLOCK, PIPE.MTE3, 3)
        with tla.scope.cube():
            block_wait_flag(MODE.BLOCK, PIPE.F, 3)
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
