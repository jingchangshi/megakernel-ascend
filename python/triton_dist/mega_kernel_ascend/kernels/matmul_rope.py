# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade TLA implementation of the Ascend-C matmul_rope operator."""

import triton.language as tl
import triton.language.extra.tla as tla
from triton.language.extra.tla.sync import MODE, PIPE, block_set_flag, block_wait_flag


@tla.jit
def matmul_rope_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
    K_VAL: tl.constexpr = 0,
    N_VAL: tl.constexpr = 0,
    R_VAL: tl.constexpr = 0,
):
    """Fused Q-B cast + matmul + rotary scatter using tight UB->L1 C/V handoffs.

    ABI:
      args[0..7] (i32): M, NUM_HEADS, MATMUL_N, MATMUL_K, ROPE_K,
                        TILE_M, TILE_HEADS, NUM_TILES_HEADS
      ios[0..5] (u64):  X (fp32), W (bf16), Sin (bf16), Cos (bf16),
                        workspace (bf16, unused), Y (bf16)
    """
    CUBE_BM: tl.constexpr = 16 if BLOCK_SIZE_M < 16 else BLOCK_SIZE_M
    HALF_BM: tl.constexpr = CUBE_BM // 2
    IS_FAST: tl.constexpr = (
        (K_VAL > 0)
        and (K_VAL % 64 == 0)
        and (K_VAL <= 256)
        and (N_VAL > 0)
        and (N_VAL % 16 == 0)
        and (R_VAL == 64)
    )

    arg_ptr = args.to(tl.pointer_type(tl.int32))
    M = tla.load_scalar(tla.view(arg_ptr + 0, (1,))).to(tl.int64)
    NUM_HEADS = tla.load_scalar(tla.view(arg_ptr + 1, (1,))).to(tl.int64)
    MATMUL_N = tla.load_scalar(tla.view(arg_ptr + 2, (1,))).to(tl.int64)
    MATMUL_K = tla.load_scalar(tla.view(arg_ptr + 3, (1,))).to(tl.int64)
    ROPE_K = tla.load_scalar(tla.view(arg_ptr + 4, (1,))).to(tl.int64)
    TILE_M = tla.load_scalar(tla.view(arg_ptr + 5, (1,))).to(tl.int64)
    TILE_HEADS = tla.load_scalar(tla.view(arg_ptr + 6, (1,))).to(tl.int64)
    NUM_TILES_HEADS = tla.load_scalar(tla.view(arg_ptr + 7, (1,))).to(tl.int64)

    io_ptr = ios.to(tl.pointer_type(tl.uint64))
    x_ptr = tla.load_scalar(tla.view(io_ptr + 0, (1,))).to(tl.pointer_type(tl.float32))
    weight_ptr = tla.load_scalar(tla.view(io_ptr + 1, (1,))).to(tl.pointer_type(tl.bfloat16))
    sin_ptr = tla.load_scalar(tla.view(io_ptr + 2, (1,))).to(tl.pointer_type(tl.bfloat16))
    cos_ptr = tla.load_scalar(tla.view(io_ptr + 3, (1,))).to(tl.pointer_type(tl.bfloat16))
    output_ptr = tla.load_scalar(tla.view(io_ptr + 5, (1,))).to(tl.pointer_type(tl.bfloat16))

    tile_i64 = tileid.to(tl.int64)
    tilecnt_i64 = tilecnt.to(tl.int64)
    token_tile = tile_i64 // NUM_TILES_HEADS
    head_tile = tile_i64 % NUM_TILES_HEADS
    token_start = token_tile * TILE_M
    head_start = head_tile * TILE_HEADS
    active_m = max(min(TILE_M, M - token_start), 0)
    active_heads = max(min(TILE_HEADS, NUM_HEADS - head_start), 0)
    input_head_stride = MATMUL_K + ROPE_K
    input_row_stride = NUM_HEADS * input_head_stride
    output_head_stride = MATMUL_N + ROPE_K
    out_head_stride = output_head_stride
    out_row_stride = NUM_HEADS * output_head_stride

    if IS_FAST:
        K_BLKS: tl.constexpr = K_VAL // 16
        K_PAIRS: tl.constexpr = K_VAL // 128
        HAS_K_TAIL64: tl.constexpr = (K_VAL % 128) == 64
        HEAD_IN_WIDTH: tl.constexpr = K_VAL + 64
        BN: tl.constexpr = BLOCK_SIZE_N if BLOCK_SIZE_N <= N_VAL else N_VAL
        N_STEPS: tl.constexpr = N_VAL // BN
        B_BANKS: tl.constexpr = 2 if (2 * K_VAL * BN * 2 <= 416 * 1024) else 1
        L0C_BANKS: tl.constexpr = 2 if (2 * CUBE_BM * BN * 4 <= 256 * 1024) else 1
        SIN_STRIDE: tl.constexpr = HALF_BM + 2
        SIN_CHUNKS: tl.constexpr = 2 if (2 * SIN_STRIDE * 64 * 2 * 2 <= 24 * 1024) else 1
        V_BANKS: tl.constexpr = 2 if (
            2 * (HALF_BM * HEAD_IN_WIDTH * 4 + K_BLKS * HALF_BM * 16 * 2 + HALF_BM * 64 * 2)
            + 2 * SIN_CHUNKS * SIN_STRIDE * 64 * 2
            <= 160 * 1024
        ) else 1

        # Shared ping-pong L1 staging for cast BF16 A-panels (zero GM workspace).
        a_l1 = tla.alloc((2 * K_BLKS * CUBE_BM * 16,), tl.bfloat16, space="l1")

        # Initial free signals from Cube so Vector can fill both L1 A-banks.
        with tla.scope.cube():
            block_set_flag(MODE.BLOCK, PIPE.MTE1, 2)
            block_set_flag(MODE.BLOCK, PIPE.MTE1, 3)

        if tile_i64 < tilecnt_i64 and active_m > 0 and active_heads > 0:
            num_m_chunks = (active_m + CUBE_BM - 1) // CUBE_BM

            with tla.scope.vector():
                sub = tla.sub_block_id()
                x_ub = tla.alloc((V_BANKS * HALF_BM, HEAD_IN_WIDTH), tl.float32, space="ub")
                a_nz_ub = tla.alloc((V_BANKS * K_BLKS, HALF_BM * 16), tl.bfloat16, space="ub")
                sin_ub = tla.alloc((SIN_CHUNKS * SIN_STRIDE, 64), tl.bfloat16, space="ub")
                cos_ub = tla.alloc((SIN_CHUNKS * SIN_STRIDE, 64), tl.bfloat16, space="ub")
                rope_out_ub = tla.alloc((V_BANKS * HALF_BM, 64), tl.bfloat16, space="ub")

                # Clear trailing guard rows so UNPK_B16 at offset +32 never
                # reads uninitialized UB elements on the final active row.
                with tla.scope.simd():
                    z16 = tla.simd.vdup(0, tl.bfloat16)
                    for sc in tl.static_range(SIN_CHUNKS):
                        tla.simd.vsts(sin_ub[sc * SIN_STRIDE + HALF_BM, 0], z16, dist="NORM_B16")
                        tla.simd.vsts(cos_ub[sc * SIN_STRIDE + HALF_BM, 0], z16, dist="NORM_B16")

                # When all tile M-chunks fit in Sin/Cos UB slots, preload once across heads.
                if num_m_chunks <= SIN_CHUNKS:
                    for m_sc in tla.range(0, num_m_chunks):
                        m_inner_sc = m_sc * CUBE_BM
                        live_m_sc = min(CUBE_BM, active_m - m_inner_sc)
                        sc_off = m_sc * SIN_STRIDE
                        for cap_sc in tl.static_range(16, CUBE_BM + 1, 16):
                            if live_m_sc <= cap_sc and live_m_sc > cap_sc - 16:
                                half_cap_sc: tl.constexpr = cap_sc // 2
                                row0_sc = sub * half_cap_sc
                                act_sc = max(min(live_m_sc - row0_sc, half_cap_sc), 0)
                                if act_sc > 0:
                                    row_g_sc = token_start + m_inner_sc + row0_sc
                                    tla.load_gm_to_ub(
                                        tla.view(sin_ptr + row_g_sc * 64, (act_sc, 64), strides=(64, 1)),
                                        tla.subview(sin_ub, (sc_off, 0), (act_sc, 64)),
                                    )
                                    tla.load_gm_to_ub(
                                        tla.view(cos_ptr + row_g_sc * 64, (act_sc, 64), strides=(64, 1)),
                                        tla.subview(cos_ub, (sc_off, 0), (act_sc, 64)),
                                    )

                for head_inner in tla.range(0, active_heads):
                    head = head_start + head_inner
                    for m_idx in tla.range(0, num_m_chunks):
                        m_inner = m_idx * CUBE_BM
                        live_m = min(CUBE_BM, active_m - m_inner)
                        step = head_inner * num_m_chunks + m_idx
                        a_bank = step % 2
                        v_bank = step % V_BANKS if V_BANKS > 1 else 0
                        v_row_off = v_bank * HALF_BM
                        v_k_off = v_bank * K_BLKS
                        sin_off = m_idx * SIN_STRIDE if num_m_chunks <= SIN_CHUNKS else (m_idx * 0)

                        for cap in tl.static_range(16, CUBE_BM + 1, 16):
                            if live_m <= cap and live_m > cap - 16:
                                half_cap: tl.constexpr = cap // 2
                                my_row0 = sub * half_cap
                                my_active = max(min(live_m - my_row0, half_cap), 0)

                                if num_m_chunks > SIN_CHUNKS and my_active > 0:
                                    row_g = token_start + m_inner + my_row0
                                    tla.load_gm_to_ub(
                                        tla.view(sin_ptr + row_g * 64, (my_active, 64), strides=(64, 1)),
                                        tla.subview(sin_ub, (0, 0), (my_active, 64)),
                                    )
                                    tla.load_gm_to_ub(
                                        tla.view(cos_ptr + row_g * 64, (my_active, 64), strides=(64, 1)),
                                        tla.subview(cos_ub, (0, 0), (my_active, 64)),
                                    )

                                if my_active > 0:
                                    x_gm_off = (token_start + m_inner + my_row0) * input_row_stride + head * HEAD_IN_WIDTH
                                    tla.load_gm_to_ub(
                                        tla.view(x_ptr + x_gm_off, (my_active, HEAD_IN_WIDTH), strides=(input_row_stride, 1)),
                                        tla.subview(x_ub, (v_row_off, 0), (my_active, HEAD_IN_WIDTH)),
                                    )

                                # Phase 1: Cast X_qc -> BF16 in NZ layout inside a_nz_ub.
                                with tla.scope.simd():
                                    for r in tla.range(my_active):
                                        for p in tl.static_range(K_PAIRS):
                                            x0 = tla.simd.vlds(x_ub[v_row_off + r, p * 128], dist="NORM")
                                            x1 = tla.simd.vlds(x_ub[v_row_off + r, p * 128 + 64], dist="NORM")
                                            b0 = tla.simd.vcvt(x0, tl.bfloat16, round=tla.simd.ROUND.R, sat=False)
                                            b1 = tla.simd.vcvt(x1, tl.bfloat16, round=tla.simd.ROUND.R, sat=False)
                                            packed, _ = tla.simd.vdintlv(b0, b1)
                                            tla.simd.vsstb(packed, a_nz_ub[v_k_off + p * 8, r * 16], HALF_BM * 16)
                                        if HAS_K_TAIL64:
                                            x2 = tla.simd.vlds(x_ub[v_row_off + r, K_PAIRS * 128], dist="NORM")
                                            b2 = tla.simd.vcvt(x2, tl.bfloat16, round=tla.simd.ROUND.R, sat=False)
                                            packed2, _ = tla.simd.vdintlv(b2, b2)
                                            mask64 = tla.simd.pset(16, tla.simd.PAT.VL64)
                                            tla.simd.vsstb(packed2, a_nz_ub[v_k_off + K_PAIRS * 8, r * 16], HALF_BM * 16, mask=mask64)

                                    zero16 = tla.simd.vdup(0, tl.bfloat16)
                                    for r in tla.range(my_active, half_cap):
                                        for p in tl.static_range(K_PAIRS):
                                            tla.simd.vsstb(zero16, a_nz_ub[v_k_off + p * 8, r * 16], HALF_BM * 16)
                                        if HAS_K_TAIL64:
                                            mask64 = tla.simd.pset(16, tla.simd.PAT.VL64)
                                            tla.simd.vsstb(zero16, a_nz_ub[v_k_off + K_PAIRS * 8, r * 16], HALF_BM * 16, mask=mask64)

                                # Publish this half of A-panel to Cube as soon as NZ pack is done.
                                block_wait_flag(MODE.BLOCK, PIPE.MTE3, 2 + a_bank)
                                a_l1_flat = tla.reshape(
                                    tla.subview(a_l1, (a_bank * K_BLKS * CUBE_BM * 16,), (K_BLKS * CUBE_BM * 16,)),
                                    (K_BLKS, CUBE_BM * 16),
                                )
                                tla.copy_ub_to_l1(
                                    tla.subview(a_nz_ub, (v_k_off, 0), (K_BLKS, half_cap * 16)),
                                    tla.subview(a_l1_flat, (0, my_row0 * 16), (K_BLKS, half_cap * 16)),
                                )
                                block_set_flag(MODE.BLOCK, PIPE.MTE3, a_bank)

                                # Phase 2 (overlapped with Cube MMAD): RoPE on X_qr -> GM.
                                if my_active > 0:
                                    with tla.scope.simd():
                                        for r in tla.range(my_active):
                                            xr = tla.simd.vlds(x_ub[v_row_off + r, K_VAL], dist="NORM")
                                            xr_rnd = tla.simd.vcvt(
                                                tla.simd.vcvt(xr, tl.bfloat16, round=tla.simd.ROUND.R, sat=False),
                                                tl.float32,
                                            )
                                            even, odd = tla.simd.vdintlv(xr_rnd, xr_rnd)
                                            cos_lo = tla.simd.vcvt(tla.simd.vlds(cos_ub[sin_off + r, 0], dist="UNPK_B16"), tl.float32)
                                            cos_hi = tla.simd.vcvt(tla.simd.vlds(cos_ub[sin_off + r, 32], dist="UNPK_B16"), tl.float32)
                                            sin_lo = tla.simd.vcvt(tla.simd.vlds(sin_ub[sin_off + r, 0], dist="UNPK_B16"), tl.float32)
                                            sin_hi = tla.simd.vcvt(tla.simd.vlds(sin_ub[sin_off + r, 32], dist="UNPK_B16"), tl.float32)
                                            first = tla.simd.vsub(tla.simd.vmul(even, cos_lo), tla.simd.vmul(odd, sin_lo))
                                            second = tla.simd.vadd(tla.simd.vmul(odd, cos_hi), tla.simd.vmul(even, sin_hi))
                                            interleaved, _ = tla.simd.vintlv(first, second)
                                            out_bf16 = tla.simd.vcvt(interleaved, tl.bfloat16, round=tla.simd.ROUND.R, sat=False)
                                            tla.simd.vsts(rope_out_ub[v_row_off + r, 0], out_bf16, dist="PK_B32")
                                    rope_out_off = (
                                        (token_start + m_inner + my_row0) * out_row_stride
                                        + head * out_head_stride
                                        + N_VAL
                                    )
                                    tla.store_ub_to_gm(
                                        tla.subview(rope_out_ub, (v_row_off, 0), (my_active, 64)),
                                        tla.view(output_ptr + rope_out_off, (my_active, 64), strides=(out_row_stride, 1)),
                                    )

            with tla.scope.cube():
                b_l1 = tla.alloc((B_BANKS * (BN // 16) * K_BLKS * 256,), tl.bfloat16, space="l1")
                acc_l0c = tla.alloc((L0C_BANKS * (BN // 16) * (CUBE_BM // 16) * 256,), tl.float32, space="l0c")

                for head_inner in tla.range(0, active_heads):
                    head = head_start + head_inner
                    w_head_base = head * K_VAL * N_VAL
                    b_bank = (head_inner % B_BANKS) if (N_STEPS == 1 and B_BANKS > 1) else (head_inner * 0)

                    # When multiple M-chunks share a head and both N-halves fit in L1,
                    # hoist both W loads outside the M-chunk loop.
                    b0_4d = tla.reshape(
                        tla.subview(b_l1, (b_bank * (BN // 16) * K_BLKS * 256,), ((BN // 16) * K_BLKS * 256,)),
                        (BN // 16, K_BLKS, 16, 16),
                    )
                    tla.load_gm_to_l1(
                        tla.view(weight_ptr + w_head_base, (K_VAL, BN), strides=(N_VAL, 1)),
                        b0_4d,
                    )
                    if num_m_chunks > 1 and N_STEPS == 2 and B_BANKS == 2:
                        b1_4d = tla.reshape(
                            tla.subview(b_l1, ((BN // 16) * K_BLKS * 256,), ((BN // 16) * K_BLKS * 256,)),
                            (BN // 16, K_BLKS, 16, 16),
                        )
                        tla.load_gm_to_l1(
                            tla.view(weight_ptr + w_head_base + BN, (K_VAL, BN), strides=(N_VAL, 1)),
                            b1_4d,
                        )

                    for m_idx in tla.range(0, num_m_chunks):
                        m_inner = m_idx * CUBE_BM
                        live_m = min(CUBE_BM, active_m - m_inner)
                        step = head_inner * num_m_chunks + m_idx
                        a_bank = step % 2
                        c_bank = (step % L0C_BANKS) if (N_STEPS == 1 and L0C_BANKS > 1) else (step * 0)
                        a_4d = tla.reshape(
                            tla.subview(a_l1, (a_bank * K_BLKS * CUBE_BM * 16,), (K_BLKS * CUBE_BM * 16,)),
                            (K_BLKS, CUBE_BM // 16, 16, 16),
                        )
                        out_base = (token_start + m_inner) * out_row_stride + head * out_head_stride

                        block_wait_flag(MODE.BLOCK, PIPE.MTE1, a_bank)
                        for cap in tl.static_range(16, CUBE_BM + 1, 16):
                            if live_m <= cap and live_m > cap - 16:
                                acc0_4d = tla.reshape(
                                    tla.subview(
                                        acc_l0c,
                                        (c_bank * (BN // 16) * (CUBE_BM // 16) * 256,),
                                        ((BN // 16) * (cap // 16) * 256,),
                                    ),
                                    (BN // 16, cap // 16, 16, 16),
                                )
                                tla.cube.mmad(a_4d, b0_4d, acc0_4d, transpose_b=False, clear_accum=True, real_m=cap)

                                if N_STEPS == 1:
                                    block_set_flag(MODE.BLOCK, PIPE.MTE1, 2 + a_bank)
                                    tla.store_l0c_to_gm(
                                        acc0_4d,
                                        tla.view(output_ptr + out_base, (live_m, BN), strides=(out_row_stride, 1)),
                                        tla.FixpipeL0C2GMParams(
                                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                            pre_quant=tla.FixpipePreQuantMode.F322BF16,
                                        ),
                                    )
                                else:
                                    b1_slot: tl.constexpr = 1 if B_BANKS == 2 else 0
                                    b1_4d_step = tla.reshape(
                                        tla.subview(
                                            b_l1,
                                            (b1_slot * (BN // 16) * K_BLKS * 256,),
                                            ((BN // 16) * K_BLKS * 256,),
                                        ),
                                        (BN // 16, K_BLKS, 16, 16),
                                    )
                                    if num_m_chunks == 1 or B_BANKS == 1:
                                        for ns in tl.static_range(1, N_STEPS):
                                            tla.load_gm_to_l1(
                                                tla.view(weight_ptr + w_head_base + ns * BN, (K_VAL, BN), strides=(N_VAL, 1)),
                                                b1_4d_step,
                                            )
                                            acc_next_slot: tl.constexpr = (ns % 2) if L0C_BANKS == 2 else 0
                                            acc_prev_slot: tl.constexpr = ((ns - 1) % 2) if L0C_BANKS == 2 else 0
                                            acc_next = tla.reshape(
                                                tla.subview(
                                                    acc_l0c,
                                                    (acc_next_slot * (BN // 16) * (CUBE_BM // 16) * 256,),
                                                    ((BN // 16) * (cap // 16) * 256,),
                                                ),
                                                (BN // 16, cap // 16, 16, 16),
                                            )
                                            acc_prev = tla.reshape(
                                                tla.subview(
                                                    acc_l0c,
                                                    (acc_prev_slot * (BN // 16) * (CUBE_BM // 16) * 256,),
                                                    ((BN // 16) * (cap // 16) * 256,),
                                                ),
                                                (BN // 16, cap // 16, 16, 16),
                                            )
                                            if L0C_BANKS == 2:
                                                tla.store_l0c_to_gm(
                                                    acc_prev,
                                                    tla.view(
                                                        output_ptr + out_base + (ns - 1) * BN,
                                                        (live_m, BN),
                                                        strides=(out_row_stride, 1),
                                                    ),
                                                    tla.FixpipeL0C2GMParams(
                                                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                                        pre_quant=tla.FixpipePreQuantMode.F322BF16,
                                                    ),
                                                )
                                                tla.cube.mmad(a_4d, b1_4d_step, acc_next, transpose_b=False, clear_accum=True, real_m=cap)
                                            else:
                                                tla.store_l0c_to_gm(
                                                    acc_prev,
                                                    tla.view(
                                                        output_ptr + out_base + (ns - 1) * BN,
                                                        (live_m, BN),
                                                        strides=(out_row_stride, 1),
                                                    ),
                                                    tla.FixpipeL0C2GMParams(
                                                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                                        pre_quant=tla.FixpipePreQuantMode.F322BF16,
                                                    ),
                                                )
                                                tla.cube.mmad(a_4d, b1_4d_step, acc_next, transpose_b=False, clear_accum=True, real_m=cap)
                                        block_set_flag(MODE.BLOCK, PIPE.MTE1, 2 + a_bank)
                                        last_slot: tl.constexpr = ((N_STEPS - 1) % 2) if L0C_BANKS == 2 else 0
                                        acc_last = tla.reshape(
                                            tla.subview(
                                                acc_l0c,
                                                (last_slot * (BN // 16) * (CUBE_BM // 16) * 256,),
                                                ((BN // 16) * (cap // 16) * 256,),
                                            ),
                                            (BN // 16, cap // 16, 16, 16),
                                        )
                                        tla.store_l0c_to_gm(
                                            acc_last,
                                            tla.view(
                                                output_ptr + out_base + (N_STEPS - 1) * BN,
                                                (live_m, BN),
                                                strides=(out_row_stride, 1),
                                            ),
                                            tla.FixpipeL0C2GMParams(
                                                dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                                pre_quant=tla.FixpipePreQuantMode.F322BF16,
                                            ),
                                        )
                                    else:
                                        # N_STEPS == 2 and B_BANKS == 2 and num_m_chunks > 1: W0/W1 already in L1.
                                        acc1_4d = tla.reshape(
                                            tla.subview(
                                                acc_l0c,
                                                ((BN // 16) * (CUBE_BM // 16) * 256,),
                                                ((BN // 16) * (cap // 16) * 256,),
                                            ),
                                            (BN // 16, cap // 16, 16, 16),
                                        )
                                        tla.store_l0c_to_gm(
                                            acc0_4d,
                                            tla.view(output_ptr + out_base, (live_m, BN), strides=(out_row_stride, 1)),
                                            tla.FixpipeL0C2GMParams(
                                                dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                                pre_quant=tla.FixpipePreQuantMode.F322BF16,
                                            ),
                                        )
                                        tla.cube.mmad(a_4d, b1_4d_step, acc1_4d, transpose_b=False, clear_accum=True, real_m=cap)
                                        block_set_flag(MODE.BLOCK, PIPE.MTE1, 2 + a_bank)
                                        tla.store_l0c_to_gm(
                                            acc1_4d,
                                            tla.view(output_ptr + out_base + BN, (live_m, BN), strides=(out_row_stride, 1)),
                                            tla.FixpipeL0C2GMParams(
                                                dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                                pre_quant=tla.FixpipePreQuantMode.F322BF16,
                                            ),
                                        )

        # Balance initial free flags on every worker regardless of tile activity.
        with tla.scope.vector():
            block_wait_flag(MODE.BLOCK, PIPE.MTE3, 2)
            block_wait_flag(MODE.BLOCK, PIPE.MTE3, 3)

    else:
        # General fallback path: fixed (16, 64, 64) UB-staged tiles supporting
        # arbitrary tail/unaligned K, N, R (including probe shapes).
        a_l1_gen = tla.alloc((4 * 16 * 16,), tl.bfloat16, space="l1")
        b_l1_gen = tla.alloc((4 * 64 * 16,), tl.bfloat16, space="l1")
        c_ub = tla.alloc((8, 64), tl.bfloat16, space="ub")

        with tla.scope.cube():
            block_set_flag(MODE.BLOCK, PIPE.MTE1, 2)
        with tla.scope.vector():
            block_set_flag(MODE.BLOCK, PIPE.MTE3, 3)

        if tile_i64 < tilecnt_i64 and active_m > 0 and active_heads > 0:
            half_rope = ROPE_K // 2

            with tla.scope.vector():
                sub = tla.sub_block_id()
                xk_ub = tla.alloc((8, 64), tl.float32, space="ub")
                a_nz_ub = tla.alloc((4, 8 * 16), tl.bfloat16, space="ub")
                w_ub = tla.alloc((32, 128), tl.bfloat16, space="ub")
                b_nz_ub = tla.alloc((4, 32 * 16), tl.bfloat16, space="ub")
                rx_ub = tla.alloc((8, 64), tl.float32, space="ub")
                rcos_lo = tla.alloc((10, 32), tl.bfloat16, space="ub")
                rcos_hi = tla.alloc((10, 32), tl.bfloat16, space="ub")
                rsin_lo = tla.alloc((10, 32), tl.bfloat16, space="ub")
                rsin_hi = tla.alloc((10, 32), tl.bfloat16, space="ub")
                rout_ub = tla.alloc((8, 64), tl.bfloat16, space="ub")

                with tla.scope.simd():
                    zf32 = tla.simd.vdup(0.0, tl.float32)
                    zbf16 = tla.simd.vdup(0, tl.bfloat16)
                    for r in tla.range(8):
                        tla.simd.vsts(rx_ub[r, 0], zf32, dist="NORM_B32")
                    tla.simd.vsts(rcos_lo[8, 0], zbf16, dist="NORM_B16")
                    tla.simd.vsts(rcos_hi[8, 0], zbf16, dist="NORM_B16")
                    tla.simd.vsts(rsin_lo[8, 0], zbf16, dist="NORM_B16")
                    tla.simd.vsts(rsin_hi[8, 0], zbf16, dist="NORM_B16")

                a_l1_flat = tla.reshape(a_l1_gen, (4, 16 * 16))
                b_l1_flat = tla.reshape(b_l1_gen, (4, 64 * 16))

                for head_inner in tla.range(0, active_heads):
                    head = head_start + head_inner
                    w_head_base = head * MATMUL_K * MATMUL_N
                    for m_inner in tla.range(0, active_m, 16):
                        live_m = min(16, active_m - m_inner)
                        my_row0 = sub * 8
                        my_active = max(min(live_m - my_row0, 8), 0)

                        for n_inner in tla.range(0, MATMUL_N, 64):
                            live_n = min(64, MATMUL_N - n_inner)
                            for k_inner in tla.range(0, MATMUL_K, 64):
                                live_k = min(64, MATMUL_K - k_inner)
                                my_k0 = sub * 32
                                my_live_k = max(min(live_k - my_k0, 32), 0)

                                with tla.scope.simd():
                                    zf = tla.simd.vdup(0.0, tl.float32)
                                    zb = tla.simd.vdup(0, tl.bfloat16)
                                    for r in tla.range(8):
                                        tla.simd.vsts(xk_ub[r, 0], zf, dist="NORM_B32")
                                    for rk in tla.range(32):
                                        tla.simd.vsts(w_ub[rk, 0], zb, dist="NORM_B16")

                                if my_active > 0 and live_k > 0:
                                    x_off = (token_start + m_inner + my_row0) * input_row_stride + head * input_head_stride + k_inner
                                    tla.load_gm_to_ub(
                                        tla.view(x_ptr + x_off, (my_active, live_k), strides=(input_row_stride, 1)),
                                        tla.subview(xk_ub, (0, 0), (my_active, live_k)),
                                    )
                                if my_live_k > 0 and live_n > 0:
                                    w_off = w_head_base + (k_inner + my_k0) * MATMUL_N + n_inner
                                    tla.load_gm_to_ub(
                                        tla.view(weight_ptr + w_off, (my_live_k, live_n), strides=(MATMUL_N, 1)),
                                        tla.subview(w_ub, (0, 0), (my_live_k, live_n)),
                                    )

                                with tla.scope.simd():
                                    mask64 = tla.simd.pset(16, tla.simd.PAT.VL64)
                                    for r in tla.range(8):
                                        x2 = tla.simd.vlds(xk_ub[r, 0], dist="NORM")
                                        b2 = tla.simd.vcvt(x2, tl.bfloat16, round=tla.simd.ROUND.R, sat=False)
                                        packed2, _ = tla.simd.vdintlv(b2, b2)
                                        tla.simd.vsstb(packed2, a_nz_ub[0, r * 16], 8 * 16, mask=mask64)
                                    for rk in tla.range(32):
                                        wv = tla.simd.vlds(w_ub[rk, 0])
                                        tla.simd.vsstb(wv, b_nz_ub[0, rk * 16], 32 * 16, mask=mask64)

                                block_wait_flag(MODE.BLOCK, PIPE.MTE3, 2)
                                tla.copy_ub_to_l1(
                                    tla.subview(a_nz_ub, (0, 0), (4, 8 * 16)),
                                    tla.subview(a_l1_flat, (0, my_row0 * 16), (4, 8 * 16)),
                                )
                                tla.copy_ub_to_l1(
                                    tla.subview(b_nz_ub, (0, 0), (4, 32 * 16)),
                                    tla.subview(b_l1_flat, (0, my_k0 * 16), (4, 32 * 16)),
                                )
                                block_set_flag(MODE.BLOCK, PIPE.MTE3, 0)

                            block_wait_flag(MODE.BLOCK, PIPE.S, 1)
                            if my_active > 0 and live_n > 0:
                                out_gm_off = (
                                    (token_start + m_inner + my_row0) * out_row_stride
                                    + head * out_head_stride
                                    + n_inner
                                )
                                tla.store_ub_to_gm(
                                    tla.subview(c_ub, (0, 0), (my_active, live_n)),
                                    tla.view(output_ptr + out_gm_off, (my_active, live_n), strides=(out_row_stride, 1)),
                                )
                            block_set_flag(MODE.BLOCK, PIPE.MTE3, 3)

                        if my_active > 0:
                            for rope_pair in tla.range(0, half_rope, 32):
                                chunk_pairs = min(32, half_rope - rope_pair)
                                chunk_elems = chunk_pairs * 2
                                row_g = token_start + m_inner + my_row0
                                x_rope_off = row_g * input_row_stride + head * input_head_stride + MATMUL_K + 2 * rope_pair
                                c_lo_off = row_g * ROPE_K + rope_pair
                                c_hi_off = row_g * ROPE_K + half_rope + rope_pair
                                tla.load_gm_to_ub(
                                    tla.view(x_ptr + x_rope_off, (my_active, chunk_elems), strides=(input_row_stride, 1)),
                                    tla.subview(rx_ub, (0, 0), (my_active, chunk_elems)),
                                )
                                tla.load_gm_to_ub(
                                    tla.view(cos_ptr + c_lo_off, (my_active, chunk_pairs), strides=(ROPE_K, 1)),
                                    tla.subview(rcos_lo, (0, 0), (my_active, chunk_pairs)),
                                )
                                tla.load_gm_to_ub(
                                    tla.view(cos_ptr + c_hi_off, (my_active, chunk_pairs), strides=(ROPE_K, 1)),
                                    tla.subview(rcos_hi, (0, 0), (my_active, chunk_pairs)),
                                )
                                tla.load_gm_to_ub(
                                    tla.view(sin_ptr + c_lo_off, (my_active, chunk_pairs), strides=(ROPE_K, 1)),
                                    tla.subview(rsin_lo, (0, 0), (my_active, chunk_pairs)),
                                )
                                tla.load_gm_to_ub(
                                    tla.view(sin_ptr + c_hi_off, (my_active, chunk_pairs), strides=(ROPE_K, 1)),
                                    tla.subview(rsin_hi, (0, 0), (my_active, chunk_pairs)),
                                )
                                with tla.scope.simd():
                                    for r in tla.range(my_active):
                                        xr = tla.simd.vlds(rx_ub[r, 0], dist="NORM")
                                        xr_rnd = tla.simd.vcvt(
                                            tla.simd.vcvt(xr, tl.bfloat16, round=tla.simd.ROUND.R, sat=False),
                                            tl.float32,
                                        )
                                        even, odd = tla.simd.vdintlv(xr_rnd, xr_rnd)
                                        clo = tla.simd.vcvt(tla.simd.vlds(rcos_lo[r, 0], dist="UNPK_B16"), tl.float32)
                                        chi = tla.simd.vcvt(tla.simd.vlds(rcos_hi[r, 0], dist="UNPK_B16"), tl.float32)
                                        slo = tla.simd.vcvt(tla.simd.vlds(rsin_lo[r, 0], dist="UNPK_B16"), tl.float32)
                                        shi = tla.simd.vcvt(tla.simd.vlds(rsin_hi[r, 0], dist="UNPK_B16"), tl.float32)
                                        first = tla.simd.vsub(tla.simd.vmul(even, clo), tla.simd.vmul(odd, slo))
                                        second = tla.simd.vadd(tla.simd.vmul(odd, chi), tla.simd.vmul(even, shi))
                                        interleaved, _ = tla.simd.vintlv(first, second)
                                        out_bf16 = tla.simd.vcvt(interleaved, tl.bfloat16, round=tla.simd.ROUND.R, sat=False)
                                        tla.simd.vsts(rout_ub[r, 0], out_bf16, dist="PK_B32")
                                out_rope_off = row_g * out_row_stride + head * out_head_stride + MATMUL_N + 2 * rope_pair
                                tla.store_ub_to_gm(
                                    tla.subview(rout_ub, (0, 0), (my_active, chunk_elems)),
                                    tla.view(output_ptr + out_rope_off, (my_active, chunk_elems), strides=(out_row_stride, 1)),
                                )

            with tla.scope.cube():
                acc_4d_gen = tla.alloc((4, 1, 16, 16), tl.float32, space="l0c")
                a_4d_gen = tla.reshape(a_l1_gen, (4, 1, 16, 16))
                b_4d_gen = tla.reshape(b_l1_gen, (4, 4, 16, 16))

                for head_inner in tla.range(0, active_heads):
                    for m_inner in tla.range(0, active_m, 16):
                        for n_inner in tla.range(0, MATMUL_N, 64):
                            for k_inner in tla.range(0, MATMUL_K, 64):
                                block_wait_flag(MODE.BLOCK, PIPE.MTE1, 0)
                                if k_inner == 0:
                                    tla.cube.mmad(
                                        a_4d_gen,
                                        b_4d_gen,
                                        acc_4d_gen,
                                        transpose_b=False,
                                        clear_accum=True,
                                        real_m=16,
                                        real_k=64,
                                        real_n=64,
                                    )
                                else:
                                    tla.cube.mmad(
                                        a_4d_gen,
                                        b_4d_gen,
                                        acc_4d_gen,
                                        transpose_b=False,
                                        clear_accum=False,
                                        real_m=16,
                                        real_k=64,
                                        real_n=64,
                                    )
                                block_set_flag(MODE.BLOCK, PIPE.MTE1, 2)
                            block_wait_flag(MODE.BLOCK, PIPE.S, 3)
                            tla.copy_l0c_to_ub(
                                acc_4d_gen,
                                c_ub,
                                tla.FixpipeL0C2UBParams(
                                    dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                    pre_quant=tla.FixpipePreQuantMode.F322BF16,
                                    dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                    sub_block_idx=None,
                                ),
                            )
                            block_set_flag(MODE.BLOCK, PIPE.F, 1)

        with tla.scope.vector():
            block_wait_flag(MODE.BLOCK, PIPE.MTE3, 2)
        with tla.scope.cube():
            block_wait_flag(MODE.BLOCK, PIPE.S, 3)
