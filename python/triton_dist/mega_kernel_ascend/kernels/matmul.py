# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named matmul compute for blade megakernel (one Graph node -> one op_id branch).
# Constexpr params are filled in by the matching ``codegen_<op>`` in
# ``models_blade/tasks/linear.py``; keep the two in sync.

import triton
import triton.language as tl
import triton.language.extra.tla as tla
import triton.language.extra.cann.extension as al
import triton.language.extra.tla as tla
from triton.language.extra.tla.sync import PIPE, set_flag, wait_flag


@triton.jit
def matmul_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Runtime-shaped outer tile with constexpr inner L0 blocks."""
    with al.scope(core_mode="cube"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        K = tl.load(arg_ptr + 2)
        TILE_M = tl.load(arg_ptr + 3)
        TILE_N = tl.load(arg_ptr + 4)
        NUM_TILES_N = tl.load(arg_ptr + 5)
        a_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        b_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        out_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))

        pid_m = tileid // NUM_TILES_N
        pid_n = tileid % NUM_TILES_N
        for m_inner in tl.range(0, TILE_M, BLOCK_SIZE_M):
            offs_m = pid_m * TILE_M + m_inner + tl.arange(0, BLOCK_SIZE_M)
            m_mask = (offs_m < M) & (offs_m < (pid_m + 1) * TILE_M)
            for n_inner in tl.range(0, TILE_N, BLOCK_SIZE_N):
                offs_n = pid_n * TILE_N + n_inner + tl.arange(0, BLOCK_SIZE_N)
                n_mask = (offs_n < N) & (offs_n < (pid_n + 1) * TILE_N)
                accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                for k in tl.range(0, K, BLOCK_SIZE_K):
                    offs_k = k + tl.arange(0, BLOCK_SIZE_K)
                    k_mask = offs_k < K
                    a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :],
                                mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                    b = tl.load(b_ptr + offs_k[:, None] * N + offs_n[None, :],
                                mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                    accumulator += tl.dot(a, b)
                tl.extra.cann.extension.compile_hint(accumulator, "matmul_at_least_once")
                out_offsets = offs_m[:, None] * N + offs_n[None, :]
                tl.store(out_ptr + out_offsets, accumulator.to(tl.bfloat16),
                        mask=m_mask[:, None] & n_mask[None, :])


@tla.jit
def matmul_colmajor_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_SIZE_M: tla.constexpr,
    BLOCK_SIZE_N: tla.constexpr,
    BLOCK_SIZE_K: tla.constexpr,
    K: tla.constexpr,
    STREAM_WEIGHT: tla.constexpr = False,
):
    """BF16 A[M,K] @ W[N,K].T with FP32 accumulation and BF16 writeback."""
    BM: tla.constexpr = BLOCK_SIZE_M
    BN: tla.constexpr = BLOCK_SIZE_N
    BK: tla.constexpr = BLOCK_SIZE_K
    tl.static_assert(BM % 16 == 0 and BN % 16 == 0 and BK % 16 == 0 and K > 0)
    with tla.scope.cube():
        ap = args.to(tl.pointer_type(tl.int32))
        m = tla.load_scalar(tla.view(ap, (1,)))
        n = tla.load_scalar(tla.view(ap + 1, (1,)))
        tm = tla.load_scalar(tla.view(ap + 3, (1,)))
        tn = tla.load_scalar(tla.view(ap + 4, (1,)))
        cols = tla.load_scalar(tla.view(ap + 5, (1,)))
        ip = ios.to(tl.pointer_type(tl.int64))
        x = tla.load_scalar(tla.view(ip, (1,))).to(tl.pointer_type(tl.bfloat16))
        w = tla.load_scalar(tla.view(ip + 1, (1,))).to(tl.pointer_type(tl.bfloat16))
        y = tla.load_scalar(tla.view(ip + 2, (1,))).to(tl.pointer_type(tl.bfloat16))

        BANKS: tla.constexpr = 2 if K > BK else 1
        tl.static_assert(BANKS * (BM + BN) * BK * 2 <= 512 * 1024)
        aa = tla.alloc((BANKS * BM * BK,), tl.bfloat16, space="l1")
        bb = tla.alloc((BANKS * BN * BK,), tl.bfloat16, space="l1")
        acc = tla.alloc((BN // 16, BM // 16, 16, 16), tl.float32, space="l0c")
        # L1 MMAD consumes the two L0 free events, even with one L1 panel.
        # Events 2 and 3 guard reuse of each L1 bank by the DMA engines.
        for bank in tl.static_range(2):
            set_flag(PIPE.M, PIPE.MTE1, bank)
        for bank in tl.static_range(BANKS):
            set_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
        row0 = (tileid // cols).to(tl.int64) * tm
        col0 = (tileid % cols).to(tl.int64) * tn
        row_end = tl.minimum(row0 + tm, m)
        col_end = tl.minimum(col0 + tn, n)
        for row in range(row0, row_end, BM):
            rows = tl.minimum(BM, row_end - row)
            for col in range(col0, col_end, BN):
                width = tl.minimum(BN, col_end - col)
                # Peel the first pair to initialize L0C once. Issue both
                # transfers before consuming either bank, as in grouped W4A8.
                for phase in tl.static_range(2):
                    for base in range(0 if phase == 0 else BANKS * BK, BANKS * BK if phase == 0 else K, BANKS * BK):
                        for stage in tl.static_range(2):
                            for bank in tl.static_range(BANKS):
                                ki = base + bank * BK
                                if ki < K:
                                    a = tla.reshape(tla.subview(aa, (bank * BM * BK,), (BM * BK,)),
                                                    (BK // 16, BM // 16, 16, 16))
                                    b = tla.reshape(tla.subview(bb, (bank * BN * BK,), (BN * BK,)),
                                                    (BK // 16, BN // 16, 16, 16))
                                    if stage == 0:
                                        live_k = tl.minimum(K - ki, BK)
                                        wait_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
                                        tla.load_gm_to_l1(tla.view(x + row * K + ki, (rows, live_k), strides=(K, 1)), a)
                                        rhs = tla.view(w + col * K + ki, (width, live_k), strides=(K, 1))
                                        if STREAM_WEIGHT:
                                            # CANN CACHE_MODE_DISABLE for W only. Other workers reuse X.
                                            tla.load_gm_to_l1(rhs, b, tla.LoadGM2L1Params(l2_cache_ctrl=4))
                                        else:
                                            tla.load_gm_to_l1(rhs, b)
                                        set_flag(PIPE.MTE2, PIPE.MTE1, bank + 2)
                                    else:
                                        wait_flag(PIPE.MTE2, PIPE.MTE1, bank + 2)
                                        # ND2NZ pads the final BF16 group to 16 elements.
                                        if K % BK and ki + BK > K:
                                            tla.cube.mmad(a, b, acc, transpose_b=True, clear_accum=phase == 0 and bank == 0,
                                                          real_k=((K % BK + 15) // 16) * 16)
                                        else:
                                            tla.cube.mmad(a, b, acc, transpose_b=True, clear_accum=phase == 0 and bank == 0)
                                        set_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
                set_flag(PIPE.M, PIPE.F, 2)
                wait_flag(PIPE.M, PIPE.F, 2)
                tla.store_l0c_to_gm(
                    acc, tla.view(y + row * n + col, (rows, width), strides=(n, 1)),
                    tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                           pre_quant=tla.FixpipePreQuantMode.F322BF16))
                set_flag(PIPE.F, PIPE.M, 2)
                wait_flag(PIPE.F, PIPE.M, 2)
        for bank in tl.static_range(2):
            wait_flag(PIPE.M, PIPE.MTE1, bank)
        for bank in tl.static_range(BANKS):
            wait_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)


@tla.jit
def matmul_transpose_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    M_SIZE: tl.constexpr, N_SIZE: tl.constexpr, K_SIZE: tl.constexpr, BATCH_SIZE: tl.constexpr,
    WORKERS: tl.constexpr,
):
    """Interleaved A[M,H,K] @ B[H,K,N] with 256-wide K panels in L1."""
    BM: tl.constexpr = BLOCK_SIZE_M
    BN: tl.constexpr = BLOCK_SIZE_N
    BK: tl.constexpr = BLOCK_SIZE_K
    SEG: tl.constexpr = 4 * BK
    PAIR: tl.constexpr = 2 * SEG
    tl.static_assert(BM % 16 == 0 and BN == 256 and BK == 64)
    tl.static_assert(M_SIZE > 0 and N_SIZE > 0 and BATCH_SIZE > 0)
    tl.static_assert(K_SIZE > 0)
    tl.static_assert(4 * (BM + BN) * SEG <= 512 * 1024)
    tl.static_assert(4 * BM * BK <= 64 * 1024)
    tl.static_assert(4 * BN * BK <= 64 * 1024)
    tl.static_assert(BM * BN * 4 <= 256 * 1024)

    with tla.scope.cube():
        ip = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        a_ptr = tl.load(ip).to(tl.pointer_type(tl.bfloat16))
        b_ptr = tl.load(ip + 1).to(tl.pointer_type(tl.bfloat16))
        c_ptr = tl.load(ip + 2).to(tl.pointer_type(tl.bfloat16))

        if WORKERS > 0:
            tl.static_assert(BM == 64 and K_SIZE % PAIR == 0)
            # Distinct banks make the one-panel lookahead explicit. Leave the
            # MTE2/MTE1/MMAD dependency fences to the normal Cube sync pass.
            a_even = tla.alloc((SEG // 16, BM // 16, 16, 16), tl.bfloat16, space="l1")
            b_even = tla.alloc((BN // 16, SEG // 16, 16, 16), tl.bfloat16, space="l1")
            a_odd = tla.alloc((SEG // 16, BM // 16, 16, 16), tl.bfloat16, space="l1")
            b_odd = tla.alloc((BN // 16, SEG // 16, 16, 16), tl.bfloat16, space="l1")
            acc0 = tla.alloc((BN // 16, BM // 16, 16, 16), tl.float32, space="l0c")
            acc1 = tla.alloc((BN // 16, BM // 16, 16, 16), tl.float32, space="l0c")
            tl.static_assert(8 * BM * BN <= 256 * 1024)
            MR: tl.constexpr = (M_SIZE + BM - 1) // BM
            JOBS: tl.constexpr = BATCH_SIZE * MR
            tl.static_assert(N_SIZE <= BN and JOBS % WORKERS == 0)
            tl.static_assert(JOBS // WORKERS >= 2 and JOBS // WORKERS <= 4 and K_SIZE <= 4 * SEG)

            # With a single N column both AscendC swizzles enumerate M in order.
            # Keep worker ownership and alternate accumulators across consecutive jobs.
            for step in tl.static_range(JOBS // WORKERS):
                job = tileid.to(tl.int64) + step * WORKERS
                head = job // MR
                row = (job % MR) * BM
                live_m = tl.minimum(BM, M_SIZE - row)
                a = a_ptr + (row * BATCH_SIZE + head) * K_SIZE
                b = b_ptr + head * K_SIZE * N_SIZE
                c = c_ptr + (row * BATCH_SIZE + head) * N_SIZE
                if step == 0:
                    tla.load_gm_to_l1(tla.view(a, (live_m, SEG), strides=(BATCH_SIZE * K_SIZE, 1)), a_even)
                    tla.load_gm_to_l1(tla.view(b, (SEG, N_SIZE), strides=(N_SIZE, 1)), b_even)
                for start in tl.static_range(0, K_SIZE, PAIR):
                    odd = start + SEG
                    tla.load_gm_to_l1(tla.view(a + odd, (live_m, SEG), strides=(BATCH_SIZE * K_SIZE, 1)), a_odd)
                    tla.load_gm_to_l1(tla.view(b + odd * N_SIZE, (SEG, N_SIZE), strides=(N_SIZE, 1)), b_odd)
                    if step % 2 == 0:
                        tla.cube.mmad(a_even, b_even, acc0, clear_accum=start == 0)
                    else:
                        tla.cube.mmad(a_even, b_even, acc1, clear_accum=start == 0)
                    if start + PAIR < K_SIZE:
                        tla.load_gm_to_l1(tla.view(a + start + PAIR, (live_m, SEG),
                                                  strides=(BATCH_SIZE * K_SIZE, 1)), a_even)
                        tla.load_gm_to_l1(tla.view(b + (start + PAIR) * N_SIZE, (SEG, N_SIZE),
                                                  strides=(N_SIZE, 1)), b_even)
                    elif step + 1 < JOBS // WORKERS:
                        successor = job + WORKERS
                        h = successor // MR
                        r = (successor % MR) * BM
                        rows = tl.minimum(BM, M_SIZE - r)
                        x = a_ptr + (r * BATCH_SIZE + h) * K_SIZE
                        w = b_ptr + h * K_SIZE * N_SIZE
                        tla.load_gm_to_l1(tla.view(x, (rows, SEG), strides=(BATCH_SIZE * K_SIZE, 1)), a_even)
                        tla.load_gm_to_l1(tla.view(w, (SEG, N_SIZE), strides=(N_SIZE, 1)), b_even)
                    if step % 2 == 0:
                        tla.cube.mmad(a_odd, b_odd, acc0)
                    else:
                        tla.cube.mmad(a_odd, b_odd, acc1)
                dst = tla.view(c, (live_m, N_SIZE), strides=(BATCH_SIZE * N_SIZE, 1))
                if step % 2 == 0:
                    tla.store_l0c_to_gm(acc0, dst, tla.FixpipeL0C2GMParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND, pre_quant=tla.FixpipePreQuantMode.F322BF16))
                else:
                    tla.store_l0c_to_gm(acc1, dst, tla.FixpipeL0C2GMParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND, pre_quant=tla.FixpipePreQuantMode.F322BF16))
        else:
            # Multi-column, short or uneven grids retain Catlass ownership.
            # Activations always use the current job's live row count.
            TAIL: tl.constexpr = K_SIZE % SEG
            # DMA uses the live extent. MMAD consumes complete 16-element NZ fragments.
            MMAD_TAIL: tl.constexpr = (TAIL + 15) // 16 * 16
            a_l1 = tla.alloc((SEG // 16, BM // 16, 16, 16), tl.bfloat16, space="l1")
            b_l1 = tla.alloc((BN // 16, SEG // 16, 16, 16), tl.bfloat16, space="l1")
            # Keep Fixpipe writeback independent of the next job's MMAD.
            tl.static_assert(8 * BM * BN <= 256 * 1024)
            acc0 = tla.alloc((BN // 16, BM // 16, 16, 16), tl.float32, space="l0c")
            acc1 = tla.alloc((BN // 16, BM // 16, 16, 16), tl.float32, space="l0c")
            if SEG < K_SIZE and K_SIZE <= 4 * SEG:
                a_next = tla.alloc((SEG // 16, BM // 16, 16, 16), tl.bfloat16, space="l1")
                b_next = tla.alloc((BN // 16, SEG // 16, 16, 16), tl.bfloat16, space="l1")
            elif K_SIZE > 4 * SEG:
                tla.annotate_multi_buffer(a_l1, 2)
                tla.annotate_multi_buffer(b_l1, 2)
            mr = tl.cdiv(M_SIZE, BM)
            nc = tl.cdiv(N_SIZE, BN)
            per_head = mr * nc
            # Every worker traverses the same waves. Mask only the last
            # incomplete wave, without changing the Catlass job ownership.
            stride = tilecnt.to(tl.int32)
            # For one column and complete K pairs the last MMAD uses b_next.
            # Keep the first weight panel of the following job in the free bank.
            PIPE_B: tl.constexpr = N_SIZE <= BN and K_SIZE <= 4 * SEG and K_SIZE % PAIR == 0
            if PIPE_B:
                if tileid < BATCH_SIZE * per_head:
                    h0 = (tileid.to(tl.int32) // per_head).to(tl.int64)
                    w0 = b_ptr + h0 * K_SIZE * N_SIZE
                    tla.load_gm_to_l1(tla.view(w0, (SEG, N_SIZE), strides=(N_SIZE, 1)), b_l1)
            for wave in range(0, BATCH_SIZE * per_head, 2 * stride):
                for step in tl.static_range(2):
                    acc = acc0 if step == 0 else acc1
                    job = wave + tileid.to(tl.int32) + step * stride
                    if job < BATCH_SIZE * per_head:
                        head = (job // per_head).to(tl.int64)
                        inner = job % per_head
                        # GemmIdentityBlockSwizzle<3, direction>, including the short final group.
                        if N_SIZE <= BN:
                            # Both swizzles traverse rows in order for a single column.
                            pid_m = inner
                            pid_n = tl.full((), 0, tl.int32)
                        elif M_SIZE > N_SIZE:
                            group = inner // (3 * nc)
                            local = inner % (3 * nc)
                            height = tl.minimum(3, mr - group * 3)
                            pid_m = group * 3 + local % height
                            c_idx = local // height
                            pid_n = tl.where(group % 2 != 0, nc - c_idx - 1, c_idx)
                        else:
                            group = inner // (3 * mr)
                            local = inner % (3 * mr)
                            width = tl.minimum(3, nc - group * 3)
                            r_idx = local // width
                            pid_m = tl.where(group % 2 != 0, mr - r_idx - 1, r_idx)
                            pid_n = group * 3 + local % width
                        row = pid_m.to(tl.int64) * BM
                        col = pid_n.to(tl.int64) * BN
                        live_m = tl.minimum(BM, M_SIZE - row)
                        live_n = tl.minimum(BN, N_SIZE - col)

                        # A[M,H,K], B[H,K,N], C[M,H,N]. The head axis is handled by
                        # the base offsets and GM row strides, not by MMAD transpose.
                        a = a_ptr + (row * BATCH_SIZE + head) * K_SIZE
                        b = b_ptr + head * K_SIZE * N_SIZE + col
                        c = c_ptr + (row * BATCH_SIZE + head) * N_SIZE + col

                        if K_SIZE <= 4 * SEG:
                            first = min(SEG, K_SIZE)
                            if not PIPE_B:
                                tla.load_gm_to_l1(tla.view(b, (first, live_n), strides=(N_SIZE, 1)), b_l1)
                            # Never prefetch a partial activation panel.
                            if not PIPE_B or job < stride or live_m < BM:
                                tla.load_gm_to_l1(tla.view(a, (live_m, first), strides=(BATCH_SIZE * K_SIZE, 1)), a_l1)
                            for offset in tl.static_range(0, K_SIZE, SEG):
                                if offset + SEG < K_SIZE:
                                    ki = offset + SEG
                                    extent = min(SEG, K_SIZE - ki)
                                    x = tla.view(a + ki, (live_m, extent), strides=(BATCH_SIZE * K_SIZE, 1))
                                    w = tla.view(b + ki * N_SIZE, (extent, live_n), strides=(N_SIZE, 1))
                                    if offset % PAIR == 0:
                                        tla.load_gm_to_l1(w, b_next)
                                        tla.load_gm_to_l1(x, a_next)
                                    else:
                                        tla.load_gm_to_l1(w, b_l1)
                                        tla.load_gm_to_l1(x, a_l1)
                                elif PIPE_B:
                                    if job + stride < BATCH_SIZE * per_head:
                                        h = ((job + stride) // per_head).to(tl.int64)
                                        weight = b_ptr + h * K_SIZE * N_SIZE
                                        tla.load_gm_to_l1(tla.view(weight, (SEG, N_SIZE),
                                                                  strides=(N_SIZE, 1)), b_l1)
                                        next_row = ((job + stride) % per_head).to(tl.int64) * BM
                                        if next_row + BM <= M_SIZE:
                                            activation = a_ptr + (next_row * BATCH_SIZE + h) * K_SIZE
                                            tla.load_gm_to_l1(tla.view(activation, (BM, SEG),
                                                                      strides=(BATCH_SIZE * K_SIZE, 1)), a_l1)
                                if offset % PAIR == 0:
                                    if offset + SEG <= K_SIZE:
                                        tla.cube.mmad(a_l1, b_l1, acc, clear_accum=offset == 0)
                                    else:
                                        tla.cube.mmad(a_l1, b_l1, acc, real_k=MMAD_TAIL, clear_accum=offset == 0)
                                elif offset + SEG <= K_SIZE:
                                    tla.cube.mmad(a_next, b_next, acc)
                                else:
                                    tla.cube.mmad(a_next, b_next, acc, real_k=MMAD_TAIL)
                        else:
                            # Keep full and partial panels on the same DMA pipeline.
                            # The first multiply clears the accumulator for each job.
                            for phase in tl.static_range(2):
                                for ki in range(0 if phase == 0 else SEG, SEG if phase == 0 else K_SIZE, SEG):
                                    if TAIL == 0:
                                        live_k: tl.constexpr = SEG
                                    else:
                                        live_k = tl.minimum(SEG, K_SIZE - ki)
                                    x = tla.view(a + ki, (live_m, live_k), strides=(BATCH_SIZE * K_SIZE, 1))
                                    w = tla.view(b + ki.to(tl.int64) * N_SIZE, (live_k, live_n), strides=(N_SIZE, 1))
                                    tla.load_gm_to_l1(x, a_l1)
                                    tla.load_gm_to_l1(w, b_l1)
                                    if TAIL == 0:
                                        tla.cube.mmad(a_l1, b_l1, acc, clear_accum=phase == 0)
                                    elif ki + SEG > K_SIZE:
                                        tla.cube.mmad(a_l1, b_l1, acc, real_k=MMAD_TAIL, clear_accum=phase == 0)
                                    else:
                                        tla.cube.mmad(a_l1, b_l1, acc, clear_accum=phase == 0)
                        dst = tla.view(c, (live_m, live_n), strides=(BATCH_SIZE * N_SIZE, 1))
                        tla.store_l0c_to_gm(acc, dst, tla.FixpipeL0C2GMParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND, pre_quant=tla.FixpipePreQuantMode.F322BF16))


@tla.jit
def matmul_lmhead_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    K_SIZE: tl.constexpr,
    PANEL_N: tl.constexpr,
    PANEL_K: tl.constexpr,
):
    """Share each activation panel between two adjacent output panels."""
    BM: tl.constexpr = BLOCK_SIZE_M
    PN: tl.constexpr = PANEL_N
    PK: tl.constexpr = PANEL_K
    tl.static_assert(BM > 0 and PN > 0 and PK > 0 and K_SIZE > 0)
    tl.static_assert(BM % 16 == 0 and PN % 16 == 0 and PK % 16 == 0)
    tl.static_assert(PK <= BLOCK_SIZE_K)
    TAIL: tl.constexpr = K_SIZE % PK
    # DMA uses the live extent. MMAD consumes complete 16-element NZ fragments.
    MMAD_TAIL: tl.constexpr = (TAIL + 15) // 16 * 16
    # Two BF16 X banks, one BF16 W bank per output, two FP32 accumulators.
    # L1 MMAD partitions K internally, with at least one 16-wide step per bank.
    tl.static_assert(4 * (BM + PN) * PK <= 512 * 1024)
    tl.static_assert(4 * 16 * BM <= 64 * 1024 and 4 * 16 * PN <= 64 * 1024)
    tl.static_assert(8 * BM * PN <= 256 * 1024)
    STEPS: tl.constexpr = K_SIZE // PK
    PAIRS: tl.constexpr = STEPS // 2

    with tla.scope.cube():
        # CANN 9.2 GetCacheModeBits(CACHE_MODE_DISABLE) = 4.
        # Only the two weight buffers are streamed. Keep default A caching.
        ap = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        m = tl.load(ap)
        n = tl.load(ap + 1)
        tm = tl.load(ap + 3)
        tn = tl.load(ap + 4)
        tiles_n = tl.load(ap + 5)
        ip = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        a = tl.load(ip).to(tl.pointer_type(tl.bfloat16))
        b = tl.load(ip + 1).to(tl.pointer_type(tl.bfloat16))
        c = tl.load(ip + 2).to(tl.pointer_type(tl.bfloat16))

        row0 = (tileid // tiles_n).to(tl.int64) * tm
        col0 = (tileid % tiles_n).to(tl.int64) * tn
        row_end = tl.minimum(m, row0 + tm)
        col_end = tl.minimum(n, col0 + tn)
        x_even = tla.alloc((PK // 16, BM // 16, 16, 16), tl.bfloat16, space="l1")
        x_odd = tla.alloc((PK // 16, BM // 16, 16, 16), tl.bfloat16, space="l1")
        w0 = tla.alloc((PK // 16, PN // 16, 16, 16), tl.bfloat16, space="l1")
        w1 = tla.alloc((PK // 16, PN // 16, 16, 16), tl.bfloat16, space="l1")
        acc0 = tla.alloc((PN // 16, BM // 16, 16, 16), tl.float32, space="l0c")
        acc1 = tla.alloc((PN // 16, BM // 16, 16, 16), tl.float32, space="l0c")
        if tileid < tilecnt:
            for row in range(row0, row_end, BM):
                rows = tl.minimum(BM, row_end - row)
                x_base = a + row * K_SIZE
                for col in range(col0, col_end, 2 * PN):
                    left = tl.minimum(PN, col_end - col)
                    right = tl.minimum(PN, col_end - col - PN)
                    w_base = b + col * K_SIZE
                    if STEPS > 0:
                        # Seed the first left product. The right bank is reused
                        # only after the previous right product has consumed it.
                        tla.load_gm_to_l1(tla.view(x_base, (rows, PK), strides=(K_SIZE, 1)), x_even)
                        tla.load_gm_to_l1(tla.view(w_base, (left, PK), strides=(K_SIZE, 1)),
                                          w0, tla.LoadGM2L1Params(l2_cache_ctrl=4))
                    if PAIRS > 0:
                        # Split the first pair so clear_accum is a compile-time flag.
                        for phase in tl.static_range(2 if PAIRS > 1 else 1):
                            for pair in range(0 if phase == 0 else 1, 1 if phase == 0 else PAIRS):
                                ki = pair * (2 * PK)
                                if right > 0:
                                    rhs = tla.view(w_base + PN * K_SIZE + ki, (right, PK), strides=(K_SIZE, 1))
                                    tla.load_gm_to_l1(rhs, w1, tla.LoadGM2L1Params(l2_cache_ctrl=4))
                                tla.cube.mmad(x_even, w0, acc0, transpose_b=True, clear_accum=phase == 0)
                                # Refill W0 and the other X bank before issuing the right product.
                                odd = ki + PK
                                x1 = tla.view(x_base + odd, (rows, PK), strides=(K_SIZE, 1))
                                lhs1 = tla.view(w_base + odd, (left, PK), strides=(K_SIZE, 1))
                                tla.load_gm_to_l1(x1, x_odd)
                                tla.load_gm_to_l1(lhs1, w0, tla.LoadGM2L1Params(l2_cache_ctrl=4))
                                if right > 0:
                                    tla.cube.mmad(x_even, w1, acc1, transpose_b=True, clear_accum=phase == 0)
                                    rhs1 = tla.view(w_base + PN * K_SIZE + odd, (right, PK), strides=(K_SIZE, 1))
                                    tla.load_gm_to_l1(rhs1, w1, tla.LoadGM2L1Params(l2_cache_ctrl=4))
                                tla.cube.mmad(x_odd, w0, acc0, transpose_b=True)
                                following = odd + PK
                                if following < STEPS * PK:
                                    x2 = tla.view(x_base + following, (rows, PK), strides=(K_SIZE, 1))
                                    lhs2 = tla.view(w_base + following, (left, PK), strides=(K_SIZE, 1))
                                    tla.load_gm_to_l1(x2, x_even)
                                    tla.load_gm_to_l1(lhs2, w0, tla.LoadGM2L1Params(l2_cache_ctrl=4))
                                if right > 0:
                                    tla.cube.mmad(x_odd, w1, acc1, transpose_b=True)

                    # An unpaired last step is already in X-even and W0.
                    # With one step it came directly from the prologue.
                    if STEPS % 2 == 1:
                        if right > 0:
                            tail = tla.view(w_base + PN * K_SIZE + (STEPS - 1) * PK,
                                            (right, PK), strides=(K_SIZE, 1))
                            tla.load_gm_to_l1(tail, w1, tla.LoadGM2L1Params(l2_cache_ctrl=4))
                        tla.cube.mmad(x_even, w0, acc0, transpose_b=True, clear_accum=PAIRS == 0)
                        if right > 0:
                            tla.cube.mmad(x_even, w1, acc1, transpose_b=True, clear_accum=PAIRS == 0)

                    if TAIL > 0:
                        x_tail = tla.view(x_base + STEPS * PK, (rows, TAIL), strides=(K_SIZE, 1))
                        lhs_tail = tla.view(w_base + STEPS * PK, (left, TAIL), strides=(K_SIZE, 1))
                        tla.load_gm_to_l1(x_tail, x_even)
                        tla.load_gm_to_l1(lhs_tail, w0, tla.LoadGM2L1Params(l2_cache_ctrl=4))
                        tla.cube.mmad(x_even, w0, acc0, transpose_b=True, clear_accum=STEPS == 0, real_k=MMAD_TAIL)
                        if right > 0:
                            rhs_tail = tla.view(w_base + PN * K_SIZE + STEPS * PK,
                                                (right, TAIL), strides=(K_SIZE, 1))
                            tla.load_gm_to_l1(rhs_tail, w1, tla.LoadGM2L1Params(l2_cache_ctrl=4))
                            tla.cube.mmad(x_even, w1, acc1, transpose_b=True, clear_accum=STEPS == 0, real_k=MMAD_TAIL)

                    dst0 = tla.view(c + row * n + col, (rows, left), strides=(n, 1))
                    tla.store_l0c_to_gm(
                        acc0, dst0,
                        tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                                pre_quant=tla.FixpipePreQuantMode.F322BF16),
                    )
                    if right > 0:
                        dst1 = tla.view(c + row * n + col + PN, (rows, right), strides=(n, 1))
                        tla.store_l0c_to_gm(
                            acc1, dst1,
                            tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                                    pre_quant=tla.FixpipePreQuantMode.F322BF16),
                        )
