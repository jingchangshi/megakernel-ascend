# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Shared Cube MX pipeline, using the grouped W4A8 bank/event protocol."""
import triton.language as tl
import triton.language.extra.tla as tla
from triton.language.extra.tla.sync import PIPE, set_flag, wait_flag


@tl.core.builtin
def _load_nz(src, dst, _semantic=None):
    # Physical Cube-NZ: a DMA copy must not introduce an ND-to-NZ conversion.
    _semantic.builder.create_hivm_load(src.handle, dst.handle)


@tla.jit
def mxfp8_pipeline(ios, args, tileid, tilecnt,
                   BM: tla.constexpr, BN: tla.constexpr, BK: tla.constexpr,
                   M: tla.constexpr, N: tla.constexpr, K: tla.constexpr,
                   NZ: tla.constexpr, MANUAL: tla.constexpr,
                   PREFETCH: tla.constexpr, MULTI_BUFFER: tla.constexpr,
                   CACHE_A: tla.constexpr = False):
    tl.static_assert(M > 0 and N > 0 and K > 0 and K % 64 == 0)
    tl.static_assert(BM % 16 == 0 and BN % 16 == 0 and BK % 64 == 0)
    tl.static_assert(not NZ or BN % 32 == 0)
    tl.static_assert(not PREFETCH or MANUAL)
    BANKS: tla.constexpr = 2 if MANUAL and K > BK else 1
    NSTEP: tla.constexpr = 64 if BN % 64 == 0 else 16
    SS: tla.constexpr = (K + 63) // 64 * 2
    PAD_K: tla.constexpr = ((K + BK - 1) // BK) * BK
    A_K: tla.constexpr = PAD_K if CACHE_A else BANKS * BK
    tl.static_assert(not CACHE_A or BM == 16)
    tl.static_assert(not CACHE_A or MANUAL)
    tl.static_assert((BM * A_K + BANKS * BN * BK) * 33 // 32 <= 512 * 1024)
    tl.static_assert(BM * BN * 4 <= 256 * 1024)
    with tla.scope.cube():
        ap = args.to(tl.pointer_type(tl.int32))
        tm = tla.load_scalar(tla.view(ap + 3, (1,)))
        tn = tla.load_scalar(tla.view(ap + 4, (1,)))
        ip = ios.to(tl.pointer_type(tl.int64))
        x = tla.load_scalar(tla.view(ip, (1,))).to(tl.pointer_type(tl.float8e4nv))
        w = tla.load_scalar(tla.view(ip + 1, (1,))).to(tl.pointer_type(tl.float8e4nv))
        xs = tla.load_scalar(tla.view(ip + 2, (1,))).to(tl.pointer_type(tl.uint8))
        ws = tla.load_scalar(tla.view(ip + 3, (1,))).to(tl.pointer_type(tl.uint8))
        if NZ:
            y = tla.load_scalar(tla.view(ip + 4, (1,))).to(tl.pointer_type(tl.float32))
        else:
            y = tla.load_scalar(tla.view(ip + 4, (1,))).to(tl.pointer_type(tl.bfloat16))
        work_count = tilecnt if NZ else tl.cdiv(M, 16) * tl.cdiv(N, tn)
        aa = tla.alloc((BM * A_K,), tl.float8e4nv, space="l1")
        bb = tla.alloc((BANKS * BN * BK,), tl.float8e4nv, space="l1")
        sas = tla.alloc((BM * (A_K // 32),), tl.uint8, space="l1")
        sbs = tla.alloc((BANKS * BN * (BK // 32),), tl.uint8, space="l1")
        if MULTI_BUFFER and not MANUAL and K > BK:
            tla.annotate_multi_buffer(aa, 2)
            tla.annotate_multi_buffer(bb, 2)
            tla.annotate_multi_buffer(sas, 2)
            tla.annotate_multi_buffer(sbs, 2)
        acc_buf = tla.alloc((BM * BN,), tl.float32, space="l0c")
        if MANUAL:
            # MMADMX rotates two L0 banks even when all K data resides in
            # a single L1 panel. Initialize both free events independently.
            for bank in tl.static_range(2):
                set_flag(PIPE.M, PIPE.MTE1, bank)
            for bank in tl.static_range(BANKS):
                set_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
            if CACHE_A:
                set_flag(PIPE.MTE1, PIPE.MTE2, 4)
        if tileid < tilecnt:
            # Match Catlass/grouped repeated-worker scheduling exactly.
            # NZ and single-row-block decode have exactly one block per task;
            # keep a constant trip count so lowering erases the worker loop.
            for step in range(1 if NZ or M <= 16 else tl.cdiv(work_count - tileid, tilecnt)):
                work = tileid + step * tilecnt
                rows = tl.cdiv(M, tm if NZ else 16)
                cols = tl.cdiv(N, tn)
                if NZ:
                    mi, ni = work // cols, work % cols
                elif M > N:
                    band = work // (3 * cols)
                    local = work % (3 * cols)
                    height = tl.minimum(3, rows - 3 * band)
                    mi = 3 * band + local % height
                    ni = local // height
                    ni = tl.where(band % 2 != 0, cols - ni - 1, ni)
                else:
                    band = work // (3 * rows)
                    local = work % (3 * rows)
                    width = tl.minimum(3, cols - 3 * band)
                    mi = local // width
                    ni = 3 * band + local % width
                    mi = tl.where(band % 2 != 0, rows - mi - 1, mi)
                row0 = mi.to(tl.int64) * (tm if NZ else 16)
                col0 = ni.to(tl.int64) * tn
                row_end = tl.minimum(M, row0 + (tm if NZ else 16))
                col_end = tl.minimum(N, col0 + tn)
                for row in range(row0, row_end, BM):
                    live_m = tl.minimum(BM, row_end - row)
                    if CACHE_A:
                        # A is shared by every N panel in this worker row.
                        # With BM=16, complete K slices of both zZ layouts
                        # remain contiguous, including pair-aligned scales.
                        # One DMA per operand even for a single N panel. Wait
                        # for the previous row's last MTE1 read before reuse.
                        wait_flag(PIPE.MTE1, PIPE.MTE2, 4)
                        a_full = tla.reshape(aa, (PAD_K // 32, BM // 16, 16, 32))
                        sa_full = tla.reshape(sas, (BM // 16, PAD_K // 64, 16, 2))
                        tla.load_gm_to_l1(tla.view(x + row * K, (live_m, K), strides=(K, 1)), a_full)
                        tla.load_gm_to_l1_mx_scale(tla.view(xs + row * SS, (live_m, SS), strides=(SS, 1)), sa_full)
                    for col in range(col0, col_end, BN):
                        live_n = tl.minimum(BN, col_end - col)
                        # Prefill the live banks before consuming them. MTE2 can fill
                        # the next bank after MTE1 releases its previous contents.
                        for phase in tl.static_range(2):
                            for pair in range(0 if phase == 0 else 1,
                                              1 if phase == 0 else tl.cdiv(K, BANKS * BK)):
                                for stage in tl.static_range(2 if PREFETCH else 1):
                                    for bank in tl.static_range(BANKS):
                                        ki = (pair * BANKS + bank) * BK
                                        if ki < K:
                                            a = tla.reshape(tla.subview(aa, ((ki * BM if CACHE_A else bank * BM * BK),), (BM * BK,)),
                                                            (BK // 32, BM // 16, 16, 32))
                                            if NZ:
                                                b = tla.reshape(tla.subview(bb, (bank * BN * BK,), (BN * BK,)),
                                                                (BN // 32, BK // 16, 16, 32))
                                            else:
                                                b = tla.reshape(tla.subview(bb, (bank * BN * BK,), (BN * BK,)),
                                                                (BK // 32, BN // 16, 16, 32))
                                            sa = tla.reshape(tla.subview(sas, ((ki * BM // 32 if CACHE_A else bank * BM * (BK // 32)),), (BM * (BK // 32),)),
                                                             (BM // 16, BK // 64, 16, 2))
                                            sb = tla.reshape(tla.subview(sbs, (bank * BN * (BK // 32),), (BN * (BK // 32),)),
                                                             (BN // 16, BK // 64, 16, 2))
                                            if not PREFETCH or stage == 0:
                                                if MANUAL:
                                                    wait_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
                                                live_k = tl.minimum(BK, K - ki)
                                                if not CACHE_A:
                                                    tla.load_gm_to_l1(tla.view(x + row * K + ki, (live_m, live_k), strides=(K, 1)), a)
                                                if NZ:
                                                    src = tla.view(w + (col // 32) * K * 32 + ki * 32,
                                                                   (live_n // 32, live_k * 32), strides=(K * 32, 1))
                                                    dst = tla.subview(tla.reshape(b, (BN // 32, BK * 32)),
                                                                      (0, 0), (live_n // 32, live_k * 32))
                                                    _load_nz(src, dst)
                                                else:
                                                    tla.load_gm_to_l1(tla.view(w + col * K + ki, (live_n, live_k), strides=(K, 1)), b)
                                                if not CACHE_A:
                                                    tla.load_gm_to_l1_mx_scale(tla.view(xs + row * SS + ki // 32,
                                                                                  (live_m, live_k // 32), strides=(SS, 1)), sa)
                                                tla.load_gm_to_l1_mx_scale(tla.view(ws + col * SS + ki // 32,
                                                                              (live_n, live_k // 32), strides=(SS, 1)), sb)
                                                if MANUAL:
                                                    set_flag(PIPE.MTE2, PIPE.MTE1, bank + 2)
                                            if not PREFETCH or stage == 1:
                                                if MANUAL:
                                                    wait_flag(PIPE.MTE2, PIPE.MTE1, bank + 2)
                                                for cap_n in tl.static_range(NSTEP, BN + 1, NSTEP):
                                                    if NSTEP == BN or (live_n <= cap_n and live_n > cap_n - NSTEP):
                                                        acc = tla.reshape(tla.subview(acc_buf, (0,), (BM * cap_n,)),
                                                                          (cap_n // 16, BM // 16, 16, 16))
                                                        if K % BK and ki + BK > K:
                                                            tla.cube.mmad_mx(a, b, sa, sb, acc, transpose_b=not NZ,
                                                                            real_k=K % BK, clear_accum=phase == 0 and bank == 0,
                                                                            l0_double_buffer=MANUAL, real_n=cap_n)
                                                        else:
                                                            tla.cube.mmad_mx(a, b, sa, sb, acc, transpose_b=not NZ,
                                                                            clear_accum=phase == 0 and bank == 0,
                                                                            l0_double_buffer=MANUAL, real_n=cap_n)
                                                if MANUAL:
                                                    set_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
                        if MANUAL:
                            set_flag(PIPE.M, PIPE.F, 2)
                            wait_flag(PIPE.M, PIPE.F, 2)
                        for cap_n in tl.static_range(NSTEP, BN + 1, NSTEP):
                            if NSTEP == BN or (live_n <= cap_n and live_n > cap_n - NSTEP):
                                acc = tla.reshape(tla.subview(acc_buf, (0,), (BM * cap_n,)),
                                                  (cap_n // 16, BM // 16, 16, 16))
                                if NZ:
                                    tla.store_l0c_to_gm(acc, tla.view(y + row * N + col, (live_m, live_n), strides=(N, 1)),
                                                       tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND))
                                else:
                                    tla.store_l0c_to_gm(acc, tla.view(y + row * N + col, (live_m, live_n), strides=(N, 1)),
                                                       tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                                                              pre_quant=tla.FixpipePreQuantMode.F322BF16))
                        if MANUAL:
                            set_flag(PIPE.F, PIPE.M, 2)
                            wait_flag(PIPE.F, PIPE.M, 2)
                    if CACHE_A:
                        set_flag(PIPE.MTE1, PIPE.MTE2, 4)
        if MANUAL:
            for bank in tl.static_range(2):
                wait_flag(PIPE.M, PIPE.MTE1, bank)
            for bank in tl.static_range(BANKS):
                wait_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
            if CACHE_A:
                wait_flag(PIPE.MTE1, PIPE.MTE2, 4)
