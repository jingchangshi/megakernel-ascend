# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Unregistered NK MXFP8 candidate; external tile geometry and ABI are unchanged."""
import triton.language as tl
import triton.language.extra.tla as tla
from triton.language.extra.tla.sync import PIPE, set_flag, wait_flag


@tla.jit
def matmul_mxfp8_colmajor_tla_compute(
    ios, args, tileid, tilecnt,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    M_SIZE: tl.constexpr, N_SIZE: tl.constexpr, K_SIZE: tl.constexpr,
    FUSE_N: tl.constexpr, MULTI_BUFFER: tl.constexpr,
    MANUAL_PIPELINE: tl.constexpr, PREFETCH: tl.constexpr = False,
):
    """Fuse adjacent N accumulations and overlap K panels inside one task.

    FUSE_N only combines operations owned by the same runtime MN window.
    It never changes the window, traversal, tile count or dependency footprint.
    The manual variant owns its local events and must compile with
    disable_hivm_auto_inject_sync=True, as the existing grouped MX kernel does.
    """
    BM: tl.constexpr = BLOCK_SIZE_M
    PN: tl.constexpr = BLOCK_SIZE_N * FUSE_N
    BK: tl.constexpr = BLOCK_SIZE_K
    SS: tl.constexpr = tl.cdiv(K_SIZE, 64) * 2
    tl.static_assert(M_SIZE > 0 and N_SIZE > 0 and K_SIZE > 0)
    tl.static_assert(FUSE_N > 0)
    tl.static_assert(not PREFETCH or MANUAL_PIPELINE)
    tl.static_assert(BM % 16 == 0 and PN % 32 == 0 and BK % 64 == 0)
    tl.static_assert(BM * PN * 4 <= 256 * 1024)
    BANKS: tl.constexpr = 2 if MANUAL_PIPELINE else 1
    VERSIONS: tl.constexpr = 2 if MANUAL_PIPELINE or (MULTI_BUFFER and K_SIZE > BK) else 1
    tl.static_assert(VERSIONS * (BM + PN) * BK * 33 // 32 <= 512 * 1024)
    with tla.scope.cube():
        ap = args.to(tl.pointer_type(tl.int32))
        tm = tl.load(ap + 3)
        tn = tl.load(ap + 4)
        ip = ios.to(tl.pointer_type(tl.int64))
        a_ptr = tl.load(ip).to(tl.pointer_type(tl.float8e4nv))
        b_ptr = tl.load(ip + 1).to(tl.pointer_type(tl.float8e4nv))
        sa_ptr = tl.load(ip + 2).to(tl.pointer_type(tl.uint8))
        sb_ptr = tl.load(ip + 3).to(tl.pointer_type(tl.uint8))
        c_ptr = tl.load(ip + 4).to(tl.pointer_type(tl.bfloat16))
        # Exact existing GemmIdentityBlockSwizzle<3> traversal.
        rows = tl.cdiv(M_SIZE, tm)
        cols = tl.cdiv(N_SIZE, tn)
        if M_SIZE > N_SIZE:
            group = tileid // (3 * cols)
            local = tileid % (3 * cols)
            height = tl.minimum(3, rows - 3 * group)
            mi = 3 * group + local % height
            ni = local // height
            ni = tl.where(group % 2 != 0, cols - ni - 1, ni)
        else:
            group = tileid // (3 * rows)
            local = tileid % (3 * rows)
            width = tl.minimum(3, cols - 3 * group)
            mi = local // width
            ni = 3 * group + local % width
            mi = tl.where(group % 2 != 0, rows - mi - 1, mi)
        row0 = mi.to(tl.int64) * tm
        col0 = ni.to(tl.int64) * tn
        row_end = tl.minimum(M_SIZE, row0 + tm)
        col_end = tl.minimum(N_SIZE, col0 + tn)
        aa = tla.alloc((BANKS * BM * BK,), tl.float8e4nv, space="l1")
        bb = tla.alloc((BANKS * PN * BK,), tl.float8e4nv, space="l1")
        ss_a = tla.alloc((BANKS * BM * (BK // 32),), tl.uint8, space="l1")
        ss_b = tla.alloc((BANKS * PN * (BK // 32),), tl.uint8, space="l1")
        if MULTI_BUFFER and not MANUAL_PIPELINE and K_SIZE > BK:
            tla.annotate_multi_buffer(aa, 2)
            tla.annotate_multi_buffer(bb, 2)
            tla.annotate_multi_buffer(ss_a, 2)
            tla.annotate_multi_buffer(ss_b, 2)
        acc = tla.alloc((PN // 16, BM // 16, 16, 16), tl.float32, space="l0c")
        if MANUAL_PIPELINE:
            for bank in tl.static_range(2):
                set_flag(PIPE.M, PIPE.MTE1, bank)
                set_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
        if tileid < tilecnt:
            for row in range(row0, row_end, BM):
                live_m = tl.minimum(BM, row_end - row)
                for col in range(col0, col_end, PN):
                    live_n = tl.minimum(PN, col_end - col)
                    # Separate initialization from the accumulating loop.
                    for phase in tl.static_range(2):
                        for pair in range(0 if phase == 0 else 1,
                                          1 if phase == 0 else tl.cdiv(K_SIZE, BANKS * BK)):
                            for stage in tl.static_range(2 if PREFETCH else 1):
                                for bank in tl.static_range(BANKS):
                                    ki = (pair * BANKS + bank) * BK
                                    if ki < K_SIZE:
                                        a = tla.reshape(tla.subview(aa, (bank * BM * BK,), (BM * BK,)),
                                                        (BK // 32, BM // 16, 16, 32))
                                        b = tla.reshape(tla.subview(bb, (bank * PN * BK,), (PN * BK,)),
                                                        (BK // 32, PN // 16, 16, 32))
                                        sa = tla.reshape(tla.subview(ss_a, (bank * BM * (BK // 32),), (BM * (BK // 32),)),
                                                         (BM // 16, BK // 64, 16, 2))
                                        sb = tla.reshape(tla.subview(ss_b, (bank * PN * (BK // 32),), (PN * (BK // 32),)),
                                                         (PN // 16, BK // 64, 16, 2))
                                        if not PREFETCH or stage == 0:
                                            if MANUAL_PIPELINE:
                                                wait_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
                                            live_k = tl.minimum(BK, K_SIZE - ki)
                                            tla.load_gm_to_l1(tla.view(a_ptr + row * K_SIZE + ki,
                                                                (live_m, live_k), strides=(K_SIZE, 1)), a)
                                            tla.load_gm_to_l1(tla.view(b_ptr + col * K_SIZE + ki,
                                                                (live_n, live_k), strides=(K_SIZE, 1)), b)
                                            tla.load_gm_to_l1_mx_scale(tla.view(sa_ptr + row * SS + ki // 32,
                                                                          (live_m, live_k // 32), strides=(SS, 1)), sa)
                                            tla.load_gm_to_l1_mx_scale(tla.view(sb_ptr + col * SS + ki // 32,
                                                                          (live_n, live_k // 32), strides=(SS, 1)), sb)
                                            if MANUAL_PIPELINE:
                                                set_flag(PIPE.MTE2, PIPE.MTE1, bank + 2)
                                        if not PREFETCH or stage == 1:
                                            if MANUAL_PIPELINE:
                                                wait_flag(PIPE.MTE2, PIPE.MTE1, bank + 2)
                                            if K_SIZE % BK and ki + BK > K_SIZE:
                                                tla.cube.mmad_mx(a, b, sa, sb, acc, transpose_b=True,
                                                                real_k=K_SIZE % BK, clear_accum=phase == 0 and bank == 0,
                                                                l0_double_buffer=MANUAL_PIPELINE)
                                            else:
                                                tla.cube.mmad_mx(a, b, sa, sb, acc, transpose_b=True,
                                                                clear_accum=phase == 0 and bank == 0,
                                                                l0_double_buffer=MANUAL_PIPELINE)
                                            if MANUAL_PIPELINE:
                                                set_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
                    if MANUAL_PIPELINE:
                        set_flag(PIPE.M, PIPE.F, 2)
                        wait_flag(PIPE.M, PIPE.F, 2)
                    tla.store_l0c_to_gm(acc, tla.view(c_ptr + row * N_SIZE + col,
                                                    (live_m, live_n), strides=(N_SIZE, 1)),
                                       tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                                              pre_quant=tla.FixpipePreQuantMode.F322BF16))
                    if MANUAL_PIPELINE:
                        set_flag(PIPE.F, PIPE.M, 2)
                        wait_flag(PIPE.F, PIPE.M, 2)
        if MANUAL_PIPELINE:
            for bank in tl.static_range(2):
                wait_flag(PIPE.M, PIPE.MTE1, bank)
                wait_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
