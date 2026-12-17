# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""MX W4A8 routed down projection and ordered, UB-local finalize on Ascend 950."""
import triton.language as tl
import triton.language.extra.tla as tla
from triton.language.extra.tla.sync import MODE, PIPE, block_set_flag, block_wait_flag, set_flag, wait_flag


@tla.jit
def grouped_matmul_finalize_ub_w4a8_compute(ios, args, tileid, tilecnt):
    geometry = args.to(tl.pointer_type(tl.uint64))
    m = tla.load_scalar(tla.view(geometry, (1,)))
    n = tla.load_scalar(tla.view(geometry + 1, (1,))).to(tl.int32)
    k = tla.load_scalar(tla.view(geometry + 2, (1,))).to(tl.int32)
    topk = tla.load_scalar(tla.view(geometry + 5, (1,))).to(tl.int32)
    has_skip = tla.load_scalar(tla.view(geometry + 6, (1,))) != 0
    dump = tla.load_scalar(tla.view(geometry + 7, (1,))) != 0
    stages = tla.load_scalar(tla.view(args.to(tl.pointer_type(tl.int32)) + 17, (1,)))
    tokens = (m // topk.to(tl.uint64)).to(tl.int32)
    ptr = ios.to(tl.pointer_type(tl.uint64))
    x = tla.load_scalar(tla.view(ptr + 0, (1,))).to(tl.pointer_type(tl.float8e4nv))
    w = tla.load_scalar(tla.view(ptr + 1, (1,))).to(tl.pointer_type(tl.uint8))
    xs = tla.load_scalar(tla.view(ptr + 3, (1,))).to(tl.pointer_type(tl.uint8))
    ws = tla.load_scalar(tla.view(ptr + 4, (1,))).to(tl.pointer_type(tl.uint8))
    row_map = tla.load_scalar(tla.view(ptr + 7, (1,))).to(tl.pointer_type(tl.int32))
    ids = tla.load_scalar(tla.view(ptr + 8, (1,))).to(tl.pointer_type(tl.int32))
    routing = tla.load_scalar(tla.view(ptr + 9, (1,))).to(tl.pointer_type(tl.float32))
    skip = tla.load_scalar(tla.view(ptr + 10, (1,))).to(tl.pointer_type(tl.bfloat16))
    down = tla.load_scalar(tla.view(ptr + 11, (1,))).to(tl.pointer_type(tl.bfloat16))
    y = tla.load_scalar(tla.view(ptr + 12, (1,))).to(tl.pointer_type(tl.bfloat16))
    scale = tla.load_scalar(tla.view(args.to(tl.pointer_type(tl.float32)) + 16, (1,)))
    tile_n = tla.load_scalar(tla.view(args.to(tl.pointer_type(tl.uint32)) + 18, (1,)))
    for variant in tl.static_range(3):
        if tile_n == (128 << variant):
            BN: tla.constexpr = 128 << variant
            BK: tla.constexpr = 128 if BN == 512 else 256
            packed = tla.alloc((2 * BK * BN // 4,), tl.uint8, space="ub")
            decoded = tla.alloc((2 * BK * BN // 2,), tl.float8e4nv, space="ub")
            results = tla.alloc((2 * 16 * BN,), tl.bfloat16, space="ub")
            factors = tla.alloc((16,), tl.float32, space="ub")
            residual = tla.alloc((BN,), tl.bfloat16, space="ub")
            output = tla.alloc((BN,), tl.bfloat16, space="ub")
            acts = tla.alloc((2 * BK * 16,), tl.float8e4nv, space="l1")
            weights = tla.alloc((2 * BK * BN,), tl.float8e4nv, space="l1")
            scales_a = tla.alloc((2 * (BK // 32) * 16,), tl.uint8, space="l1")
            scales_b = tla.alloc((2 * (BK // 32) * BN,), tl.uint8, space="l1")
            acc_pair = tla.alloc((2 * 16 * BN,), tl.float32, space="l0c")
            # Each bank has separate MTE2/MTE1/MMAD and unpack/copy lifetimes.
            # Cross-core flags 0/1 publish decoded weights and 4/5 release L1.
            with tla.scope.cube():
                for bank in tl.static_range(2):
                    set_flag(PIPE.F, PIPE.M, 2 + bank)
                    set_flag(PIPE.M, PIPE.MTE1, bank)
                    set_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
                    block_set_flag(MODE.BLOCK, PIPE.MTE1, bank + 4)
            with tla.scope.vector():
                for bank in tl.static_range(2):
                    set_flag(PIPE.V, PIPE.MTE2, bank + 2)
                    set_flag(PIPE.MTE3, PIPE.V, bank + 2)

            columns = (n + BN - 1) // BN
            jobs = tokens * columns
            panels = (k + BK - 1) // BK
            first = tileid.to(tl.int32)
            workers = tilecnt.to(tl.int32)

            count = (jobs + workers - 1 - first) // workers
            # Each job owns one (token, n tile). Flags 12/13 publish all its
            # projections and 14/15 release its UB slot after optional GM stores.
            # At depth two, start the next job before reducing the previous one.
            for q in tla.range(count * topk + (stages - 1)):
                seq = q // topk
                rank = q % topk
                job = first + seq * workers
                slot = seq % stages
                if q < count * topk:
                    token = job // columns
                    col = job % columns * BN
                    row = tla.load_scalar(tla.view(row_map + rank * tokens + token, (1,))).to(tl.int64)
                    expert = tla.load_scalar(tla.view(ids + token * topk + rank, (1,))).to(tl.int64)
                    wa = w + expert * (k.to(tl.int64) * n // 2) + col * 16
                    xb = x + row * k
                    xa = xs + row * (k // 32)
                    wb = ws + (expert * n + col) * (k // 32)
                    bank = q % 2
                    cols = min(BN, n - col)
                    # Keep bank offsets fixed while reducing the work on the last N tile.
                    for size_class in tl.static_range(3 if BN > 128 else 2):
                        if ((size_class == 0 and cols <= 16) or
                            (size_class == 1 and cols > 16 and cols <= 128) or
                            (size_class == 2 and cols > 128)):
                            WIDTH: tla.constexpr = 16 if size_class == 0 else (128 if size_class == 1 else BN)
                            acc_bank = tla.subview(acc_pair, offsets=(bank * 16 * BN,), sizes=(16 * WIDTH,))
                            acc = tla.reshape(acc_bank, (WIDTH // 16, 1, 16, 16))
                            with tla.scope.cube():
                                if seq >= stages and rank == 0:
                                    block_wait_flag(MODE.BLOCK, PIPE.F, 14 + slot)
                                wait_flag(PIPE.F, PIPE.M, 2 + bank)
                            for panel in tla.range(panels):
                                stage = (q * panels + panel) % 2
                                depth = min(k - panel * BK, BK)
                                with tla.scope.vector():
                                    # Both AIVs decode consecutive K32 rows. Balance the last K panel too.
                                    half = tla.sub_block_id()
                                    rows = depth // 64
                                    src = wa + (panel * (BK // 32) + half * rows) * n * 16
                                    packed_tile = tla.reshape(tla.subview(packed, offsets=(stage * BK * BN // 4,),
                                                                         sizes=(BK * WIDTH // 4,)), (BK // 64, WIDTH * 16))
                                    expanded = tla.subview(decoded, offsets=(stage * BK * BN // 2,), sizes=(BK * WIDTH // 2,))
                                    wait_flag(PIPE.V, PIPE.MTE2, stage + 2)
                                    tla.load_gm_to_ub(tla.view(src, (rows, cols * 16), strides=(n * 16, 1)),
                                                      tla.subview(packed_tile, offsets=(0, 0), sizes=(rows, cols * 16)))
                                    set_flag(PIPE.MTE2, PIPE.V, stage + 2)
                                    wait_flag(PIPE.MTE2, PIPE.V, stage + 2)
                                    wait_flag(PIPE.MTE3, PIPE.V, stage + 2)
                                    flat = tla.reshape(packed_tile, (BK * WIDTH // 4,))
                                    with tla.scope.simd():
                                        # US_B8 duplicates a packed byte. The shifts place its two FP4
                                        # nibbles into E4M3 bytes at 1/64 scale, including signed zero.
                                        pattern = tla.simd.vbitcast(tla.simd.vdup(1, "u16"), "u8")
                                        even = tla.simd.vcmp(pattern, tla.simd.vdup(0, "u8"), op=tla.simd.CMP.NE)
                                        for chunk in tla.range(rows * WIDTH // 8):
                                            raw = tla.simd.vbitcast(tla.simd.vlds(flat[chunk * 128], dist="US_B8"), "i8")
                                            high = tla.simd.vshrs(raw, 2)
                                            low = tla.simd.vshrs(tla.simd.vshls(raw, 4), 2)
                                            lanes = tla.simd.vbitcast(tla.simd.vsel(even, low, high), "u8")
                                            bits = tla.simd.vand(lanes, tla.simd.vdup(0x9c, "u8"))
                                            fp8 = tla.simd.vbitcast(bits, "fp8e4nv")
                                            tla.simd.vsts(expanded[chunk * 256], fp8, dist="NORM_B8")
                                    set_flag(PIPE.V, PIPE.MTE2, stage + 2)
                                    set_flag(PIPE.V, PIPE.MTE3, stage + 2)
                                    wait_flag(PIPE.V, PIPE.MTE3, stage + 2)
                                    block_wait_flag(MODE.BLOCK, PIPE.MTE3, stage + 4)
                                    dst = tla.subview(weights, offsets=(stage * BK * BN + half * rows * WIDTH * 32,),
                                                      sizes=(rows * WIDTH * 32,))
                                    tla.copy_ub_to_l1(tla.subview(expanded, offsets=(0,), sizes=(rows * WIDTH * 32,)), dst)
                                    set_flag(PIPE.MTE3, PIPE.V, stage + 2)
                                    block_set_flag(MODE.BLOCK, PIPE.MTE3, stage)
                                with tla.scope.cube():
                                    wait_flag(PIPE.MTE1, PIPE.MTE2, stage + 2)
                                    a_bank = tla.subview(acts, offsets=(stage * BK * 16,), sizes=(BK * 16,))
                                    b_bank = tla.subview(weights, offsets=(stage * BK * BN,), sizes=(BK * WIDTH,))
                                    a = tla.reshape(a_bank, (BK // 32, 1, 16, 32))
                                    b = tla.reshape(b_bank, (BK // 32, WIDTH // 16, 16, 32))
                                    sa_bank = tla.subview(scales_a, offsets=(stage * (BK // 32) * 16,), sizes=((BK // 32) * 16,))
                                    sb_bank = tla.subview(scales_b, offsets=(stage * (BK // 32) * BN,), sizes=((BK // 32) * WIDTH,))
                                    sa = tla.reshape(sa_bank, (1, BK // 64, 16, 2))
                                    sb = tla.reshape(sb_bank, (WIDTH // 16, BK // 64, 16, 2))
                                    sa_gm = tla.view(xa + panel * (BK // 32), (1, depth // 32), strides=(k // 32, 1))
                                    sb_gm = tla.view(wb + panel * (BK // 32), (cols, depth // 32), strides=(k // 32, 1))
                                    tla.load_gm_to_l1(tla.view(xb + panel * BK, (1, depth), strides=(k, 1)), a)
                                    tla.load_gm_to_l1_mx_scale(sa_gm, sa)
                                    tla.load_gm_to_l1_mx_scale(sb_gm, sb)
                                    block_wait_flag(MODE.BLOCK, PIPE.MTE1, stage)
                                    set_flag(PIPE.MTE2, PIPE.MTE1, stage + 2)
                                    wait_flag(PIPE.MTE2, PIPE.MTE1, stage + 2)
                                    # MMAD requires a static K extent. Only the last K64-aligned panel can be short.
                                    for blocks in tl.static_range(1, BK // 64 + 1):
                                        if depth == blocks * 64:
                                            if panel == 0:
                                                tla.cube.mmad_mx(a, b, sa, sb, acc, transpose_b=True, real_m=16,
                                                                 real_k=blocks * 64, clear_accum=True, l0_double_buffer=True)
                                            else:
                                                tla.cube.mmad_mx(a, b, sa, sb, acc, transpose_b=True, real_m=16,
                                                                 real_k=blocks * 64, l0_double_buffer=True)
                                    set_flag(PIPE.MTE1, PIPE.MTE2, stage + 2)
                                    block_set_flag(MODE.BLOCK, PIPE.MTE1, stage + 4)
                            with tla.scope.cube():
                                set_flag(PIPE.M, PIPE.F, 2)
                                wait_flag(PIPE.M, PIPE.F, 2)
                                result = tla.subview(results, offsets=((slot * 16 + rank) * BN,), sizes=(WIDTH,))
                                dst = tla.reshape(result, (1, WIDTH))
                                tla.copy_l0c_to_ub(acc, dst, tla.FixpipeL0C2UBParams(dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                                    pre_quant=tla.FixpipePreQuantMode.QF322BF16_PRE, quant_scale=64.0))
                                set_flag(PIPE.F, PIPE.M, 2 + bank)
                                if rank == topk - 1:
                                    block_set_flag(MODE.BLOCK, PIPE.F, 12 + slot)
                with tla.scope.vector():
                    if (stages == 1 and rank == topk - 1) or (stages == 2 and seq > 0 and rank == 0):
                        finished_job = job - (stages - 1) * workers
                        finished_slot = (seq - (stages - 1)) % stages
                        token = finished_job // columns
                        col = (finished_job % columns) * BN
                        cols = min(BN, n - col)
                        block_wait_flag(MODE.BLOCK, PIPE.V, 12 + finished_slot)
                        if tla.sub_block_id() == 0:
                            projections = tla.subview(results, offsets=(finished_slot * 16 * BN,), sizes=(16 * BN,))
                            row_offset = token.to(tl.int64) * n + col
                            tla.load_gm_to_ub(tla.view(routing + token * topk, (topk,)),
                                              tla.subview(factors, offsets=(0,), sizes=(topk,)))
                            if has_skip:
                                tla.load_gm_to_ub(tla.view(skip + row_offset, (cols,)),
                                                  tla.subview(residual, offsets=(0,), sizes=(cols,)))
                            set_flag(PIPE.MTE2, PIPE.V, 4)
                            wait_flag(PIPE.MTE2, PIPE.V, 4)
                            with tla.scope.simd():
                                for part in tla.range((cols + 63) // 64):
                                    start = part * 64
                                    value = tla.simd.vcvt(tla.simd.vlds(projections[start], dist="UNPK_B16"), tl.float32)
                                    total = tla.simd.vmul(value, tla.simd.vlds(factors[0], dist="BRC_B32"))
                                    for route in tla.range(1, topk):
                                        proj = tla.simd.vlds(projections[route * BN + start], dist="UNPK_B16")
                                        factor = tla.simd.vlds(factors[route], dist="BRC_B32")
                                        total = tla.simd.vadd(total, tla.simd.vmul(tla.simd.vcvt(proj, tl.float32), factor))
                                    rounded = tla.simd.vcvt(total, tl.bfloat16, round=tla.simd.ROUND.R, sat=False)
                                    scaled = tla.simd.vmuls(tla.simd.vcvt(rounded, tl.float32), scale)
                                    final = tla.simd.vcvt(scaled, tl.bfloat16, round=tla.simd.ROUND.R, sat=False)
                                    if has_skip:
                                        residual_f = tla.simd.vcvt(tla.simd.vlds(residual[start], dist="UNPK_B16"), tl.float32)
                                        with_skip = tla.simd.vadd(tla.simd.vcvt(final, tl.float32), residual_f)
                                        with_skip_bf16 = tla.simd.vcvt(with_skip, tl.bfloat16, round=tla.simd.ROUND.R, sat=False)
                                        tla.simd.vsts(output[start], with_skip_bf16, dist="PK_B32")
                                    else:
                                        tla.simd.vsts(output[start], final, dist="PK_B32")
                            set_flag(PIPE.V, PIPE.MTE3, 4)
                            wait_flag(PIPE.V, PIPE.MTE3, 4)
                            tla.store_ub_to_gm(tla.subview(output, offsets=(0,), sizes=(cols,)),
                                               tla.view(y + row_offset, (cols,)))
                            if dump:
                                for route in tla.range(topk):
                                    row = tla.load_scalar(tla.view(row_map + route * tokens + token, (1,))).to(tl.int64)
                                    tla.store_ub_to_gm(tla.subview(projections, offsets=(route * BN,), sizes=(cols,)),
                                                       tla.view(down + row * n + col, (cols,)))
                            tla.sync.barrier(PIPE.ALL)
                        block_set_flag(MODE.BLOCK, PIPE.MTE3, 14 + finished_slot)
            with tla.scope.cube():
                for seq in tla.range(max(count - stages, 0), count):
                    block_wait_flag(MODE.BLOCK, PIPE.F, 14 + seq % stages)
                for bank in tl.static_range(2):
                    wait_flag(PIPE.F, PIPE.M, 2 + bank)
                    wait_flag(PIPE.M, PIPE.MTE1, bank)
                    wait_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
            with tla.scope.vector():
                for bank in tl.static_range(2):
                    wait_flag(PIPE.V, PIPE.MTE2, bank + 2)
                    wait_flag(PIPE.MTE3, PIPE.V, bank + 2)
                    block_wait_flag(MODE.BLOCK, PIPE.MTE3, bank + 4)
