# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Expert-local M/N workers: W4A8 gate/up -> UB-local SwiGLU/MX32.

Uses the native 80-byte GroupedMatmulFusedArgs ABI. Projection matrices stay
in UB; public gate/up and SwiGLU diagnostics are written only when requested.
All device stages are TLA. The logical worker count follows AscendC.
Row blocking and UB buffering depend on the activation shape.
"""
import triton.language as tl
import triton.language.extra.tla as tla
from triton.language.extra.tla.sync import MODE, PIPE, block_set_flag, block_wait_flag, set_flag, wait_flag


@tla.jit
def grouped_matmul_gateup_swiglu_ub_w4a8_compute(ios, args, tileid, tilecnt,
                                            N: tla.constexpr, K: tla.constexpr, BM: tla.constexpr, BN: tla.constexpr, BK: tla.constexpr,
                                            UB_SCALES: tla.constexpr):
    geometry = args.to(tl.pointer_type(tl.uint64))
    m = tla.load_scalar(tla.view(geometry, (1,)), bypass_dcache=False).to(tl.int64)
    n: tla.constexpr = N
    k: tla.constexpr = K
    dump = tla.load_scalar(tla.view(geometry + 7, (1,)), bypass_dcache=False) != 0
    stages = tla.load_scalar(tla.view(args.to(tl.pointer_type(tl.int32)) + 17, (1,)), bypass_dcache=False)
    # The M64 path publishes each result before reusing its single UB slot.
    if BM == 64:
        stages = 1
    ptr = ios.to(tl.pointer_type(tl.uint64))
    x = tla.load_scalar(tla.view(ptr, (1,)), bypass_dcache=False).to(tl.pointer_type(tl.float8e4nv))
    w = tla.load_scalar(tla.view(ptr + 1, (1,)), bypass_dcache=False).to(tl.pointer_type(tl.uint8))
    active = tla.load_scalar(tla.view(ptr + 5, (1,)), bypass_dcache=False).to(tl.pointer_type(tl.int32))
    ends = tla.load_scalar(tla.view(ptr + 2, (1,)), bypass_dcache=False).to(tl.pointer_type(tl.int64))
    xs = tla.load_scalar(tla.view(ptr + 3, (1,)), bypass_dcache=False).to(tl.pointer_type(tl.uint8))
    ws_addr = tla.load_scalar(tla.view(ptr + 4, (1,)), bypass_dcache=False)
    ws = ws_addr.to(tl.pointer_type(tl.uint8))
    gate_up = tla.load_scalar(tla.view(ptr + 7, (1,)), bypass_dcache=False).to(tl.pointer_type(tl.bfloat16))
    y = tla.load_scalar(tla.view(ptr + 8, (1,)), bypass_dcache=False).to(tl.pointer_type(tl.float8e4nv))
    scales_gm = tla.load_scalar(tla.view(ptr + 9, (1,)), bypass_dcache=False).to(tl.pointer_type(tl.uint8))
    origin_gm = tla.load_scalar(tla.view(ptr + 10, (1,)), bypass_dcache=False).to(tl.pointer_type(tl.bfloat16))
    # Ports 5/6/11 preserve active-expert and expert-ready graph dependencies.
    # Numeric ready values are not consumed, matching the model contract.
    half_n: tla.constexpr = N // 2
    active_count = tla.load_scalar(tla.view(active, (1,)), bypass_dcache=False)
    # One native N job spans both projections when gate and up are adjacent.
    # The combined panel reuses X and its scales; Fixpipe splits the two halves.
    paired: tla.constexpr = N == 2 * BN
    WIDTH: tla.constexpr = N if paired else BN
    PROJECTIONS: tla.constexpr = 1 if paired else 2
    packed = tla.alloc((2 * BK * WIDTH // 4,), tl.uint8, space="ub")
    decoded = tla.alloc((2 * BK * WIDTH // 2,), tl.float8e4nv, space="ub")
    # Full-register epilogue loads stay within each BN-aligned result.
    # Split M64 across both Vector sub-blocks. Each holds just its half
    # of the epilogue, leaving room for two decoded K192 buffers.
    SPLIT: tla.constexpr = BM == 64
    EP_M: tla.constexpr = BM // 2 if SPLIT else BM
    RESULT_SLOTS: tla.constexpr = 1 if BM == 64 else 2
    results = tla.alloc((2 * RESULT_SLOTS * EP_M * BN,), tl.bfloat16, space="ub")
    origin_tiles = tla.alloc((EP_M * BN,), tl.bfloat16, space="ub")
    quant_tiles = tla.alloc((EP_M * BN,), tl.float8e4nv, space="ub")
    # MTE3 may read an aligned 32-byte UB line for short scale stores.
    SCALE_STRIDE: tla.constexpr = BN // 32 if paired else 32
    scale_tiles = tla.alloc((EP_M * SCALE_STRIDE,), tl.uint8, space="ub")
    BATCH: tla.constexpr = 2 if paired and K % (2 * BK) == 0 else 1
    DEPTH: tla.constexpr = BATCH * BK
    RESIDENT: tla.constexpr = BM == 16 and K == 6144 and paired and BK == 192
    A_K: tla.constexpr = K if RESIDENT else 2 * DEPTH
    acts = tla.alloc((A_K * BM,), tl.float8e4nv, space="l1")
    BANK_K: tla.constexpr = 2 * DEPTH
    weights = tla.alloc((BANK_K * WIDTH,), tl.float8e4nv, space="l1")
    scales_a = tla.alloc(((A_K // 32) * BM,), tl.uint8, space="l1")
    scales_b = tla.alloc(((BANK_K // 32) * WIDTH,), tl.uint8, space="l1")
    acc_pair = tla.alloc((PROJECTIONS * BM * WIDTH,), tl.float32, space="l0c")
    if UB_SCALES:
        # GLM short jobs only. Each AIV caches 256 rows of paired E8M0
        # bytes and publishes one compact K384 scale panel with its weights.
        SCALE_PAIRS: tla.constexpr = K // 64
        PANEL_BYTES: tla.constexpr = BN * (DEPTH // 32)
        raw_scales = tla.alloc((BN * SCALE_PAIRS,), tl.uint16, space="ub")
        stage_scales = tla.alloc((PANEL_BYTES,), tl.uint8, space="ub")
    with tla.scope.cube():
        if RESIDENT:
            set_flag(PIPE.MTE1, PIPE.MTE2, 5)
        for bank in tl.static_range(2):
            set_flag(PIPE.F, PIPE.M, 2 + bank)
            set_flag(PIPE.M, PIPE.MTE1, bank)
            set_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
            block_set_flag(MODE.BLOCK, PIPE.MTE1, bank + 4)
    with tla.scope.vector():
        if UB_SCALES:
            set_flag(PIPE.MTE3, PIPE.V, 6)
            set_flag(PIPE.V, PIPE.MTE2, 6)
        for bank in tl.static_range(2):
            set_flag(PIPE.V, PIPE.MTE2, bank + 2)
            set_flag(PIPE.MTE3, PIPE.V, bank + 2)
    columns = (half_n + BN - 1) // BN
    panels: tla.constexpr = K // DEPTH
    first = tileid.to(tl.int64)
    workers = tilecnt.to(tl.int64)
    # Match native Tasks<GateUp>: active-expert order, then M/N tiles.
    # Each non-empty expert contributes at most one partial row panel.
    # Bound the walk without first rereading the full expert list.
    jobs = min(m, active_count.to(tl.int64) + m // BM) * columns
    count = max((jobs + workers - 1 - first) // workers, 0)
    ordinal = m * 0
    first_task = m * 0
    # With at most one M block and a single column panel, each listed
    # expert fits on its own worker. A dense list can include empty slots.
    direct = (m <= BM and columns == 1 and active_count <= workers) if BM == 16 else False
    if direct:
        ordinal = first
        first_task = first
        count = min(max(active_count - first, 0), 1)
    # Sparse multi-token routes can have more active experts than workers.
    # Walk every workers-th entry. Extra panels of a large expert stay on
    # its worker, even if the list includes zero-length entries.
    striped = ((m == 64 or m == 72) and active_count >= workers and workers == 32) if K == 6144 and BM == 16 and half_n == BN and BN == 256 else False
    if striped:
        ordinal = first
        count = (active_count.to(tl.int64) + workers - 1 - first) // workers + (m - 1) // BM
    if BM == 16:
        if count < 2:
            stages = 1
    pending_row = m * 0
    pending_rows = m * 0
    pending_col = 0
    for q in tla.range(count + stages - 1):
        job = first + q * workers
        slot = q % stages
        row = m * 0
        rows = m * 0
        col = 0
        cols = 0
        expert = m * 0
        if q < count:
            # Keep the expert prefix cursor across this lane's jobs.
            found = False
            while ordinal < active_count and not found:
                expert = tla.load_scalar(tla.view(active + ordinal + 1, (1,)), bypass_dcache=False).to(tl.int64)
                begin = m * 0
                if expert > 0:
                    begin = tla.load_scalar(tla.view(ends + expert - 1, (1,)), bypass_dcache=False)
                end = tla.load_scalar(tla.view(ends + expert, (1,)), bypass_dcache=False)
                expert_tasks = ((end - begin + BM - 1) // BM) * columns
                local = job - first_task
                if striped:
                    local = q - first_task
                if local < expert_tasks:
                    found = True
                    row = begin + (local // columns) * BM
                    rows = min(BM, end - row)
                    col = (local % columns).to(tl.int32) * BN
                    cols = min(BN, half_n - col)
                else:
                    if direct:
                        ordinal = active_count.to(tl.int64)
                    else:
                        if striped:
                            ordinal += workers
                        else:
                            ordinal += 1
                        first_task += expert_tasks
            if not found:
                count = q
            with tla.scope.cube():
                if found and q >= stages:
                    block_wait_flag(MODE.BLOCK, PIPE.F, 14 + slot)
        for projection in tl.static_range(PROJECTIONS):
            wa = w + expert * (K * N // 2) + (col + projection * half_n) * 16
            xb = x + row * k
            xa = xs + row * (k // 32)
            wb = ws + (expert * n + col + projection * half_n) * (k // 32)
            bank = projection
            acc = tla.reshape(tla.subview(acc_pair, offsets=(bank * BM * WIDTH,),
                                         sizes=(BM * WIDTH,)), (WIDTH // 16, BM // 16, 16, 16))
            with tla.scope.cube():
                if q < count:
                    wait_flag(PIPE.F, PIPE.M, 2 + bank)
                    if RESIDENT:
                        wait_flag(PIPE.MTE1, PIPE.MTE2, 5)
                        a_all = tla.reshape(acts, (K // 32, 1, 16, 32))
                        sa_all = tla.reshape(scales_a, (1, K // 64, 16, 2))
                        tla.load_gm_to_l1(tla.view(xb, (rows, K), strides=(K, 1)), a_all)
                        tla.load_gm_to_l1_mx_scale(tla.view(xa, (rows, K // 32), strides=(K // 32, 1)), sa_all)
            # One extra iteration publishes Fixpipe and drains the final
            # pending output. At depth two, consume after two prefetched
            # panels of the next gate projection, as native Prefetch does.
            limit = 1
            if q < count:
                limit = panels + 1
            for panel in tla.range(limit):
                if q < count and panel < panels:
                    stage = ((q * PROJECTIONS + projection) * panels + panel) % 2
                    extent = WIDTH if paired else cols
                    with tla.scope.vector():
                        half = tla.sub_block_id()
                        if UB_SCALES and panel == 0:
                            wait_flag(PIPE.V, PIPE.MTE2, 6)
                            sb_src = ws_addr.to(tl.pointer_type(tl.uint16)) + (expert * N + half * BN) * SCALE_PAIRS
                            tla.load_gm_to_ub(tla.view(sb_src, (BN * SCALE_PAIRS,)), raw_scales)
                            set_flag(PIPE.MTE2, PIPE.V, 6)
                        unpack_rows = BK // 64
                        if BATCH == 1 or panel == 0:
                            for lane in tl.static_range(BATCH):
                                buf = lane if BATCH == 2 else stage
                                # Keep both packed loads from each AIV adjacent. Use the
                                # same lane order for the refill and the expanded L1 copy.
                                if UB_SCALES:
                                    src = wa + (panel * 4 + half * 2 + lane) * (BK * WIDTH // 4)
                                else:
                                    src = wa + ((panel * BATCH + lane) * (BK // 32) + half * unpack_rows) * n * 16
                                flat = tla.subview(packed, offsets=(buf * BK * WIDTH // 4,), sizes=(BK * WIDTH // 4,))
                                wait_flag(PIPE.V, PIPE.MTE2, buf + 2)
                                if paired:
                                    if RESIDENT:
                                        tla.load_gm_to_ub(tla.view(src, (BK * WIDTH // 4,)), flat,
                                                          tla.LoadGM2UBParams(l2_cache_ctrl=tla.LoadL2CachePolicy.NORMAL_LV))
                                    else:
                                        tla.load_gm_to_ub(tla.view(src, (BK * WIDTH // 4,)), flat)
                                else:
                                    packed_tile = tla.reshape(flat, (BK // 64, WIDTH * 16))
                                    tla.load_gm_to_ub(tla.view(src, (unpack_rows, extent * 16), strides=(n * 16, 1)),
                                                      tla.subview(packed_tile, offsets=(0, 0), sizes=(unpack_rows, extent * 16)))
                                set_flag(PIPE.MTE2, PIPE.V, buf + 2)
                        block_wait_flag(MODE.BLOCK, PIPE.MTE3, stage + 4)
                        if UB_SCALES:
                            if panel == 0:
                                wait_flag(PIPE.MTE2, PIPE.V, 6)
                            wait_flag(PIPE.MTE3, PIPE.V, 6)
                            with tla.scope.simd():
                                # L1 order is [N/16, 6, 16, 2]. Each i32 lane packs
                                # the two u16 gather indices of adjacent N rows.
                                ids = tla.simd.vci(0)
                                row_part = tla.simd.vmuls(tla.simd.vand(ids, tla.simd.vdup(7, "i32")), 2 * SCALE_PAIRS)
                                for j in tl.static_range(PANEL_BYTES // 256):
                                    group_id = tla.simd.vadds(tla.simd.vshrs(ids, 3), j * 8)
                                    # floor(group_id / 6) for group_id in [0, 95].
                                    block_id = tla.simd.vshrs(tla.simd.vmuls(group_id, 43), 8)
                                    offset = tla.simd.vmuls(block_id, 16 * SCALE_PAIRS - DEPTH // 64)
                                    idx = tla.simd.vadd(row_part, tla.simd.vadd(group_id, offset))
                                    pair = tla.simd.vadds(tla.simd.vmuls(idx, 0x10001), SCALE_PAIRS << 16)
                                    values = tla.simd.vgather(raw_scales[panel * (DEPTH // 64)],
                                                              tla.simd.vbitcast(pair, "u16"))
                                    tla.simd.vsts(stage_scales[j * 256], tla.simd.vbitcast(values, "u8"), dist="NORM_B8")
                            if panel + 1 == panels:
                                set_flag(PIPE.V, PIPE.MTE2, 6)
                            set_flag(PIPE.V, PIPE.MTE3, 6)
                            wait_flag(PIPE.V, PIPE.MTE3, 6)
                            scale_dst = tla.subview(scales_b, offsets=((stage * 2 + half) * PANEL_BYTES,),
                                                    sizes=(PANEL_BYTES,))
                            tla.copy_ub_to_l1(stage_scales, scale_dst)
                            set_flag(PIPE.MTE3, PIPE.V, 6)
                        for lane in tl.static_range(BATCH):
                            buf = lane if BATCH == 2 else stage
                            flat = tla.subview(packed, offsets=(buf * BK * WIDTH // 4,), sizes=(BK * WIDTH // 4,))
                            dec = buf
                            expanded = tla.subview(decoded, offsets=(dec * BK * WIDTH // 2,), sizes=(BK * WIDTH // 2,))
                            wait_flag(PIPE.MTE2, PIPE.V, buf + 2)
                            wait_flag(PIPE.MTE3, PIPE.V, dec + 2)
                            with tla.scope.simd():
                                # US_B8 duplicates a packed byte. The shifts place its two FP4
                                # nibbles into E4M3 bytes at 1/64 scale, including signed zero.
                                shifts = tla.simd.vbitcast(tla.simd.vdup(4, "u16"), "i8")
                                for group in tla.range(unpack_rows * WIDTH // 32):
                                    for lane4 in tl.static_range(4):
                                        chunk = group * 4 + lane4
                                        raw = tla.simd.vbitcast(tla.simd.vlds(flat[chunk * 128], dist="US_B8"), "i8")
                                        shifted = tla.simd.vshrs(tla.simd.vshl(raw, shifts), 2)
                                        lanes = tla.simd.vbitcast(shifted, "u8")
                                        bits = tla.simd.vand(lanes, tla.simd.vdup(0x9c, "u8"))
                                        fp8 = tla.simd.vbitcast(bits, "fp8e4nv")
                                        tla.simd.vsts(expanded[chunk * 256], fp8, dist="NORM_B8")
                            set_flag(PIPE.V, PIPE.MTE2, buf + 2)
                            # Refill the packed bank as its expanded bytes move to L1.
                            if BATCH == 2 and panel + 1 < panels:
                                if UB_SCALES:
                                    src = wa + ((panel + 1) * 4 + half * 2 + lane) * (BK * WIDTH // 4)
                                else:
                                    src = wa + ((panel + 1) * BATCH + lane) * (BK * WIDTH // 2) + half * (BK * WIDTH // 4)
                                wait_flag(PIPE.V, PIPE.MTE2, buf + 2)
                                if RESIDENT:
                                    tla.load_gm_to_ub(tla.view(src, (BK * WIDTH // 4,)), flat,
                                                      tla.LoadGM2UBParams(l2_cache_ctrl=tla.LoadL2CachePolicy.NORMAL_LV))
                                else:
                                    tla.load_gm_to_ub(tla.view(src, (BK * WIDTH // 4,)), flat)
                                set_flag(PIPE.MTE2, PIPE.V, buf + 2)
                            set_flag(PIPE.V, PIPE.MTE3, buf + 2)
                            wait_flag(PIPE.V, PIPE.MTE3, buf + 2)
                            if UB_SCALES:
                                dst_idx = (stage * 4 + half * 2 + lane) * (BK * WIDTH // 2)
                            else:
                                dst_idx = (stage * BATCH + lane) * BK * WIDTH + half * unpack_rows * WIDTH * 32
                            dst = tla.subview(weights, offsets=(dst_idx,),
                                              sizes=(unpack_rows * WIDTH * 32,))
                            tla.copy_ub_to_l1(tla.subview(expanded, offsets=(0,), sizes=(unpack_rows * WIDTH * 32,)), dst)
                            set_flag(PIPE.MTE3, PIPE.V, dec + 2)
                        block_set_flag(MODE.BLOCK, PIPE.MTE3, stage)
                    with tla.scope.cube():
                        buf = stage
                        if not RESIDENT:
                            wait_flag(PIPE.MTE1, PIPE.MTE2, buf + 2)
                        a_index = panel if RESIDENT else buf
                        a_bank = tla.subview(acts, offsets=(a_index * DEPTH * BM,), sizes=(DEPTH * BM,))
                        b_bank = tla.subview(weights, offsets=(buf * DEPTH * WIDTH,), sizes=(DEPTH * WIDTH,))
                        a = tla.reshape(a_bank, (DEPTH // 32, BM // 16, 16, 32))
                        b = tla.reshape(b_bank, (DEPTH // 32, WIDTH // 16, 16, 32))
                        sa_bank = tla.subview(scales_a, offsets=(a_index * (DEPTH // 32) * BM,), sizes=((DEPTH // 32) * BM,))
                        sb_bank = tla.subview(scales_b, offsets=(buf * (DEPTH // 32) * WIDTH,), sizes=((DEPTH // 32) * WIDTH,))
                        sa = tla.reshape(sa_bank, (BM // 16, DEPTH // 64, 16, 2))
                        sb = tla.reshape(sb_bank, (WIDTH // 16, DEPTH // 64, 16, 2))
                        sb_gm = tla.view(wb + panel * (DEPTH // 32), (extent, DEPTH // 32), strides=(k // 32, 1))
                        if not RESIDENT:
                            sa_gm = tla.view(xa + panel * (DEPTH // 32), (rows, DEPTH // 32), strides=(k // 32, 1))
                            tla.load_gm_to_l1(tla.view(xb + panel * DEPTH, (rows, DEPTH), strides=(k, 1)), a)
                            tla.load_gm_to_l1_mx_scale(sa_gm, sa)
                        if UB_SCALES:
                            # The cross-core weight event also covers the scale copy.
                            # Only the resident activation needs a Cube DMA fence.
                            if panel == 0:
                                set_flag(PIPE.MTE2, PIPE.MTE1, 5)
                        elif RESIDENT:
                            # Keep MX scales one panel ahead of Cube. Reuse each
                            # scale bank only after its previous MTE1 read.
                            if panel == 0:
                                wait_flag(PIPE.MTE1, PIPE.MTE2, buf + 2)
                                tla.load_gm_to_l1_mx_scale(sb_gm, sb)
                                set_flag(PIPE.MTE2, PIPE.MTE1, buf + 2)
                            if panel + 1 < panels:
                                other = 1 - buf
                                ns = tla.subview(scales_b, offsets=(other * (DEPTH // 32) * WIDTH,),
                                                 sizes=((DEPTH // 32) * WIDTH,))
                                next_sb = tla.reshape(ns, (WIDTH // 16, DEPTH // 64, 16, 2))
                                next_src = tla.view(wb + (panel + 1) * (DEPTH // 32), (WIDTH, DEPTH // 32),
                                                    strides=(k // 32, 1))
                                wait_flag(PIPE.MTE1, PIPE.MTE2, other + 2)
                                tla.load_gm_to_l1_mx_scale(next_src, next_sb)
                                set_flag(PIPE.MTE2, PIPE.MTE1, other + 2)
                        else:
                            tla.load_gm_to_l1_mx_scale(sb_gm, sb)
                            set_flag(PIPE.MTE2, PIPE.MTE1, buf + 2)
                        block_wait_flag(MODE.BLOCK, PIPE.MTE1, buf)
                        if UB_SCALES:
                            if panel == 0:
                                wait_flag(PIPE.MTE2, PIPE.MTE1, 5)
                        else:
                            wait_flag(PIPE.MTE2, PIPE.MTE1, buf + 2)
                        if panel == 0:
                            tla.cube.mmad_mx(a, b, sa, sb, acc, transpose_b=True, real_m=BM,
                                             clear_accum=True, l0_double_buffer=True)
                        else:
                            tla.cube.mmad_mx(a, b, sa, sb, acc, transpose_b=True, real_m=BM,
                                             l0_double_buffer=True)
                        if not UB_SCALES:
                            set_flag(PIPE.MTE1, PIPE.MTE2, buf + 2)
                        block_set_flag(MODE.BLOCK, PIPE.MTE1, buf + 4)
                if q < count and panel == panels:
                    with tla.scope.cube():
                        if RESIDENT:
                            set_flag(PIPE.MTE1, PIPE.MTE2, 5)
                        set_flag(PIPE.M, PIPE.F, 2)
                        wait_flag(PIPE.M, PIPE.F, 2)
                        for half_id in tl.static_range(WIDTH // BN):
                            section = tla.subview(acc, offsets=(half_id * (BN // 16), 0, 0, 0),
                                                  sizes=(BN // 16, BM // 16, 16, 16))
                            dst = tla.reshape(tla.subview(results, offsets=((slot * 2 + projection + half_id) * EP_M * BN,),
                                                         sizes=(EP_M * BN,)), (EP_M, BN))
                            if SPLIT:
                                tla.copy_l0c_to_ub(section, dst, tla.FixpipeL0C2UBParams(
                                    dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                    dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT, sub_block_idx=None,
                                    pre_quant=tla.FixpipePreQuantMode.QF322BF16_PRE, quant_scale=64.0))
                            else:
                                tla.copy_l0c_to_ub(section, tla.subview(dst, offsets=(0, 0), sizes=(rows, cols)),
                                    tla.FixpipeL0C2UBParams(dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                        pre_quant=tla.FixpipePreQuantMode.QF322BF16_PRE, quant_scale=64.0))
                        set_flag(PIPE.F, PIPE.M, 2 + bank)
                    if projection == PROJECTIONS - 1:
                        with tla.scope.cube():
                            block_set_flag(MODE.BLOCK, PIPE.F, 12 + slot)
                consume = False
                if stages == 2 and projection == 0:
                    consume = (q > 0 and q < count and panel == (1 if panels > 1 and BATCH == 1 else 0)) or (q > 0 and q == count and panel == 0)
                if stages == 1 and projection == PROJECTIONS - 1 and panel == panels:
                    consume = True
                if consume:
                    out_row = row
                    out_rows = rows
                    out_col = col
                    finished_slot = slot
                    if stages == 2:
                        out_row = pending_row
                        out_rows = pending_rows
                        out_col = pending_col
                        finished_slot = (q - 1) % 2
                    with tla.scope.vector():
                        block_wait_flag(MODE.BLOCK, PIPE.V, 12 + finished_slot)
                        sub = tla.sub_block_id()
                        if SPLIT:
                            # Only publish rows belonging to this expert, including
                            # tails that leave the second sub-block empty.
                            out_row = out_row + sub * EP_M
                            out_rows = min(max(out_rows - sub * EP_M, 0), EP_M)
                        elif sub != 0:
                            out_rows = out_rows * 0
                        if out_rows > 0:
                            ep_cols = min(BN, half_n - out_col)
                            # Contiguous full rows share one activation pass and one
                            # MX32 pass. A tail uses the same BN stride and only
                            # the valid columns are copied out.
                            gate = tla.subview(results, offsets=(finished_slot * 2 * EP_M * BN,), sizes=(EP_M * BN,))
                            up = tla.subview(results, offsets=((finished_slot * 2 + 1) * EP_M * BN,), sizes=(EP_M * BN,))
                            origin = origin_tiles
                            quant = quant_tiles
                            scales = scale_tiles
                            valid_cols = ep_cols
                            ep_cols = out_rows * BN
                            # Independent UB activation pass: 64 BF16 pairs per register.
                            # Inline UB passes avoid a nested-function buffer ABI.
                            with tla.scope.simd():
                                for offset in tla.range(0, ep_cols, 64):
                                    gate_register = tla.simd.vlds(gate[offset], dist="UNPK_B16")
                                    up_register = tla.simd.vlds(up[offset], dist="UNPK_B16")
                                    gate_f32 = tla.simd.vcvt(gate_register, tl.float32)
                                    up_f32 = tla.simd.vcvt(up_register, tl.float32)
                                    exponential = tla.simd.vexp(tla.simd.vmuls(gate_f32, -1.0))
                                    denominator = tla.simd.vadds(exponential, 1.0)
                                    silu = tla.simd.vdiv(gate_f32, denominator)
                                    value = tla.simd.vmul(silu, up_f32)
                                    # Native Add(+0) canonicalizes exact FP32 zeros.
                                    # An explicit select survives add-zero folding.
                                    is_zero = tla.simd.vcmps(value, 0.0, op=tla.simd.CMP.EQ)
                                    canonical = tla.simd.vsel(is_zero, tla.simd.vdup(0.0, tl.float32), value)
                                    rounded = tla.simd.vcvt(canonical, tl.bfloat16)
                                    tla.simd.vsts(origin[offset], rounded, dist="PK_B32")
                                tla.simd.membar("VST_VLD")
                            # Independent MX32 pass: two scale groups share each 64-value load.
                            # Unsigned magnitude-bit reduction keeps NaN/Inf groups explicit.
                            with tla.scope.simd():
                                first_group = tla.simd.pset(32, "VL32")
                                second_group = tla.simd.vcmps(tla.simd.vci(0), 32, op=tla.simd.CMP.GE)
                                exponent_floor = tla.simd.vdup(8, tl.uint32)
                                invalid_scale = tla.simd.vdup(255, tl.uint32)
                                for offset in tla.range(0, ep_cols, 64):
                                    source = tla.simd.vlds(origin[offset], dist="UNPK_B16")
                                    values = tla.simd.vcvt(source, tl.float32)
                                    magnitude_bits = tla.simd.vand(tla.simd.vbitcast(values, "u32"),
                                                                   tla.simd.vdup(0x7fffffff, tl.uint32))
                                    peak0 = tla.simd.vdupv(tla.simd.vcmax(magnitude_bits, mask=first_group))
                                    peak1 = tla.simd.vdupv(tla.simd.vcmax(magnitude_bits, mask=second_group))
                                    exponent0 = tla.simd.vshrs(peak0, 23)
                                    exponent1 = tla.simd.vshrs(peak1, 23)
                                    scale0 = tla.simd.vsub(tla.simd.vmax(exponent0, exponent_floor), exponent_floor)
                                    scale1 = tla.simd.vsub(tla.simd.vmax(exponent1, exponent_floor), exponent_floor)
                                    scale0 = tla.simd.vsel(tla.simd.vcmps(exponent0, 255, op=tla.simd.CMP.EQ), invalid_scale, scale0)
                                    scale1 = tla.simd.vsel(tla.simd.vcmps(exponent1, 255, op=tla.simd.CMP.EQ), invalid_scale, scale1)
                                    tla.simd.vsts(scales[(offset // BN) * SCALE_STRIDE + (offset % BN) // 32], tla.simd.vpack(tla.simd.vpack(scale0)), dist="ONEPT_B8")
                                    tla.simd.vsts(scales[(offset // BN) * SCALE_STRIDE + (offset % BN) // 32 + 1], tla.simd.vpack(tla.simd.vpack(scale1)), dist="ONEPT_B8")
                                    exponent = tla.simd.vsel(first_group, exponent0, exponent1)
                                    shared = tla.simd.vsel(first_group, scale0, scale1)
                                    reciprocal_bits = tla.simd.vshls(tla.simd.vsub(tla.simd.vdup(254, tl.uint32), shared), 23)
                                    reciprocal_bits = tla.simd.vsel(tla.simd.vcmps(exponent, 0, op=tla.simd.CMP.EQ),
                                                                    tla.simd.vdup(0, tl.uint32), reciprocal_bits)
                                    nonfinite = tla.simd.vcmps(exponent, 255, op=tla.simd.CMP.EQ)
                                    reciprocal_bits = tla.simd.vsel(nonfinite, tla.simd.vdup(0x7fc00000, tl.uint32), reciprocal_bits)
                                    scaled = tla.simd.vmul(values, tla.simd.vbitcast(reciprocal_bits, "f32"))
                                    scaled_bf16 = tla.simd.vcvt(scaled, tl.bfloat16)
                                    rounded_scaled = tla.simd.vcvt(scaled_bf16, tl.float32)
                                    # E4M3 overflow must clamp to finite 448, not become a NaN.
                                    bounded = tla.simd.vmins(tla.simd.vmaxs(rounded_scaled, -448.0), 448.0)
                                    converted = tla.simd.vcvt(bounded, tl.float8e4nv, round=tla.simd.ROUND.R)
                                    # Define one canonical NaN byte per element of an invalid group.
                                    words = tla.simd.vsel(nonfinite, tla.simd.vdup(0x7f, tl.uint32),
                                                           tla.simd.vbitcast(converted, "u32"))
                                    tla.simd.vsts(quant[offset], tla.simd.vbitcast(words, "fp8e4nv"), dist="PK4_B32")
                            ep_cols = valid_cols
                            # Store the whole M tile as strided row blocks,
                            # like native Store(), rather than issuing one DMA per row.
                            set_flag(PIPE.V, PIPE.MTE3, 4)
                            wait_flag(PIPE.V, PIPE.MTE3, 4)
                            qtile = tla.reshape(quant_tiles, (EP_M, BN))
                            otile = tla.reshape(origin_tiles, (EP_M, BN))
                            tla.store_ub_to_gm(tla.subview(qtile, offsets=(0, 0), sizes=(out_rows, ep_cols)),
                                              tla.view(y + out_row * half_n + out_col, (out_rows, ep_cols), strides=(half_n, 1)))
                            if half_n == BN:
                                tla.store_ub_to_gm(tla.subview(scale_tiles, offsets=(0,), sizes=(out_rows * (BN // 32),)),
                                                  tla.view(scales_gm + out_row * (BN // 32), (out_rows * (BN // 32),)))
                            else:
                                for i in tla.range(out_rows):
                                    tla.store_ub_to_gm(tla.subview(scale_tiles, offsets=(i * 32,), sizes=(ep_cols // 32,)),
                                                      tla.view(scales_gm + (out_row + i) * (half_n // 32) + out_col // 32,
                                                               (ep_cols // 32,)))
                            if dump:
                                gate_tile = tla.reshape(tla.subview(results, offsets=(finished_slot * 2 * EP_M * BN,),
                                                                    sizes=(EP_M * BN,)), (EP_M, BN))
                                up_tile = tla.reshape(tla.subview(results, offsets=((finished_slot * 2 + 1) * EP_M * BN,),
                                                                  sizes=(EP_M * BN,)), (EP_M, BN))
                                tla.store_ub_to_gm(tla.subview(gate_tile, offsets=(0, 0), sizes=(out_rows, ep_cols)),
                                                  tla.view(gate_up + out_row * n + out_col, (out_rows, ep_cols), strides=(n, 1)))
                                tla.store_ub_to_gm(tla.subview(up_tile, offsets=(0, 0), sizes=(out_rows, ep_cols)),
                                                  tla.view(gate_up + out_row * n + half_n + out_col, (out_rows, ep_cols), strides=(n, 1)))
                                tla.store_ub_to_gm(tla.subview(otile, offsets=(0, 0), sizes=(out_rows, ep_cols)),
                                                  tla.view(origin_gm + out_row * half_n + out_col,
                                                           (out_rows, ep_cols), strides=(half_n, 1)))
                            # The final MTE3 block event below drains the last store.
                            # Earlier jobs need a barrier before reusing the UB workspace.
                            if not RESIDENT or q + 1 < count:
                                tla.sync.barrier(PIPE.ALL)
                        block_set_flag(MODE.BLOCK, PIPE.MTE3, 14 + finished_slot)
        if q < count:
            pending_row = row
            pending_rows = rows
            pending_col = col
    with tla.scope.cube():
        if RESIDENT:
            wait_flag(PIPE.MTE1, PIPE.MTE2, 5)
        for seq in tla.range(max(count - stages, 0), count):
            block_wait_flag(MODE.BLOCK, PIPE.F, 14 + seq % stages)
        for bank in tl.static_range(2):
            wait_flag(PIPE.F, PIPE.M, 2 + bank)
            wait_flag(PIPE.M, PIPE.MTE1, bank)
            wait_flag(PIPE.MTE1, PIPE.MTE2, bank + 2)
    with tla.scope.vector():
        if UB_SCALES:
            wait_flag(PIPE.MTE3, PIPE.V, 6)
            wait_flag(PIPE.V, PIPE.MTE2, 6)
        for bank in tl.static_range(2):
            wait_flag(PIPE.V, PIPE.MTE2, bank + 2)
            wait_flag(PIPE.MTE3, PIPE.V, bank + 2)
            block_wait_flag(MODE.BLOCK, PIPE.MTE3, bank + 4)
