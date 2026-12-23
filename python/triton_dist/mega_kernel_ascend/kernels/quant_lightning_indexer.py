# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Quant Lightning Indexer compute for the Blade megakernel."""

import triton.language as tl
import triton.language.extra.tla as tla
from triton.language.core import builtin
from triton.language.extra.tla.sync import MODE, PIPE, block_set_flag, block_wait_flag


@builtin
def _qli_accumulate(acc, values, weight, _semantic=None):
    """Accumulate one head without materializing a tensor between vector ops."""
    if values.dtype == tla.int32:
        values = tla.simd.vcvt(values, tla.float32, _semantic=_semantic)
        values = tla.simd.vmuls(values, 1.0 / 1024.0, _semantic=_semantic)
        values = tla.simd.vcvt(values, tla.float16, sat=False, _semantic=_semantic)
        values = tla.simd.vcvt(values, tla.float32, _semantic=_semantic)
        values = tla.simd.vmaxs(values, 0.0, _semantic=_semantic)
    return tla.simd.vmula(acc, values, weight, _semantic=_semantic)


@builtin
def _qli_bf16_keys(lo, hi, _semantic=None):
    """Combine the even BF16 lanes of both halves before encoding signed keys."""
    simd = tla.simd
    low = simd.vcvt(lo, tla.bfloat16, round=simd.ROUND.A, sat=False, _semantic=_semantic)
    high = simd.vcvt(hi, tla.bfloat16, round=simd.ROUND.A, sat=False, _semantic=_semantic)
    # BF16 conversion writes the even halfwords of each register.
    bits, _ = simd.vdintlv(simd.vbitcast(low, "uint16", _semantic=_semantic),
                           simd.vbitcast(high, "uint16", _semantic=_semantic), _semantic=_semantic)
    magnitude = simd.vand(bits, simd.vdup(0x7fff, tla.uint16, _semantic=_semantic), _semantic=_semantic)
    zero = simd.vdup(0, tla.uint16, _semantic=_semantic)
    # Both signed zeros map to 0x8000. Only strictly negative values invert.
    negative = simd.vcmps(bits, 0x8000, op=simd.CMP.UGT, _semantic=_semantic)
    positive_key = simd.vor(bits, simd.vdup(0x8000, tla.uint16, _semantic=_semantic), _semantic=_semantic)
    negative_key = simd.vxor(bits, simd.vdup(0xffff, tla.uint16, _semantic=_semantic), _semantic=_semantic)
    key = simd.vsel(negative, negative_key, positive_key, _semantic=_semantic)
    nan = simd.vcmps(magnitude, 0x7f80, op=simd.CMP.UGT, _semantic=_semantic)
    return simd.vsel(nan, zero, key, _semantic=_semantic), low, high, nan


@builtin
def _qli_histogram256(src, bins, _semantic=None):
    """Emit the A5 histogram library operation directly on two TLA UB views."""
    builder = _semantic.builder
    parse = builder._ascend_builder.parse_attr
    attrs = {
        "hivm.pipe": parse("#hivm.pipe<PIPE_V>"),
        "hivm.tcore_type": parse("#hivm.tcore_type<VECTOR>"),
        "hivm.vf_mode": parse("#hivm.vf_mode<SIMT>"),
    }
    # Use the unified builder to preserve the enclosing loop's insertion point.
    builder.create_custom_op("__builtin_histogram", attrs, [src.handle, builder.get_int64(256)],
                             [bins.handle], [{}, {}, {}])


@builtin
def _qli_append(dst, offset, packed, _semantic=None, _generator=None):
    """Append a packed SIMD register at an unaligned element offset."""
    from triton._C.libtriton.ascend import ir

    # TLA vsts does not expose AVE's unaligned attribute. Identify only this
    # SIMD block's store, and reject ambiguous lowering before code generation.
    block = _generator.builder.get_insertion_block().id()
    builder = ir.tla_builder(dst.handle.get_context(), _semantic.builder.options.arch)
    stores = []

    def visit(op):
        if op.get_name() == "ave.hir.masked_store" and op.get_block().id() == block:
            stores.append(op)

    tla.simd.vsts(dst, [offset], packed, dist="NORM_B16" if dst.dtype == tla.int16 else "NORM_B32", _semantic=_semantic)
    _generator.module.walk(visit)
    if len(stores) != 1:
        raise ValueError("QLI append requires exactly one SIMD store in this block")
    builder.set_op_attr(stores[0], "ave.unaligned_ub_access", builder.parse_attr("#ave.unaligned_ub_access"))


@tla.jit
def quant_lightning_indexer_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_S2: tla.constexpr,
    BLOCK_D: tla.constexpr,
    BLOCK_G: tla.constexpr,
    BLOCK_TOPK: tla.constexpr,
    BLOCK_TOPK_KEEP: tla.constexpr,
    LOCAL_CAP: tla.constexpr,
    FP16_SCALE: tla.constexpr,
    K_TILES: tla.constexpr,
    IS_INT8: tla.constexpr,
    IS_PA: tla.constexpr,
    BLOCK_SIZE: tla.constexpr,
    SCALE_TILES: tla.constexpr,
    ENCODED_STRIDE: tla.constexpr,
    QUERY_ROWS: tla.constexpr,
    HEADS: tla.constexpr,
    INDICES_ONLY: tla.constexpr = False,
):
    """Compute one or more complete ``(batch, query)`` TopK rows per tile.

    Cube computes Q @ K.T; Vector applies the native rounding and weights.
    FP8 scoring produces 16-bit keys in UB or GM. Only callers requesting
    scores and the INT8 merge path need a full FP32 score workspace.
    Long rows select candidates with byte histograms and publish greater-than-
    cutoff indices before ties, retaining source candidate order in each merge.
    Rows with fewer visible keys than K write sequential indices and pad with -1.
    """
    QK_DTYPE: tla.constexpr = tla.int8 if IS_INT8 else tl.float8e4nv
    WEIGHT_DTYPE: tla.constexpr = tla.float16 if FP16_SCALE else tla.bfloat16
    SCALE_DTYPE: tla.constexpr = tla.float16 if FP16_SCALE else tla.float32
    arg_ptr = args.to(tl.pointer_type(tla.int32))
    S1 = tla.load_scalar(tla.view(arg_ptr + 1, (1,)), bypass_dcache=False)
    S2 = tla.load_scalar(tla.view(arg_ptr + 4, (1,)), bypass_dcache=False)
    SPARSE_COUNT = tla.load_scalar(tla.view(arg_ptr + 5, (1,)), bypass_dcache=False)
    SPARSE_MODE = tla.load_scalar(tla.view(arg_ptr + 6, (1,)), bypass_dcache=False)
    MAX_BLOCKS = tla.load_scalar(tla.view(arg_ptr + 9, (1,)), bypass_dcache=False)
    TILE_ROWS = tla.load_scalar(tla.view(arg_ptr + 10, (1,)), bypass_dcache=False)

    base = ios.to(tl.pointer_type(tla.int64))
    actual_q_ptr = tla.load_scalar(tla.view(base + 5, (1,)), bypass_dcache=False).to(
        tl.pointer_type(tla.int32))
    actual_k_ptr = tla.load_scalar(tla.view(base + 6, (1,)), bypass_dcache=False).to(
        tl.pointer_type(tla.int32))
    output_ptr = tla.load_scalar(tla.view(base + 8, (1,)), bypass_dcache=False).to(
        tl.pointer_type(tla.int32))
    workspace_ptr = tla.load_scalar(tla.view(base + 9, (1,)), bypass_dcache=False).to(
        tl.pointer_type(tla.float32))

    ACC_DTYPE: tla.constexpr = tla.int32 if IS_INT8 else tla.float32
    HALF_ROWS: tla.constexpr = QUERY_ROWS // 2
    HALF: tla.constexpr = HALF_ROWS * BLOCK_G
    M: tla.constexpr = 2 * HALF
    PITCH: tla.constexpr = max(64, BLOCK_S2)
    # Bound page lookups per wave while preserving full page-local DMA runs.
    SCALE_WAVE: tla.constexpr = min(16, 4 * SCALE_TILES)
    KEEP: tla.constexpr = BLOCK_TOPK_KEEP
    # KEEP is rounded up to a power of two, with a minimum of 256.
    # Keep the MIX entry points and specialize only selection.
    # Above that minimum K is strictly greater than KEEP/2. LOCAL_CAP
    # bounds every replay length, including the last partially filled page.
    SHORT_ONLY: tla.constexpr = INDICES_ONLY and KEEP > 256 and LOCAL_CAP > 0 and LOCAL_CAP <= KEEP // 2
    CHUNK: tla.constexpr = 6144 if IS_INT8 else 16384
    EXTENT: tla.constexpr = LOCAL_CAP if LOCAL_CAP else min(CHUNK, BLOCK_TOPK) + KEEP
    WIDTH: tla.constexpr = 64 if IS_INT8 else 128
    if not IS_INT8:
        tla.static_assert(EXTENT <= 32767)
    CODE: tla.constexpr = tla.uint32 if IS_INT8 else tla.uint16
    POS: tla.constexpr = tla.int32 if IS_INT8 else tla.int16
    OVERLAP: tla.constexpr = (K_TILES == 2 and HALF_ROWS == 1 and LOCAL_CAP > 0 and
                              3 * K_TILES * M * PITCH * 4 <= 256 * 1024)
    PANELS: tla.constexpr = 2 if OVERLAP else 1
    matrix = tla.alloc((PANELS * PITCH // 64, 2 * HALF, 64), ACC_DTYPE, space="ub")
    ROW_STRIDE: tla.constexpr = EXTENT
    local = tla.alloc((HALF_ROWS * ROW_STRIDE if LOCAL_CAP else ROW_STRIDE,), CODE, space="ub")
    lanes16 = tla.alloc((128,), tla.int16, space="ub")
    digits = tla.alloc((EXTENT,), CODE, space="ub")
    encoded_ptr = tla.load_scalar(tla.view(base + 11, (1,)), bypass_dcache=False).to(tl.pointer_type(tla.uint16))
    tiles_per_batch = tla.cdiv(S1, TILE_ROWS)
    batch = tileid // tiles_per_batch
    first = ((tileid % tiles_per_batch) * TILE_ROWS).to(tla.int32)
    actual_q = tla.minimum(tla.load_scalar(tla.view(actual_q_ptr + batch, (1,)), bypass_dcache=False), S1)
    actual_k = tla.load_scalar(tla.view(actual_k_ptr + batch, (1,)), bypass_dcache=False)
    tile_end = tla.minimum(first + TILE_ROWS, actual_q)
    for group_start in tla.range(first, tile_end, QUERY_ROWS):
        valid_rows = tla.minimum(tile_end - group_start, QUERY_ROWS)
        # Split once for Q loading, scoring and output. The odd tail belongs to AIV0.
        split = tla.cdiv(valid_rows, 2)
        row_base = batch.to(tla.int64) * S1 + group_start
        base_k = actual_k - actual_q + group_start + 1
        last_visible = tla.maximum(0, tla.minimum(S2, tla.select(SPARSE_MODE == 3, base_k + valid_rows - 1, actual_k)))
        chunks = tla.cdiv(last_visible, BLOCK_S2)
        if not INDICES_ONLY or last_visible >= SPARSE_COUNT:
            # Short indices-only rows need only lengths and the output.
            query_ptr = tla.load_scalar(tla.view(base, (1,)), bypass_dcache=False).to(
                tl.pointer_type(QK_DTYPE))
            key_ptr = tla.load_scalar(tla.view(base + 1, (1,)), bypass_dcache=False).to(
                tl.pointer_type(QK_DTYPE))
            weight_ptr = tla.load_scalar(tla.view(base + 2, (1,)), bypass_dcache=False).to(
                tl.pointer_type(WEIGHT_DTYPE))
            query_scale_ptr = tla.load_scalar(tla.view(base + 3, (1,)), bypass_dcache=False).to(
                tl.pointer_type(SCALE_DTYPE))
            key_scale_ptr = tla.load_scalar(tla.view(base + 4, (1,)), bypass_dcache=False).to(
                tl.pointer_type(SCALE_DTYPE))
            block_table_ptr = tla.load_scalar(tla.view(base + 7, (1,)), bypass_dcache=False).to(
                tl.pointer_type(tla.int32))
            with tla.scope.cube():
                a = tla.alloc((BLOCK_D // 32, M // 16, 16, 32), QK_DTYPE, space="l1")
                if (valid_rows == QUERY_ROWS) & (HEADS == BLOCK_G):
                    tla.load_gm_to_l1(tla.view(query_ptr + row_base * HEADS * BLOCK_D, (M, BLOCK_D)), a)
                else:
                    for side in tla.static_range(2):
                        live = tla.minimum(split, valid_rows - side * split)
                        if live > 0:
                            src = tla.view(query_ptr + (row_base + side * split) * HEADS * BLOCK_D, (live * HEADS, BLOCK_D))
                            slab = tla.subview(a, (0, side * (HALF // 16), 0, 0), (BLOCK_D // 32, HALF // 16, 16, 32))
                            tla.load_gm_to_l1(src, slab)
                # Three independent L1 allocations keep a future ND2NZ
                # disjoint from both the current MMAD and the pending one.
                # MMAD consumes i-1 with overlap, i-2 otherwise. Empty prologue /
                # drain ticks never publish QK flags or read page metadata.
                BANK_K: tla.constexpr = BLOCK_D // 32 if OVERLAP else K_TILES * (BLOCK_D // 32)
                BANK_N: tla.constexpr = K_TILES * PITCH // 16 if OVERLAP else PITCH // 16
                bank0 = tla.alloc((BANK_K, BANK_N, 16, 32), QK_DTYPE, space="l1")
                bank1 = tla.alloc((BANK_K, BANK_N, 16, 32), QK_DTYPE, space="l1")
                bank2 = tla.alloc((BANK_K, BANK_N, 16, 32), QK_DTYPE, space="l1")
                # Place each independently paged K slab along N of the same
                # NZ matrix. One MMAD shares Q across all slabs of a window.
                tla.static_assert(K_TILES == 1 or K_TILES == 2)
                tla.static_assert(K_TILES * M * PITCH * 4 <= 256 * 1024)
                out0 = tla.alloc((BANK_N, M // 16, 16, 16), ACC_DTYPE, space="l0c")
                if K_TILES == 2:
                    out1 = tla.alloc((BANK_N, M // 16, 16, 16), ACC_DTYPE, space="l0c")
                if OVERLAP:
                    out2 = tla.alloc((BANK_N, M // 16, 16, 16), ACC_DTYPE, space="l0c")
                windows = tla.cdiv(chunks, K_TILES)
                DELAY: tla.constexpr = 2
                for tick in tla.range(0, windows + DELAY, 3):
                    for phase_c in tla.static_range(3):
                        window = tick + phase_c
                        incoming = bank0 if phase_c == 0 else bank1 if phase_c == 1 else bank2
                        if OVERLAP:
                            ready = bank2 if phase_c == 0 else bank0 if phase_c == 1 else bank1
                        else:
                            ready = bank1 if phase_c == 0 else bank2 if phase_c == 1 else bank0
                        if window < windows:
                            prefetch = window * K_TILES
                            if OVERLAP and IS_PA and BLOCK_SIZE == BLOCK_S2 and prefetch + 1 < chunks:
                                # Consecutive logical pages may be physically unrelated.
                                table = block_table_ptr + batch * MAX_BLOCKS + prefetch
                                p0 = tla.load_scalar(tla.view(table, (1,)), bypass_dcache=False)
                                p1 = tla.load_scalar(tla.view(table + 1, (1,)), bypass_dcache=False)
                                addr = key_ptr + p0.to(tla.int64) * BLOCK_SIZE * BLOCK_D
                                if p1 == p0 + 1:
                                    tla.load_gm_to_l1(tla.view(addr, (2 * BLOCK_SIZE, BLOCK_D)), incoming)
                                else:
                                    for part_k in tla.static_range(2):
                                        pp = p0 if part_k == 0 else p1
                                        slab_k = tla.subview(incoming, (0, part_k * (PITCH // 16), 0, 0),
                                                             (BLOCK_D // 32, PITCH // 16, 16, 32))
                                        tla.load_gm_to_l1(tla.view(key_ptr + pp.to(tla.int64) * BLOCK_SIZE * BLOCK_D,
                                                                  (BLOCK_SIZE, BLOCK_D)), slab_k)
                            else:
                                for part in tla.static_range(K_TILES):
                                    if part == 0 or prefetch + part < chunks:
                                        start_c = (prefetch + part) * BLOCK_S2
                                        if IS_PA:
                                            page_c = tla.load_scalar(tla.view(block_table_ptr + batch * MAX_BLOCKS +
                                                                              start_c // BLOCK_SIZE, (1,)), bypass_dcache=False)
                                            token = page_c.to(tla.int64) * BLOCK_SIZE + start_c % BLOCK_SIZE
                                        else:
                                            token = batch.to(tla.int64) * S2 + start_c
                                        k0 = 0 if OVERLAP else part * (BLOCK_D // 32)
                                        n0 = part * (PITCH // 16) if OVERLAP else 0
                                        pending = tla.subview(incoming, (k0, n0, 0, 0),
                                                              (BLOCK_D // 32, PITCH // 16, 16, 32))
                                        if IS_PA:
                                            tla.load_gm_to_l1(tla.view(key_ptr + token * BLOCK_D, (BLOCK_S2, BLOCK_D)), pending)
                                        else:
                                            live_c = tla.minimum(BLOCK_S2, S2 - start_c)
                                            tla.load_gm_to_l1(tla.view(key_ptr + token * BLOCK_D, (live_c, BLOCK_D)), pending)
                        if OVERLAP:
                            # At tick i compute i-1, then publish i-2. The last tick
                            # drains the pending product without reading a new page.
                            product = out0 if phase_c == 0 else out1 if phase_c == 1 else out2
                            previous = out2 if phase_c == 0 else out0 if phase_c == 1 else out1
                            if (window >= 1) & (window < windows + 1):
                                if (window - 1) * K_TILES + 1 >= chunks:
                                    tail = tla.subview(product, (0, 0, 0, 0), (PITCH // 16, M // 16, 16, 16))
                                    tla.cube.mmad(a, ready, tail, transpose_b=True, clear_accum=True, real_n=PITCH)
                                else:
                                    tla.cube.mmad(a, ready, product, transpose_b=True, clear_accum=True)
                        if (window >= DELAY) & (window < windows + DELAY):
                            step = (window - DELAY) * K_TILES
                            # One hand-off per window. The tail only publishes
                            # initialized planes. Both AIVs return the slot.
                            for part_m in tla.static_range(K_TILES):
                                if OVERLAP:
                                    emit = tla.minimum(chunks - step, K_TILES) == part_m + 1
                                else:
                                    emit = step + part_m < chunks
                                if emit:
                                    WIDTH_N: tla.constexpr = (part_m + 1) * PITCH if OVERLAP else PITCH
                                    if OVERLAP:
                                        acc = tla.subview(previous, (0, 0, 0, 0), (WIDTH_N // 16, M // 16, 16, 16))
                                    else:
                                        current = tla.subview(ready, (part_m * (BLOCK_D // 32), 0, 0, 0),
                                                              (BLOCK_D // 32, PITCH // 16, 16, 32))
                                        acc = out0 if part_m == 0 else out1
                                        tla.cube.mmad(a, current, acc, transpose_b=True, clear_accum=True)
                                    slot = (window - DELAY) % 2 if OVERLAP else (step + part_m) % 2
                                    block_wait_flag(MODE.BLOCK, PIPE.F, 2 + slot)
                                    # A batch of ND planes uses ND_PARA. RegBase widens
                                    # NZ2ND to the UB row stride, so keep it exactly 64.
                                    planes = tla.reshape(acc, (WIDTH_N // 64, 4, M // 16, 16, 16))
                                    dst = tla.subview(matrix, (0, slot * HALF, 0), (WIDTH_N // 64, HALF, 64))
                                    tla.copy_l0c_to_ub(planes, dst, tla.FixpipeL0C2UBParams(
                                        pre_relu=tla.FixpipePreReluMode.NO_RELU if IS_INT8 else
                                        tla.FixpipePreReluMode.NORMAL_RELU,
                                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                        dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT, sub_block_idx=None))
                                    block_set_flag(MODE.BLOCK, PIPE.F, slot)
                for flag in tla.static_range(2):
                    block_wait_flag(MODE.BLOCK, PIPE.F, 2 + flag)
            with tla.scope.vector():
                sub = tla.sub_block_id().to(tla.int32)
                owned = tla.minimum(split, valid_rows - sub * split)
                weights = tla.alloc((HALF_ROWS, 64), tla.float32, space="ub")
                w = tla.alloc((64,), WEIGHT_DTYPE, space="ub")
                qs = tla.alloc((64,), SCALE_DTYPE, space="ub")
                scores = tla.alloc((HALF_ROWS * PITCH,), tla.float32, space="ub")
                tmp = tla.alloc((HALF_ROWS * 128,), tla.uint16, space="ub")
                for flag_v in tla.static_range(2):
                    block_set_flag(MODE.BLOCK, PIPE.V, 2 + flag_v)
                with tla.scope.simd():
                    lower = tla.simd.vpack(tla.simd.vci(0))
                    upper = tla.simd.vpack(tla.simd.vci(64), part=tla.simd.PART.ODD)
                    tla.simd.vsts(lanes16[0], tla.simd.vsel(tla.simd.pset(16, tla.simd.PAT.VL64), lower, upper))
                for rr in tla.range(0, owned):
                    offset = (row_base + sub * split + rr) * HEADS
                    tla.load_gm_to_ub(tla.view(weight_ptr + offset, (HEADS,)), tla.subview(w, (0,), (HEADS,)))
                    tla.load_gm_to_ub(tla.view(query_scale_ptr + offset, (HEADS,)), tla.subview(qs, (0,), (HEADS,)))
                    with tla.scope.simd():
                        raw = tla.simd.vextf(tla.simd.vlds(w[0], dist="UNPK_B16"), tla.float32)
                        if FP16_SCALE:
                            qscale = tla.simd.vextf(tla.simd.vlds(qs[0], dist="UNPK_B16"), tla.float32)
                        else:
                            qscale = tla.simd.vlds(qs[0])
                        factor = tla.simd.vmul(raw, qscale)
                        if IS_INT8:
                            factor = tla.simd.vcvt(tla.simd.vcvt(factor, tla.float16, sat=False), tla.float32)
                        tla.simd.vsts(weights[rr, 0], factor)
                # The idle AIV still waits for and releases every FIX slot.
                for wave in tla.range(0, chunks, SCALE_WAVE):
                    stop = tla.minimum(wave + SCALE_WAVE, chunks)
                    scale_ring = tla.alloc((SCALE_WAVE, PITCH), SCALE_DTYPE, space="ub")
                    tla.annotate_multi_buffer(scale_ring, 2)
                    if owned > 0:
                        flat = tla.reshape(scale_ring, (SCALE_WAVE * PITCH,))
                        if OVERLAP and IS_PA and BLOCK_SIZE == BLOCK_S2 and SCALE_WAVE == 4 and stop == wave + 4:
                            # Only coalesce physical runs. A partial wave never reads
                            # an unused entry, even if the page table has spare slots.
                            pages = block_table_ptr + batch * MAX_BLOCKS + wave
                            pg0 = tla.load_scalar(tla.view(pages, (1,)), bypass_dcache=False)
                            pg1 = tla.load_scalar(tla.view(pages + 1, (1,)), bypass_dcache=False)
                            pg2 = tla.load_scalar(tla.view(pages + 2, (1,)), bypass_dcache=False)
                            pg3 = tla.load_scalar(tla.view(pages + 3, (1,)), bypass_dcache=False)
                            if (pg1 == pg0 + 1) & (pg2 == pg0 + 2) & (pg3 == pg0 + 3):
                                tla.load_gm_to_ub(tla.view(key_scale_ptr + pg0.to(tla.int64) * BLOCK_SIZE, (4 * PITCH,)), flat)
                            else:
                                for page_id in tla.static_range(4):
                                    phys = pg0 if page_id == 0 else pg1 if page_id == 1 else pg2 if page_id == 2 else pg3
                                    tla.load_gm_to_ub(tla.view(key_scale_ptr + phys.to(tla.int64) * BLOCK_SIZE, (PITCH,)),
                                                      tla.subview(flat, (page_id * PITCH,), (PITCH,)))
                        else:
                            for load_idx in tla.range(wave, stop, SCALE_TILES):
                                start_s = load_idx * BLOCK_S2
                                if IS_PA:
                                    page = tla.load_scalar(tla.view(block_table_ptr + batch * MAX_BLOCKS +
                                                                   start_s // BLOCK_SIZE, (1,)), bypass_dcache=False)
                                    scale_start = page.to(tla.int64) * BLOCK_SIZE + start_s % BLOCK_SIZE
                                else:
                                    scale_start = batch.to(tla.int64) * S2 + start_s
                                dst_s = (load_idx - wave) * PITCH
                                if IS_PA and SCALE_TILES == 1:
                                    # PA allocates whole physical pages, including the last one.
                                    tla.load_gm_to_ub(tla.view(key_scale_ptr + scale_start, (BLOCK_S2,)),
                                                      tla.subview(flat, (dst_s,), (BLOCK_S2,)))
                                else:
                                    run = tla.minimum(SCALE_TILES, stop - load_idx) * BLOCK_S2
                                    live_scale = tla.minimum(run, S2 - start_s)
                                    tla.load_gm_to_ub(tla.view(key_scale_ptr + scale_start, (live_scale,)),
                                                      tla.subview(flat, (dst_s,), (live_scale,)))
                    FUSE_PAIR: tla.constexpr = OVERLAP and INDICES_ONLY and not FP16_SCALE and HEADS % 2 == 0
                    for chunk in tla.range(wave, stop, 2 if FUSE_PAIR else 1):
                        start = chunk * BLOCK_S2
                        live_s = tla.minimum(BLOCK_S2, S2 - start)
                        scales = tla.reshape(tla.subview(scale_ring, (chunk - wave, 0), (1, PITCH)), (PITCH,))
                        slot_v = (chunk // PANELS) % 2
                        plane = 0 if FUSE_PAIR else (chunk % PANELS) * (PITCH // 64)
                        if FUSE_PAIR or chunk % PANELS == 0:
                            block_wait_flag(MODE.BLOCK, PIPE.V, slot_v)
                        if FUSE_PAIR and chunk + 1 < stop:
                            # Both panels have arrived. Broadcast each pair of factors
                            # once, preserving the even/odd reduction order per panel.
                            if owned > 0:
                                head = slot_v * HALF
                                with tla.scope.simd():
                                    even0 = tla.simd.vdup(0.0, tla.float32)
                                    odd0 = tla.simd.vdup(0.0, tla.float32)
                                    even1 = tla.simd.vdup(0.0, tla.float32)
                                    odd1 = tla.simd.vdup(0.0, tla.float32)
                                    even2 = tla.simd.vdup(0.0, tla.float32)
                                    odd2 = tla.simd.vdup(0.0, tla.float32)
                                    even3 = tla.simd.vdup(0.0, tla.float32)
                                    odd3 = tla.simd.vdup(0.0, tla.float32)
                                    for hp in range(HEADS // 2):
                                        h = hp * 2
                                        w0 = tla.simd.vlds(weights[0, h], dist="BRC_B32")
                                        w1 = tla.simd.vlds(weights[0, h + 1], dist="BRC_B32")
                                        even0 = tla.simd.vmula(even0, tla.simd.vlds(matrix[0, head + h, 0]), w0)
                                        odd0 = tla.simd.vmula(odd0, tla.simd.vlds(matrix[0, head + h + 1, 0]), w1)
                                        even1 = tla.simd.vmula(even1, tla.simd.vlds(matrix[1, head + h, 0]), w0)
                                        odd1 = tla.simd.vmula(odd1, tla.simd.vlds(matrix[1, head + h + 1, 0]), w1)
                                        even2 = tla.simd.vmula(even2, tla.simd.vlds(matrix[2, head + h, 0]), w0)
                                        odd2 = tla.simd.vmula(odd2, tla.simd.vlds(matrix[2, head + h + 1, 0]), w1)
                                        even3 = tla.simd.vmula(even3, tla.simd.vlds(matrix[3, head + h, 0]), w0)
                                        odd3 = tla.simd.vmula(odd3, tla.simd.vlds(matrix[3, head + h + 1, 0]), w1)
                                    for panel in tla.static_range(2):
                                        scale_row = chunk - wave + panel
                                        sl = tla.simd.vlds(scale_ring[scale_row, 0])
                                        sh = tla.simd.vlds(scale_ring[scale_row, 64])
                                        lo = tla.simd.vadd(even0, odd0) if panel == 0 else tla.simd.vadd(even2, odd2)
                                        hi = tla.simd.vadd(even1, odd1) if panel == 0 else tla.simd.vadd(even3, odd3)
                                        codes, _, _, nan = _qli_bf16_keys(tla.simd.vmul(lo, sl), tla.simd.vmul(hi, sh))
                                        pos = start + panel * PITCH
                                        tla.simd.vsts(local[pos], codes)
                                        high8 = tla.simd.vsel(nan, tla.simd.vdup(256, CODE), tla.simd.vshrs(codes, 8))
                                        tla.simd.vsts(digits[pos], high8)
                        else:
                            # The single-row path sums even/odd heads separately.
                            # Two rows share one head loop and both scale registers.
                            for dual in tla.static_range(HALF_ROWS):
                                if owned == dual + 1:
                                    head = slot_v * HALF
                                    with tla.scope.simd():
                                        lo = tla.simd.vdup(0.0, tla.float32)
                                        hi = tla.simd.vdup(0.0, tla.float32)
                                        other = tla.simd.vdup(0.0, tla.float32)
                                        other_hi = tla.simd.vdup(0.0, tla.float32)
                                        if dual:
                                            for h in range(HEADS):
                                                w0 = tla.simd.vlds(weights[0, h], dist="BRC_B32")
                                                w1 = tla.simd.vlds(weights[1, h], dist="BRC_B32")
                                                lo = _qli_accumulate(lo, tla.simd.vlds(matrix[plane, head + h, 0]), w0)
                                                other = _qli_accumulate(other, tla.simd.vlds(matrix[plane, head + HEADS + h, 0]), w1)
                                                if PITCH == 128:
                                                    hi = _qli_accumulate(hi, tla.simd.vlds(matrix[plane + 1, head + h, 0]), w0)
                                                    other_hi = _qli_accumulate(other_hi, tla.simd.vlds(matrix[plane + 1, head + HEADS + h, 0]), w1)
                                        else:
                                            for pair in range(HEADS // 2):
                                                h0 = pair * 2
                                                w0 = tla.simd.vlds(weights[0, h0], dist="BRC_B32")
                                                w1 = tla.simd.vlds(weights[0, h0 + 1], dist="BRC_B32")
                                                lo = _qli_accumulate(lo, tla.simd.vlds(matrix[plane, head + h0, 0]), w0)
                                                other = _qli_accumulate(other, tla.simd.vlds(matrix[plane, head + h0 + 1, 0]), w1)
                                                if PITCH == 128:
                                                    hi = _qli_accumulate(hi, tla.simd.vlds(matrix[plane + 1, head + h0, 0]), w0)
                                                    other_hi = _qli_accumulate(other_hi, tla.simd.vlds(matrix[plane + 1, head + h0 + 1, 0]), w1)
                                            if HEADS % 2:
                                                tail = tla.simd.vlds(weights[0, HEADS - 1], dist="BRC_B32")
                                                lo = _qli_accumulate(lo, tla.simd.vlds(matrix[plane, head + HEADS - 1, 0]), tail)
                                                if PITCH == 128:
                                                    hi = _qli_accumulate(hi, tla.simd.vlds(matrix[plane + 1, head + HEADS - 1, 0]), tail)
                                            lo = tla.simd.vadd(lo, other)
                                            hi = tla.simd.vadd(hi, other_hi)
                                        if FP16_SCALE:
                                            sl = tla.simd.vextf(tla.simd.vlds(scales[0], dist="UNPK_B16"), tla.float32)
                                        else:
                                            sl = tla.simd.vlds(scales[0])
                                        if PITCH == 128:
                                            if FP16_SCALE:
                                                sh = tla.simd.vextf(tla.simd.vlds(scales[64], dist="UNPK_B16"), tla.float32)
                                            else:
                                                sh = tla.simd.vlds(scales[64])
                                        for rr_out in tla.static_range(dual + 1):
                                            low = tla.simd.vmul(lo if rr_out == 0 else other, sl)
                                            high = hi
                                            if PITCH == 128:
                                                high = tla.simd.vmul(hi if rr_out == 0 else other_hi, sh)
                                            if not IS_INT8:
                                                codes, rounded_lo, rounded_hi, nan_mask = _qli_bf16_keys(low, high)
                                                if LOCAL_CAP:
                                                    active = tla.simd.pset(16, tla.simd.PAT.ALL if BLOCK_S2 == 128 else
                                                                           tla.simd.PAT.VL64 if BLOCK_S2 == 64 else
                                                                           tla.simd.PAT.VL32 if BLOCK_S2 == 32 else tla.simd.PAT.VL16)
                                                    tla.simd.vsts(local[rr_out * ROW_STRIDE + start], codes, mask=active)
                                                    if HALF_ROWS == 1:
                                                        high_byte = tla.simd.vshrs(codes, 8)
                                                        first_byte = tla.simd.vsel(nan_mask, tla.simd.vdup(256, CODE), high_byte)
                                                        tla.simd.vsts(digits[start], first_byte, mask=active)
                                                else:
                                                    tla.simd.vsts(tmp[rr_out * 128], codes)
                                                if not INDICES_ONLY:
                                                    low = tla.simd.vcvt(rounded_lo, tla.float32)
                                                    high = tla.simd.vcvt(rounded_hi, tla.float32)
                                            if not INDICES_ONLY or IS_INT8:
                                                tla.simd.vsts(scores[rr_out * PITCH], low)
                                                if PITCH == 128:
                                                    tla.simd.vsts(scores[rr_out * PITCH + 64], high)
                        if FUSE_PAIR or (chunk % PANELS == PANELS - 1) | (chunk + 1 == chunks):
                            block_set_flag(MODE.BLOCK, PIPE.V, 2 + slot_v)
                        if not LOCAL_CAP or not INDICES_ONLY:
                            for r in tla.range(0, owned):
                                off = sub * split + r
                                row = row_base + off
                                visible = tla.maximum(0, tla.minimum(S2, tla.select(SPARSE_MODE == 3, base_k + off, actual_k)))
                                live_out = tla.minimum(live_s, visible - start)
                                if live_out > 0:
                                    if not IS_INT8 and not LOCAL_CAP:
                                        tla.store_ub_to_gm(tla.subview(tmp, (r * 128,), (live_out,)),
                                                           tla.view(encoded_ptr + row * ENCODED_STRIDE + start, (live_out,)))
                                    if not INDICES_ONLY or IS_INT8:
                                        tla.store_ub_to_gm(tla.subview(scores, (r * PITCH,), (live_out,)),
                                                           tla.view(workspace_ptr + row * S2 + start, (live_out,)))
                if not LOCAL_CAP:
                    tla.sync.set_flag(PIPE.MTE3, PIPE.MTE2, 0)
                    tla.sync.wait_flag(PIPE.MTE3, PIPE.MTE2, 0)
        with tla.scope.vector():
            v = tla.sub_block_id().to(tla.int32)
            winners = tla.alloc((KEEP,), tla.int32, space="ub")
            scratch = tla.alloc((KEEP + WIDTH,), POS, space="ub")
            bins = tla.alloc((256,), tla.int32, space="ub")
            choice = tla.alloc((16,), tla.int32, space="ub")
            sizes = tla.alloc((EXTENT // (2 * WIDTH), 8), tla.int32, space="ub")
            for lane_r in tla.range(0, tla.minimum(split, valid_rows - v * split)):
                delta = v * split + lane_r
                idx = row_base + delta
                length = tla.maximum(0, tla.minimum(S2, tla.select(SPARSE_MODE == 3, base_k + delta, actual_k)))
                if not INDICES_ONLY:
                    pad = tla.alloc((256,), tla.float32, space="ub")
                    tla.fill(pad, -float("inf"))
                    for tail_pos in tla.range(length, S2, 256):
                        left = tla.minimum(S2 - tail_pos, 256)
                        tla.store_ub_to_gm(tla.subview(pad, (0,), (left,)),
                                           tla.view(workspace_ptr + idx * S2 + tail_pos, (left,)))
                if SHORT_ONLY or length < SPARSE_COUNT:
                    live_groups = tla.cdiv(length, 64)
                    with tla.scope.simd():
                        padding = tla.simd.vdup(-1, tla.int32)
                        for p in range(live_groups):
                            seq = tla.simd.vci(p * 64)
                            live_p = tla.simd.vcmps(seq, length, op=tla.simd.CMP.LT)
                            tla.simd.vsts(winners[p * 64], tla.simd.vsel(live_p, seq, padding))
                        if SHORT_ONLY:
                            # One UB row can be reused for every query. Only the
                            # prefix up to the capacity can ever contain valid IDs.
                            for pad_group in range(live_groups, LOCAL_CAP // 64):
                                tla.simd.vsts(winners[pad_group * 64], padding)
                            for tail_group in range(LOCAL_CAP // 256, KEEP // 256):
                                for segment in tla.static_range(4):
                                    tla.simd.vsts(winners[tail_group * 256 + segment * 64], padding)
                        else:
                            for pad_group in range(live_groups, KEEP // 64):
                                tla.simd.vsts(winners[pad_group * 64], padding)
                else:
                    if not LOCAL_CAP:
                        # Merge the previous winners before each fresh chunk.
                        # Keep 32-bit global IDs even when local ranks fit in 16 bits.
                        history = tla.alloc((KEEP,), tla.int32, space="ub")
                        next_codes = tla.alloc((KEEP,), CODE, space="ub")
                        with tla.scope.simd():
                            for z0 in range(KEEP // WIDTH):
                                tla.simd.vsts(local[z0 * WIDTH], tla.simd.vdup(0, CODE))
                    STEP: tla.constexpr = LOCAL_CAP if LOCAL_CAP else CHUNK
                    for begin in tla.range(0, length, STEP):
                        if LOCAL_CAP:
                            key_start = lane_r * ROW_STRIDE
                            num_keys = length
                        else:
                            take = tla.minimum(CHUNK, length - begin)
                            if IS_INT8:
                                staging = tla.alloc((256,), tla.float32, space="ub")
                                for j in tla.range(0, take, 256):
                                    live_j = tla.minimum(take - j, 256)
                                    # The conversion below consumes four full FP32 registers.
                                    if live_j < 256:
                                        tla.fill(staging, 0.0)
                                    tla.load_gm_to_ub(tla.view(workspace_ptr + idx * S2 + begin + j, (live_j,)),
                                                      tla.subview(staging, (0,), (live_j,)))
                                    with tla.scope.simd():
                                        for k in range(4):
                                            raw32 = tla.simd.vbitcast(tla.simd.vlds(staging[k * 64]), "uint32")
                                            mag = tla.simd.vand(raw32, tla.simd.vdup(2147483647, tla.uint32))
                                            z = tla.simd.vdup(0, tla.uint32)
                                            bits = tla.simd.vsel(tla.simd.vcmps(mag, 0, op=tla.simd.CMP.EQ), z, raw32)
                                            sign = tla.simd.vcmps(bits, 2147483647, op=tla.simd.CMP.UGT)
                                            flip = tla.simd.vsel(sign, tla.simd.vdup(4294967295, tla.uint32),
                                                                  tla.simd.vdup(2147483648, tla.uint32))
                                            finite = tla.simd.vcmps(mag, 2139095040, op=tla.simd.CMP.ULE)
                                            ordered = tla.simd.vsel(finite, tla.simd.vxor(bits, flip), z)
                                            tla.simd.vsts(local[KEEP + j + k * 64], ordered)
                            else:
                                if take % WIDTH != 0:
                                    tail = KEEP + (take // WIDTH) * WIDTH
                                    with tla.scope.simd():
                                        tla.simd.vsts(local[tail], tla.simd.vdup(0, CODE))
                                tla.load_gm_to_ub(tla.view(encoded_ptr + idx * ENCODED_STRIDE + begin, (take,)),
                                                  tla.subview(local, (KEEP,), (take,)))
                            key_start = length - length
                            num_keys = KEEP + take
                        BITS: tla.constexpr = 32 if IS_INT8 else 16
                        SIGNED: tla.constexpr = tla.int32 if IS_INT8 else tla.int16
                        groups = tla.cdiv(num_keys, WIDTH)
                        pairs = tla.cdiv(groups, 2)
                        with tla.scope.simd():
                            if IS_INT8:
                                lanes = tla.simd.vci(0)
                            else:
                                lanes = tla.simd.vlds(lanes16[0])
                            last_pos = (groups - 1) * WIDTH
                            inside = tla.simd.vcmps(lanes, (num_keys - last_pos).to(SIGNED), op=tla.simd.CMP.LT)
                            end_keys = tla.simd.vlds(local[key_start + last_pos])
                            final_keys = tla.simd.vsel(inside, end_keys, tla.simd.vdup(0, CODE))
                            tla.simd.vsts(local[key_start + last_pos], final_keys)
                            for pad in range(groups, pairs * 2):
                                tla.simd.vsts(local[key_start + pad * WIDTH], tla.simd.vdup(0, CODE))
                            if LOCAL_CAP and HALF_ROWS == 1:
                                # Derive the last histogram group from the same sanitized keys as the collector.
                                live_byte = tla.simd.vcmps(final_keys, 0, op=tla.simd.CMP.NE)
                                end_byte = tla.simd.vsel(live_byte, tla.simd.vshrs(final_keys, 8), tla.simd.vdup(256, CODE))
                                tla.simd.vsts(digits[last_pos], end_byte)
                            tla.simd.membar("VST_VLD")
                        # MSD radix selection. 256 is outside the histogram and
                        # excludes padding, NaNs and keys in other prefixes.
                        prefix = num_keys - num_keys
                        rank = SPARSE_COUNT
                        for digit in tla.static_range(BITS // 8):
                            shift = BITS - 8 * (digit + 1)
                            if not IS_INT8 and digit == 1:
                                # The last rank is one-based within this high byte. Map
                                # nonmatches to bin 0: no positive suffix changes, and
                                # bin 0 can only win when no positive suffix reaches rank.
                                low_bytes = tla.alloc((EXTENT,), tla.uint8, space="ub")
                                # Consume the first decision on the vector pipe. The pair
                                # padding above makes both 128-key loads valid on the tail.
                                with tla.scope.simd():
                                    tla.simd.membar("VST_VLD")
                                    packed_high = tla.simd.vlds(choice[0], dist="BRC_B32")
                                    high16 = tla.simd.vpack(tla.simd.vbitcast(packed_high, "uint32"))
                                    high8 = tla.simd.vdupv(tla.simd.vpack(high16))
                                    zero8 = tla.simd.vdup(0, tla.uint8)
                                    for pair_idx in range(pairs):
                                        off8 = pair_idx * (2 * WIDTH)
                                        left16 = tla.simd.vlds(local[key_start + off8])
                                        right16 = tla.simd.vlds(local[key_start + off8 + WIDTH])
                                        low8, parent8 = tla.simd.vdintlv(tla.simd.vbitcast(left16, "uint8"),
                                                                         tla.simd.vbitcast(right16, "uint8"))
                                        match = tla.simd.vcmp(parent8, high8, op=tla.simd.CMP.EQ)
                                        tla.simd.vsts(low_bytes[off8], tla.simd.vsel(match, low8, zero8))
                                    tla.simd.membar("VST_VLD")
                                _qli_histogram256(tla.subview(low_bytes, (0,), (pairs * (2 * WIDTH),)), bins)
                            else:
                                if digit > 0 or not LOCAL_CAP or HALF_ROWS != 1:
                                    with tla.scope.simd():
                                        invalid = tla.simd.vdup(256, CODE)
                                        byte_mask = tla.simd.vdup(255, CODE)
                                        for group in range(groups):
                                            hist_values = tla.simd.vlds(local[key_start + group * WIDTH])
                                            hist_live = tla.simd.vcmps(hist_values, 0, op=tla.simd.CMP.NE)
                                            if digit > 0:
                                                parent = tla.simd.vshrs(hist_values, shift + 8)
                                                hist_live = tla.simd.vcmps(parent, prefix.to(CODE), hist_live, op=tla.simd.CMP.EQ)
                                            byte = tla.simd.vand(tla.simd.vshrs(hist_values, shift), byte_mask)
                                            tla.simd.vsts(digits[group * WIDTH], tla.simd.vsel(hist_live, byte, invalid))
                                        tla.simd.membar("VST_VLD")
                                _qli_histogram256(tla.subview(digits, (0,), (groups * WIDTH,)), bins)
                            with tla.scope.simd():
                                tla.simd.membar("VST_VLD")
                                b0 = tla.simd.vlds(bins[0])
                                b1 = tla.simd.vlds(bins[64])
                                b2 = tla.simd.vlds(bins[128])
                                b3 = tla.simd.vlds(bins[192])
                                # Select one of four registers, then the lane.
                                # rank stays one-based within the hist_selected prefix.
                                hist_top = tla.simd.vadd(b2, b3)
                                if not IS_INT8 and digit == 1:
                                    high_word = tla.simd.vlds(choice[0], dist="BRC_B32")
                                    target = tla.simd.vshrs(high_word, 8)
                                else:
                                    target = tla.simd.vdup(rank, tla.int32)
                                if digit == 0:
                                    # Later digits inherit a rank already bounded by the selected bin.
                                    hist_bottom = tla.simd.vadd(b0, b1)
                                    total = tla.simd.vdupv(tla.simd.vcadd(tla.simd.vadd(hist_top, hist_bottom)))
                                    target = tla.simd.vmaxs(tla.simd.vmin(target, total), 1)
                                # Three independent suffix totals avoid a second dependent reduction.
                                n3 = tla.simd.vdupv(tla.simd.vcadd(b3))
                                n23 = tla.simd.vdupv(tla.simd.vcadd(hist_top))
                                n123 = tla.simd.vdupv(tla.simd.vcadd(tla.simd.vadd(b1, hist_top)))
                                take3 = tla.simd.vcmp(n3, target, op=tla.simd.CMP.GE)
                                take23 = tla.simd.vcmp(n23, target, op=tla.simd.CMP.GE)
                                take123 = tla.simd.vcmp(n123, target, op=tla.simd.CMP.GE)
                                zero32 = tla.simd.vdup(0, tla.int32)
                                counts = tla.simd.vsel(take23, tla.simd.vsel(take3, b3, b2),
                                                       tla.simd.vsel(take123, b1, b0))
                                before = tla.simd.vsel(take23, tla.simd.vsel(take3, zero32, n3),
                                                       tla.simd.vsel(take123, n23, n123))
                                target = tla.simd.vsub(target, before)
                                high_base = tla.simd.vsel(take3, tla.simd.vdup(192, tla.int32), tla.simd.vdup(128, tla.int32))
                                low_base = tla.simd.vsel(take123, tla.simd.vdup(64, tla.int32), zero32)
                                base_byte = tla.simd.vsel(take23, high_base, low_base)
                                lane_ids = tla.simd.vci(0)
                                # Inclusive suffix counts. Clamp shuffle indices even for discarded lanes.
                                suffix = counts
                                for bit_id in tla.static_range(6):
                                    shuffle_src = tla.simd.vci(1 << bit_id)
                                    inside_reg = tla.simd.vcmps(shuffle_src, 64, op=tla.simd.CMP.LT)
                                    safe_lane = tla.simd.vmins(shuffle_src, 63)
                                    offsets32 = tla.simd.vbitcast(safe_lane, "uint32")
                                    next_sum = tla.simd.vselr(suffix, offsets32, mask=inside_reg)
                                    suffix = tla.simd.vadd(suffix, next_sum)
                                # Enough is a prefix ending at the cutoff. Empty histograms select lane 0.
                                enough = tla.simd.vcmp(suffix, target, op=tla.simd.CMP.GE)
                                lane = tla.simd.vcmax(tla.simd.vsel(enough, lane_ids, zero32))
                                # The low byte is the bin,
                                # the remaining bits hold the next rank (at most 2048).
                                decision = tla.simd.vadd(base_byte, lane)
                                if digit + 1 < BITS // 8:
                                    skipped = tla.simd.vcadd(tla.simd.vsel(enough, zero32, counts))
                                    next_rank = tla.simd.vsub(target, skipped)
                                    decision = tla.simd.vor(decision, tla.simd.vshls(next_rank, 8))
                                if not IS_INT8 and digit == 1:
                                    hi_bin = tla.simd.vand(high_word, tla.simd.vdup(255, tla.int32))
                                    cutoff_word = tla.simd.vor(tla.simd.vshls(hi_bin, 8), decision)
                                    tla.simd.vsts(choice[8], cutoff_word, dist="ONEPT_B32")
                                else:
                                    tla.simd.vsts(choice[0], decision, dist="ONEPT_B32")
                                if IS_INT8 or digit == 1:
                                    tla.simd.membar("VST_LD")
                            if IS_INT8:
                                word = tla.load_scalar(tla.subview(choice, (0,), (1,)))
                                if digit + 1 < BITS // 8:
                                    rank = word >> 8
                                prefix = (prefix << 8) | (word & 255)
                        if not IS_INT8:
                            prefix = tla.load_scalar(tla.subview(choice, (8,), (1,)))
                        limit = prefix.to(CODE)
                        # Zero means unwritten. Encode position i as i + 1 so index zero
                        # cannot be confused with padding or a missing append.
                        with tla.scope.simd():
                            for init in range(KEEP // WIDTH):
                                tla.simd.vsts(scratch[init * WIDTH], tla.simd.vdup(0, POS))
                            tla.simd.membar("VST_VST")
                            cutoff = tla.simd.vdup(limit, CODE)
                            units = tla.simd.vdup(1, SIGNED)
                            radix = tla.simd.vdup(-256, SIGNED)
                            zeros = tla.simd.vdup(0, SIGNED)
                            # Two adjacent count pairs share one 32-bit read.
                            # GT - 256*EQ fits signed 16 bits even for 128 ties.
                            for g in range(pairs):
                                a0 = tla.simd.vlds(local[key_start + g * (2 * WIDTH)])
                                a1 = tla.simd.vlds(local[key_start + g * (2 * WIDTH) + WIDTH])
                                gt0 = tla.simd.vcmp(a0, cutoff, op=tla.simd.CMP.UGT)
                                gt1 = tla.simd.vcmp(a1, cutoff, op=tla.simd.CMP.UGT)
                                nz0 = tla.simd.vcmps(a0, 0, op=tla.simd.CMP.NE)
                                nz1 = tla.simd.vcmps(a1, 0, op=tla.simd.CMP.NE)
                                eq0 = tla.simd.vcmp(a0, cutoff, nz0, op=tla.simd.CMP.EQ)
                                eq1 = tla.simd.vcmp(a1, cutoff, nz1, op=tla.simd.CMP.EQ)
                                c0 = tla.simd.vcadd(tla.simd.vsel(gt0, units, tla.simd.vsel(eq0, radix, zeros)))
                                c1 = tla.simd.vcadd(tla.simd.vsel(gt1, units, tla.simd.vsel(eq1, radix, zeros)))
                                if not IS_INT8:
                                    c0 = tla.simd.vbitcast(c0, "int32")
                                    c1 = tla.simd.vbitcast(c1, "int32")
                                lo_count = tla.simd.vand(c0, tla.simd.vdup(65535, tla.int32))
                                both = tla.simd.vor(lo_count, tla.simd.vshls(c1, 16))
                                tla.simd.vsts(sizes[g, 0], both, dist="ONEPT_B32")
                            tla.simd.membar("VST_LD")
                        kept = num_keys - num_keys
                        lo_eq = pairs
                        hi_eq = pairs - pairs
                        # One cursor for both passes. Never publish EQ before GT.
                        for phase in tla.static_range(2):
                            left_pair = 0 if phase == 0 else tla.minimum(lo_eq, hi_eq)
                            right_pair = pairs if phase == 0 else hi_eq
                            for pair_id in tla.range(left_pair, right_pair):
                                word = tla.load_scalar(tla.subview(sizes, (pair_id, 0), (1, 1)))
                                if phase == 0:
                                    has_eq = (word < 0) | ((word & 32768) != 0)
                                    lo_eq = tla.select(has_eq & (lo_eq == pairs), pair_id, lo_eq)
                                    hi_eq = tla.select(has_eq, pair_id + 1, hi_eq)
                                for member in tla.static_range(2):
                                    count = (word << 16) >> 16 if member == 0 else word >> 16
                                    n = (count & 255) if phase == 0 else ((128 - count) >> 8)
                                    if (n > 0) & (kept < SPARSE_COUNT):
                                        pos = (pair_id * 2 + member) * WIDTH
                                        with tla.scope.simd():
                                            data = tla.simd.vlds(local[key_start + pos])
                                            if IS_INT8:
                                                ids_v = tla.simd.vci(pos + 1)
                                            else:
                                                ids_v = tla.simd.vadds(tla.simd.vlds(lanes16[0]), (pos + 1).to(tla.int16))
                                            if phase == 0:
                                                chosen = tla.simd.vcmps(data, limit, op=tla.simd.CMP.UGT)
                                            else:
                                                chosen = tla.simd.vcmps(data, limit, op=tla.simd.CMP.EQ)
                                            _qli_append(scratch, kept, tla.simd.vsqz(ids_v, chosen))
                                            tla.simd.membar("VST_VST")
                                        kept += n
                        kept = tla.minimum(kept, SPARSE_COUNT)
                        with tla.scope.simd():
                            tla.simd.membar("VST_VLD")
                        if LOCAL_CAP:
                            with tla.scope.simd():
                                for p in range(KEEP // 64):
                                    half = tla.simd.vlds(scratch[p * 64], dist="UNPK_B16")
                                    ids = tla.simd.vunpack(half, tla.int32, part=tla.simd.PART.EVEN)
                                    mask = tla.simd.vcmps(tla.simd.vci(p * 64), kept, op=tla.simd.CMP.LT)
                                    ids = tla.simd.vadds(ids, -1)
                                    mask = tla.simd.vcmps(ids, num_keys, mask, op=tla.simd.CMP.ULT)
                                    tla.simd.vsts(winners[p * 64], tla.simd.vsel(mask, ids, tla.simd.vdup(2147483647, tla.int32)))
                        else:
                            valid_k = kept
                            first_pos = tla.maximum(0, KEEP - begin)
                            # Gather only committed positions. An FP8 merge spans at most
                            # 16384 + 2048 keys, so widen before adding the GM offset.
                            with tla.scope.simd():
                                for page_id in range(KEEP // 64):
                                    if IS_INT8:
                                        loc = tla.simd.vlds(scratch[page_id * 64])
                                    else:
                                        raw_loc = tla.simd.vlds(scratch[page_id * 64], dist="UNPK_B16")
                                        loc = tla.simd.vunpack(raw_loc, tla.int32, part=tla.simd.PART.EVEN)
                                    commit = tla.simd.vcmps(tla.simd.vci(page_id * 64), valid_k, op=tla.simd.CMP.LT)
                                    loc = tla.simd.vadds(loc, -1)
                                    commit = tla.simd.vcmps(loc, first_pos, commit, op=tla.simd.CMP.UGE)
                                    commit = tla.simd.vcmps(loc, num_keys, commit, op=tla.simd.CMP.ULT)
                                    from_old = tla.simd.vcmps(loc, KEEP, commit, op=tla.simd.CMP.ULT)
                                    safe_id = tla.simd.vsel(from_old, loc, tla.simd.vdup(0, tla.int32))
                                    prev = tla.simd.vgather(history, tla.simd.vbitcast(safe_id, "uint32"), mask=from_old)
                                    new_id = tla.simd.vadds(loc, begin - KEEP)
                                    mapped = tla.simd.vsel(from_old, prev, new_id)
                                    padded = tla.simd.vsel(commit, mapped, tla.simd.vdup(2147483647, tla.int32))
                                    tla.simd.vsts(winners[page_id * 64], padded)
                            if begin + take < length:
                                with tla.scope.simd():
                                    for batch_id in range(KEEP // WIDTH):
                                        if IS_INT8:
                                            ordinals = tla.simd.vci(batch_id * WIDTH)
                                        else:
                                            ordinals = tla.simd.vadds(tla.simd.vlds(lanes16[0]), (batch_id * WIDTH).to(tla.int16))
                                        hit = tla.simd.vcmps(ordinals, valid_k.to(POS), op=tla.simd.CMP.LT)
                                        pos_v = tla.simd.vlds(scratch[batch_id * WIDTH])
                                        pos_v = tla.simd.vadds(pos_v, -1)
                                        hit = tla.simd.vcmps(pos_v, first_pos.to(POS), hit, op=tla.simd.CMP.UGE)
                                        hit = tla.simd.vcmps(pos_v, num_keys.to(POS), hit, op=tla.simd.CMP.ULT)
                                        src_v = tla.simd.vsel(hit, pos_v, tla.simd.vdup(0, POS))
                                        offsets = tla.simd.vbitcast(src_v, "uint32" if IS_INT8 else "uint16")
                                        selected = tla.simd.vgather(local, offsets, mask=hit)
                                        tla.simd.vsts(next_codes[batch_id * WIDTH], selected)
                                tla.copy_ub_to_ub(winners, history)
                                tla.copy_ub_to_ub(next_codes, tla.subview(local, (0,), (KEEP,)))
                tla.store_ub_to_gm(tla.subview(winners, (0,), (SPARSE_COUNT,)),
                                   tla.view(output_ptr + idx * SPARSE_COUNT, (SPARSE_COUNT,)))
