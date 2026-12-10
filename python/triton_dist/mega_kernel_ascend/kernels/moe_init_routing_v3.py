# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Pre-sorted BF16 gather and MXFP8 expansion; sorting is a separate op."""

import triton
import triton.language as tl
import triton.language.extra.tla as tla

@triton.jit
def _valid_count(total, capacity):
    valid = (total >= 0) & (total <= capacity)
    tl.device_assert(valid, "moe_init_routing_v3: invalid expertTotalCount")
    return valid


@triton.jit
def _valid_sources(routes, live, capacity):
    valid = (routes >= 0) & (routes < capacity)
    tl.device_assert(tl.sum((live & ~valid).to(tl.int32), 0) == 0,
                     "moe_init_routing_v3: invalid sorted source")
    return valid


@tla.jit
def moe_init_routing_v3_compute(
    ios, args, tileid, tilecnt, BLOCK_H: tla.constexpr, T: tla.constexpr, H: tla.constexpr,
    K: tla.constexpr, CORES: tla.constexpr, BATCH: tla.constexpr, LAST_BATCH: tla.constexpr,
    INDEX_BLOCK: tla.constexpr, COLUMN_WINDOW: tla.constexpr,
):
    """Gather and quantize contiguous rows in the native tiler's column windows."""
    tl.static_assert(H % COLUMN_WINDOW == 0)
    RB: tla.constexpr = BATCH
    LAST_RB: tla.constexpr = LAST_BATCH
    CW: tla.constexpr = COLUMN_WINDOW
    LAST_CW: tla.constexpr = COLUMN_WINDOW
    NC: tla.constexpr = H // COLUMN_WINDOW
    WORD_SCALES: tla.constexpr = COLUMN_WINDOW % 64 == 0
    table = ios.to(tl.pointer_type(tl.uint64))
    X = tla.load_scalar(tla.view(table, (1,))).to(tl.pointer_type(tl.uint16))
    ORDER = tla.load_scalar(tla.view(table + 3, (1,))).to(tl.pointer_type(tl.int32))
    Y = tla.load_scalar(tla.view(table + 4, (1,))).to(tl.pointer_type(tl.uint32))
    S = tla.load_scalar(tla.view(table + 5, (1,))).to(tl.pointer_type(tl.uint16 if WORD_SCALES else tl.uint8))
    B: tl.constexpr = max(RB, LAST_RB)
    BLOCKS: tl.constexpr = (CW + 255) // 256
    PAD: tl.constexpr = BLOCKS * 256
    ALIGNED: tl.constexpr = ((T * K + 7) // 8) * 8
    GSLOTS: tl.constexpr = ((BLOCKS + 15) // 16) * 128
    ROWPAD: tl.constexpr = ((CW + 511) // 512) * 512
    indices = tla.alloc((B,), tl.int32, space="ub")
    row = tla.alloc((ROWPAD,), tl.uint16, space="ub")
    packed = tla.alloc((PAD // 4,), tl.uint32, space="ub")
    maxima = tla.alloc((GSLOTS // 2,), tl.uint32, space="ub")
    inverses = tla.alloc((GSLOTS,), tl.uint16, space="ub")
    if WORD_SCALES:
        scales = tla.alloc((GSLOTS // 2,), tl.uint16, space="ub")
    else:
        scales = tla.alloc((GSLOTS,), tl.uint8, space="ub")
    with tla.scope.vector():
        # Match AscendC: saturate E4M3 overflow instead of emitting its NaN encoding.
        tla.set_ctrl(False, 60)
        if CW % 512 or (CW // 32) % 128:
            with tla.scope.simd():
                tailzero = tla.simd.vdup(0, tl.uint16)
                if CW % 512:
                    for jpad in tl.static_range(4):
                        tla.simd.vsts(row[ROWPAD - 512 + jpad * 128], tailzero, dist="NORM_B16")
                if (CW // 32) % 128:
                    tla.simd.vsts(maxima[(GSLOTS - 128) // 2], tla.simd.vdup(0, tl.uint32), dist="NORM_B32")
        total = tla.load_scalar(tla.view(ORDER + 2 * ALIGNED + 256, (1,)))
        tla.device_assert((total >= 0) & (total <= T * K), "moe_init_routing_v3: invalid expertTotalCount")
        if total > 0 and total <= T * K:
            per = tla.cdiv(total, CORES)
            active = tla.cdiv(total, per)
            for owner in range(tileid, active, tilecnt):
                first = owner * per
                limit = tla.minimum(first + per, total)
                batch = tla.select(owner == active - 1, LAST_RB, RB)
                for start in range(first, limit, batch):
                    rows = tla.minimum(batch, limit - start)
                    tla.load_gm_to_ub(
                        tla.view(ORDER + ALIGNED + start, (rows,)), tla.subview(indices, (0,), (rows,))
                    )
                    for j in range(rows):
                        route = tla.load_scalar(tla.subview(indices, (j,), (1,)))
                        tla.device_assert((route >= 0) & (route < T * K), "moe_init_routing_v3: invalid sorted source")
                        if route >= 0 and route < T * K:
                            src = tla.cast(route // K, tl.int64)
                            dest = tla.cast(start + j, tl.int64)
                            for seg in tla.static_range(NC):
                                W = LAST_CW if seg == NC - 1 else CW
                                WS = W // 32
                                CHUNKS = (W + 255) // 256
                                tla.load_gm_to_ub(
                                    tla.view(X + src * H + seg * CW, (W,)), tla.subview(row, (0,), (W,))
                                )
                                with tla.scope.simd():
                                    maskmag = tla.simd.vdup(32767, tl.uint16)
                                    # Four u32 words hold eight adjacent BF16-group maxima.
                                    first4 = tla.simd.pset(32, tla.simd.PAT.VL4)
                                    for part in range(CHUNKS):
                                        base = part * 256
                                        lo, hi = tla.simd.vdintlv(
                                            tla.simd.vlds(row[base]), tla.simd.vlds(row[base + 128])
                                        )
                                        mx = tla.simd.vcgmax(
                                            tla.simd.vmax(
                                                tla.simd.vand(lo, maskmag), tla.simd.vand(hi, maskmag)
                                            )
                                        )
                                        at = tla.simd.vbitcast(tla.simd.vci(part * 4), "uint32")
                                        tla.simd.vscatter(
                                            tla.simd.vbitcast(mx, "uint32"), maxima, at, mask=first4
                                        )
                                with tla.scope.simd():
                                    zero = tla.simd.vdup(0, tl.uint16)
                                    eight = tla.simd.vdup(8, tl.uint16)
                                    max_e = tla.simd.vdup(254, tl.uint16)
                                    special_e = tla.simd.vdup(255, tl.uint16)
                                    invalid = tla.simd.vdup(65535, tl.uint16)
                                    low128 = tla.simd.pset(8, tla.simd.PAT.VL128)
                                    for block in range((WS + 127) // 128):
                                        mx = tla.simd.vbitcast(tla.simd.vlds(maxima[block * 64]), "uint16")
                                        exp = tla.simd.vshrs(mx, 7)
                                        special = tla.simd.vcmps(exp, 255, op=tla.simd.CMP.EQ)
                                        zeros = tla.simd.vcmps(exp, 0, op=tla.simd.CMP.EQ)
                                        scale = tla.simd.vsel(
                                            special,
                                            special_e,
                                            tla.simd.vsub(tla.simd.vmax(exp, eight), eight),
                                        )
                                        inverse = tla.simd.vshls(tla.simd.vsub(max_e, scale), 7)
                                        inverse = tla.simd.vsel(zeros, zero, inverse)
                                        inverse = tla.simd.vsel(special, invalid, inverse)
                                        tla.simd.vsts(inverses[block * 128], inverse, dist="NORM_B16")
                                        # Pack the low byte from each 16-bit scale lane directly to UB.
                                        if WORD_SCALES:
                                            tla.simd.vsts(scales[block * 64], scale, dist="PK_B16")
                                        else:
                                            sb = tla.simd.vpack(scale, part="part_even")
                                            tla.simd.vsts(
                                                scales[block * 128], sb, dist="NORM_B8", mask=low128
                                            )
                                with tla.scope.simd():
                                    high16 = tla.simd.vshls(tla.simd.vdup(65535, tl.uint32), 16)
                                    for part in range(CHUNKS):
                                        base = part * 256
                                        lo = tla.simd.vlds(row[base])
                                        hi = tla.simd.vlds(row[base + 128])
                                        broadcast = tla.simd.vlds(
                                            inverses[part * 8], dist="E2B_B16"
                                        )
                                        invlo, invhi = tla.simd.vintlv(broadcast, broadcast)
                                        mlo = tla.simd.vcmps(invlo, 65535, op=tla.simd.CMP.NE)
                                        mhi = tla.simd.vcmps(invhi, 65535, op=tla.simd.CMP.NE)
                                        lo = tla.simd.vmul(
                                            tla.simd.vbitcast(lo, "bf16"),
                                            tla.simd.vbitcast(invlo, "bf16"),
                                            mask=mlo,
                                        )
                                        hi = tla.simd.vmul(
                                            tla.simd.vbitcast(hi, "bf16"),
                                            tla.simd.vbitcast(invhi, "bf16"),
                                            mask=mhi,
                                        )
                                        lw = tla.simd.vbitcast(lo, "uint32")
                                        hw = tla.simd.vbitcast(hi, "uint32")
                                        fa = tla.simd.vbitcast(tla.simd.vshls(lw, 16), "fp32")
                                        fb = tla.simd.vbitcast(tla.simd.vand(lw, high16), "fp32")
                                        fc = tla.simd.vbitcast(tla.simd.vshls(hw, 16), "fp32")
                                        fd = tla.simd.vbitcast(tla.simd.vand(hw, high16), "fp32")
                                        qa = tla.simd.vcvt(
                                            fa, tl.float8e4nv, round=tla.simd.ROUND.R, sat=True
                                        )
                                        qb = tla.simd.vcvt(
                                            fb,
                                            tl.float8e4nv,
                                            round=tla.simd.ROUND.R,
                                            sat=True,
                                            part=tla.simd.PART.ODD,
                                        )
                                        qc = tla.simd.vcvt(
                                            fc, tl.float8e4nv, round=tla.simd.ROUND.R, sat=True
                                        )
                                        qd = tla.simd.vcvt(
                                            fd,
                                            tl.float8e4nv,
                                            round=tla.simd.ROUND.R,
                                            sat=True,
                                            part=tla.simd.PART.ODD,
                                        )
                                        low = tla.simd.vor(
                                            tla.simd.vbitcast(qa, "uint32"), tla.simd.vbitcast(qb, "uint32")
                                        )
                                        high = tla.simd.vor(
                                            tla.simd.vbitcast(qc, "uint32"), tla.simd.vbitcast(qd, "uint32")
                                        )
                                        tla.simd.vsts(packed[part * 64], low, dist="PK_B32")
                                        tla.simd.vsts(packed[part * 64 + 32], high, dist="PK_B32")
                                tla.store_ub_to_gm(
                                    tla.subview(packed, (0,), (W // 4,)),
                                    tla.view(Y + dest * (H // 4) + seg * (CW // 4), (W // 4,)),
                                )
                                if WORD_SCALES:
                                    tla.store_ub_to_gm(
                                        tla.subview(scales, (0,), (WS // 2,)),
                                        tla.view(S + dest * (H // 64) + seg * (CW // 64), (WS // 2,)),
                                    )
                                else:
                                    tla.store_ub_to_gm(
                                        tla.subview(scales, (0,), (WS,)),
                                        tla.view(S + dest * (H // 32) + seg * (CW // 32), (WS,)),
                                    )
