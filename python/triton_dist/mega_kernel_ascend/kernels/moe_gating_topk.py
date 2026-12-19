# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Single-compute grouped selection with token-owned FP32 padding workspace."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton.extension.buffer.language as bl
import triton.language.extra.tla as tla
from triton.language.core import builtin


@builtin
def _gating_ub(buf, _semantic=None):
    from triton._C.libtriton.ascend import ir
    from triton.language.extra.tla.builder import setup_unified_builder

    builder = _semantic.builder
    if not hasattr(builder, "create_simd_group_reduce"):
        setup_unified_builder(builder, ir.tla_builder(buf.handle.get_context(), builder.options.arch))
    return tla.buffer(buf.handle, tla.buffer_type(tuple(buf.shape), buf.dtype, "ub"))


@triton.jit
def _gating_simd_rows(X, BIAS, W, IDS, SC, PX, PB, TID, CNT, ROWS, TAIL,
                      E: tl.constexpr, K: tl.constexpr, RB: tl.constexpr):
    """Process contiguous GLM gate rows and materialize all five outputs."""
    es = tl.arange(0, E)
    lanes = tl.arange(0, RB * E)
    wins = tl.arange(0, RB * K)
    biasbuf = _gating_ub(bl.to_buffer(tl.load(BIAS + es), al.ascend_address_space.UB))
    begin = TID * ROWS
    limit = begin + tl.where(TID == CNT - 1, TAIL, ROWS)
    for first in range(begin, limit, RB):
        nr = tl.minimum(RB, limit - first)
        ne, nk = nr * E, nr * K
        xbuf = _gating_ub(bl.to_buffer(tl.load(X + first * E + lanes, lanes < ne, other=0), al.ascend_address_space.UB))
        xround_store = bl.alloc(tl.float32, [RB * E], al.ascend_address_space.UB)
        xround = _gating_ub(xround_store)
        scor_store = bl.alloc(tl.float32, [RB * E], al.ascend_address_space.UB)
        scor = _gating_ub(scor_store)
        biasrows_store = bl.alloc(tl.float32, [RB * E], al.ascend_address_space.UB)
        biasrows = _gating_ub(biasrows_store)
        out_ids_store = bl.alloc(tl.int32, [RB * K], al.ascend_address_space.UB)
        out_ids = _gating_ub(out_ids_store)
        out_w_store = bl.alloc(tl.float32, [RB * K], al.ascend_address_space.UB)
        out_w = _gating_ub(out_w_store)
        for lr in range(nr):
            with tla.scope.simd():
                one = tla.simd.vdup(1.0, tl.float32)
                neg = tla.simd.vdup(float("-inf"), tl.float32)
                sent = tla.simd.vdup(E, tl.int32)
                missing = tla.simd.vdup(-1, tl.int32)
                keys = ()
                cand_id = ()
                slot = tla.simd.vci(0)
                ordered = missing
                for j in tl.static_range(E // 64):
                    v = tla.simd.vlds(xbuf[lr * E + j * 64], dist="NORM")
                    rounded = tla.simd.vextf(
                        tla.simd.vcvt(v, tl.bfloat16, round=tla.simd.ROUND.R, sat=False), tl.float32
                    )
                    vb = tla.simd.vlds(biasbuf[j * 64], dist="NORM")
                    # AscendC SigmoidWithBias uses precisionMode=true here;
                    # its subsequent TopK normalization uses ordinary Div.
                    y = tla.simd.vdiv(one, tla.simd.vadd(one, tla.simd.vexp(tla.simd.vneg(rounded))),
                                      precision=tla.simd.PRECISION.EXACT)
                    key = tla.simd.vadd(y, vb)
                    valid = tla.simd.vcmp(key, key, op=tla.simd.CMP.EQ)
                    lane = tla.simd.vci(64 * j)
                    keys = keys + (tla.simd.vsel(valid, key, neg),)
                    cand_id = cand_id + (tla.simd.vsel(valid, lane, sent),)
                    tla.simd.vsts(xround[lr * E + j * 64], rounded, dist="NORM_B32")
                    tla.simd.vsts(biasrows[lr * E + j * 64], vb, dist="NORM_B32")
                    tla.simd.vsts(scor[lr * E + j * 64], y, dist="NORM_B32")
                # Sort the four experts in each SIMD lane before merging the 64 lane heads.
                k0 = keys[0]
                i0 = cand_id[0]
                k1 = keys[1]
                i1 = cand_id[1]
                k2 = keys[2]
                i2 = cand_id[2]
                k3 = keys[3]
                i3 = cand_id[3]
                gt = tla.simd.vcmp(k1, k0, op=tla.simd.CMP.GT)
                eq = tla.simd.vcmp(k1, k0, op=tla.simd.CMP.EQ)
                lower_id = tla.simd.vcmp(i1, i0, op=tla.simd.CMP.LT)
                swap = tla.simd.por(gt, tla.simd.pand(eq, lower_id))
                lo_k = tla.simd.vsel(swap, k0, k1)
                lo_i = tla.simd.vsel(swap, i0, i1)
                k0 = tla.simd.vsel(swap, k1, k0)
                i0 = tla.simd.vsel(swap, i1, i0)
                k1 = lo_k
                i1 = lo_i
                gt = tla.simd.vcmp(k3, k2, op=tla.simd.CMP.GT)
                eq = tla.simd.vcmp(k3, k2, op=tla.simd.CMP.EQ)
                lower_id = tla.simd.vcmp(i3, i2, op=tla.simd.CMP.LT)
                swap = tla.simd.por(gt, tla.simd.pand(eq, lower_id))
                lo_k = tla.simd.vsel(swap, k2, k3)
                lo_i = tla.simd.vsel(swap, i2, i3)
                k2 = tla.simd.vsel(swap, k3, k2)
                i2 = tla.simd.vsel(swap, i3, i2)
                k3 = lo_k
                i3 = lo_i
                gt = tla.simd.vcmp(k2, k0, op=tla.simd.CMP.GT)
                eq = tla.simd.vcmp(k2, k0, op=tla.simd.CMP.EQ)
                lower_id = tla.simd.vcmp(i2, i0, op=tla.simd.CMP.LT)
                swap = tla.simd.por(gt, tla.simd.pand(eq, lower_id))
                lo_k = tla.simd.vsel(swap, k0, k2)
                lo_i = tla.simd.vsel(swap, i0, i2)
                k0 = tla.simd.vsel(swap, k2, k0)
                i0 = tla.simd.vsel(swap, i2, i0)
                k2 = lo_k
                i2 = lo_i
                gt = tla.simd.vcmp(k3, k1, op=tla.simd.CMP.GT)
                eq = tla.simd.vcmp(k3, k1, op=tla.simd.CMP.EQ)
                lower_id = tla.simd.vcmp(i3, i1, op=tla.simd.CMP.LT)
                swap = tla.simd.por(gt, tla.simd.pand(eq, lower_id))
                lo_k = tla.simd.vsel(swap, k1, k3)
                lo_i = tla.simd.vsel(swap, i1, i3)
                k1 = tla.simd.vsel(swap, k3, k1)
                i1 = tla.simd.vsel(swap, i3, i1)
                k3 = lo_k
                i3 = lo_i
                gt = tla.simd.vcmp(k2, k1, op=tla.simd.CMP.GT)
                eq = tla.simd.vcmp(k2, k1, op=tla.simd.CMP.EQ)
                lower_id = tla.simd.vcmp(i2, i1, op=tla.simd.CMP.LT)
                swap = tla.simd.por(gt, tla.simd.pand(eq, lower_id))
                lo_k = tla.simd.vsel(swap, k1, k2)
                lo_i = tla.simd.vsel(swap, i1, i2)
                k1 = tla.simd.vsel(swap, k2, k1)
                i1 = tla.simd.vsel(swap, i2, i1)
                k2 = lo_k
                i2 = lo_i
                for q in tl.static_range(K):
                    m = tla.simd.vdupv(tla.simd.vcmax(k0))
                    contenders = tla.simd.vsel(tla.simd.vcmp(k0, m, op=tla.simd.CMP.EQ), i0, sent)
                    win = tla.simd.vreduce_min(contenders)
                    oi = tla.simd.vsel(tla.simd.vcmp(win, sent, op=tla.simd.CMP.LT), win, missing)
                    ordered = tla.simd.vsel(tla.simd.vcmps(slot, q, op=tla.simd.CMP.EQ), oi, ordered)
                    advance = tla.simd.vcmp(i0, win, op=tla.simd.CMP.EQ)
                    k0 = tla.simd.vsel(advance, k1, k0)
                    i0 = tla.simd.vsel(advance, i1, i0)
                    k1 = tla.simd.vsel(advance, k2, k1)
                    i1 = tla.simd.vsel(advance, i2, i1)
                    k2 = tla.simd.vsel(advance, k3, k2)
                    i2 = tla.simd.vsel(advance, i3, i2)
                    k3 = tla.simd.vsel(advance, neg, k3)
                    i3 = tla.simd.vsel(advance, sent, i3)
                # Gather unbiased probabilities once for all K winners, as in
                # AscendC SmallKCoreImpl. Unselected lanes carry -1.
                tla.simd.membar("VST_VLD")
                keep = tla.simd.vcmps(ordered, 0, op=tla.simd.CMP.GE)
                safe = tla.simd.vbitcast(tla.simd.vmaxs(ordered, 0), "uint32")
                selected = tla.simd.vgather(scor[lr * E], safe, mask=keep)
                denom = tla.simd.vadds(tla.simd.vdupv(tla.simd.vcadd(selected)), 1e-20)
                normalized = tla.simd.vdiv(selected, denom)
                o = tla.simd.vextf(
                    tla.simd.vcvt(normalized, tl.bfloat16, round=tla.simd.ROUND.R, sat=False), tl.float32
                )
                firstk = tla.simd.vcmps(slot, K, op=tla.simd.CMP.LT)
                tla.simd.vsts(out_ids[lr * K], ordered, mask=firstk, dist="NORM_B32")
                tla.simd.vsts(out_w[lr * K], o, mask=firstk, dist="NORM_B32")
        tl.store(PX + first * E + lanes, bl.to_tensor(xround_store), lanes < ne)
        tl.store(SC + first * E + lanes, bl.to_tensor(scor_store), lanes < ne)
        tl.store(PB + first * E + lanes, bl.to_tensor(biasrows_store), lanes < ne)
        tl.store(IDS + first * K + wins, bl.to_tensor(out_ids_store), wins < nk)
        tl.store(W + first * K + wins, bl.to_tensor(out_w_store), wins < nk)


@triton.jit
def moe_gating_topk_compute(
    ios, args, tileid, tilecnt, NATIVE_ROWS: tl.constexpr, NATIVE_TAIL: tl.constexpr, ROW_BATCH: tl.constexpr,
):
    with al.scope(core_mode="vector"):
        table = ios.to(tl.pointer_type(tl.uint64))
        logits = tl.load(table).to(tl.pointer_type(tl.float32))
        bias = tl.load(table + 1).to(tl.pointer_type(tl.float32))
        weights = tl.load(table + 2).to(tl.pointer_type(tl.float32))
        ids = tl.load(table + 3).to(tl.pointer_type(tl.int32))
        scores = tl.load(table + 4).to(tl.pointer_type(tl.float32))
        prepared = tl.load(table + 5).to(tl.pointer_type(tl.float32))
        prepared_bias = tl.load(table + 6).to(tl.pointer_type(tl.float32))
        _gating_simd_rows(logits, bias, weights, ids, scores, prepared, prepared_bias,
                          tileid, tilecnt, NATIVE_ROWS, NATIVE_TAIL, 256, 8, ROW_BATCH)
