# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""BF16 MoE finalize routing with the native CutH schedule (key 20033)."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def _finalize_lane_pair(x, idx, weights, token, columns, valid, m, h, base_k, K: tl.constexpr):
    a = tl.load(idx + base_k * m + token)
    b = tl.load(idx + (base_k + 1) * m + token)
    wa = tl.load(weights + token * K + base_k)
    wb = tl.load(weights + token * K + base_k + 1)
    xa = tl.load(x + tl.maximum(a, 0).to(tl.int64) * h + columns, valid, other=0).to(tl.float32)
    xb = tl.load(x + tl.maximum(b, 0).to(tl.int64) * h + columns, valid, other=0).to(tl.float32)
    return tl.where(a >= 0, xa, 0.) * wa, tl.where(b >= 0, xb, 0.) * wb


@triton.jit
def moe_finalize_routing_v2_compute(ios, args, tileid, tilecnt, WIDTH: tl.constexpr, TOP_K: tl.constexpr,
                                    SKIP1_NULL: tl.constexpr = False):
    # The vendor host packs 29 int64 fields. The TD IO list retains its seven inputs.
    with al.scope(core_mode="vector"):
        meta = args.to(tl.uint64).to(tl.pointer_type(tl.int64))
        pp = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        x = tl.load(pp).to(tl.pointer_type(tl.bfloat16))
        idx = tl.load(pp + 1).to(tl.pointer_type(tl.int32))
        skip = tl.load(pp + 2).to(tl.pointer_type(tl.bfloat16))
        weights = tl.load(pp + 5).to(tl.pointer_type(tl.float32))
        out = tl.load(pp + 7).to(tl.pointer_type(tl.bfloat16))
        cores = tl.load(meta + 1)
        m = tl.load(meta + 4)
        h = tl.load(meta + 5)
        width = tl.load(meta + 6)
        tail = tl.load(meta + 7)
        normal_slices = tl.load(meta + 8)
        slices = normal_slices + 1
        rows_per_core = tl.load(meta + 13)
        parallel = tl.load(meta + 26) != 0
        core = tileid.to(tl.int64)
        total = m * slices
        per_core = total // cores
        rem = total % cores
        start = tl.where(parallel, core * per_core + tl.minimum(core, rem), 0)
        loops = tl.where(parallel, per_core + (core < rem).to(tl.int64),
                         tl.where(core + 1 == cores, tl.load(meta + 18), tl.load(meta + 14)))
        lanes = tl.arange(0, WIDTH)
        for step in tl.range(0, loops):
            job = start + step
            token = tl.where(parallel, 0, core * rows_per_core) + job // slices
            slot = job % slices
            # In the row-split path the C++ worker rotates its full slices on successive rows.
            stripe = tl.where((parallel == 0) & (slot < normal_slices),
                              step % tl.maximum(normal_slices, 1), slot)
            cols = stripe * width + lanes
            mask = lanes < tl.where(slot < normal_slices, width, tail)
            first, second = _finalize_lane_pair(x, idx, weights, token, cols, mask, m, h, 0, TOP_K)
            acc = first + second
            for j in tl.static_range(1, TOP_K // 2):
                first, second = _finalize_lane_pair(x, idx, weights, token, cols, mask, m, h, 2 * j, TOP_K)
                acc += first
                acc += second
            acc = (acc.to(tl.bfloat16).to(tl.float32) * 2.5).to(tl.bfloat16).to(tl.float32)
            residual = tl.full((WIDTH,), 0.0, tl.float32)
            if not SKIP1_NULL:
                residual = tl.load(skip + token * h + cols, mask, other=0).to(tl.float32)
            tl.store(out + token * h + cols, (acc + residual).to(tl.bfloat16), mask)
