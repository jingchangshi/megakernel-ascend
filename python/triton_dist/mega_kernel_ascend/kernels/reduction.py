# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Reduction kernels use runtime row geometry from ``args`` and compile-time
# dtype/vector widths emitted by ``models_blade/tasks/reduction.py``.

import triton
import triton.language as tl
import triton.language.extra.tla as tla
import triton.language.extra.cann.extension as al


@triton.jit
def cumsum_compute(ios, args, tileid, tilecnt,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                   DTYPE: tl.constexpr):
    """Compute inclusive cumsum for one runtime window of complete rows."""
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        ROWS = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        TILE_ROWS = tl.load(arg_ptr + 2)
        input_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(DTYPE))
        output_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(DTYPE))

        row_start = tileid * TILE_ROWS
        for row in tl.range(0, TILE_ROWS, BLOCK_M):
            rows = row_start + row + tl.arange(0, BLOCK_M)
            row_mask = (
                (tileid < tilecnt)
                & (rows < ROWS)
                & (rows < row_start + TILE_ROWS)
            )
            accumulator = tl.zeros([BLOCK_M], dtype=DTYPE)

            for col in tl.range(0, N, BLOCK_N):
                cols = col + tl.arange(0, BLOCK_N)
                col_mask = cols < N
                mask = row_mask[:, None] & col_mask[None, :]
                offsets = rows[:, None] * N + cols[None, :]
                values = tl.load(input_ptr + offsets, mask=mask, other=0)
                # Use the backend scan primitive. The previous hand-written
                # two-dimensional gather scan could generate out-of-range UB
                # accesses on Ascend vector cores.
                local_prefix = tl.cumsum(values, axis=1)
                tl.store(
                    output_ptr + offsets,
                    accumulator[:, None] + local_prefix,
                    mask=mask,
                )
                accumulator += tl.sum(values, axis=1)


@tla.jit
def arg_max_v2_compute(ios, args, tileid, tilecnt,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                       INPUT_TYPE: tl.constexpr):
    """Stream logits and reduce the leftmost maximum over the entire row."""
    DTYPE: tl.constexpr = tl.float16 if INPUT_TYPE == 0 else (tl.bfloat16 if INPUT_TYPE == 1 else tl.float32)
    lanes: tl.constexpr = 64
    tl.static_assert(BLOCK_M == 1 and BLOCK_N % lanes == 0)
    with tla.scope.vector():
        params = args.to(tl.pointer_type(tl.int32))
        batch = tla.load_scalar(tla.view(params, (1,)))
        width = tla.load_scalar(tla.view(params + 1, (1,)))
        tile_rows = tla.load_scalar(tla.view(params + 2, (1,)))
        table = ios.to(tl.pointer_type(tl.int64))
        logits = tla.load_scalar(tla.view(table, (1,))).to(tl.pointer_type(DTYPE))
        tokens = tla.load_scalar(tla.view(table + 2, (1,))).to(tl.pointer_type(tl.int32))
        start = tileid.to(tl.int32) * tile_rows
        data = tla.alloc((2 * BLOCK_N,), DTYPE)
        maxima = tla.alloc((lanes,), tl.float32)
        indices = tla.alloc((lanes,), tl.int32)
        result = tla.alloc((8,), tl.int32)
        for row in range(start, tl.minimum(start + tile_rows, batch)):
            base = row.to(tl.int64) * width
            with tla.scope.simd():
                tla.simd.vsts(maxima[0], tla.simd.vdup(float("-inf"), tl.float32), dist="NORM_B32")
                tla.simd.vsts(indices[0], tla.simd.vdup(0, tl.int32), dist="NORM_B32")
            first = tl.minimum(width, BLOCK_N)
            tla.load_gm_to_ub(tla.view(logits + base, (first,)), tla.subview(data, (0,), (first,)))
            for block in range(tl.cdiv(width, BLOCK_N)):
                bank = (block % 2) * BLOCK_N
                col = block * BLOCK_N
                count = tl.minimum(width - col, BLOCK_N)
                if col + BLOCK_N < width:
                    size = tl.minimum(width - col - BLOCK_N, BLOCK_N)
                    tla.load_gm_to_ub(tla.view(logits + base + col + BLOCK_N, (size,)),
                                      tla.subview(data, (BLOCK_N - bank,), (size,)))
                # Keep one winner per lane across all blocks. Strict comparison
                # retains the earlier index in each lane, including all -inf.
                vectors = tl.cdiv(count, lanes)
                with tla.scope.simd():
                    best = tla.simd.vlds(maxima[0])
                    ids = tla.simd.vlds(indices[0])
                    for part in tla.range(vectors):
                        pos = part * lanes
                        idx = tla.simd.vci(col + pos)
                        if DTYPE == tl.float32:
                            x = tla.simd.vlds(data[bank + pos])
                        else:
                            x = tla.simd.vcvt(tla.simd.vlds(data[bank + pos], dist="UNPK_B16"), tl.float32)
                        live = tla.simd.vcmps(idx, width, op=tla.simd.CMP.LT)
                        take = tla.simd.vcmp(x, best, mask=live, op=tla.simd.CMP.GT)
                        ids = tla.simd.vsel(take, idx, ids)
                        best = tla.simd.vsel(take, x, best)
                    tla.simd.vsts(maxima[0], best, dist="NORM_B32")
                    tla.simd.vsts(indices[0], ids, dist="NORM_B32")
            # Different lanes can tie across blocks. Minimize global indices,
            # since the first winning lane need not hold the earliest column.
            with tla.scope.simd():
                values = tla.simd.vlds(maxima[0])
                top = tla.simd.vdupv(tla.simd.vcmax(values))
                equal = tla.simd.vcmp(values, top, op=tla.simd.CMP.EQ)
                candidates = tla.simd.vsel(equal, tla.simd.vlds(indices[0]), tla.simd.vdup(2147483647, tl.int32))
                tla.simd.vsts(result[0], tla.simd.vcmin(candidates), dist="ONEPT_B32")
            tla.store_ub_to_gm(tla.subview(result, (0,), (1,)), tla.view(tokens + row, (1,)))
