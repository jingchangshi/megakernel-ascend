# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named matmul compute for blade megakernel (one Graph node -> one op_id branch).
# Constexpr params are filled in by the matching ``codegen_<op>`` in
# ``models_blade/tasks/linear.py``; keep the two in sync.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

@triton.jit
def add_rms_norm_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EPSILON: tl.constexpr,
):
    """Fused add + RMS normalization compute kernel (Ascend C compatible).

    Computes:
        y = (x1 + x2) * rstd * gamma

    where:
        rstd = 1 / sqrt(mean((x1 + x2)^2) + EPSILON)

    Args:
        ios: pointer to IO tensor array [x1, x2, gamma, y, x, rstd]
        args: pointer to tiling data
        tileid: current tile/block index
        tilecnt: total number of tiles/blocks
        M/N and TILE_ROWS are loaded from the runtime packed args slot.
        BLOCK_M: row block size
        BLOCK_N: column block size
        EPSILON: RMS normalization epsilon
    """
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        TILE_ROWS = tl.load(arg_ptr + 2)

        # Load tensor pointers from ios array
        x1_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        x2_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        gamma_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        y_ptr = tl.load((ios.to(tl.uint64) + 24).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        x_out_ptr = tl.load((ios.to(tl.uint64) + 32).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        rstd_out_ptr = tl.load((ios.to(tl.uint64) + 40).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.float32))

        avg_factor = 1.0 / N

        row_start = tileid * TILE_ROWS
        row_end = tl.minimum(row_start + TILE_ROWS, M)

        for row_base in tl.range(row_start, row_end, BLOCK_M):
            row_offs = row_base + tl.arange(0, BLOCK_M)
            row_mask = row_offs < row_end

            sum_sq = tl.zeros([BLOCK_M], dtype=tl.float32)

            for col in tl.range(0, N, BLOCK_N):
                col_offs = col + tl.arange(0, BLOCK_N)
                col_mask = col_offs < N

                mask = row_mask[:, None] & col_mask[None, :]
                offs = row_offs[:, None] * N + col_offs[None, :]

                x1 = tl.load(x1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                x2 = tl.load(x2_ptr + offs, mask=mask, other=0.0).to(tl.float32)

                x_fp32 = x1 + x2

                tl.store(x_out_ptr + offs, x_fp32.to(tl.bfloat16), mask=mask)

                sq = x_fp32 * x_fp32 * avg_factor
                sum_sq += tl.sum(sq, axis=1)

            rstd = 1.0 / tl.sqrt(sum_sq + EPSILON)

            tl.store(rstd_out_ptr + row_offs, rstd, mask=row_mask)

            for col in tl.range(0, N, BLOCK_N):
                col_offs = col + tl.arange(0, BLOCK_N)
                col_mask = col_offs < N

                mask = row_mask[:, None] & col_mask[None, :]
                offs = row_offs[:, None] * N + col_offs[None, :]

                x1 = tl.load(x1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                x2 = tl.load(x2_ptr + offs, mask=mask, other=0.0).to(tl.float32)

                x_fp32 = x1 + x2

                gamma = tl.load(
                    gamma_ptr + col_offs,
                    mask=col_mask,
                    other=0.0,
                ).to(tl.float32)

                norm_fp32 = x_fp32 * rstd[:, None]
                y_fp32 = norm_fp32 * gamma[None, :]

                tl.store(y_ptr + offs, y_fp32.to(tl.bfloat16), mask=mask)


@triton.jit
def indexer_rope_compute(ios, args, tileid, tilecnt, BLOCK_N: tl.constexpr):
    """IO: position, Q, K, compact cache, Qout, Kout; tile = token window.

    Heads are BF16[128], with interleaved RoPE on [0:64] and NoPE on [64:128].
    Runtime int32 ABI: M,QH,KH,QS,KS,CS,QOS,KOS,P,TILE_ROWS (element strides).
    """
    with al.scope(core_mode="vector"):
        ap = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(ap + 0)
        QH = tl.load(ap + 1)
        KH = tl.load(ap + 2)
        QS = tl.load(ap + 3).to(tl.int64)
        KS = tl.load(ap + 4).to(tl.int64)
        CS = tl.load(ap + 5).to(tl.int64)
        QOS = tl.load(ap + 6).to(tl.int64)
        KOS = tl.load(ap + 7).to(tl.int64)
        P = tl.load(ap + 8)
        TILE_ROWS = tl.load(ap + 9)
        ip = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        pos_ptr = tl.load(ip + 0).to(tl.pointer_type(tl.int64))
        q_ptr = tl.load(ip + 1).to(tl.pointer_type(tl.bfloat16))
        k_ptr = tl.load(ip + 2).to(tl.pointer_type(tl.bfloat16))
        cache_ptr = tl.load(ip + 3).to(tl.pointer_type(tl.bfloat16))
        qo_ptr = tl.load(ip + 4).to(tl.pointer_type(tl.bfloat16))
        ko_ptr = tl.load(ip + 5).to(tl.pointer_type(tl.bfloat16))
        cols = tl.arange(0, BLOCK_N)
        rotary = cols < 64
        row_start = tileid.to(tl.int64) * TILE_ROWS
        row_end = tl.minimum(row_start + TILE_ROWS, M)
        for row in tl.range(row_start, row_end):
            position = tl.load(pos_ptr + row)
            valid = (position >= 0) & (position < P)
            cos = tl.load(cache_ptr + position * CS + cols // 2,
                          mask=rotary & valid, other=0).to(tl.float32)
            sin = tl.load(cache_ptr + position * CS + 32 + cols // 2,
                          mask=rotary & valid, other=0).to(tl.float32)
            signed_sin = tl.where(cols % 2 == 0, -sin, sin)
            # Separate Q/K loops avoid scalar pointer selects in TritonToUnstructure.
            for head in tl.range(0, QH):
                h = head.to(tl.int64)
                offset = row * QS + h * 128
                raw = tl.load(q_ptr + offset + cols, mask=valid, other=0)
                partner = tl.load(q_ptr + offset + (cols ^ 1),
                                  mask=rotary & valid, other=0).to(tl.float32)
                x = raw.to(tl.float32)
                rotated = x * cos + partner * signed_sin
                result = tl.where(rotary, rotated.to(tl.bfloat16), raw)
                tl.store(qo_ptr + row * QOS + h * 128 + cols,
                         result, mask=valid)
            for head in tl.range(0, KH):
                h = head.to(tl.int64)
                offset = row * KS + h * 128
                raw = tl.load(k_ptr + offset + cols, mask=valid, other=0)
                partner = tl.load(k_ptr + offset + (cols ^ 1),
                                  mask=rotary & valid, other=0).to(tl.float32)
                x = raw.to(tl.float32)
                rotated = x * cos + partner * signed_sin
                result = tl.where(rotary, rotated.to(tl.bfloat16), raw)
                tl.store(ko_ptr + row * KOS + h * 128 + cols,
                         result, mask=valid)
