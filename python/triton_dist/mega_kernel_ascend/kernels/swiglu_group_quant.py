# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named SwiGLU + microscaling group-quant compute for blade megakernel
# (one Graph node -> one op_id branch). Constexpr params are filled in by the
# matching ``codegen_swiglu_group_quant`` in
# ``models_blade/tasks/swiglu_group_quant.py``; keep the two in sync.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def swiglu_group_quant_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CLAMP_LIMIT: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WRITE_ORIGIN: tl.constexpr,
):
    """Fused SwiGLU + microscaling group quant (Ascend ops::swiglu_group_quant).

    x rows hold ``[gate | up]`` halves, so x is ``[M, 2*N]`` while y / y_origin
    are ``[M, N]``. Each 32-column group quantizes with the power-of-two scale
    ``2 ** e8m0`` where ``e8m0 = biased-ceil-log2(amax / 448)``; y stores the
    round-to-nearest-even E4M3 bytes and y_scale stores the raw E8M0 scale
    bytes (value ``2 ** (byte - 127)``). y_origin stores the pre-quant SwiGLU
    result in bf16.
    """
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        TILE_ROWS = tl.load(arg_ptr + 2)
        scale_col = (N + 31) // 32

        base = ios.to(tl.uint64)
        x_ptr = tl.load(base.to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        if HAS_WEIGHT:
            w_ptr = tl.load((base + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.float32))
            y_off = 16
        else:
            y_off = 8
        y_ptr = tl.load((base + y_off).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.float8e4nv))
        scale_ptr = tl.load((base + y_off + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.uint8))
        if WRITE_ORIGIN:
            origin_ptr = tl.load((base + y_off + 16).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))

        G: tl.constexpr = BLOCK_N // 32
        cols2d = tl.arange(0, BLOCK_N)

        row_start = tileid * TILE_ROWS
        for row in tl.range(0, TILE_ROWS, BLOCK_M):
            rows = row_start + row + tl.arange(0, BLOCK_M)
            row_mask = (rows < M) & (rows < row_start + TILE_ROWS)
            if HAS_WEIGHT:
                w = tl.load(w_ptr + rows, mask=row_mask, other=0.0)
            for col in tl.range(0, N, BLOCK_N):
                cols = col + cols2d
                mask = row_mask[:, None] & (cols < N)[None, :]
                offs = rows[:, None] * (2 * N) + cols[None, :]

                gate = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                up = tl.load(x_ptr + offs + N, mask=mask, other=0.0).to(tl.float32)

                if HAS_CLAMP:
                    gate = tl.minimum(gate, CLAMP_LIMIT)
                    up = tl.maximum(up, -CLAMP_LIMIT)
                    up = tl.minimum(up, CLAMP_LIMIT)

                y = gate * (1.0 / (1.0 + tl.exp(-gate))) * up
                if HAS_WEIGHT:
                    y = y * w[:, None]

                if WRITE_ORIGIN:
                    tl.store(origin_ptr + rows[:, None] * N + cols[None, :],
                             y.to(tl.bfloat16), mask=mask)

                y_grp = tl.reshape(tl.abs(y), [BLOCK_M * G, 32])
                amax = tl.max(y_grp, axis=1)
                amax = tl.reshape(amax, [BLOCK_M, G])

                sf = tl.maximum(amax, 1e-4) * (1.0 / 448.0)
                sfb = sf.to(tl.int32, bitcast=True)
                e8m0 = ((sfb >> 23) & 0xFF) + ((sfb & 0x7FFFFF) != 0).to(tl.int32)
                inv = tl.exp2((127 - e8m0).to(tl.float32))

                inv_2d = tl.reshape(
                    tl.expand_dims(inv, 2) + tl.zeros([1, 1, 32], dtype=tl.float32),
                    [BLOCK_M, BLOCK_N])

                q = (y * inv_2d).to(tl.float8e4nv)
                tl.store(y_ptr + rows[:, None] * N + cols[None, :], q, mask=mask)

                gcols = col // 32 + tl.arange(0, G)
                smask = row_mask[:, None] & (gcols < scale_col)[None, :]
                tl.store(scale_ptr + rows[:, None] * scale_col + gcols[None, :],
                         e8m0.to(tl.uint8), mask=smask)