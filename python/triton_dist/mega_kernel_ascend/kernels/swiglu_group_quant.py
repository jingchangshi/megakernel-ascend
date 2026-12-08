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
    HAS_GROUPS: tl.constexpr,
    N_COLS: tl.constexpr,
):
    """Fused SwiGLU + microscaling group quant (Ascend ops::swiglu_group_quant).

    x rows hold ``[gate | up]`` halves, so x is ``[M, 2*N]`` while y / y_origin
    are ``[M, N]``. The quantization rounds the fp32 SwiGLU result to
    bf16 FIRST; y_origin is that bf16 value, and every 32-column group then
    quantizes from it: the E8M0 scale byte is the group's maximum bf16
    exponent field minus 8 (``floor(log2(amax)) - 8``, biased), with byte 0
    for all-zero/subnormal groups and 255 for non-finite groups. The scaled
    product is rounded through bf16 again, saturates at +/-448 (NaN passes
    through), and casts to E4M3. y_scale stores the raw E8M0 bytes (value
    ``2 ** (byte - 127)``).

    ``HAS_GROUPS`` selects the grouped (expert-lane) entry used by the MoE
    layer instead of the dense row window:

    * ios layout becomes ``[x, group_list, expert_depend]`` in and
      ``[y, y_scale, y_origin, expert]`` out (no per-row weight);
    * one dispatched tile is one expert lane: rows come from the int64
      cumulative ``group_list`` (``[group_list[t-1], group_list[t])`` in
      K-major expanded order), so the tile count equals the number of
      experts and the dense ``TILE_ROWS`` window is unused;
    * ``expert_depend`` is the producer's per-expert ready mask. Cross-op
      ordering is owned by the tile graph, so the lane always computes;
      ``expert[lane] = 1`` publishes this stage's per-expert completion
      flag for the downstream grouped matmul (AscendC expert-ready
      handshake).
    """
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        # The output width is baked in by the codegen (the packed args still
        # carry N): a constant N makes the column loop trip count static and
        # lets an exactly divisible width drop the column mask entirely.
        # Dense: row window. Grouped: number of expert lanes (unused here,
        # the lane set is the dispatch tile range).
        TILE_ROWS = tl.load(arg_ptr + 2)
        scale_col = (N_COLS + 31) // 32

        base = ios.to(tl.uint64)
        x_ptr = tl.load(base.to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        if HAS_GROUPS:
            group_ptr = tl.load((base + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.int64))
            y_off = 24
        elif HAS_WEIGHT:
            w_ptr = tl.load((base + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.float32))
            y_off = 16
        else:
            y_off = 8
        y_ptr = tl.load((base + y_off).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.float8e4nv))
        scale_ptr = tl.load((base + y_off + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.uint8))
        if WRITE_ORIGIN:
            origin_ptr = tl.load((base + y_off + 16).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        if HAS_GROUPS:
            expert_ptr = tl.load((base + y_off + 24).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.int64))

        G: tl.constexpr = BLOCK_N // 32
        cols2d = tl.arange(0, BLOCK_N)

        if HAS_GROUPS:
            lane = tileid
            prev = tl.load(group_ptr + tl.maximum(lane - 1, 0)).to(tl.int32)
            row_lo = tl.maximum(tl.where(lane > 0, prev, 0), 0)
            row_hi = tl.minimum(tl.load(group_ptr + lane).to(tl.int32), M)
            span = tl.maximum(row_hi - row_lo, 0)
        else:
            row_start = tileid * TILE_ROWS
            row_lo = row_start
            row_hi = tl.minimum(row_start + TILE_ROWS, M)
            span = TILE_ROWS

        for row in tl.range(0, span, BLOCK_M):
            rows = row_lo + row + tl.arange(0, BLOCK_M)
            if HAS_GROUPS:
                row_mask = rows < row_hi
            else:
                row_mask = (rows < M) & (rows < row_start + TILE_ROWS)
            if HAS_WEIGHT:
                w = tl.load(w_ptr + rows, mask=row_mask, other=0.0)
            for col in tl.range(0, N_COLS, BLOCK_N):
                cols = col + cols2d
                if N_COLS % BLOCK_N == 0:
                    mask = row_mask[:, None]
                else:
                    mask = row_mask[:, None] & (cols < N_COLS)[None, :]
                offs = rows[:, None] * (2 * N_COLS) + cols[None, :]

                gate = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                up = tl.load(x_ptr + offs + N_COLS, mask=mask, other=0.0).to(tl.float32)

                if HAS_CLAMP:
                    gate = tl.minimum(gate, CLAMP_LIMIT)
                    up = tl.maximum(up, -CLAMP_LIMIT)
                    up = tl.minimum(up, CLAMP_LIMIT)

                y = gate * (1.0 / (1.0 + tl.exp(-gate))) * up
                if HAS_WEIGHT:
                    y = y * w[:, None]

                if WRITE_ORIGIN:
                    tl.store(origin_ptr + rows[:, None] * N_COLS + cols[None, :],
                             y.to(tl.bfloat16), mask=mask)

                # Round the fp32 SwiGLU result to bf16 first, then
                # quantize from the bf16 value.
                value = y.to(tl.bfloat16)

                vbits = value.to(tl.uint16, bitcast=True).to(tl.int32)
                exponents = (vbits >> 7) & 255
                exp_grp = tl.max(tl.reshape(exponents, [BLOCK_M * G, 32]), axis=1)
                exp_grp = tl.reshape(exp_grp, [BLOCK_M, G])
                scale = tl.where(exp_grp == 255, 255,
                                 tl.maximum(exp_grp - 8, 0))
                inverse_bits = tl.where(
                    exp_grp == 0, 0,
                    tl.where(exp_grp == 255, 0x7FC00000, (254 - scale) << 23))
                inverse = inverse_bits.to(tl.int32).to(tl.float32, bitcast=True)

                inv_2d = tl.reshape(
                    tl.expand_dims(inverse, 2) + tl.zeros([1, 1, 32], dtype=tl.float32),
                    [BLOCK_M, BLOCK_N])
                scaled = (value.to(tl.float32) * inv_2d).to(tl.bfloat16).to(tl.float32)
                # Reference satfinite cast: clamp finite values to the E4M3
                # range, preserve NaN groups.
                clipped = tl.where(scaled == scaled,
                                   tl.minimum(tl.maximum(scaled, -448.0), 448.0),
                                   scaled)
                q = clipped.to(tl.float8e4nv)
                tl.store(y_ptr + rows[:, None] * N_COLS + cols[None, :], q, mask=mask)

                gcols = col // 32 + tl.arange(0, G)
                if N_COLS % BLOCK_N == 0:
                    smask = row_mask[:, None]
                else:
                    smask = row_mask[:, None] & (gcols < scale_col)[None, :]
                tl.store(scale_ptr + rows[:, None] * scale_col + gcols[None, :],
                         scale.to(tl.uint8), mask=smask)

        if HAS_GROUPS:
            # Publish this expert lane's completion flag for the downstream
            # grouped matmul (AscendC expert-ready handshake). One-lane
            # one-hot store: single computed-address stores are fragile on
            # the AIGC backend.
            tl.store(expert_ptr + lane + tl.arange(0, 1),
                     tl.full((1,), 1, tl.int64))
