# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named SwiGLU + microscaling group-quant compute for blade megakernel
# (one Graph node -> one op_id branch). Constexpr params are filled in by the
# matching ``codegen_swiglu_group_quant`` in
# ``models_blade/tasks/swiglu_group_quant.py``; keep the two in sync.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


_MX_GROUP = 32


def column_pass(cols: int, block_n: int) -> tuple[int, int]:
    """Return ``(N_FULL, BLOCK_N_TAIL)`` for one ``dFactor`` column pass.

    The vendor tiling keeps the whole output width in one pass
    (``dFactor == splitD``, ``dLoop == 1``). A compiled block is a
    power-of-two ``tl.arange`` extent, so the pass is ``cols // block_n``
    uniform ``block_n`` blocks plus, when the width is not a multiple, one
    power-of-two tail block (``0`` when it divides exactly) that masks the
    columns past ``cols``.

    Every block is a whole number of 32-element microscaling groups, so no
    group is ever split across two blocks; the same floor applies to the
    tail, whose block therefore stays at least one group wide (a 1-column
    tail would compile to ``G = BLOCK_N // 32 == 0`` and cannot be shaped).
    The surplus columns are masked by ``cols < N_COLS``, never stored.

    This is a host helper: the two codegens bake its result into the kernel
    as ``N_FULL``/``BLOCK_N_TAIL`` constexprs and the tiling specs use it for
    ``estimate_work``; the JIT kernel itself never calls it.
    """
    full = (int(cols) // int(block_n)) * int(block_n)
    tail = int(cols) - full
    if not tail:
        return full, 0
    return full, max(1 << (tail - 1).bit_length(), _MX_GROUP)


@triton.jit
def swiglu_group_quant_cols(
    x_ptr,
    y_ptr,
    scale_ptr,
    origin_ptr,
    rows,
    row_mask,
    w,
    col,
    N_COLS: tl.constexpr,
    SCALE_COL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    COL_TAIL: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    CLAMP_LIMIT: tl.constexpr,
    WRITE_ORIGIN: tl.constexpr,
):
    """Quantize one column block of one row block.

    ``x`` rows hold ``[gate | up]`` halves, so x is ``[M, 2*N]`` while y /
    y_origin are ``[M, N]``. The quantization rounds the fp32 SwiGLU result to
    bf16 FIRST; y_origin is that bf16 value, and every 32-column group then
    quantizes from it: the E8M0 scale byte is the group's maximum bf16
    exponent field minus 8 (``floor(log2(amax)) - 8``, biased), with byte 0
    for all-zero/subnormal groups and 255 for non-finite groups. The scaled
    product is rounded through bf16 again, saturates at +/-448 (NaN passes
    through), and casts to E4M3. y_scale stores the raw E8M0 bytes (value
    ``2 ** (byte - 127)``).

    ``COL_TAIL`` marks the one block the width may not divide evenly; only
    that block needs the column mask.
    """
    G: tl.constexpr = BLOCK_N // 32
    cols = col + tl.arange(0, BLOCK_N)
    if COL_TAIL:
        mask = row_mask[:, None] & (cols < N_COLS)[None, :]
    else:
        mask = row_mask[:, None]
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

    # Round the fp32 SwiGLU result to bf16 first, then quantize from the
    # bf16 value.
    value = y.to(tl.bfloat16)

    vbits = value.to(tl.uint16, bitcast=True).to(tl.int32)
    exponents = (vbits >> 7) & 255
    exp_grp = tl.max(tl.reshape(exponents, [BLOCK_M * G, 32]), axis=1)
    exp_grp = tl.reshape(exp_grp, [BLOCK_M, G])
    scale = tl.where(exp_grp == 255, 255, tl.maximum(exp_grp - 8, 0))
    inverse_bits = tl.where(
        exp_grp == 0, 0,
        tl.where(exp_grp == 255, 0x7FC00000, (254 - scale) << 23))
    inverse = inverse_bits.to(tl.int32).to(tl.float32, bitcast=True)

    inv_2d = tl.reshape(
        tl.expand_dims(inverse, 2) + tl.zeros([1, 1, 32], dtype=tl.float32),
        [BLOCK_M, BLOCK_N])
    scaled = (value.to(tl.float32) * inv_2d).to(tl.bfloat16).to(tl.float32)
    # Reference satfinite cast: clamp finite values to the E4M3 range,
    # preserve NaN groups.
    clipped = tl.where(scaled == scaled,
                       tl.minimum(tl.maximum(scaled, -448.0), 448.0),
                       scaled)
    q = clipped.to(tl.float8e4nv)
    tl.store(y_ptr + rows[:, None] * N_COLS + cols[None, :], q, mask=mask)

    gcols = col // 32 + tl.arange(0, G)
    if COL_TAIL:
        smask = row_mask[:, None] & (gcols < SCALE_COL)[None, :]
    else:
        smask = row_mask[:, None]
    tl.store(scale_ptr + rows[:, None] * SCALE_COL + gcols[None, :],
             scale.to(tl.uint8), mask=smask)


@triton.jit
def swiglu_group_quant_rows(
    x_ptr,
    y_ptr,
    scale_ptr,
    origin_ptr,
    w_ptr,
    row_lo,
    row_hi,
    span,
    N_COLS: tl.constexpr,
    SCALE_COL: tl.constexpr,
    N_FULL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_N_TAIL: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    CLAMP_LIMIT: tl.constexpr,
    WRITE_ORIGIN: tl.constexpr,
):
    """One row window: ``ceil(span / BLOCK_M)`` row blocks, one column pass each.

    This is the vendor kernel's ``rowLoopOfExpert`` x ``dLoop`` nest
    (``BLOCK_M`` plays ``rowFactor``, the column blocks are the single
    ``dFactor`` pass split at power-of-two widths). ``row_hi`` is exclusive
    and masks the tail, so a lane's real row count only shrinks the masked
    extent, not the trip count.
    """
    for row in tl.range(0, span, BLOCK_M):
        rows = row_lo + row + tl.arange(0, BLOCK_M)
        row_mask = rows < row_hi
        if HAS_WEIGHT:
            w = tl.load(w_ptr + rows, mask=row_mask, other=0.0)
        else:
            w = tl.zeros([BLOCK_M], dtype=tl.float32)
        for col in tl.range(0, N_FULL, BLOCK_N):
            swiglu_group_quant_cols(
                x_ptr, y_ptr, scale_ptr, origin_ptr, rows, row_mask, w, col,
                N_COLS=N_COLS, SCALE_COL=SCALE_COL, BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N, COL_TAIL=False, HAS_WEIGHT=HAS_WEIGHT,
                HAS_CLAMP=HAS_CLAMP, CLAMP_LIMIT=CLAMP_LIMIT,
                WRITE_ORIGIN=WRITE_ORIGIN)
        if BLOCK_N_TAIL > 0:
            swiglu_group_quant_cols(
                x_ptr, y_ptr, scale_ptr, origin_ptr, rows, row_mask, w, N_FULL,
                N_COLS=N_COLS, SCALE_COL=SCALE_COL, BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N_TAIL,
                COL_TAIL=(N_FULL + BLOCK_N_TAIL > N_COLS),
                HAS_WEIGHT=HAS_WEIGHT, HAS_CLAMP=HAS_CLAMP,
                CLAMP_LIMIT=CLAMP_LIMIT, WRITE_ORIGIN=WRITE_ORIGIN)


@triton.jit
def swiglu_group_quant_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    N_FULL: tl.constexpr,
    BLOCK_N_TAIL: tl.constexpr,
    CLAMP_LIMIT: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WRITE_ORIGIN: tl.constexpr,
    HAS_GROUPS: tl.constexpr,
    N_COLS: tl.constexpr,
):
    """Fused SwiGLU + microscaling group quant (Ascend ops::swiglu_group_quant).

    Tile geometry follows the vendor tiling (``SwigluGroupQuantTilingData``):
    a dispatched tile runs the vendor's ``rowLoopOfExpert`` x ``dLoop`` nest
    with ``BLOCK_M`` standing in for ``rowFactor`` and the column blocks for
    the single ``dFactor == splitD`` pass. What is left is how a tile picks
    its rows:

    ``HAS_GROUPS`` selects the grouped (expert-lane) entry used by the MoE
    layer instead of the dense row window:

    * ios layout becomes ``[x, group_list, expert_depend]`` in and
      ``[y, y_scale, y_origin, expert]`` out (no per-row weight);
    * a dispatched tile is one of the vendor's ``expertTileCount`` tiles
      (``tilecnt``), and lanes are striped like the vendor kernel's
      ``Process``: the vendor counts only non-empty experts, so tile ``t``
      takes the active lanes ``t, t + tilecnt, ...``. Rows come from the
      int64 cumulative ``group_list`` (``[group_list[t-1], group_list[t])``
      in K-major expanded order), so an inactive lane is a zero-length
      window;
    * ``expert_depend`` is the producer's per-expert ready mask. Cross-op
      ordering is owned by the tile graph, so the lane always computes;
      ``expert[lane] = 1`` publishes this stage's per-expert completion flag
      for the downstream grouped matmul (AscendC expert-ready handshake).

    The dense entry keeps the row window in ``args[2]`` (``TILE_ROWS``): the
    vendor runs its dense form as one tile over all rows (``ProcessRows(0,
    bs)``), because its parallelism is the expert lane; the megakernel splits
    the same rows across dispatch tiles instead.
    """
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        # Dense: row window. Grouped: expert lane count (lanes are striped
        # across the dispatch, see the docstring).
        tile_arg = tl.load(arg_ptr + 2)
        SCALE_COL: tl.constexpr = (N_COLS + 31) // 32

        base = ios.to(tl.uint64)
        x_ptr = tl.load(base.to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.bfloat16))
        if HAS_GROUPS:
            group_ptr = tl.load((base + 8).to(tl.pointer_type(tl.int64))).to(
                tl.pointer_type(tl.int64))
            w_ptr = x_ptr
            y_off = 24
        elif HAS_WEIGHT:
            w_ptr = tl.load((base + 8).to(tl.pointer_type(tl.int64))).to(
                tl.pointer_type(tl.float32))
            y_off = 16
        else:
            w_ptr = x_ptr
            y_off = 8
        y_ptr = tl.load((base + y_off).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.float8e4nv))
        scale_ptr = tl.load((base + y_off + 8).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.uint8))
        if WRITE_ORIGIN:
            origin_ptr = tl.load((base + y_off + 16).to(
                tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        else:
            origin_ptr = x_ptr
        if HAS_GROUPS:
            expert_ptr = tl.load((base + y_off + 24).to(
                tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.int64))

        if HAS_GROUPS:
            # Vendor Process(): a tile stripes the *active* experts.  The
            # vendor skips zero-length lanes before counting them, so tile
            # `tileid` of `tilecnt` takes the active lanes tileid,
            # tileid + tilecnt, ...  Scanning lanes this way keeps the work
            # balanced when only a few experts hold rows.  The scan is
            # branch-free: a lane the tile does not own gets span 0 and
            # computes nothing.
            lanes = tile_arg
            # Loop-carried scalars start typed: Triton wants the carried type
            # to stay stable across iterations.
            zero = tl.full((), 0, tl.int32)
            want = zero + tileid
            active = zero
            prev = zero
            for lane in tl.range(0, lanes):
                cur = tl.load(group_ptr + lane).to(tl.int32)
                nonempty = cur > prev
                mine = nonempty & (active == want)
                row_lo = tl.where(mine, prev, 0)
                row_hi = tl.minimum(cur, M)
                span = tl.where(mine, tl.maximum(row_hi - row_lo, 0), 0)
                swiglu_group_quant_rows(
                    x_ptr, y_ptr, scale_ptr, origin_ptr, w_ptr,
                    row_lo, row_hi, span,
                    N_COLS=N_COLS, SCALE_COL=SCALE_COL, N_FULL=N_FULL,
                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                    BLOCK_N_TAIL=BLOCK_N_TAIL, HAS_WEIGHT=HAS_WEIGHT,
                    HAS_CLAMP=HAS_CLAMP, CLAMP_LIMIT=CLAMP_LIMIT,
                    WRITE_ORIGIN=WRITE_ORIGIN)
                want = tl.where(mine, want + tilecnt, want)
                active = active + tl.where(nonempty, 1, 0)
                prev = cur
                # Publish this lane's completion flag for the downstream
                # grouped matmul (AscendC expert-ready handshake).  The flags
                # stay a partition of the lane index -- one writer per lane,
                # empty lanes included -- so the tensor is unchanged.  One-lane
                # one-hot stores: single computed-address stores are fragile on
                # the AIGC backend.
                tl.store(
                    expert_ptr + lane + tl.arange(0, 1),
                    tl.full((1,), 1, tl.int64),
                    mask=(tl.arange(0, 1) >= 0) & (lane % tilecnt == tileid))
        else:
            row_start = tileid * tile_arg
            row_lo = row_start
            row_hi = tl.minimum(row_start + tile_arg, M)
            swiglu_group_quant_rows(
                x_ptr, y_ptr, scale_ptr, origin_ptr, w_ptr,
                row_lo, row_hi, tile_arg,
                N_COLS=N_COLS, SCALE_COL=SCALE_COL, N_FULL=N_FULL,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                BLOCK_N_TAIL=BLOCK_N_TAIL, HAS_WEIGHT=HAS_WEIGHT,
                HAS_CLAMP=HAS_CLAMP, CLAMP_LIMIT=CLAMP_LIMIT,
                WRITE_ORIGIN=WRITE_ORIGIN)
