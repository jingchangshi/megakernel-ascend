# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named SwiGLU + microscaling group-quant compute for blade megakernel
# (one Graph node -> one op_id branch). Constexpr params are filled in by the
# matching ``codegen_swiglu_group_quant`` in
# ``models_blade/tasks/swiglu_group_quant.py``; keep the two in sync.

import triton
import triton.language as tl
import triton.extension.buffer.language as bl
import triton.language.extra.cann.extension as al
import triton.language.extra.tla as tla
from triton.language.core import builtin

# Older standalone callers import this host helper from the kernel module.
from ..swiglu_group_quant_config import column_pass as column_pass


# OCP MX scale and reciprocal encodings used by the SIMD path.
MX_BLOCK_SIZE = tl.constexpr(32)
MX_EMAX = tl.constexpr(8)
MX_SCALE_BYTE_NAN = tl.constexpr(255)
BF16_MANT_BITS = tl.constexpr(7)
FP8_E4M3FN_MAX = tl.constexpr(448.0)
BF16_ONE_BITS = tl.constexpr(0x7F00)
BF16_NAN_BITS = tl.constexpr(0x7F81)


@builtin
def _supports_mx_simd(_semantic=None):
    return tl.constexpr(_semantic.builder.options.arch.startswith("Ascend950"))


@builtin
def _mx_init_tla(anchor, _semantic=None):
    from triton._C.libtriton.ascend import ir
    from triton.language.extra.tla.builder import setup_unified_builder

    builder = _semantic.builder
    if not hasattr(builder, "create_simd_group_reduce"):
        setup_unified_builder(builder, ir.tla_builder(anchor.handle.get_context(), builder.options.arch))


@builtin
def _mx_ub(buf, _semantic=None):
    return tla.buffer(buf.handle, tla.buffer_type(tuple(buf.shape), buf.dtype, "ub"))


@triton.jit
def _swiglu_mx_quant_bf16(data, groups, anchor, WIDTH: tl.constexpr):
    """Quantize SwiGLU's contiguous BF16 result in UB, with no GM copy."""
    _mx_init_tla(anchor)
    slots: tl.constexpr = max(128, WIDTH // MX_BLOCK_SIZE)
    source = _mx_ub(bl.to_buffer(data, al.ascend_address_space.UB))
    output_buf = bl.alloc(tl.uint8, [WIDTH], al.ascend_address_space.UB)
    scale_buf = bl.alloc(tl.uint8, [slots], al.ascend_address_space.UB)
    output = _mx_ub(output_buf)
    scale_ub = _mx_ub(scale_buf)
    maxima_ub = tla.alloc((slots,), tl.uint16)
    inverse_ub = tla.alloc((slots,), tl.uint32)

    ids_ub = _mx_ub(bl.to_buffer(tl.arange(0, 128).to(tl.uint16), al.ascend_address_space.UB))
    with tla.scope.simd():
        exp_mask = tla.simd.vdup(0x7F80, tl.uint16)
        low_eight = tla.simd.pset(16, "VL8")
        store_sixteen = tla.simd.pset(16, "VL16")
        lanes = tla.simd.vlds(ids_ub[0])
        even_ids = tla.simd.vshls(lanes, 1)
        odd_ids = tla.simd.vadds(even_ids, 1)
        repeat_eight = tla.simd.vand(lanes, tla.simd.vdup(7, tl.uint16))
        for strip in range(tl.cdiv(groups, 16)):
            first_eight = tla.simd.vdup(0, tl.uint16)
            for half in tl.static_range(2):
                offset = strip * 512 + half * 256
                # Gather the same even and odd values as DINTLV_B16.
                left = tla.simd.vgather(source[offset], even_ids)
                right = tla.simd.vgather(source[offset], odd_ids)
                even = tla.simd.vand(tla.simd.vbitcast(left, "uint16"), exp_mask)
                odd = tla.simd.vand(tla.simd.vbitcast(right, "uint16"), exp_mask)
                reduced = tla.simd.vcgmax(tla.simd.vmax(even, odd))
                if half == 0:
                    first_eight = reduced
                else:
                    high_eight = tla.simd.vselr(reduced, repeat_eight)
                    packed = tla.simd.vsel(low_eight, first_eight, high_eight)
                    tla.simd.vsts(maxima_ub[strip * 16], packed, dist="NORM_B16", mask=store_sixteen)

    with tla.scope.simd():
        zero = tla.simd.vdup(0, tl.uint32)
        emax = tla.simd.vdup(MX_EMAX << BF16_MANT_BITS, tl.uint32)
        bias = tla.simd.vdup(BF16_ONE_BITS, tl.uint32)
        nan = tla.simd.vdup(BF16_NAN_BITS, tl.uint32)
        for strip in range(tl.cdiv(groups, 64)):
            offset = strip * 64
            packed = tla.simd.vlds(maxima_ub[offset], dist="UNPK_B16")
            maxima = tla.simd.vunpack(packed, tl.uint32)
            shared = tla.simd.vsub(tla.simd.vmax(maxima, emax), emax)
            invalid = tla.simd.vcmps(maxima, 0x7F80, op=tla.simd.CMP.EQ)
            scale = tla.simd.vsel(
                invalid, tla.simd.vdup(MX_SCALE_BYTE_NAN, tl.uint32), tla.simd.vshrs(shared, BF16_MANT_BITS))
            inverse = tla.simd.vsel(invalid, nan, tla.simd.vsub(bias, shared))
            inverse = tla.simd.vsel(tla.simd.vcmp(maxima, zero, op=tla.simd.CMP.EQ), zero, inverse)
            tla.simd.vsts(scale_ub[offset], scale, dist="PK4_B32")
            tla.simd.vsts(inverse_ub[offset], tla.simd.vshls(inverse, 16), dist="NORM_B32")

    with tla.scope.simd():
        lanes = tla.simd.vbitcast(tla.simd.vci(0), "uint32")
        group_lanes = tla.simd.vshls(tla.simd.vshrs(lanes, 5), 3)
        # The persistent worker can produce NaN for out-of-range finite
        # inputs even with sat=True. Clamp before the FP8 conversion.
        lower = tla.simd.vdup(-FP8_E4M3FN_MAX, tl.float32)
        upper = tla.simd.vdup(FP8_E4M3FN_MAX, tl.float32)
        invalid_payload = tla.simd.vdup(0, tl.uint32)
        for segment in range(tl.cdiv(groups, 8)):
            reciprocals = tla.simd.vlds(inverse_ub[segment * 8], dist="E2B_B32")
            for part in tl.static_range(4):
                pos = segment * 256 + part * 64
                inverse = tla.simd.vselr(reciprocals, tla.simd.vadds(group_lanes, part * 16))
                values = tla.simd.vlds(source[pos], dist="UNPK_B16")
                # Multiplying by a power of two preserves a BF16 significand.
                # BF16 underflow can only change values that round to FP8 zero.
                scaled = tla.simd.vmul(tla.simd.vcvt(values, tl.float32), tla.simd.vbitcast(inverse, "fp32"))
                scaled = tla.simd.vmin(tla.simd.vmax(scaled, lower), upper)
                fp8 = tla.simd.vcvt(scaled, tl.float8e4nv, sat=True)
                invalid = tla.simd.vcmps(inverse, BF16_NAN_BITS << 16, op=tla.simd.CMP.EQ)
                bits = tla.simd.vsel(invalid, invalid_payload, tla.simd.vbitcast(fp8, "uint32"))
                tla.simd.vsts(output[pos], bits, dist="PK4_B32")

    return bl.to_tensor(output_buf), bl.to_tensor(scale_buf)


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
    HAS_GROUPS: tl.constexpr,
):
    """Quantize one column block of one row block.

    ``x`` rows hold ``[gate | up]`` halves, so x is ``[M, 2*N]`` while y /
    y_origin are ``[M, N]``. The quantization rounds the fp32 SwiGLU result to
    bf16 FIRST; y_origin is that bf16 value, and every 32-column group then
    quantizes from it: the E8M0 scale byte is the group's maximum bf16
    exponent field minus 8 (``floor(log2(amax)) - 8``, biased), with byte 0
    for all-zero/subnormal groups and 255 for non-finite groups. Finite
    scaled values saturate at +/-448 before conversion to E4M3. y_scale
    stores the raw E8M0 bytes (value ``2 ** (byte - 127)``).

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

    denom = 1.0 + tl.exp(-gate)
    if HAS_GROUPS:
        # VFSwiGlu divides the gate before multiplying the up projection.
        y = tl.div_rn(gate, denom) * up + 0.0
    else:
        y = gate * (1.0 / denom) * up
    if HAS_WEIGHT:
        y = y * w[:, None]

    value = y.to(tl.bfloat16)
    if WRITE_ORIGIN:
        tl.store(origin_ptr + rows[:, None] * N_COLS + cols[None, :],
                 value, mask=mask)

    # Use SIMD over complete MX groups in large blocks of 512–2048 columns.
    SIMD_SIZE_OK: tl.constexpr = BLOCK_N >= 512 and BLOCK_N <= 2048 and BLOCK_M * BLOCK_N >= 4096
    if HAS_GROUPS and not COL_TAIL and SIMD_SIZE_OK and _supports_mx_simd():
        # Each row contains complete MX groups. The SIMD helper consumes the
        # BF16 origin in UB and avoids expanding reciprocals to a row-wide tensor.
        # The registered AscendC SwiGLU emits a zero payload for NaN scale groups.
        q_bits, scales = _swiglu_mx_quant_bf16(
            tl.reshape(value, [BLOCK_M * BLOCK_N]),
            BLOCK_M * G, x_ptr, BLOCK_M * BLOCK_N)
        q = tl.reshape(q_bits, [BLOCK_M, BLOCK_N]).to(tl.float8e4nv, bitcast=True)
        scale = tl.reshape(scales, [BLOCK_M, G])
    else:
        exponents = value.to(tl.uint16, bitcast=True) & 0x7F80
        exp_grp = tl.max(tl.reshape(exponents, [BLOCK_M * G, 32]), axis=1)
        exp_grp = tl.reshape(exp_grp.to(tl.int32) >> 7, [BLOCK_M, G])
        scale = tl.where(exp_grp == 255, 255, tl.maximum(exp_grp - 8, 0))
        inverse_bits = tl.where(
            exp_grp == 0, 0,
            tl.where(exp_grp == 255, 0x7FC00000, (254 - scale) << 23))
        inverse = inverse_bits.to(tl.int32).to(tl.float32, bitcast=True)

        inv_2d = tl.reshape(
            tl.expand_dims(inverse, 2) + tl.zeros([1, 1, 32], dtype=tl.float32),
            [BLOCK_M, BLOCK_N])
        scaled = (value.to(tl.float32) * inv_2d).to(tl.bfloat16).to(tl.float32)
        # A non-finite group uses a NaN inverse for all 32 values. Match
        # AscendC's zero payload for grouped calls; dense keeps its NaNs.
        clipped = tl.where(scaled == scaled,
                           tl.minimum(tl.maximum(scaled, -448.0), 448.0),
                           0.0 if HAS_GROUPS else scaled)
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
    """Dense TD row window, with optional weight and clamp."""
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
                WRITE_ORIGIN=WRITE_ORIGIN, HAS_GROUPS=False)
        if BLOCK_N_TAIL > 0:
            swiglu_group_quant_cols(
                x_ptr, y_ptr, scale_ptr, origin_ptr, rows, row_mask, w, N_FULL,
                N_COLS=N_COLS, SCALE_COL=SCALE_COL, BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N_TAIL,
                COL_TAIL=(N_FULL + BLOCK_N_TAIL > N_COLS),
                HAS_WEIGHT=HAS_WEIGHT, HAS_CLAMP=HAS_CLAMP,
                CLAMP_LIMIT=CLAMP_LIMIT, WRITE_ORIGIN=WRITE_ORIGIN,
                HAS_GROUPS=False)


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
    """Group active experts by ordinal modulo tilecnt, as in AscendC.

    Grouped dependency ports expert_depend/expert have no device data access.
    The standalone dense TD entry retains its separate TILE_ROWS ABI.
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
            row_factor = tl.load(arg_ptr + 3)
            want = tileid.to(tl.int32)
            active = tl.full((), 0, tl.int32)
            prev = tl.full((), 0, tl.int64)
            # At most M - prev non-empty experts remain. Stop once this
            # tile's next active ordinal cannot exist, including after prev == M.
            lane = tl.full((), 0, tl.int32)
            while (lane < tile_arg) & (want - active < M - prev):
                cur = tl.load(group_ptr + lane)
                if cur > prev:
                    if active == want:
                        swiglu_group_quant_expert_rows(
                            x_ptr, y_ptr, scale_ptr, origin_ptr, prev.to(tl.int32),
                            tl.minimum(cur, M).to(tl.int32), row_factor,
                            N_COLS, SCALE_COL, BLOCK_M, BLOCK_N, N_FULL, BLOCK_N_TAIL)
                        want += tilecnt
                    active += 1
                prev = cur
                lane += 1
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


@triton.jit
def swiglu_group_quant_expert_rows(
    x_ptr, y_ptr, scale_ptr, origin_ptr, start, end, row_factor,
    N_COLS: tl.constexpr,
    SCALE_COL: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    N_FULL: tl.constexpr, BLOCK_N_TAIL: tl.constexpr,
):
    for window in tl.range(start, end, row_factor):
        limit = tl.minimum(window + row_factor, end)
        row = window
        while row < limit:
            if BLOCK_M >= 4 and limit - row <= BLOCK_M // 2:
                # A six-row AscendC window uses a 4-row block and a 2-row
                # tail. Short experts can use the same smaller block.
                swiglu_group_quant_expert_block(
                    x_ptr, y_ptr, scale_ptr, origin_ptr, row, limit, N_COLS,
                    SCALE_COL, BLOCK_M // 2, BLOCK_N, N_FULL, BLOCK_N_TAIL)
            else:
                swiglu_group_quant_expert_block(
                    x_ptr, y_ptr, scale_ptr, origin_ptr, row, limit, N_COLS,
                    SCALE_COL, BLOCK_M, BLOCK_N, N_FULL, BLOCK_N_TAIL)
            row += BLOCK_M


@triton.jit
def swiglu_group_quant_expert_block(
    x_ptr, y_ptr, scale_ptr, origin_ptr, row, limit,
    N_COLS: tl.constexpr, SCALE_COL: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, N_FULL: tl.constexpr,
    BLOCK_N_TAIL: tl.constexpr,
):
    rows = row + tl.arange(0, BLOCK_M)
    row_mask = rows < limit
    # The registered AscendC tiler always emits a single logical D window.
    # Specialize the common 1024+64 case without a runtime column loop.
    if N_FULL == BLOCK_N:
        swiglu_group_quant_cols(
            x_ptr, y_ptr, scale_ptr, origin_ptr, rows, row_mask, 0, 0,
            N_COLS, SCALE_COL, BLOCK_M, BLOCK_N, False, False, False, 0.0, True, True)
    elif N_FULL > BLOCK_N:
        for col in tl.range(0, N_FULL, BLOCK_N):
            swiglu_group_quant_cols(
                x_ptr, y_ptr, scale_ptr, origin_ptr, rows, row_mask, 0, col,
                N_COLS, SCALE_COL, BLOCK_M, BLOCK_N, False, False, False, 0.0, True, True)
    if BLOCK_N_TAIL:
        swiglu_group_quant_cols(
            x_ptr, y_ptr, scale_ptr, origin_ptr, rows, row_mask, 0, N_FULL,
            N_COLS, SCALE_COL, BLOCK_M, BLOCK_N_TAIL,
            N_FULL + BLOCK_N_TAIL > N_COLS, False, False, 0.0, True, True)
