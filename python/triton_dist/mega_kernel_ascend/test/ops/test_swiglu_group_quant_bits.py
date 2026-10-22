# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Bit-level checks for the swiglu_group_quant quantization algorithms.
# Pure stdlib: no NPU, triton, or torch required, so it runs on any machine.
#
# The kernel quantizes from the bf16-rounded SwiGLU result: per
# 32-column group take the maximum bf16
# exponent field as the scale byte minus 8 (byte 0 for all-zero/subnormal
# groups, 255 for non-finite groups), multiply by the power-of-two inverse,
# round the product through bf16 again, saturate at +/-448 (NaN preserved)
# and cast to E4M3.
#
# Verifies, against exact Fraction-arithmetic references:
#   1. the kernel's fp32 -> E4M3FN round-to-nearest-even byte conversion
#      (subnormals, ties-to-even, saturation at 448, signed zero, inf, NaN)
#   2. the scale byte: max bf16 exponent field - 8, with the 0 / 255 specials
#   3. the power-of-two inverse scale bits
#   4. a full scalar simulation of swiglu_group_quant_compute vs the
#      reference pipeline (swiglu, clamp, weight, bf16 rounding, group scale,
#      bf16-rounded scaled product, satfinite, quant)
# on random sweeps and hand-picked edge cases.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_swiglu_group_quant_bits
# (on machines without torch, run the file directly instead:
#   python3 python/triton_dist/mega_kernel_ascend/test/ops/test_swiglu_group_quant_bits.py)

import math
import random
import struct
from fractions import Fraction


def f32(x):
    """Round a python number to fp32."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bits_of_f32(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_of_bits(b):
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def bf16_bits_to_f32(b):
    return f32_of_bits((b & 0xFFFF) << 16)


def f32_to_bf16_bits(x):
    """Round fp32 to bf16 bits (round-to-nearest-even)."""
    bits = bits_of_f32(x)
    lower = bits & 0xFFFF
    upper = bits >> 16
    if lower > 0x8000 or (lower == 0x8000 and (upper & 1)):
        upper += 1
    return upper & 0xFFFF


def f32_sat(x):
    """Round to fp32, mapping out-of-range magnitudes to +/-inf like hardware."""
    try:
        return f32(x)
    except OverflowError:
        return float("inf") if x > 0 else float("-inf")


# --------------------------------------------------------------------------
# Exact references (Fraction arithmetic over the E4M3FN value grid).
_E4M3_FINITE = {}
for _e in range(16):
    for _m in range(8):
        if _e == 15 and _m == 7:
            continue  # NaN slot
        if _e == 0:
            _E4M3_FINITE[(_e, _m)] = Fraction(_m, 1) * Fraction(1, 512)
        else:
            _E4M3_FINITE[(_e, _m)] = (
                Fraction(1) + Fraction(_m, 8)) * Fraction(2) ** (_e - 7)


def exact_e4m3_bits(f):
    """Nearest-representable E4M3FN byte, ties to even mantissa, saturated."""
    if isinstance(f, float) and math.isnan(f):
        return 0x7F
    sign = 0x80 if (f < 0 or (isinstance(f, float)
                              and math.copysign(1.0, f) < 0)) else 0
    if isinstance(f, float) and math.isinf(f):
        return sign | 0x7E
    a = abs(Fraction(f))
    best = None
    for (e, m), val in _E4M3_FINITE.items():
        key = (abs(a - val), m & 1)
        if best is None or key < best[0]:
            best = (key, (e, m))
    e, m = best[1]
    return sign | (e << 3) | m


def spec_scale_byte(group_abs_max):
    """Reference scale byte from the group's max |value| (exact Fraction).

    Non-finite groups -> 255; all-zero/subnormal groups (bf16 exponent
    field 0) -> 0; otherwise floor(log2(amax)) - 8 + 127.
    """
    if isinstance(group_abs_max, float):
        if math.isnan(group_abs_max):
            return 255
        if math.isinf(group_abs_max):
            return 255
    a = Fraction(group_abs_max)
    if a == 0:
        return 0
    k = math.frexp(float(a))[1] - 1  # floor(log2(a)), exact for exact floats
    # kernel: max(exp_field - 8, 0) with exp_field = floor(log2) + 127
    return max(k + 119, 0)


def spec_inverse_scale(scale_byte, exp_max):
    """Exact inverse for the given scale byte / group exponent field."""
    if exp_max == 0:
        return Fraction(0)
    if exp_max == 255:
        return float("nan")
    return Fraction(2) ** (127 - scale_byte)


# --------------------------------------------------------------------------
# Scalar ports of the Triton kernel's branch-free algorithms; keep in sync
# with kernels/swiglu_group_quant.py.
def algo_e4m3_bits(x):
    bits = bits_of_f32(f32(x))
    sgn = (bits >> 31) & 1
    ef = (bits >> 23) & 0xFF
    man = bits & 0x007FFFFF

    t = ef - 120
    normal = 0 < t <= 15
    sub = -23 <= t <= 0

    shift = min(max((20 if normal else 21 - t), 20), 31)
    src = man if normal else (man | 0x00800000)

    m1 = shift - 1
    shifted = src >> m1
    round_bit = shifted & 1
    sticky = 1 if src != (shifted << m1) else 0

    rm = (src >> shift) & 7
    rm = rm + (round_bit & (sticky | (rm & 1)))
    carry = 1 if rm > 7 else 0
    rm &= 7
    re = (t if normal else 0) + carry
    nan_slot = 1 if (re == 15 and rm == 7) else 0
    sat = 1 if t > 15 else (1 if re > 15 else nan_slot)
    body = 0x7E if sat else ((re << 3) | rm)
    if t < -23:
        body = sgn << 7
    res = (sgn << 7) | body
    if ef == 0xFF and man != 0:
        res = 0x7F
    return res


def algo_scale_byte(exp_max):
    """Kernel port: scale byte from the group's max bf16 exponent field."""
    return 255 if exp_max == 255 else max(exp_max - 8, 0)


def algo_inverse_scale(exp_max, scale_byte):
    """Kernel port: inverse-scale bits ((254 - scale) << 23 with specials)."""
    if exp_max == 0:
        return f32_of_bits(0)
    if exp_max == 255:
        return f32_of_bits(0x7FC00000)
    return f32_of_bits(((254 - scale_byte) << 23) & 0xFFFFFFFF)


def bf16_exp_field(bf16_bits):
    return (bf16_bits >> 7) & 0xFF


# --------------------------------------------------------------------------
def test_e4m3_round_trip_over_all_bytes():
    """Decoding every finite byte and re-encoding must reproduce the byte."""
    for byte in range(256):
        e, m = (byte >> 3) & 0xF, byte & 0x7
        if e == 15 and m == 7:
            continue
        if byte & 0x7F == 0x7F and byte != 0xFF:
            continue  # 0x7F/0xFF payload decodes to NaN by convention
        val = float(_E4M3_FINITE[(e, m)])
        if byte & 0x80:
            val = -val
        got = algo_e4m3_bits(val)
        assert got == byte, f"round-trip byte {byte:#04x}: got {got:#04x}"


def test_e4m3_against_exact_reference():
    rng = random.Random(20260921)
    for _ in range(60000):
        raw = rng.getrandbits(32)
        x = f32_of_bits(raw)
        if math.isnan(x):
            continue
        assert algo_e4m3_bits(x) == exact_e4m3_bits(x), f"x={x!r} ({raw:#010x})"


def test_e4m3_edges():
    two = lambda k: f32(2.0 ** k)
    cases = [0.0, -0.0, two(-9), -two(-9), two(-10), -two(-10),
             f32(two(-10) + two(-24)), two(-23), two(0), two(7), two(8),
             448.0, -448.0, 464.0, -464.0, 465.0, 449.0, 452.0, 470.0,
             480.0, 500.0, 240.0, 250.0, 256.0, 272.0, 288.0, 300.0,
             1.0625, 1.1875, 7.5 * two(-9), 7.0 * two(-9), two(-126),
             f32(1e-40), float("inf"), float("-inf"), float("nan")]
    for x in cases:
        if math.isnan(x):
            assert algo_e4m3_bits(x) == 0x7F
            continue
        assert algo_e4m3_bits(x) == exact_e4m3_bits(x), f"edge x={x!r}"
    assert algo_e4m3_bits(float("inf")) == 0x7E
    assert algo_e4m3_bits(float("-inf")) == 0xFE
    assert algo_e4m3_bits(448.0) == 0x7E and algo_e4m3_bits(-448.0) == 0xFE
    assert algo_e4m3_bits(464.0) == 0x7E
    assert algo_e4m3_bits(two(-10)) == 0x00
    assert algo_e4m3_bits(f32(two(-10) + two(-24))) == 0x01
    assert algo_e4m3_bits(0.0) == 0x00 and algo_e4m3_bits(-0.0) == 0x80
    assert algo_e4m3_bits(f32(1e-40)) == 0x00


def test_scale_byte_against_exact_reference():
    """Max bf16 exponent field - 8 must equal floor(log2(amax)) - 8 + 127."""
    rng = random.Random(20260922)
    for _ in range(60000):
        group = []
        for _ in range(32):
            raw = rng.getrandbits(16)
            exp_field = (raw >> 7) & 0xFF
            if exp_field == 0 or exp_field == 255:
                raw = (raw & 0x8000) | (rng.randrange(1, 255) << 7) \
                    | rng.getrandbits(7)
            group.append(raw & 0xFFFF)
        exp_max = max(bf16_exp_field(b) for b in group)
        got = algo_scale_byte(exp_max)
        amax = max(abs(bf16_bits_to_f32(b)) for b in group)
        want = spec_scale_byte(amax)
        assert got == want, (
            f"exp_max={exp_max} amax={amax!r}: {got} != {want}")
        if exp_max not in (0, 255):
            inv = algo_inverse_scale(exp_max, got)
            want_inv = f32(2.0 ** (127 - got))
            assert inv == want_inv, (inv, want_inv)


def test_scale_byte_edges():
    # all-zero / all-subnormal group -> byte 0, zero inverse
    assert algo_scale_byte(0) == 0
    assert algo_inverse_scale(0, 0) == 0.0
    # non-finite group -> byte 255, NaN inverse
    assert algo_scale_byte(255) == 255
    inv = algo_inverse_scale(255, 255)
    assert math.isnan(inv)
    # exact powers of two: floor(log2(2**k)) - 8 + 127 == k - 8 + 127
    for k in (-6, 0, 1, 8, 20, 100):
        v = bf16_bits_to_f32((k + 127) << 7)
        exp_max = bf16_exp_field((k + 127) << 7)
        assert algo_scale_byte(exp_max) == spec_scale_byte(abs(v))
        assert algo_scale_byte(exp_max) == max(k + 119, 0)
    # a value just below a power of two keeps the same exponent field
    v = bf16_bits_to_f32((0 + 127 << 7) | 0x7F)  # (1 - 2**-7) * 2**0
    assert bf16_exp_field((127 << 7) | 0x7F) == 127
    assert algo_scale_byte(127) == spec_scale_byte(abs(v))
    # the largest normal bf16 (exp field 254) and its byte
    assert algo_scale_byte(254) == 246
    assert algo_scale_byte(254) == spec_scale_byte(
        abs(bf16_bits_to_f32(254 << 7)))


# --------------------------------------------------------------------------
# Full scalar simulation of swiglu_group_quant_compute vs the exact pipeline.
def sigmoid_f32(x):
    try:
        e = f32(math.exp(-x))
    except OverflowError:
        e = float("inf")
    return f32(1.0 / f32(1.0 + e))


def simulate_kernel(x_bf16_rows, weight=None, clamp_limit=0.0, block_n=256):
    """Mirror of the Triton kernel body in scalar ops.

    Rows use the kernel's ``[gate | up]`` split (gate = row[c],
    up = row[half + c]) and column-major groups of 32 on the OUTPUT index,
    exactly like ``swiglu_group_quant_compute``. Returns (y_bytes, scale
    bytes, origin bf16 bits), columns padded to groups * 32.
    """
    rows = len(x_bf16_rows)
    half = len(x_bf16_rows[0]) // 2
    groups = (half + 31) // 32
    scale_col = groups
    y = [[0] * (groups * 32) for _ in range(rows)]
    scale = [[0] * scale_col for _ in range(rows)]
    origin = [[0] * (groups * 32) for _ in range(rows)]
    for r in range(rows):
        for g0 in range(0, half, block_n):
            for g in range(g0 // 32, min(g0 // 32 + block_n // 32, groups)):
                values = []  # bf16 bit patterns of the rounded swiglu result
                for i in range(32):
                    c = g * 32 + i
                    if c >= half:
                        values.append(0)
                        continue
                    gate = bf16_bits_to_f32(x_bf16_rows[r][c])
                    up = bf16_bits_to_f32(x_bf16_rows[r][half + c])
                    if clamp_limit != 0.0:
                        gate = f32(min(gate, clamp_limit))
                        up = f32(min(up, clamp_limit))
                        up = f32(max(up, -clamp_limit))
                    yv = f32(f32(gate * sigmoid_f32(gate)) * up)
                    if weight is not None:
                        yv = f32(yv * weight[r])
                    vbits = f32_to_bf16_bits(yv)
                    values.append(vbits)
                    origin[r][c] = vbits
                exp_max = max(bf16_exp_field(v) for v in values)
                scale_byte = algo_scale_byte(exp_max)
                scale[r][g] = scale_byte & 0xFF
                inv = algo_inverse_scale(exp_max, scale_byte)
                for i in range(32):
                    c = g * 32 + i
                    if c >= half:
                        continue
                    v = bf16_bits_to_f32(values[i])
                    if math.isnan(inv):
                        scaled = float("nan")
                    else:
                        scaled = bf16_bits_to_f32(
                            f32_to_bf16_bits(f32_sat(v * inv)))
                    if math.isnan(scaled):
                        clipped = scaled
                    else:
                        clipped = min(max(scaled, -448.0), 448.0)
                    y[r][c] = algo_e4m3_bits(clipped)
    return y, scale, origin


def exact_quant_group(values):
    """Reference quantization of one group's bf16 values via Fractions."""
    exp_max = max(bf16_exp_field(v) for v in values)
    scale_byte = algo_scale_byte(exp_max)
    inv = spec_inverse_scale(scale_byte, exp_max)
    out = []
    for v in values:
        val = bf16_bits_to_f32(v)
        if isinstance(inv, float) and math.isnan(inv):
            scaled = float("nan")
        else:
            product = Fraction(val) * inv
            if product == 0:
                # Fraction drops the sign of -0.0; keep it like the hardware.
                scaled = 0.0 if math.copysign(1.0, val) > 0 else -0.0
            elif abs(product) >= Fraction(2) ** 128:
                scaled = float("inf") if product > 0 else float("-inf")
            else:
                scaled = float(product)
            scaled = bf16_bits_to_f32(f32_to_bf16_bits(f32(scaled)))
        if isinstance(scaled, float) and math.isnan(scaled):
            clipped = scaled
        else:
            clipped = min(max(scaled, -448.0), 448.0)
        out.append(exact_e4m3_bits(clipped))
    return scale_byte, out


def simulate_reference(x_bf16_rows, weight=None, clamp_limit=0.0):
    rows = len(x_bf16_rows)
    half = len(x_bf16_rows[0]) // 2
    groups = (half + 31) // 32
    y = [[0] * (groups * 32) for _ in range(rows)]
    scale = [[0] * groups for _ in range(rows)]
    origin = [[0] * (groups * 32) for _ in range(rows)]
    for r in range(rows):
        for g in range(groups):
            values = []
            for i in range(32):
                c = g * 32 + i
                if c >= half:
                    values.append(0)
                    continue
                gate = bf16_bits_to_f32(x_bf16_rows[r][c])
                up = bf16_bits_to_f32(x_bf16_rows[r][half + c])
                if clamp_limit != 0.0:
                    gate = f32(min(gate, clamp_limit))
                    up = f32(min(up, clamp_limit))
                    up = f32(max(up, -clamp_limit))
                yv = f32(f32(gate * sigmoid_f32(gate)) * up)
                if weight is not None:
                    yv = f32(yv * weight[r])
                vbits = f32_to_bf16_bits(yv)
                values.append(vbits)
                origin[r][c] = vbits
            scale_byte, qbits = exact_quant_group(values)
            scale[r][g] = scale_byte
            for i in range(32):
                c = g * 32 + i
                if c < half:
                    y[r][c] = qbits[i]
    return y, scale, origin


def random_bf16_rows(rng, rows, half, scale_exp=0):
    out = []
    for _ in range(rows):
        row = []
        for _ in range(2 * half):
            sign = rng.getrandbits(1) << 15
            exp = rng.randrange(100 + scale_exp, 135 + scale_exp)
            man = rng.getrandbits(7)
            row.append(sign | (exp << 7) | man)
        out.append(row)
    return out


def test_pipeline_simulation_matches_reference():
    rng = random.Random(424242)
    shapes = [(4, 64, 0), (3, 50, 0), (2, 96, 2), (5, 32, -4), (1, 256, 1)]
    for rows, half, sexp in shapes:
        x = random_bf16_rows(rng, rows, half, sexp)
        k_y, k_s, k_o = simulate_kernel(x)
        r_y, r_s, r_o = simulate_reference(x)
        assert k_y == r_y and k_s == r_s and k_o == r_o, (
            f"mismatch at rows={rows} half={half}")

    x = random_bf16_rows(rng, 4, 128, 4)
    weight = [f32(rng.random() + 0.5) for _ in range(4)]
    k_y, k_s, k_o = simulate_kernel(x, weight=weight)
    r_y, r_s, r_o = simulate_reference(x, weight=weight)
    assert k_y == r_y and k_s == r_s and k_o == r_o, "weight path mismatch"

    x = random_bf16_rows(rng, 4, 128, 5)
    k_y, k_s, k_o = simulate_kernel(x, clamp_limit=7.5)
    r_y, r_s, r_o = simulate_reference(x, clamp_limit=7.5)
    assert k_y == r_y and k_s == r_s and k_o == r_o, "clamp path mismatch"

    clamped = any(
        abs(bf16_bits_to_f32(x[r][c])) > 7.5
        for r in range(4) for c in range(128))
    assert clamped, "clamp case never exercised the clamp branch"

    # Special-value groups: zero, subnormal, inf and NaN lanes.
    special = [[0] * 128 for _ in range(2)]
    pattern = [0x0000,          # +0.0
               0x8000,          # -0.0
               0x0001,          # smallest bf16 subnormal
               0x007F,          # largest bf16 subnormal
               0x7F80,          # +inf
               0xFF80,          # -inf
               0x7FC1,          # NaN
               (0 + 127 << 7) | 0x40]  # 1.5
    for i, bits in enumerate(pattern):
        special[0][i] = bits
        special[0][64 + i] = bits
        special[1][32 + i] = bits
        special[1][96 + i] = bits
    k_y, k_s, k_o = simulate_kernel(special)
    r_y, r_s, r_o = simulate_reference(special)
    assert k_y == r_y and k_s == r_s and k_o == r_o, "special group mismatch"
    assert k_s[0][0] == 255, "row0 group0 (inf/NaN lanes) must scale to 255"
    assert k_s[1][1] == 255, "row1 group1 (inf/NaN lanes) must scale to 255"
    assert k_s[0][1] == 0, "row0 group1 (all-zero) must scale to 0"
    assert k_s[1][0] == 0, "row1 group0 (all-zero) must scale to 0"
    # The inf/NaN group quantizes to NaN bytes; the zero group to zero bytes.
    assert all(k_y[0][c] == 0x7F for c in range(0, 8)), k_y[0][:8]
    assert all(k_y[1][c] == 0x00 for c in range(0, 32)), k_y[1][:32]
    assert all(k_y[1][c] == 0x7F for c in range(32, 40)), k_y[1][32:40]


def main():
    test_e4m3_round_trip_over_all_bytes()
    test_e4m3_against_exact_reference()
    test_e4m3_edges()
    test_scale_byte_against_exact_reference()
    test_scale_byte_edges()
    test_pipeline_simulation_matches_reference()
    print("[OK] swiglu_group_quant quantization matches exact "
          "E4M3FN/scale-byte references (round-trip, 60k random, edges, "
          "special groups, pipeline)")


if __name__ == "__main__":
    main()
