# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Bit-level checks for the swiglu_group_quant quantization algorithms.
# Pure stdlib: no NPU, triton, or torch required, so it runs on any machine.
#
# Verifies, against exact Fraction-arithmetic references:
#   1. the kernel's fp32 -> E4M3FN round-to-nearest-even byte conversion
#      (subnormals, ties-to-even, saturation at 448, signed zero, inf, NaN)
#   2. the kernel's fast-log E8M0 scale byte (biased ceil-log2)
#   3. the bit-trick inverse scale (exact power of two)
#   4. a full scalar simulation of swiglu_group_quant_compute vs the
#      reference pipeline (swiglu, clamp, weight, group amax, quant)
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


# --------------------------------------------------------------------------
# Exact references (Fraction arithmetic over the E4M3FN / E8M0 value grids).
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
    if math.isnan(f):
        return 0x7F
    sign = 0x80 if math.copysign(1.0, f) < 0 else 0
    if math.isinf(f):
        return sign | 0x7E
    a = abs(Fraction(f))
    best = None
    for (e, m), val in _E4M3_FINITE.items():
        key = (abs(a - val), m & 1)
        if best is None or key < best[0]:
            best = (key, (e, m))
    e, m = best[1]
    return sign | (e << 3) | m


def exact_e8m0_byte(sf):
    """Smallest k with 2**k >= sf, biased by 127 (sf > 0 finite)."""
    a = Fraction(sf)
    k = 0
    if a > 1:
        while Fraction(2) ** k < a:
            k += 1
    else:
        while k > -300 and Fraction(2) ** (k - 1) >= a:
            k -= 1
    return k + 127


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


def algo_e8m0_byte(sf_f32):
    bits = bits_of_f32(sf_f32)
    ef = (bits >> 23) & 0xFF
    man_nz = 1 if (bits & 0x7FFFFF) != 0 else 0
    return ef + man_nz


def algo_inv_scale(sf_f32):
    """Kernel's ((254 - e8m0) << 23) bitcast, i.e. exactly 2 ** (127 - e8m0)."""
    e8m0 = algo_e8m0_byte(sf_f32)
    return f32_of_bits(((254 - e8m0) << 23) & 0xFFFFFFFF)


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
        want = byte if e != 15 or m != 7 else byte
        assert got == want, f"round-trip byte {byte:#04x}: got {got:#04x}"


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


def test_e8m0_against_exact_reference():
    rng = random.Random(20260920)
    for _ in range(40000):
        raw = rng.getrandbits(32) & 0x7FFFFFFF
        sf = f32_of_bits(raw)
        if math.isnan(sf) or sf == 0.0 or math.isinf(sf):
            continue
        if raw & 0x7F800000 == 0:
            # fp32 subnormal: unreachable as a scale (amax is clamped to
            # >= 1e-4, so sf >= 1e-4/448), and the fast-log is meaningless.
            continue
        assert algo_e8m0_byte(sf) == exact_e8m0_byte(sf), f"sf={sf!r}"
        e8m0 = algo_e8m0_byte(sf)
        if e8m0 <= 253:
            inv = algo_inv_scale(sf)
            want = f32(2.0 ** (127 - e8m0))
            assert inv == want and (inv == 0.0 or math.frexp(inv)[0] == 0.5), (
                f"inv sf={sf!r}: {inv!r} vs {want!r}")
        else:
            # Degenerate amax/448 > 2**126 territory: ((254 - e8m0) << 23)
            # reproduces the C++ VF's ((127 - (exp-127+man)) << 23) exactly.
            assert algo_inv_scale(sf) == (0.0 if e8m0 == 254 else float("-inf"))


def test_e8m0_edges():
    floor_sf = f32(f32(1e-4) * f32(1.0 / 448.0))
    assert algo_e8m0_byte(floor_sf) == exact_e8m0_byte(floor_sf)
    for k in (-20, -7, -1, 0, 1, 8, 100, 118):
        sf = f32(2.0 ** k)
        assert algo_e8m0_byte(sf) == k + 127, f"2**{k}"
        just_below = f32_of_bits(bits_of_f32(sf) - 1)
        assert algo_e8m0_byte(just_below) == k + 127, f"just below 2**{k}"
        just_above = f32_of_bits(bits_of_f32(sf) + 1)
        assert algo_e8m0_byte(just_above) == k + 1 + 127, f"just above 2**{k}"


# --------------------------------------------------------------------------
# Full scalar simulation of swiglu_group_quant_compute vs the exact pipeline.
def sigmoid_f32(x):
    try:
        e = f32(math.exp(-x))
    except OverflowError:
        e = float("inf")
    return f32(1.0 / f32(1.0 + e))


def simulate_kernel(x_bf16_rows, weight=None, clamp_limit=0.0, block_n=256):
    """Mirror of the Triton kernel body in scalar fp32 ops.

    Rows use the kernel's ``[gate | up]`` split (gate = row[c],
    up = row[half + c]) and column-major groups of 32 on the OUTPUT index,
    exactly like ``swiglu_group_quant_compute``.

    Returns (y_bytes, scale_bytes, origin_bf16_bits) with y/scale padded to
    ``groups * 32`` columns so callers can compare the stored region only.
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
                grp_vals = []
                for i in range(32):
                    c = g * 32 + i
                    if c >= half:
                        grp_vals.append(0.0)
                        continue
                    gate = bf16_bits_to_f32(x_bf16_rows[r][c])
                    up = bf16_bits_to_f32(x_bf16_rows[r][half + c])
                    if clamp_limit != 0.0:
                        gate = f32(min(gate, clamp_limit))
                        up = f32(min(up, clamp_limit))
                        up = f32(max(up, -clamp_limit))
                    sig = sigmoid_f32(gate)
                    yv = f32(f32(gate * sig) * up)
                    if weight is not None:
                        yv = f32(yv * weight[r])
                    grp_vals.append(yv)
                    origin[r][c] = f32_to_bf16_bits(yv)
                amax = max(abs(v) for v in grp_vals)
                cs = max(amax, f32(1e-4))
                sf = f32(cs * f32(1.0 / 448.0))
                e8m0 = algo_e8m0_byte(sf)
                scale[r][g] = e8m0 & 0xFF
                inv = algo_inv_scale(sf)
                for i in range(32):
                    c = g * 32 + i
                    if c >= half:
                        continue
                    y[r][c] = algo_e4m3_bits(f32(grp_vals[i] * inv))
    return y, scale, origin


def exact_quant_group(grp_vals):
    """Reference quantization of one group's fp32 values via Fractions."""
    amax = max(Fraction(abs(v)) for v in grp_vals)
    cs = max(amax, Fraction(f32(1e-4)))
    sf = f32(float(cs) * f32(1.0 / 448.0))
    e8m0 = exact_e8m0_byte(Fraction(sf))
    inv = f32(2.0 ** (127 - e8m0))
    return e8m0 & 0xFF, [exact_e4m3_bits(f32(v * inv)) for v in grp_vals]


def simulate_reference(x_bf16_rows, weight=None, clamp_limit=0.0):
    rows = len(x_bf16_rows)
    half = len(x_bf16_rows[0]) // 2
    groups = (half + 31) // 32
    y = [[0] * (groups * 32) for _ in range(rows)]
    scale = [[0] * groups for _ in range(rows)]
    origin = [[0] * (groups * 32) for _ in range(rows)]
    for r in range(rows):
        for g in range(groups):
            grp_vals = []
            for i in range(32):
                c = g * 32 + i
                if c >= half:
                    grp_vals.append(0.0)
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
                grp_vals.append(yv)
                origin[r][c] = f32_to_bf16_bits(yv)
            e8m0, qbits = exact_quant_group(grp_vals)
            scale[r][g] = e8m0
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
        abs(bf16_bits_to_f32(x[r][2 * c])) > 7.5
        for r in range(4) for c in range(128))
    assert clamped, "clamp case never exercised the clamp branch"


def main():
    test_e4m3_round_trip_over_all_bytes()
    test_e4m3_against_exact_reference()
    test_e4m3_edges()
    test_e8m0_against_exact_reference()
    test_e8m0_edges()
    test_pipeline_simulation_matches_reference()
    print("[OK] swiglu_group_quant bit-level algorithms match exact "
          "E4M3FN/E8M0 references (round-trip, 60k random, edges, pipeline)")


if __name__ == "__main__":
    main()
