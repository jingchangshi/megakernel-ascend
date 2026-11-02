# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Pre-sorted BF16 gather and MXFP8 expansion; sorting is a separate op."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

MX_BLOCK_SIZE = tl.constexpr(32)
BF16_EXP_MASK = tl.constexpr(0x7F80)
BF16_MANT_BITS = tl.constexpr(7)
BF16_EXP_NONFINITE = tl.constexpr(255)
BF16_NAN_BITS = tl.constexpr(0x7F81)
MX_SCALE_NAN = tl.constexpr(255)
FP8_MAX_EXP = tl.constexpr(8)
RECIP_EXP_BIAS = tl.constexpr(254)  # Twice the BF16 exponent bias (127).
FP8_MAX_FINITE = tl.constexpr(448.0)


@triton.jit
def _routing_ptr(ios, slot: tl.constexpr, dtype: tl.constexpr):
    return tl.load((ios.to(tl.uint64) + slot * 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(dtype))


@triton.jit
def _routing_quantized(ios, H, K, N, tileid, tilecnt, BLOCK_H: tl.constexpr):
    """Gather token-major routes and quantize each 32-value feature block."""
    x = _routing_ptr(ios, 0, tl.bfloat16)
    # ios[1:3] preserve model binding roles (expert IDs and inverse map).
    # The forward permutation is in sort/count's second aligned segment.
    order = _routing_ptr(ios, 3, tl.int32)
    output = _routing_ptr(ios, 4, tl.float8e4nv)
    scale = _routing_ptr(ios, 5, tl.uint8)
    cols = tl.arange(0, BLOCK_H)
    blocks = tl.arange(0, BLOCK_H // MX_BLOCK_SIZE)
    # Native metadata uses the fixed 256-expert space, not active_count.
    aligned_n = tl.cdiv(N, 8) * 8
    total = tl.load(order + 2 * aligned_n + 256).to(tl.int64)
    total_valid = (total >= 0) & (total <= N)
    tl.device_assert(total_valid, "moe_init_routing_v3: invalid expertTotalCount")
    total = tl.where(total_valid, total, 0)
    rows_per_tile = tl.cdiv(total, tilecnt)
    first = tileid.to(tl.int64) * rows_per_tile
    for dst in tl.range(first, tl.minimum(first + rows_per_tile, total)):
        # AscendC Align(N, sizeof(int32_t)) rounds to 32 bytes (8 elements).
        route = tl.load(order + aligned_n + dst).to(tl.int64)
        valid = (route >= 0) & (route < N)
        tl.device_assert(valid, "moe_init_routing_v3: invalid sorted source")
        if valid:
            source = route // K  # Here route IDs use token*K + k.
            for start in tl.range(0, H, BLOCK_H):
                h = start + cols
                values = tl.load(x + source * H + h, h < H, other=0.0)
                exponent = (values.to(tl.uint16, bitcast=True).to(tl.int32) & BF16_EXP_MASK) >> BF16_MANT_BITS
                exponent = tl.max(tl.reshape(exponent, (BLOCK_H // MX_BLOCK_SIZE, MX_BLOCK_SIZE)), 1)
                nonfinite = exponent == BF16_EXP_NONFINITE
                scale_byte = tl.where(nonfinite, MX_SCALE_NAN, tl.maximum(exponent - FP8_MAX_EXP, 0))
                # CLAMP_AMAX=false: zero/all-subnormal blocks have inverse=0.
                # Nonfinite blocks have E8M0=255 and a BF16 NaN inverse.
                reciprocal_bits = tl.where(
                    nonfinite, BF16_NAN_BITS,
                    tl.where(exponent == 0, 0, (RECIP_EXP_BIAS - scale_byte) << BF16_MANT_BITS)
                )
                reciprocal = reciprocal_bits.to(tl.uint16).to(
                    tl.bfloat16, bitcast=True
                )
                product = tl.reshape(
                    values.to(tl.float32), (BLOCK_H // MX_BLOCK_SIZE, MX_BLOCK_SIZE)
                ) * reciprocal[:, None].to(tl.float32)
                # The vendor routing quantizer rounds through BF16 before FP8.
                product = product.to(tl.bfloat16).to(tl.float32)
                product = tl.where(
                    product == product,
                    tl.minimum(tl.maximum(product, -FP8_MAX_FINITE), FP8_MAX_FINITE),
                    product,
                )
                # Native A5 OCP emits +0 FP8 bytes for nonfinite MX blocks;
                # the E8M0=255 scale retains their invalid-value marker.
                product = tl.where(nonfinite[:, None], 0.0, product)
                # Let the FP8 cast round subnormals; pre-flushing values below
                # 2**-9 would discard values that round up to the smallest FP8.
                quantized = tl.reshape(product.to(tl.float8e4nv), (BLOCK_H,))
                tl.store(output + dst * H + h, quantized, h < H)
                scale_col = start // MX_BLOCK_SIZE + blocks
                tl.store(
                    scale + dst * (H // MX_BLOCK_SIZE) + scale_col,
                    scale_byte.to(tl.uint8), scale_col < H // MX_BLOCK_SIZE,
                )


@triton.jit
def moe_init_routing_v3_compute(ios, args, tileid, tilecnt, BLOCK_H: tl.constexpr):
    """ios: [x, expert_ids, inverse, sort_workspace, expanded_fp8, scale]."""
    with al.scope(core_mode="vector"):
        p = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        T, H, K = tl.load(p), tl.load(p + 1), tl.load(p + 2)
        _routing_quantized(ios, H, K, T.to(tl.int64) * K, tileid, tilecnt, BLOCK_H)
