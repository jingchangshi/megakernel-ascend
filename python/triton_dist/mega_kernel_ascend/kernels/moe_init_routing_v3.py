# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Pre-sorted BF16 gather and MXFP8 expansion; sorting is a separate op."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

MX_BLOCK_SIZE = tl.constexpr(32)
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
def _quantize_block(values, BLOCK_H: tl.constexpr):
    # The positive BF16 bit pattern orders magnitudes, including subnormals.
    magnitude = values.to(tl.int16, bitcast=True) & 0x7fff
    maximum = tl.max(tl.reshape(magnitude, (BLOCK_H // MX_BLOCK_SIZE, MX_BLOCK_SIZE)), 1)
    exponent = maximum.to(tl.int32) >> BF16_MANT_BITS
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
    return quantized, scale_byte.to(tl.uint8)


@triton.jit
def moe_init_routing_v3_compute(
    ios, args, tileid, tilecnt, BLOCK_H: tl.constexpr,
    ROUTE_WINDOW: tl.constexpr = 32, SOURCE_BUCKETS: tl.constexpr = 1, BLOCKS_PER_TILE: tl.constexpr = 0,
):
    """Quantize each source stripe once for its destinations in a bounded window."""
    with al.scope(core_mode="vector"):
        params = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        tokens, hidden, top_k = tl.load(params), tl.load(params + 1), tl.load(params + 2)
        capacity = tokens.to(tl.int64) * top_k
        aligned = tl.cdiv(capacity, 8) * 8
        x = _routing_ptr(ios, 0, tl.bfloat16)
        order = _routing_ptr(ios, 3, tl.int32)
        output = _routing_ptr(ios, 4, tl.float8e4nv)
        scales = _routing_ptr(ios, 5, tl.uint8)
        total = tl.load(order + 2 * aligned + 256).to(tl.int64)
        valid_count = (total >= 0) & (total <= capacity)
        tl.device_assert(valid_count, "moe_init_routing_v3: invalid expertTotalCount")
        total = tl.where(valid_count, total, 0)
        blocks_per_tile = BLOCKS_PER_TILE if BLOCKS_PER_TILE else tl.cdiv(hidden, BLOCK_H)
        stripes = tl.cdiv(hidden, BLOCK_H * blocks_per_tile)
        jobs = tl.cdiv(total, ROUTE_WINDOW) * SOURCE_BUCKETS * stripes
        lanes = tl.arange(0, ROUTE_WINDOW)
        features = tl.arange(0, BLOCK_H)
        groups = tl.arange(0, BLOCK_H // MX_BLOCK_SIZE)
        for job in tl.range(tileid.to(tl.int64), jobs, tilecnt):
            owner = job // stripes
            window = (owner // SOURCE_BUCKETS) * ROUTE_WINDOW
            bucket = owner % SOURCE_BUCKETS
            first_col = (job % stripes) * (BLOCK_H * blocks_per_tile)
            routes = tl.load(order + aligned + window + lanes, window + lanes < total, other=-1)
            valid = (routes >= 0) & (routes < capacity)
            tl.device_assert(tl.sum(((window + lanes < total) & ~valid).to(tl.int32), 0) == 0,
                             "moe_init_routing_v3: invalid sorted source")
            sources = routes // top_k
            pending = valid & (sources % SOURCE_BUCKETS == bucket)
            source = tl.min(tl.where(pending, sources, tokens), 0)
            while source < tokens:
                matches = pending & (sources == source)
                for block in range(blocks_per_tile):
                    col = first_col + block * BLOCK_H
                    cols = col + features
                    values = tl.load(x + source.to(tl.int64) * hidden + cols, cols < hidden, other=0)
                    quantized, scale_byte = _quantize_block(values, BLOCK_H)
                    # Enumerate destination lanes, including repeated forward indices.
                    for word in tl.static_range((ROUTE_WINDOW + 31) // 32):
                        bit = tl.full((ROUTE_WINDOW,), 1, tl.uint32) << (lanes % 32)
                        mask = tl.sum(tl.where(matches & (lanes // 32 == word), bit, 0).to(tl.uint32), 0)
                        while mask != 0:
                            low = mask & (0 - mask)
                            # Every power of two in a 32-bit word is exactly representable in FP32.
                            lane = (low.to(tl.uint32).to(tl.float32).to(tl.int32, bitcast=True) >> 23) - 127
                            dst = window + word * 32 + lane
                            tl.store(output + dst * hidden + cols, quantized, cols < hidden)
                            scale_col = col // MX_BLOCK_SIZE + groups
                            tl.store(scales + dst * (hidden // MX_BLOCK_SIZE) + scale_col, scale_byte,
                                     scale_col < hidden // MX_BLOCK_SIZE)
                            mask = mask & (mask - 1)
                pending = pending & (sources != source)
                source = tl.min(tl.where(pending, sources, tokens), 0)
