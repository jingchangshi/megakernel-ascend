# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Single-compute grouped selection with token-owned FP32 padding workspace."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def _gating_ptr(ios, slot: tl.constexpr, dtype: tl.constexpr):
    return tl.load((ios.to(tl.uint64) + slot * 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(dtype))


@triton.jit
def _gating_activation(values, NORM_TYPE: tl.constexpr):
    if NORM_TYPE == 1:
        scores = 1.0 / (1.0 + tl.exp(-values))
    else:
        # Keep the supplied AscendC mapping (normType 0/2), but evaluate
        # sqrt(softplus(x)) stably instead of reproducing Exp overflow and
        # loss of the small exponential in 1 + exp(x).
        central = tl.maximum(values, -16.0)
        small_exp = tl.exp(-tl.abs(central))
        # Avoid backend log1p lowering that loses small z in log(1 + z).
        # For 0 <= z <= 1/8, the degree-7 alternating series has relative
        # truncation error < 6.4e-8. Clamp both eager branches to their
        # accurate domains; use ordinary log only for z >= 1/8.
        z = tl.minimum(small_exp, 0.125)
        polynomial = z * (
            1.0 + z * (-0.5 + z * (1.0 / 3.0 + z * (-0.25 + z * (0.2 + z * (-1.0 / 6.0 + z / 7.0)))))
        )
        log_term = tl.where(small_exp <= 0.125, polynomial, tl.log(1.0 + tl.maximum(small_exp, 0.125)))
        softplus = tl.maximum(central, 0.0) + log_term
        # For x < -16, sqrt(softplus(x)) = exp(x/2) * (1 + O(exp(x))).
        # The relative correction is below 3e-8. Computing the square root
        # this way also preserves representable scores when exp(x) would
        # underflow (e.g. x=-100). Keep both eager where branches safe.
        negative_tail = tl.exp(tl.minimum(values, 0.0) * 0.5)
        scores = tl.where(values < -16.0, negative_tail, tl.sqrt(softplus))
    return scores


@triton.jit
def _gating_write_all_scores(
    x,
    out,
    elements,
    tileid,
    tilecnt,
    NORM_TYPE: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    ROUND_BF16_IO: tl.constexpr,
):
    # This pointwise pass has no reductions or group-boundary stores. Flatten
    # [T,E] so each GM write starts at a full block offset, even for E/G=9.
    for output_tile in range(tileid.to(tl.int64), tl.cdiv(elements, BLOCK_E), tilecnt):
        offsets = output_tile * BLOCK_E + tl.arange(0, BLOCK_E)
        valid = offsets < elements
        values = tl.load(x + offsets, valid, other=0.0).to(tl.float32)
        if ROUND_BF16_IO:
            values = values.to(tl.bfloat16).to(tl.float32)
        scores = _gating_activation(values, NORM_TYPE)
        tl.store(out + offsets, scores.to(DTYPE), valid)


@triton.constexpr_function
def _log2(width):
    return width.bit_length() - 1


@triton.jit
def _window_topk_ids(keys, eligible, experts, WIDTH: tl.constexpr, KEEP: tl.constexpr):
    lanes = tl.arange(0, WIDTH)
    slots = tl.arange(0, KEEP)
    # Float flip gives non-NaN FP32 keys an increasing unsigned rank.
    # Both signed zeros tie. Rank zero is reserved for excluded lanes.
    bits = keys.to(tl.uint32, bitcast=True)
    bits = tl.where(keys == 0.0, 0, bits).to(tl.uint32)
    flip = tl.where((bits >> 31) != 0, 0xffffffff, 0x80000000).to(tl.uint32)
    rank = tl.where(eligible, bits ^ flip, 0).to(tl.uint32)

    # Use only positive normal FP32 bit patterns for the value-only sort.
    # The high bits contain the exact rank relative to the window base;
    # the low bits break ties in favour of the smaller expert ID.
    ID_BITS: tl.constexpr = _log2(WIDTH)
    MIN_NORMAL_BITS: tl.constexpr = 0x00800000
    WINDOW: tl.constexpr = ((0x7f800000 - MIN_NORMAL_BITS) >> ID_BITS) - 1
    base = tl.maximum(tl.max(rank, 0), WINDOW).to(tl.uint32) - WINDOW
    in_window = (rank > 0) & (rank >= base)
    payload = ((rank - base) << ID_BITS) | (WIDTH - 1 - lanes).to(tl.uint32)
    packed = tl.where(in_window, (MIN_NORMAL_BITS + payload).to(tl.float32, bitcast=True), 0.0)
    top = al.extract_slice(al.sort(packed, dim=-1, descending=True), (0,), (KEEP,), (1,))
    used = top != 0.0
    ids = tl.where(used, WIDTH - 1 - (top.to(tl.int32, bitcast=True) & (WIDTH - 1)), experts)

    # If fewer than KEEP valid keys fit, fill only the remaining slots
    # from the original ranks. A row can run out of eligible experts.
    covered = tl.sum(used.to(tl.int32), 0)
    remaining = tl.where(rank < base, rank, 0).to(tl.uint32)
    for slot in tl.range(covered, KEEP):
        best = tl.max(remaining, 0)
        winner = tl.min(tl.where((remaining == best) & (best != 0), lanes, experts), 0)
        ids = tl.where(slots == slot, winner, ids)
        remaining = tl.where(lanes == winner, 0, remaining).to(tl.uint32)
    return ids


@triton.jit
def _select_topk(keys, scores, eligible, experts, WIDTH: tl.constexpr, KEEP: tl.constexpr, GROUPS: tl.constexpr):
    lanes = tl.arange(0, WIDTH)
    slots = tl.arange(0, KEEP)
    if GROUPS == 1 and WIDTH >= 128 and 1 < KEEP and KEEP <= 8 and WIDTH * KEEP <= 4096:
        ids = _window_topk_ids(keys, eligible, experts, WIDTH, KEEP)
        # Each valid ID matches one lane. This also avoids an indirect
        # short-vector read from UB for the selected, unbiased scores.
        chosen = tl.sum(tl.where(ids[:, None] == lanes[None, :], scores[None, :], 0.0), 1)
    else:
        ids = tl.full((KEEP,), 0, tl.int32) + experts
        chosen = tl.full((KEEP,), 0.0, tl.float32)
        for slot in tl.range(0, KEEP):
            best = tl.max(tl.where(eligible, keys, -float("inf")), 0)
            winner = tl.min(tl.where(eligible & (keys == best), lanes, experts), 0)
            value = tl.sum(tl.where(eligible & (lanes == winner), scores, 0.0), 0)
            ids = tl.where(slots == slot, winner, ids)
            chosen = tl.where(slots == slot, value, chosen)
            eligible = eligible & (lanes != winner)
    return ids, chosen


@triton.jit
def moe_gating_topk_compute(
    ios, args, tileid, tilecnt, INPUT_DTYPE: tl.constexpr, OUTPUT_DTYPE: tl.constexpr,
    BIAS_DTYPE: tl.constexpr, HAS_BIAS: tl.constexpr, TOP_K: tl.constexpr, GROUP_COUNT: tl.constexpr,
    K_GROUP: tl.constexpr, GROUP_SELECT_MODE: tl.constexpr, NORM_TYPE: tl.constexpr, RENORM: tl.constexpr,
    SCALE: tl.constexpr, EPS: tl.constexpr, OUT_MODE: tl.constexpr, BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_G: tl.constexpr, GROUP_STRIDE: tl.constexpr,
    ROUND_BF16_IO: tl.constexpr = False, EXPERTS: tl.constexpr = 0,
):
    with al.scope(core_mode="vector"):
        params = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        tokens = tl.load(params)
        experts = EXPERTS if EXPERTS else tl.load(params + 1)
        logits_ptr = _gating_ptr(ios, 0, INPUT_DTYPE)
        weights_ptr = _gating_ptr(ios, 1 + HAS_BIAS, OUTPUT_DTYPE)
        ids_ptr = _gating_ptr(ios, 2 + HAS_BIAS, tl.int32)
        if OUT_MODE:
            norm_out = _gating_ptr(ios, 3 + HAS_BIAS, INPUT_DTYPE)
        WORKSPACE: tl.constexpr = 3 + HAS_BIAS + (OUT_MODE != 0)
        prepared_x = _gating_ptr(ios, WORKSPACE, tl.float32)
        if HAS_BIAS:
            bias_ptr = _gating_ptr(ios, 1, BIAS_DTYPE)
            prepared_bias = _gating_ptr(ios, WORKSPACE + 1, tl.float32)

        WIDTH: tl.constexpr = triton.next_power_of_2(EXPERTS or min(2048, GROUP_COUNT * GROUP_STRIDE))
        # Aligned row stores can reuse the scores already resident in this tile.
        ALIGNED_ROWS: tl.constexpr = EXPERTS > 0 and (EXPERTS * INPUT_DTYPE.primitive_bitwidth) % 256 == 0
        group_width = experts // GROUP_COUNT
        lanes = tl.arange(0, WIDTH)
        slots = tl.arange(0, BLOCK_K)
        for row in range(tileid.to(tl.int64), tokens.to(tl.int64), tilecnt):
            logits = tl.load(logits_ptr + row * experts + lanes, lanes < experts, other=0).to(tl.float32)
            if ROUND_BF16_IO:
                logits = logits.to(tl.bfloat16).to(tl.float32)
            if HAS_BIAS:
                correction = tl.load(bias_ptr + lanes, lanes < experts, other=0).to(tl.float32)
            # The graph publishes both padded input rows even though selection
            # consumes the resident values directly.
            if group_width == GROUP_STRIDE:
                tl.store(prepared_x + row * experts + lanes, logits, lanes < experts)
                if HAS_BIAS:
                    tl.store(prepared_bias + row * experts + lanes, correction, lanes < experts)
            else:
                for start in tl.range(0, GROUP_COUNT * GROUP_STRIDE, BLOCK_E):
                    physical = start + tl.arange(0, BLOCK_E)
                    within = physical % GROUP_STRIDE
                    source = (physical // GROUP_STRIDE) * group_width + within
                    source = tl.minimum(source, experts - 1)
                    address = row * (GROUP_COUNT * GROUP_STRIDE) + physical
                    in_bounds = physical < GROUP_COUNT * GROUP_STRIDE
                    padded = tl.where(within < group_width, tl.gather(logits, source, 0), 0.0)
                    tl.store(prepared_x + address, padded, in_bounds)
                    if HAS_BIAS:
                        padded_bias = tl.where(within < group_width, tl.gather(correction, source, 0), 0.0)
                        tl.store(prepared_bias + address, padded_bias, in_bounds)

            scores = _gating_activation(logits, NORM_TYPE)
            if OUT_MODE == 1 and ALIGNED_ROWS:
                tl.store(norm_out + row * experts + lanes, scores.to(INPUT_DTYPE), lanes < experts)
            keys = scores
            if HAS_BIAS:
                keys += correction
            eligible = (lanes < experts) & (keys == keys)
            if GROUP_COUNT > 1:
                groups = tl.arange(0, BLOCK_G)
                group_scores = tl.full((BLOCK_G,), -float("inf"), tl.float32)
                group_ids = lanes // group_width
                for group in tl.range(0, GROUP_COUNT):
                    member = eligible & (group_ids == group)
                    best = tl.max(tl.where(member, keys, -float("inf")), 0)
                    group_score = best
                    if GROUP_SELECT_MODE == 1:
                        first = tl.min(tl.where(member & (keys == best), lanes, experts), 0)
                        second = tl.max(tl.where(member & (lanes != first), keys, -float("inf")), 0)
                        group_score += second
                    group_scores = tl.where(groups == group, group_score, group_scores)
                remaining = groups < GROUP_COUNT
                included = tl.full((BLOCK_G,), 0, tl.int32)
                for rank in tl.range(0, K_GROUP):
                    best = tl.max(tl.where(remaining, group_scores, -float("inf")), 0)
                    group = tl.min(tl.where(remaining & (group_scores == best), groups, GROUP_COUNT), 0)
                    included = tl.where(groups == group, 1, included)
                    remaining &= groups != group
                eligible &= tl.gather(included, tl.minimum(group_ids, GROUP_COUNT - 1), 0) != 0

            keys = tl.where(eligible, keys, -float("inf"))
            ids, chosen = _select_topk(keys, scores, eligible, experts, WIDTH, BLOCK_K, GROUP_COUNT)
            chosen = tl.where((slots < TOP_K) & (ids < experts), chosen, 0.0)
            address = row * TOP_K + slots
            if OUT_MODE == 2:
                tl.store(norm_out + address, chosen, slots < TOP_K)
            if NORM_TYPE != 0 or RENORM != 0:
                chosen = chosen / (tl.sum(chosen, 0) + EPS)
            weights = chosen * SCALE
            if ROUND_BF16_IO:
                weights = weights.to(tl.bfloat16).to(tl.float32)
            tl.store(weights_ptr + address, weights.to(OUTPUT_DTYPE), slots < TOP_K)
            # A missing winner has zero weight and the integer sentinel -1.
            tl.store(ids_ptr + address, tl.where(ids < experts, ids, -1), slots < TOP_K)
        if OUT_MODE == 1 and not ALIGNED_ROWS:
            _gating_write_all_scores(logits_ptr, norm_out, tokens.to(tl.int64) * experts,
                                     tileid, tilecnt, NORM_TYPE, INPUT_DTYPE, BLOCK_E, ROUND_BF16_IO)
