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
def _gating_scores(
    x,
    row,
    group,
    local,
    valid,
    GROUP_COUNT: tl.constexpr,
    GROUP_STRIDE: tl.constexpr,
    NORM_TYPE: tl.constexpr,
):
    # Physical storage covers every lane, including each group's tail. Keep
    # full loads in the reduction consumer; validity only affects arithmetic.
    values = tl.load(x + (row * GROUP_COUNT + group) * GROUP_STRIDE + local)
    values = tl.where(valid, values, 0.0)
    return tl.where(valid, _gating_activation(values, NORM_TYPE), 0.0)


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


@triton.jit
def moe_gating_topk_compute(
    ios,
    args,
    tileid,
    tilecnt,
    INPUT_DTYPE: tl.constexpr,
    OUTPUT_DTYPE: tl.constexpr,
    BIAS_DTYPE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    TOP_K: tl.constexpr,
    GROUP_COUNT: tl.constexpr,
    K_GROUP: tl.constexpr,
    GROUP_SELECT_MODE: tl.constexpr,
    NORM_TYPE: tl.constexpr,
    RENORM: tl.constexpr,
    SCALE: tl.constexpr,
    EPS: tl.constexpr,
    OUT_MODE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_G: tl.constexpr,
    GROUP_STRIDE: tl.constexpr,
    ROUND_BF16_IO: tl.constexpr = False,
):
    with al.scope(core_mode="vector"):
        p = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        T, E = tl.load(p), tl.load(p + 1)
        # One tile prepares and consumes each owned token row. Scratch is
        # represented as hidden outputs, never as another tile's input.
        raw_x = _gating_ptr(ios, 0, INPUT_DTYPE)
        WORKSPACE_SLOT: tl.constexpr = 3 + HAS_BIAS + (OUT_MODE != 0)
        x = _gating_ptr(ios, WORKSPACE_SLOT, tl.float32)
        bias = x
        if HAS_BIAS:
            raw_bias = _gating_ptr(ios, 1, BIAS_DTYPE)
            bias = _gating_ptr(ios, WORKSPACE_SLOT + 1, tl.float32)
        y = _gating_ptr(ios, 1 + HAS_BIAS, OUTPUT_DTYPE)
        indices = _gating_ptr(ios, 2 + HAS_BIAS, tl.int32)
        if OUT_MODE:
            norm_out = _gating_ptr(ios, 3 + HAS_BIAS, INPUT_DTYPE)
        features = tl.arange(0, BLOCK_E)
        group_ids = tl.arange(0, BLOCK_G).to(tl.float32)
        slots = tl.arange(0, BLOCK_K)
        slot_ids = slots.to(tl.float32)
        # validate_gating rejects E % GROUP_COUNT != 0 before registration.
        # Uneven groups are unsupported; padding below handles block tails
        # within each equal-sized group (for example E=36, groups=4 -> 9).
        group_width = E // GROUP_COUNT
        for row in range(tileid.to(tl.int64), T.to(tl.int64), tilecnt):
            # Keep logits/bias copies in separate loops to avoid pointer
            # selection across control flow in the Ascend lowering. Full
            # physical stores initialize every padded lane before reductions.
            for prep_group in tl.range(0, GROUP_COUNT):
                for prep_start in tl.range(0, GROUP_STRIDE, BLOCK_E):
                    prep_local = prep_start + features
                    prep_valid = prep_local < group_width
                    prep_values = tl.load(
                        raw_x + row * E + prep_group * group_width + prep_local, prep_valid, other=0.0
                    ).to(tl.float32)
                    if ROUND_BF16_IO:
                        prep_values = prep_values.to(tl.bfloat16).to(tl.float32)
                    prep_values = tl.where(prep_local.to(tl.float32) < group_width.to(tl.float32), prep_values, 0.0)
                    tl.store(x + (row * GROUP_COUNT + prep_group) * GROUP_STRIDE + prep_local, prep_values)
            if HAS_BIAS:
                for prep_bias_group in tl.range(0, GROUP_COUNT):
                    for prep_bias_start in tl.range(0, GROUP_STRIDE, BLOCK_E):
                        prep_bias_local = prep_bias_start + features
                        prep_bias_valid = prep_bias_local < group_width
                        prep_bias_values = tl.load(
                            raw_bias + prep_bias_group * group_width + prep_bias_local, prep_bias_valid, other=0.0
                        ).to(tl.float32)
                        prep_bias_values = tl.where(
                            prep_bias_local.to(tl.float32) < group_width.to(tl.float32), prep_bias_values, 0.0
                        )
                        tl.store(
                            bias + (row * GROUP_COUNT + prep_bias_group) * GROUP_STRIDE + prep_bias_local,
                            prep_bias_values,
                        )
            group_scores = tl.full((BLOCK_G,), -float("inf"), tl.float32)
            for group_index in tl.range(0, GROUP_COUNT):
                best = tl.full((), -float("inf"), tl.float32)
                second = tl.full((), -float("inf"), tl.float32)
                for start in tl.range(0, GROUP_STRIDE, BLOCK_E):
                    local = start + features
                    cols = group_index * group_width + local
                    valid = local.to(tl.float32) < group_width.to(tl.float32)
                    scores = _gating_scores(
                        x,
                        row,
                        group_index,
                        local,
                        valid,
                        GROUP_COUNT,
                        GROUP_STRIDE,
                        NORM_TYPE,
                    )
                    choice = scores
                    if HAS_BIAS:
                        bias_values = tl.load(bias + (row * GROUP_COUNT + group_index) * GROUP_STRIDE + local)
                        choice = scores + tl.where(valid, bias_values, 0.0)
                    chunk_best = tl.max(tl.where(valid, choice, -float("inf")), axis=0)
                    if GROUP_SELECT_MODE == 1:
                        first_id = tl.min(
                            tl.where(
                                valid & (choice == chunk_best),
                                cols.to(tl.float32),
                                float("inf"),
                            ),
                            axis=0,
                        )
                        chunk_second = tl.max(
                            tl.where(
                                valid & (cols.to(tl.float32) != first_id),
                                choice,
                                -float("inf"),
                            ),
                            axis=0,
                        )
                        second = tl.maximum(
                            tl.maximum(second, chunk_second),
                            tl.minimum(best, chunk_best),
                        )
                    best = tl.maximum(best, chunk_best)
                value = best
                if GROUP_SELECT_MODE == 1:
                    value += second
                group_scores = tl.where(group_ids == group_index.to(tl.float32), value, group_scores)
            group_remaining = group_ids < GROUP_COUNT
            selected_groups = tl.full((BLOCK_G,), 0.0, tl.float32)
            for group_rank in tl.range(0, K_GROUP):
                best = tl.max(tl.where(group_remaining, group_scores, -float("inf")), axis=0)
                selected_group = tl.min(
                    tl.where(
                        group_remaining & (group_scores == best),
                        group_ids,
                        float("inf"),
                    ),
                    axis=0,
                )
                selected_groups = tl.where(group_ids == selected_group, 1.0, selected_groups)
                group_remaining = group_remaining & (group_ids != selected_group)

            # Select one rank per complete scan, as in the established Router
            # path. Carry only the preceding (score, id) selection boundary;
            # do not mutate/reduce a short K-entry replacement buffer in a
            # nested loop. Keep arithmetic selection masks in FP32.
            selected = tl.full((BLOCK_K,), 0.0, tl.float32)
            selected_ids = tl.full((BLOCK_K,), -1.0, tl.float32)
            previous_score = tl.full((), float("inf"), tl.float32)
            previous_expert = tl.full((), -1.0, tl.float32)
            for expert_rank in tl.range(0, TOP_K):
                best = tl.full((), -float("inf"), tl.float32)
                expert = tl.full((), float("inf"), tl.float32)
                original = tl.full((), 0.0, tl.float32)
                for candidate_group in tl.range(0, GROUP_COUNT):
                    allowed = (
                        tl.sum(
                            tl.where(
                                group_ids == candidate_group.to(tl.float32),
                                selected_groups,
                                0.0,
                            ),
                            axis=0,
                        )
                        > 0
                    )
                    for start in tl.range(0, GROUP_STRIDE, BLOCK_E):
                        local = start + features
                        cols = candidate_group * group_width + local
                        ids = cols.to(tl.float32)
                        valid = local.to(tl.float32) < group_width.to(tl.float32)
                        scores = _gating_scores(
                            x,
                            row,
                            candidate_group,
                            local,
                            valid,
                            GROUP_COUNT,
                            GROUP_STRIDE,
                            NORM_TYPE,
                        )
                        choice = scores
                        if HAS_BIAS:
                            bias_values = tl.load(bias + (row * GROUP_COUNT + candidate_group) * GROUP_STRIDE + local)
                            choice = scores + tl.where(valid, bias_values, 0.0)
                        # Descending corrected score, then ascending expert ID.
                        # This excludes all earlier winners without storing a
                        # mutable expert mask or subtracting bias from scores.
                        eligible = (
                            valid
                            & allowed
                            & ((choice < previous_score) | ((choice == previous_score) & (ids > previous_expert)))
                        )
                        local_best = tl.max(tl.where(eligible, choice, -float("inf")), axis=0)
                        local_expert = tl.min(
                            tl.where(eligible & (choice == local_best), ids, float("inf")),
                            axis=0,
                        )
                        local_original = tl.sum(tl.where(ids == local_expert, scores, 0.0), axis=0)
                        better = (local_best > best) | ((local_best == best) & (local_expert < expert))
                        original = tl.where(better, local_original, original)
                        expert = tl.where(better, local_expert, expert)
                        best = tl.where(better, local_best, best)
                selected = tl.where(slot_ids == expert_rank.to(tl.float32), original, selected)
                selected_ids = tl.where(slot_ids == expert_rank.to(tl.float32), expert, selected_ids)
                previous_score = best
                previous_expert = expert
            if OUT_MODE == 2:
                tl.store(norm_out + row * TOP_K + slots, selected, slots < TOP_K)
            if NORM_TYPE != 0 or RENORM != 0:
                selected = selected / (tl.sum(selected, axis=0) + EPS)
            weights = selected * SCALE
            if ROUND_BF16_IO:
                weights = weights.to(tl.bfloat16).to(tl.float32)
            tl.store(
                y + row * TOP_K + slots,
                weights.to(OUTPUT_DTYPE),
                slots < TOP_K,
            )
            tl.store(indices + row * TOP_K + slots, selected_ids.to(tl.int32), slots < TOP_K)
        if OUT_MODE == 1:
            _gating_write_all_scores(
                raw_x,
                norm_out,
                T.to(tl.int64) * E,
                tileid,
                tilecnt,
                NORM_TYPE,
                INPUT_DTYPE,
                BLOCK_E,
                ROUND_BF16_IO,
            )
