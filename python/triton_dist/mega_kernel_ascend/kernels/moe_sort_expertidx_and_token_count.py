# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named compute kernel for Blade megakernel (no scheduling). Runtime
# shape/geometry values are loaded from ``args``. Only inner block sizes
# remain compile-time parameters filled in by the matching ``codegen_<op>``
# in models_blade/tasks; keep the two in sync.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def moe_sort_expertidx_and_token_count_compute(
    ios, args, tileid, tilecnt,
    BLOCK_SORT: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Sort expert_idx and emit token-count metadata for one MoE tile."""
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        N = tl.load(arg_ptr + 0)
        TOP_K = tl.load(arg_ptr + 1)
        EXPERT_START = tl.load(arg_ptr + 2)
        EXPERT_END = tl.load(arg_ptr + 3)

        # Validated tiling requires N > 32, so this is zero for every
        # supported invocation. Keep initialization dependent on this
        # dispatch's args load: constant zero tensors can be hoisted to
        # megakernel entry and their UB storage clobbered by native ops.
        dispatch_zero = tl.minimum(N, 0)

        # ios1 (sortExpertAndTokenCount) is both the sorted-ids output
        # and the workspace.
        pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        expert_idx_ptr = tl.load(pointers + 0).to(tl.pointer_type(tl.int32))
        meta_ptr = tl.load(pointers + 1).to(tl.pointer_type(tl.int32))
        sorted_row_ptr = tl.load(pointers + 2).to(tl.pointer_type(tl.int32))
        tokens_count_ptr = tl.load(pointers + 3).to(tl.pointer_type(tl.int64))
        active_experts_ptr = tl.load(pointers + 4).to(tl.pointer_type(tl.int32))

        rows = tl.arange(0, BLOCK_SORT)
        lane_mask = (tileid < tilecnt) & (rows < N)
        expert_idx = tl.load(expert_idx_ptr + rows, mask=lane_mask, other=dispatch_zero)

        # Descending keys (inverted expert, inverted row) sort to
        # expert-asc / row-asc. The expert field spans the fixed
        # [EXPERT_START, EXPERT_END) space, never BLOCK_SORT (which can
        # drop below 256); +1 puts the 0 pads last. The stores around
        # the sort are load-bearing workarounds.
        expert_num = EXPERT_END - EXPERT_START
        key = tl.where(
            lane_mask,
            (expert_num - 1 - (expert_idx - EXPERT_START)) * BLOCK_SORT
            + ((BLOCK_SORT - 1) - rows)
            + 1,
            dispatch_zero,
        )
        tl.store(meta_ptr + rows, key, mask=lane_mask)

        sorted_key = al.sort(key, dim=-1, descending=True)
        tl.store(meta_ptr + rows, sorted_key, mask=lane_mask)

        # Pad lanes carry key 0 and decode to the out-of-range expert
        # EXPERT_END (never matched by the histogram); the decode must
        # not lean on negative-division semantics, hence the explicit
        # select. lane_mask drops them from every store.
        dec = sorted_key - 1
        sorted_expert = tl.where(
            sorted_key > 0,
            EXPERT_START + (expert_num - 1 - dec // BLOCK_SORT),
            EXPERT_END)
        sorted_row = (BLOCK_SORT - 1) - dec % BLOCK_SORT

        # Native workspace segments are aligned to 32 bytes (eight int32s).
        # Keep the legacy active-count slot and the fixed v3 total slot.
        align_n = (N + 7) // 8 * 8
        tl.store(meta_ptr + rows, sorted_expert, mask=lane_mask)
        tl.store(meta_ptr + align_n + rows, sorted_row, mask=lane_mask)

        # Consume the forward map before another independent sort. No
        # sorted_row value needs to survive the inverse sort's scratch.
        token_num = N // TOP_K
        token = sorted_row // TOP_K
        dst = (sorted_row - token * TOP_K) * token_num + token
        inv_key = tl.where(
            lane_mask, (BLOCK_SORT - 1 - dst) * BLOCK_SORT + rows, dispatch_zero
        )
        inv_sorted = al.sort(inv_key, dim=-1, descending=True)
        tl.store(sorted_row_ptr + rows, inv_sorted % BLOCK_SORT, mask=lane_mask)

        # Count original routes independently of the sorted/decode path.
        # Reload after the inverse sort rather than keeping input vectors
        # live across it; explicitly exclude padding from the histogram.
        count_experts = tl.load(expert_idx_ptr + rows, mask=lane_mask, other=EXPERT_END)
        expert_lanes = tl.arange(0, BLOCK_E)
        running = tl.full((1,), dispatch_zero, tl.float32)
        e_vec = tl.full((1,), dispatch_zero, tl.int32)
        active_count = tl.full((1,), dispatch_zero, tl.int32)
        # Experts are visited in ascending order. Append each live expert
        # to its rank with a vector one-hot, avoiding dynamic scatter and
        # a final sort with metadata vectors live across its scratch use.
        active_ids = tl.full((BLOCK_E,), dispatch_zero, tl.int32)
        for _ in tl.range(0, BLOCK_E):
            diff = count_experts - (EXPERT_START + e_vec)
            hit = tl.where(
                lane_mask, tl.maximum(1 - tl.maximum(diff, -diff), 0), dispatch_zero
            )
            hit2d = tl.reshape(hit.to(tl.float32), (BLOCK_SORT // 64, 64))
            cnt = tl.sum(
                tl.reshape(tl.sum(hit2d, axis=1),
                           (1, BLOCK_SORT // 64)), axis=1)
            running += cnt
            # Keep the original per-expert int64 publication path. The
            # vector accumulator/store rewrite regressed on the GLM run;
            # its device-side failure mechanism has not been established.
            tl.store(tokens_count_ptr + e_vec, running.to(tl.int64))
            live = tl.minimum(tl.cast(cnt, tl.int32), 1)
            ind = tl.maximum(
                1
                - tl.maximum(expert_lanes - active_count, active_count - expert_lanes),
                0,
            )
            active_ids += live * e_vec * ind
            active_count += live
            e_vec += 1
        tl.store(active_experts_ptr + tl.arange(0, 1), active_count)

        # expertTotalCount = N rides a pure-int one-hot (computed
        # single-address stores are broken on the backend); slot =
        # Align(active_count,4).
        align_slot = (active_count + 3) & -4
        n1 = tl.full((1,), N, tl.int32)
        lane_a = tl.arange(0, BLOCK_E)
        ind_a = tl.maximum(
            1 - tl.maximum(lane_a - align_slot,
                           align_slot - lane_a), 0)
        total = ind_a * n1
        tl.store(meta_ptr + align_n * 2 + lane_a, total)
        # Routing v3 always reads this fixed slot, even when fewer than
        # BLOCK_E experts are active. Do not gate it on active_count.
        tl.store(meta_ptr + align_n * 2 + BLOCK_E + tl.arange(0, 1), n1)

        # Publish the already compacted list; unused lanes remain zero.
        tl.store(active_experts_ptr + 1 + tl.arange(0, BLOCK_E), active_ids)
