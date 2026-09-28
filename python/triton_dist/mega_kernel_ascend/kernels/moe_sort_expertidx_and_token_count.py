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
        expert_idx = tl.load(expert_idx_ptr + rows, mask=lane_mask, other=0)

        # Descending integer keys (inverted expert, inverted row) sort to
        # expert-asc / row-asc. The expert field spans the FIXED
        # [EXPERT_START, EXPERT_END) space, never BLOCK_SORT (expert 255
        # would go negative once BLOCK_SORT < 256); +1 puts the 0 pads
        # last. The two stores around the sort are redundant (overwritten
        # below) but LOAD-BEARING: dropping either re-faults 507035.
        expert_num = EXPERT_END - EXPERT_START
        key = tl.where(
            lane_mask,
            (expert_num - 1 - (expert_idx - EXPERT_START)) * BLOCK_SORT
            + ((BLOCK_SORT - 1) - rows) + 1, 0)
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

        # ios1 layout: [0, Align(N,4)) sorted ids, [Align(N,4),
        # 2*Align(N,4)) token-major dst->src row map, then
        # expertTotalCount = N at Align(N,4)*2 + Align(actualExpertNum,4).
        align_n = (N + 3) // 4 * 4
        tl.store(meta_ptr + rows, sorted_expert, mask=lane_mask)
        tl.store(meta_ptr + align_n + rows, sorted_row, mask=lane_mask)

        # Per-expert histogram + inclusive cumsum + active-list keys,
        # before the inverse-permutation sorts: any value crossing an
        # al.sort gets clobbered by its UB scratch. tl.histogram is
        # dead on 950; the match indicator is the pure-int one-hot
        # max(1-|diff|,0) reduced by the 2D form (1D reductions return
        # garbage).
        running = tl.zeros((1,), dtype=tl.float32)
        e_vec = tl.zeros((1,), dtype=tl.int32)
        active_count = tl.zeros((1,), dtype=tl.int32)
        # Register active-list keys: slot r = (E-1-r)*E + expert, dead
        # slots 0; ordered by the sort below (scatter stores are dead).
        active_keys = tl.zeros((BLOCK_E,), dtype=tl.int32)
        for _ in tl.range(0, BLOCK_E):
            diff = sorted_expert - e_vec
            hit = tl.maximum(1 - tl.maximum(diff, -diff), 0)
            hit2d = tl.reshape(hit.to(tl.float32),
                               (BLOCK_SORT // 64, 64))
            cnt = tl.sum(
                tl.reshape(tl.sum(hit2d, axis=1),
                           (1, BLOCK_SORT // 64)), axis=1)
            running += cnt
            tl.store(tokens_count_ptr + e_vec, running.to(tl.int64))
            live = tl.minimum(tl.cast(cnt, tl.int32), 1)
            key_e = live * ((BLOCK_E - 1 - active_count) * BLOCK_E
                            + e_vec)
            ind = tl.maximum(
                1 - tl.maximum(tl.arange(0, BLOCK_E) - e_vec,
                               e_vec - tl.arange(0, BLOCK_E)), 0)
            active_keys += key_e * ind
            active_count += live
            e_vec += 1
        tl.store(active_experts_ptr + tl.arange(0, 1), active_count)

        # expertTotalCount = N: N rides a pure-int one-hot over the
        # static window (computed single-address stores and constant
        # non-pow2 masks are 507035 scatters).
        align_slot = BLOCK_E
        n1 = N + tl.zeros((1,), dtype=tl.int32)
        lane_a = tl.arange(0, BLOCK_E)
        ind_a = tl.maximum(
            1 - tl.maximum(lane_a - align_slot,
                           align_slot - lane_a), 0)
        tl.store(meta_ptr + align_n * 2 + lane_a, ind_a * n1)
        ind_b = tl.maximum(
            1 - tl.maximum(align_slot - BLOCK_E,
                           BLOCK_E - align_slot), 0)
        tl.store(meta_ptr + align_n * 2 + BLOCK_E
                 + tl.arange(0, 1), ind_b * n1)

        # Descending rank-coded keys put rank r at position r; the low
        # bits stored at 1+r are the active list.
        sorted_keys = al.sort(active_keys, dim=-1, descending=True)
        tl.store(active_experts_ptr + 1 + tl.arange(0, BLOCK_E),
                 sorted_keys % BLOCK_E)

        # K-major row map (sourceRowGm): row_map[k*tokenNum + token] =
        # slot of source row token*TOP_K + k, via the inverse
        # permutation (dst-keyed unique descending keys put dst=d at
        # position d); tl.gather is wrong on 950.
        token_num = N // TOP_K
        token = sorted_row // TOP_K
        dst = (sorted_row - token * TOP_K) * token_num + token
        inv_key = tl.where(lane_mask,
                           (BLOCK_SORT - 1 - dst) * BLOCK_SORT + rows, 0)
        inv_sorted = al.sort(inv_key, dim=-1, descending=True)
        tl.store(sorted_row_ptr + rows, inv_sorted % BLOCK_SORT,
                 mask=rows < N)