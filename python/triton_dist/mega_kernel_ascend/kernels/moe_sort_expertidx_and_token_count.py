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

        # N may be smaller than the compile-time sort width (notably the
        # one-token decode case); masked lanes must still derive zero from
        # this dispatch's args load so constant tensors are not hoisted to
        # megakernel entry and clobbered by native ops.
        dispatch_zero = tl.minimum(N, 0)

        # ios1 (sortExpertAndTokenCount) is both the sorted-ids output
        # and the workspace.
        pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        expert_idx_ptr = tl.load(pointers + 0).to(tl.pointer_type(tl.int32))
        meta_ptr = tl.load(pointers + 1).to(tl.pointer_type(tl.int32))
        sorted_row_ptr = tl.load(pointers + 2).to(tl.pointer_type(tl.int32))
        # expertTokensCount is int64[BLOCK_E]; it is addressed as int32
        # throughout so no int64 value ever enters the vector path.
        tokens_count_i32 = tl.load(pointers + 3).to(tl.pointer_type(tl.int32))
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

        # An int32 vector sort costs about 15x an fp32 one on this backend:
        # at BLOCK_SORT=4096 the two sorts below take ~0.56 ms of the 0.69 ms
        # launch as int32 and ~0.02 ms as fp32. Every key here is an exact
        # integer, so sorting through fp32 is order-identical as long as the
        # packed key stays exact in the 24-bit mantissa. The widest key in
        # this kernel is the inverse one, BLOCK_SORT**2 - 1, so 4096 lanes is
        # the largest width that stays bit-exact; anything wider keeps the
        # int32 path (it is outside the supported sort envelope anyway).
        if BLOCK_SORT <= 4096:
            sorted_key = al.sort(
                key.to(tl.float32), dim=-1, descending=True).to(tl.int32)
        else:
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

        # Invert the permutation with a second sort: ``dst`` is the K-major
        # slot of the source row that landed at ``rows``, so ranking
        # (BLOCK_SORT - 1 - dst) descending recovers, slot by slot, the
        # source row. A masked scatter store would skip this sort, but on
        # the 950 it runs off the end of its UB buffer (507035) at
        # BLOCK_SORT 128 and 4096 -- only 512 survived -- so keep the sort,
        # which is exact at every size.
        token_num = N // TOP_K
        token = sorted_row // TOP_K
        dst = (sorted_row - token * TOP_K) * token_num + token
        inv_key = tl.where(
            lane_mask, (BLOCK_SORT - 1 - dst) * BLOCK_SORT + rows, dispatch_zero
        )
        if BLOCK_SORT <= 4096:
            inv_sorted = al.sort(
                inv_key.to(tl.float32), dim=-1, descending=True).to(tl.int32)
        else:
            inv_sorted = al.sort(inv_key, dim=-1, descending=True)
        tl.store(sorted_row_ptr + rows, inv_sorted % BLOCK_SORT, mask=lane_mask)

        # Count routes per expert with a native histogram over the sorted
        # ids, replacing the old 256-iteration per-expert sweep. Feed it
        # 512-lane chunks: the same 950 miscompiles that break the scatter
        # store and tl.cumsum have only been cleared up to that width.
        # Padding decodes to EXPERT_END, one past the last bin, so park it
        # in bin 0 and subtract the pad total afterwards.
        expert_lanes = tl.arange(0, BLOCK_E)
        _CHUNK: tl.constexpr = 512 if BLOCK_SORT >= 512 else BLOCK_SORT
        _NCHUNK: tl.constexpr = BLOCK_SORT // _CHUNK
        count = tl.full((BLOCK_E,), dispatch_zero, tl.int32)
        for _c in tl.static_range(0, _NCHUNK):
            _r = _c * _CHUNK + tl.arange(0, _CHUNK)
            _ex = tl.gather(sorted_expert, _r, 0)
            _bins = tl.where(_ex < EXPERT_END, _ex - EXPERT_START,
                             dispatch_zero)
            count = count + tl.histogram(_bins, BLOCK_E)
        count = count - tl.where(expert_lanes == 0, BLOCK_SORT - N,
                                 dispatch_zero)

        # tl.cumsum is unusable here: its lowering runs past the end of
        # its UB buffer on the 950 (507035, "VEC to access UB is out of
        # bounds"), in both the 1D and the reshaped 2D form. Scan with a
        # Hillis-Steele pass instead: step s adds the partial sum shifted
        # by 2**s, so log2(BLOCK_E) gather-and-add steps cover the whole
        # vector. Every value is an exact integer well inside the fp32
        # mantissa (count and the running total are both bounded by N).
        tl.static_assert(BLOCK_E == 256)
        lanes_gs = tl.arange(0, BLOCK_E)
        cumulative = count
        for _s in tl.static_range(0, 8):
            _step = 1 << _s
            _sh = tl.gather(cumulative, tl.maximum(lanes_gs - _step, 0), 0)
            cumulative = cumulative + tl.where(lanes_gs >= _step, _sh,
                                               dispatch_zero)

        # Publish int64 counts as two int32 halves. All totals are
        # non-negative and below 2^31, so the high word is zero. This
        # keeps int64 out of the vector path entirely; the zero word is
        # derived from dispatch_zero because constant zero tensors get
        # hoisted to megakernel entry and clobbered by native ops.
        tl.store(tokens_count_i32 + 2 * expert_lanes, cumulative)
        tl.store(tokens_count_i32 + 2 * expert_lanes + 1,
                 tl.full((BLOCK_E,), dispatch_zero, tl.int32))

        # Compact the live experts by sorting their lane ids instead of
        # ranking them with a scan and scattering: a data-dependent
        # scatter store is another 950 UB hazard (the very same 507035),
        # and the sort keeps lanes ascending, which is the required
        # published order. Keys of BLOCK_E sort after every real id and
        # decode to zero, so unused lanes read as zero like the previous
        # one-hot accumulation.
        live = tl.minimum(tl.maximum(count, 0), 1)
        # The active total is a plain sum now. Keep the same float32
        # two-level reduction shape the rest of this kernel uses: 1D
        # reductions return garbage on the 950.
        active_count = tl.sum(
            tl.reshape(tl.sum(tl.reshape(live.to(tl.float32), (BLOCK_E // 64, 64)),
                              axis=1), (1, BLOCK_E // 64)), axis=1).to(tl.int32)
        act_key = tl.where(live > 0, expert_lanes, BLOCK_E)
        # IDs and the padding sentinel lie in [0, 256], exactly representable
        # in FP32. The INT32 ascending sort can hang when linked with QLI.
        act_sorted = al.sort(
            act_key.to(tl.float32), dim=-1, descending=False).to(tl.int32)
        act_ids = tl.where(act_sorted < BLOCK_E, act_sorted, dispatch_zero)
        # The published ids are local expert indices (id - EXPERT_START),
        # as in the AscendC loop.
        tl.store(active_experts_ptr + 1 + expert_lanes, act_ids)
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
