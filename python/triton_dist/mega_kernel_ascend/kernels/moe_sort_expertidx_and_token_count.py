# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named compute kernel for Blade megakernel (no scheduling). Runtime
# shape/geometry values are loaded from ``args``. Only inner block sizes
# remain compile-time parameters filled in by the matching ``codegen_<op>``
# in models_blade/tasks; keep the two in sync.

import triton
import triton.language as tl
import triton.extension.buffer.language as bl
import triton.language.extra.cann.extension as al
import triton.language.extra.tla as tla
from triton.language.core import builtin


@builtin
def _supports_simd_inverse(_semantic=None):
    return tl.constexpr(_semantic.builder.options.arch.startswith("Ascend950"))


@builtin
def _init_inverse_simd(anchor, _semantic=None):
    from triton._C.libtriton.ascend import ir
    from triton.language.extra.tla.builder import setup_unified_builder

    builder = _semantic.builder
    if not hasattr(builder, "create_simd_group_reduce"):
        setup_unified_builder(builder, ir.tla_builder(anchor.handle.get_context(), builder.options.arch))


@builtin
def _inverse_ub(buf, _semantic=None):
    return tla.buffer(buf.handle, tla.buffer_type(tuple(buf.shape), buf.dtype, "ub"))


@triton.jit
def _invert_routes_simd(dst, N, anchor, BLOCK_SORT: tl.constexpr):
    """Scatter sorted ranks into their unique K-major slots in UB."""
    _init_inverse_simd(anchor)
    dst_ub = _inverse_ub(bl.to_buffer(dst, al.ascend_address_space.UB))
    inverse_buf = bl.alloc(tl.int32, [BLOCK_SORT], al.ascend_address_space.UB)
    inverse_ub = _inverse_ub(inverse_buf)
    with tla.scope.simd():
        # Static UB offsets avoid an unsupported i32-to-index conversion
        # in the SIMD lowering of a runtime loop.
        for base in tl.static_range(0, BLOCK_SORT, 64):
            ranks = tla.simd.vci(base)
            valid = tla.simd.vcmps(ranks, N, op=tla.simd.CMP.LT)
            indices = tla.simd.vbitcast(tla.simd.vlds(dst_ub[base]), "uint32")
            tla.simd.vscatter(ranks, inverse_ub, indices, mask=valid)
    return bl.to_tensor(inverse_buf)


@triton.jit
def _k_major_slot(row, N, TOP_K):
    token = row // TOP_K
    return (row - token * TOP_K) * (N // TOP_K) + token


@triton.jit
def _short_sort_outputs(input_ids, anchor, N: tl.constexpr, LOG_N: tl.constexpr):
    """Build the short top-8 routing metadata in one SIMD scope."""
    _init_inverse_simd(anchor)
    source = _inverse_ub(bl.to_buffer(input_ids, al.ascend_address_space.UB))
    routes_buf = bl.alloc(tl.int32, [256], al.ascend_address_space.UB)
    counts_buf = bl.alloc(tl.int32, [512], al.ascend_address_space.UB)
    routes_ub = _inverse_ub(routes_buf)
    counts_ub = _inverse_ub(counts_buf)
    with tla.scope.simd():
        lanes = tla.simd.vci(0)
        zero = tla.simd.vdup(0, tl.int32)
        valid = tla.simd.vcmps(lanes, N, op=tla.simd.CMP.LT)
        input_vec = tla.simd.vlds(source[0])
        # The row field gives a stable tie break; sentinel expert 256 sorts last.
        keys = tla.simd.vor(tla.simd.vshls(input_vec, 6), lanes)
        keys = tla.simd.vsel(valid, keys, tla.simd.vdup(256 << 6, tl.int32))
        # Bitonic network. Only the first power-of-two run contains live keys.
        for stage in tl.static_range(1, LOG_N + 1):
            for step in tl.static_range(stage - 1, -1, -1):
                partner = tla.simd.vxor(lanes, tla.simd.vdup(1 << step, tl.int32))
                other = tla.simd.vselr(keys, tla.simd.vbitcast(partner, "uint32"))
                direction = tla.simd.vxor(tla.simd.vshrs(lanes, stage), tla.simd.vshrs(lanes, step))
                ascending = tla.simd.vcmps(
                    tla.simd.vand(direction, tla.simd.vdup(1, tl.int32)), 0, op=tla.simd.CMP.EQ)
                keys = tla.simd.vsel(ascending, tla.simd.vmin(keys, other), tla.simd.vmax(keys, other))

        forward = tla.simd.vand(keys, tla.simd.vdup(63, tl.int32))
        sorted_ids = tla.simd.vshrs(keys, 6)
        previous = tla.simd.vmax(tla.simd.vadds(lanes, -1), zero)
        previous_ids = tla.simd.vselr(sorted_ids, tla.simd.vbitcast(previous, "uint32"))
        first = tla.simd.pset(32, "VL1")
        different = tla.simd.vcmp(sorted_ids, previous_ids, op=tla.simd.CMP.NE)
        live = tla.simd.pand(valid, tla.simd.por(first, different))
        active = tla.simd.vsqz(sorted_ids, live)
        active_count = tla.simd.vcadd(tla.simd.vdup(1.0, tl.float32), mask=live)
        # Four register segments: sorted IDs, packed permutations, active IDs, count.
        tla.simd.vsts(routes_ub[0], sorted_ids, mask=valid)
        tla.simd.vsts(routes_ub[128], active)
        tla.simd.vsts(routes_ub[192], tla.simd.vbitcast(active_count, "int32"), mask=first)
        if N == 8:
            dst = forward
        else:
            k = tla.simd.vand(forward, tla.simd.vdup(7, tl.int32))
            dst = tla.simd.vadd(tla.simd.vmuls(k, N // 8), tla.simd.vshrs(forward, 3))
        tla.simd.vscatter(lanes, routes_ub, tla.simd.vbitcast(tla.simd.vadds(dst, 64), "uint32"), mask=valid)

        # The upper bound of each expert ID is its inclusive cumulative count.
        # The sentinel makes probes into padding fail, even for expert 255.
        for base in tl.static_range(0, 256, 64):
            threshold = tla.simd.vci(base)
            count = zero
            for shift in tl.static_range(LOG_N - 1, -1, -1):
                slot = tla.simd.vbitcast(tla.simd.vadds(count, (1 << shift) - 1), "uint32")
                probe = tla.simd.vselr(sorted_ids, slot)
                take = tla.simd.vcmp(probe, threshold, op=tla.simd.CMP.LE)
                count = tla.simd.vsel(take, tla.simd.vadds(count, 1 << shift), count)
            last = tla.simd.vselr(sorted_ids, tla.simd.vdup(N - 1, tl.uint32))
            count = tla.simd.vsel(tla.simd.vcmp(last, threshold, op=tla.simd.CMP.LE),
                                 tla.simd.vdup(N, tl.int32), count)
            # Insert zero high words in UB so the INT64 output has one contiguous GM store.
            lower = tla.simd.vshrs(lanes, 1)
            upper = tla.simd.vadds(lower, 32)
            even = tla.simd.vcmps(tla.simd.vand(lanes, tla.simd.vdup(1, tl.int32)), 0, op=tla.simd.CMP.EQ)
            lo32 = tla.simd.vselr(count, tla.simd.vbitcast(lower, "uint32"), mask=even)
            hi32 = tla.simd.vselr(count, tla.simd.vbitcast(upper, "uint32"), mask=even)
            tla.simd.vsts(counts_ub[2 * base], lo32)
            tla.simd.vsts(counts_ub[2 * base + 64], hi32)
        tla.simd.membar("VST_VLD")
        inverse = tla.simd.vlds(routes_ub[64])
        tla.simd.vsts(routes_ub[64], tla.simd.vor(forward, tla.simd.vshls(inverse, 8)), mask=valid)
    return bl.to_tensor(routes_buf), bl.to_tensor(counts_buf)


@triton.jit
def _short_sort(expert_idx_ptr, meta_ptr, sorted_row_ptr, tokens_count_i32,
                active_experts_ptr, tileid, tilecnt, runtime_n, N: tl.constexpr,
                LOG_N: tl.constexpr, BLOCK_E: tl.constexpr, EXPERT_START):
    zero = tl.minimum(runtime_n, 0)
    rows = tl.arange(0, 64)
    valid = (rows < runtime_n) & (tileid < tilecnt)
    experts = tl.load(expert_idx_ptr + rows, mask=valid, other=zero) - EXPERT_START
    routes, counts = _short_sort_outputs(experts, meta_ptr, N, LOG_N)
    slots = tl.arange(0, 1 << LOG_N)
    route_valid = (tileid < tilecnt) & (slots < N)
    ids = tl.gather(routes, slots, 0)
    perm = tl.gather(routes, slots + 64, 0)
    tl.store(meta_ptr + slots, ids + EXPERT_START, mask=route_valid)
    tl.store(meta_ptr + N + slots, perm & 63, mask=route_valid)
    tl.store(sorted_row_ptr + slots, perm >> 8, mask=route_valid)
    lanes = tl.arange(0, BLOCK_E)
    tl.store(tokens_count_i32 + tl.arange(0, BLOCK_E * 2), counts)
    active_count = tl.gather(routes, tl.arange(0, 1) + 192, 0).to(tl.float32, bitcast=True).to(tl.int32)
    active = tl.gather(routes, slots + 128, 0)
    tl.store(active_experts_ptr + 1 + slots, tl.where(slots < active_count, active, zero))
    tl.store(active_experts_ptr + 1 + lanes, tl.full((BLOCK_E,), zero, tl.int32), mask=lanes >= (1 << LOG_N))
    tl.store(active_experts_ptr + tl.arange(0, 1), active_count)
    # Top-8 makes N already aligned to eight, including the workspace offsets.
    tl.store(meta_ptr + 2 * N + lanes, tl.where(lanes == ((active_count + 3) & -4), runtime_n, zero))
    tl.store(meta_ptr + 2 * N + BLOCK_E + tl.arange(0, 1), tl.full((1,), runtime_n, tl.int32))


@triton.jit
def moe_sort_expertidx_and_token_count_compute(
    ios, args, tileid, tilecnt,
    BLOCK_SORT: tl.constexpr,
    BLOCK_E: tl.constexpr,
    SHORT_N: tl.constexpr = 0,
    LOG_N: tl.constexpr = 0,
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

        if SHORT_N and BLOCK_SORT == 64 and _supports_simd_inverse():
            _short_sort(expert_idx_ptr, meta_ptr, sorted_row_ptr, tokens_count_i32, active_experts_ptr,
                        tileid, tilecnt, N, SHORT_N, LOG_N, BLOCK_E, EXPERT_START)
        else:
            _sort_routes(expert_idx_ptr, meta_ptr, sorted_row_ptr, tokens_count_i32, active_experts_ptr,
                         tileid, tilecnt, N, TOP_K, EXPERT_START, EXPERT_END, dispatch_zero,
                         BLOCK_SORT, BLOCK_E)


@triton.jit
def _sort_routes(expert_idx_ptr, meta_ptr, sorted_row_ptr, tokens_count_i32, active_experts_ptr,
                 tileid, tilecnt, N, TOP_K, EXPERT_START, EXPERT_END, dispatch_zero,
                 BLOCK_SORT: tl.constexpr, BLOCK_E: tl.constexpr):
    with al.scope(core_mode="vector"):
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
        # at BLOCK_SORT=4096 the two full-width sorts take ~0.56 ms of the 0.69 ms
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

        # Invert the permutation: dst is the K-major slot of the source
        # row that landed at rank `rows`.
        if BLOCK_SORT == 1024 and _supports_simd_inverse():
            if TOP_K == 8:
                # Valid source rows are nonnegative: /8 and %8 are exact.
                dst = (sorted_row & 7) * (N >> 3) + (sorted_row >> 3)
            else:
                dst = _k_major_slot(sorted_row, N, TOP_K)
            # Use an explicit UB scatter: a data-dependent tl.store uses a
            # different lowering and can overrun its UB buffer on the 950.
            valid_rows = tl.where(tileid < tilecnt, N, dispatch_zero)
            dst = tl.where(lane_mask, dst, dispatch_zero)
            inverse = _invert_routes_simd(dst, valid_rows, sorted_row_ptr, BLOCK_SORT)
        else:
            dst = _k_major_slot(sorted_row, N, TOP_K)
            inv_key = tl.where(
                lane_mask, (BLOCK_SORT - 1 - dst) * BLOCK_SORT + rows, dispatch_zero
            )
            if BLOCK_SORT <= 4096:
                inv_sorted = al.sort(
                    inv_key.to(tl.float32), dim=-1, descending=True).to(tl.int32)
            else:
                inv_sorted = al.sort(inv_key, dim=-1, descending=True)
            inverse = inv_sorted % BLOCK_SORT
        tl.store(sorted_row_ptr + rows, inverse, mask=lane_mask)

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
