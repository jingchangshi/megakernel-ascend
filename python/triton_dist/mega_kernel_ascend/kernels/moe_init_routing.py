# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Single-tile exact-key routing with bounded reduction-sort fallback."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def _routing_ptr(ios, slot: tl.constexpr, dtype: tl.constexpr):
    return tl.load((ios.to(tl.uint64) + slot * 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(dtype))


@triton.jit
def _routing_all(condition, BLOCK_R: tl.constexpr):
    # Use a 2-D FP32 reduction for the Ascend vector lowering. Counts up to
    # BLOCK_R <= 2048 are exact; the final one-element reduction is scalar.
    bad = tl.where(condition, 0.0, 1.0)
    return tl.sum(tl.sum(tl.reshape(bad, (1, BLOCK_R)), 1), 0) == 0


@triton.jit
def _routing_input_valid(rows, ids, N, NUM_EXPERTS: tl.constexpr, BLOCK_R: tl.constexpr):
    lanes = tl.arange(0, BLOCK_R)
    active = lanes < N
    source = tl.load(rows + lanes, active, other=0)
    expert = tl.load(ids + lanes, active, other=0)
    rows_ok = _routing_all((~active) | ((source >= 0) & (source < N)), BLOCK_R)
    experts_ok = _routing_all((~active) | ((expert >= 0) & (expert < NUM_EXPERTS)), BLOCK_R)
    return rows_ok, experts_ok


# Inline helpers: retained noinline tt.call is not supported by the tested
# Ascend adapter. Keep key vectors and sorted results in SSA. GM scratch is
# diagnostic output and must not be reloaded by later permutation stages.
@triton.jit
def _routing_sort_exact_keys(keys, ordered, BLOCK_R: tl.constexpr):
    # Host and compile-time guards keep every
    # valid and dummy integer key within FP32's exact-integer range. GM
    # storage and decoding remain INT32; no approximate index encoding.
    lanes = tl.arange(0, BLOCK_R)
    values = keys.to(tl.float32)
    if BLOCK_R <= 256:
        # The native sort helper faults for some small-routing megakernels,
        # even with full-width GM staging. Use a bounded O(BLOCK_R**2) path.
        # All three encodings are unique, including dummy routes and source
        # keys with duplicate row IDs (their destination bits still differ).
        # Each maximum therefore removes exactly one key. Use the same 2-D
        # reduction form as the input validators rather than a native sort.
        sorted_values = tl.full((BLOCK_R,), 0.0, tl.float32)
        for position in range(BLOCK_R):
            best = tl.max(tl.max(tl.reshape(values, (1, BLOCK_R)), 1), 0)
            sorted_values = tl.where(lanes == position, best, sorted_values)
            values = tl.where(values == best, float("-inf"), values)
    else:
        sorted_values = al.sort(values, dim=-1, descending=True)
    result = sorted_values.to(tl.int32)
    tl.store(ordered + lanes, result)
    return result


@triton.jit
def _routing_sort(ids, input_keys, ordered, N, NUM_EXPERTS: tl.constexpr, BLOCK_R: tl.constexpr):
    # Host tiling enforces BLOCK_R >= T*K, T*K <= 2048 and the INT32 key
    # bound. Device validation checks actual expert values before encoding.
    lanes = tl.arange(0, BLOCK_R)
    # Dummy routes N..BLOCK_R-1 belong to an expert after every real expert.
    # They have unique finite keys and sort after all real routes, in lane
    # order. All later sorts can therefore process a full-width permutation.
    # Build dummy IDs explicitly. The tested non-full-block lowering produced
    # zero in masked lanes for other=NUM_EXPERTS, letting dummy routes enter
    # the real experts' sorted prefix. Only rely on zero-filled masked loads.
    expert = tl.load(ids + lanes, lanes < N, other=0)
    expert = expert + (lanes >= N).to(tl.int32) * NUM_EXPERTS
    keys = -(expert * BLOCK_R + lanes)
    # Record every pre-sort key, including padding, for exact diagnostics.
    tl.store(input_keys + lanes, keys)
    return _routing_sort_exact_keys(keys, ordered, BLOCK_R)


@triton.jit
def _routing_invert_routes(expert_order, route_keys, route_ordered, BLOCK_R: tl.constexpr):
    lanes = tl.arange(0, BLOCK_R)
    # Dummy routes retain their lane numbers; inversion includes them too.
    key = -expert_order
    route = key % BLOCK_R
    encoded = -(route * BLOCK_R + lanes)
    tl.store(route_keys + lanes, encoded)
    return _routing_sort_exact_keys(encoded, route_ordered, BLOCK_R)


@triton.jit
def _routing_invert_sources(rows, route_order, source_keys, source_ordered, N, BLOCK_R: tl.constexpr):
    lanes = tl.arange(0, BLOCK_R)
    active = lanes < N
    source = tl.load(rows + lanes, active, other=0)
    source = tl.where(active, source, lanes)
    key = -route_order
    target = key % BLOCK_R
    # A second permutation inversion orders destinations by caller-provided
    # source ID. This avoids arbitrary vector gather/scatter addresses.
    encoded = -(source * BLOCK_R + target)
    tl.store(source_keys + lanes, encoded)
    return _routing_sort_exact_keys(encoded, source_ordered, BLOCK_R)


@triton.jit
def _routing_mapping_valid(source_order, N, BLOCK_R: tl.constexpr):
    lanes = tl.arange(0, BLOCK_R)
    active = lanes < N
    key = -source_order
    # Sorted source IDs equal 0..N-1 iff the input is a complete permutation.
    # Range checks alone cannot detect duplicate IDs and unwritten inverse slots.
    source_ok = (key // BLOCK_R) == lanes
    target = key % BLOCK_R
    # Validate real and dummy sources. Real destinations stay below N;
    # dummy routes must keep their identity mapping and never reach outputs.
    target_ok = tl.where(active, (target >= 0) & (target < N), target == lanes)
    return _routing_all(source_ok & target_ok, BLOCK_R)


@triton.jit
def _routing_metadata(expert_order, source_order, inverse, sorted_experts, N, BLOCK_R: tl.constexpr):
    lanes = tl.arange(0, BLOCK_R)
    active = lanes < N
    expert_key = -expert_order
    source_key = -source_order
    tl.store(inverse + lanes, source_key % BLOCK_R, active)
    tl.store(sorted_experts + lanes, expert_key // BLOCK_R, active)


@triton.jit
def _routing_copy(x, inverse, output, T, H, N, BLOCK_H: tl.constexpr):
    # One scalar destination load per row; feature loads and stores remain
    # contiguous vectors. Mapping metadata is written in batches above.
    lanes = tl.arange(0, BLOCK_H)
    for source in range(N):
        target = tl.load(inverse + source).to(tl.int64)
        in_range = (target >= 0) & (target < N)
        tl.device_assert(in_range, "moe_init_routing: destination index out of range")
        safe_target = tl.where(in_range, target, 0)
        for start in tl.range(0, H, BLOCK_H):
            cols = start + lanes
            valid = (cols < H) & in_range
            value = tl.load(x + (source % T) * H + cols, valid, other=0.0)
            tl.store(output + safe_target * H + cols, value, valid)


@triton.jit
def moe_init_routing_compute(
    ios,
    args,
    tileid,
    tilecnt,
    DTYPE: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Validate each replay, sort routes, invert permutations and copy rows.

    Three public outputs plus private INT32 scratch [6,BLOCK_R]. Exactly one
    tile is registered. Blade compiles with debug=True for device assertions.
    Explicit branches also prevent invalid input from reaching public writes
    when assertions are disabled. No validation copies indices to the host.
    """
    tl.static_assert((NUM_EXPERTS + 1) * BLOCK_R <= 16777216, "real and dummy keys must be exact in FP32")
    tl.static_assert(BLOCK_R * BLOCK_R <= 16777216, "permutation keys must be exact in FP32")
    with al.scope(core_mode="vector"):
        p = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        T, H, K = tl.load(p), tl.load(p + 1), tl.load(p + 2)
        N = T.to(tl.int64) * K
        x = _routing_ptr(ios, 0, DTYPE)
        rows = _routing_ptr(ios, 1, tl.int32)
        ids = _routing_ptr(ios, 2, tl.int32)
        output = _routing_ptr(ios, 3, DTYPE)
        inverse = _routing_ptr(ios, 4, tl.int32)
        sorted_experts = _routing_ptr(ios, 5, tl.int32)
        scratch = _routing_ptr(ios, 6, tl.int32)
        rows_ok, experts_ok = _routing_input_valid(rows, ids, N, NUM_EXPERTS, BLOCK_R)
        tl.device_assert(rows_ok, "moe_init_routing: row_idx must be in [0,T*K)")
        tl.device_assert(experts_ok, "moe_init_routing: expert_idx must be in [0,num_experts)")
        if rows_ok & experts_ok:
            expert_order = _routing_sort(ids, scratch + 5 * BLOCK_R, scratch, N, NUM_EXPERTS, BLOCK_R)
            route_order = _routing_invert_routes(expert_order, scratch + BLOCK_R, scratch + 2 * BLOCK_R, BLOCK_R)
            source_order = _routing_invert_sources(
                rows, route_order, scratch + 3 * BLOCK_R, scratch + 4 * BLOCK_R, N, BLOCK_R
            )
            permutation_ok = _routing_mapping_valid(source_order, N, BLOCK_R)
            tl.device_assert(permutation_ok, "moe_init_routing: row_idx must be a permutation of [0,T*K)")
            if permutation_ok:
                _routing_metadata(expert_order, source_order, inverse, sorted_experts, N, BLOCK_R)
                # The feature-copy loop reads inverse through scalar GM loads.
                tl.debug_barrier()
                _routing_copy(x, inverse, output, T, H, N, BLOCK_H)
