# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named expert-compaction compute kernel for Blade megakernel (no scheduling).
# The expert count is packed by the compact_active_experts.single tiling spec;
# dtype and scan chunk size are supplied by models_blade/tasks/compact_active_experts.py.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def compact_active_experts_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_N: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """Compact experts with positive counts, preserving ascending expert IDs.

    ABI:
        ios: int64 addresses [counts, active_experts]. Counts is a contiguous
            DTYPE array of num_experts elements (e.g. int32 or int64).
            Active_experts is a contiguous int32 array of num_experts + 1
            elements; input and output must not overlap.
        args: packed int32 [num_experts], with num_experts >= 0.
        tileid/tilecnt: scheduler tile index/count; only tile 0 performs work.
        BLOCK_N: positive power-of-two scan chunk size, independent of num_experts.
        DTYPE: count element type, corresponding to AscendC's CountT.

    Output is [active_count, expert_id_0, ...]. Only this valid prefix is
    written; the remaining output elements are untouched. With zero experts,
    only active_experts[0] is written, with value zero.

    Each chunk uses the AscendC copy-in / local scalar scan / copy-out pattern.
    Local tensors have fixed BLOCK_N capacity, so large expert arrays do not
    require a UB allocation proportional to num_experts. The compiler manages
    pipeline synchronization for the load, local tensor updates, and store.
    """
    tl.static_assert(BLOCK_N > 0 and (BLOCK_N & (BLOCK_N - 1)) == 0,
                     "BLOCK_N must be a positive power of two")
    with al.scope(core_mode="vector"):
        if tileid == 0:
            arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
            num_experts = tl.load(arg_ptr)
            pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
            active_experts_ptr = tl.load(pointers + 1).to(tl.pointer_type(tl.int32))

            active_count = tl.full((), 0, tl.int32)
            if num_experts > 0:
                counts_ptr = tl.load(pointers + 0).to(tl.pointer_type(DTYPE))
                lanes = tl.arange(0, BLOCK_N)
                for start in tl.range(0, num_experts, BLOCK_N):
                    chunk_size = tl.minimum(BLOCK_N, num_experts - start)
                    # GM -> local tensor: one contiguous, tail-masked load.
                    counts_local = tl.load(
                        counts_ptr + start + lanes,
                        mask=lanes < chunk_size,
                        other=0,
                    )
                    active_local = tl.zeros((BLOCK_N,), dtype=tl.int32)
                    chunk_active = tl.full((), 0, tl.int32)
                    for local_id in tl.range(0, chunk_size):
                        count = al.get_element(counts_local, (local_id,))
                        if count > 0:
                            # Update the local tensor, not a GM scatter. Before
                            # insertion, chunk_active <= local_id < BLOCK_N.
                            expert = tl.full((1,), start + local_id, tl.int32)
                            active_local = al.insert_slice(
                                active_local, expert,
                                offsets=(chunk_active,), sizes=(1,), strides=(1,),
                            )
                            chunk_active += 1

                    if chunk_active > 0:
                        # Local tensor -> GM: consecutive addresses with a
                        # prefix mask. Empty chunks perform no output transfer.
                        tl.store(
                            active_experts_ptr + active_count + 1 + lanes,
                            active_local,
                            mask=lanes < chunk_active,
                        )
                    active_count += chunk_active

            tl.store(active_experts_ptr, active_count)
