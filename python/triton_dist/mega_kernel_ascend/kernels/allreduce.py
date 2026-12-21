# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Fused one-shot AllReduce for the Blade megakernel.
#
# One tile per flat balanced slice (tilecnt = rank count):
#   tile 0 copies the full local input into the local symmetric stage and
#   publishes one rank-ready flag. Every tile waits for all peer ranks, then
#   reduces its own slice from the peer stage with remote loads.
#
# SYNC (single-writer SIGNAL_SET(generation) only):
# Strictly use single-writer SIGNAL_SET(generation); never issue concurrent
# SIGNAL_ADD from multiple cores to the same remote address.
# Rationale (Ascend 950 + ACLSHMEM):
# 1. aclshmemx_signal_op operates on int32_t, which takes the async
#    Scalar -> UB -> MTE3 -> remote GM path on Ascend 950 MTE (only
#    uint32/int64/uint64 use Scalar AtomicAdd). Because it relies on UB staging
#    and caller-managed pipeline sync, concurrent/default-buffer usage risks
#    operand overwrite or corruption.
# 2. Multi-core concurrent non-idempotent RMW (SIGNAL_ADD) on a shared address
#    amplifies remote contention, and CANN SHMEM only explicitly guarantees
#    signal_set atomicity on Ascend 950 (while RDMA/UDMA disallow concurrent
#    RMA/AMO to the same PE). Any lost, duplicated, or corrupted add permanently
#    drifts the shared counter, causing deadlock or premature release.
# 3. Assigning disjoint 64B-aligned slots per (src_rank, stager_id) with
#    idempotent SIGNAL_SET(generation) eliminates multi-writer contention and
#    false sharing, ensuring consistent, safe behavior across MTE/UDMA/RDMA.
#
# sync layout (int32 words, SYNC_FLAG_STRIDE per slot):
#   [r * STRIDE]                                   per-source-rank ready SET flag.
#                                                  Rank r writes its generation once its
#                                                  full local stage is ready.
#   [(WORLD_SIZE + tile) * STRIDE]                 per-tile generation epoch.
#   [(WORLD_SIZE + tilecnt + tile * WORLD_SIZE + r) * STRIDE]
#                                                  per-(tile, peer) READ_DONE ACK SET flag.
# A tile reads its epoch k and waits every peer flag == k, reduces its slice,
# then fences remote loads and exchanges per-(tile, peer) READ_DONE ACKs before
# persisting epoch k. Without ACK, a fast rank can reuse a shared
# ShmemRecyclable stage while a slow peer's tile still remote-loads its slice.
# Zero the area once before the first launch; rounds are serialized by the
# caller's host barrier, as in the vendor harness.

import triton.language as tl
import triton.language.extra.tla as tla
from triton_dist.language.extra import libshmem_device

# int32 words per flag/epoch slot (mirrors the vendor kFlagStride).
SYNC_FLAG_STRIDE = tl.constexpr(16)
# BF16 SIMD register width. The reduction walks the staged UB block one full
# register at a time.
REDUCE_LANES = tl.constexpr(128)


@tla.jit
def allreduce_compute(ios, args, tileid, tilecnt,
                      BLOCK_N: tl.constexpr, WORLD_SIZE: tl.constexpr):
    """Stage the full input, then reduce one flat balanced slice.

    ios = [x, stage_shmem, sync_shmem, output]; args = int32 [N].
    Tile j stages its flat balanced slice, waits for the same slice from every
    peer, then reduces that window.
    """
    tl.static_assert(BLOCK_N % REDUCE_LANES == 0)
    arena_elems: tl.constexpr = WORLD_SIZE * BLOCK_N
    copy_elems: tl.constexpr = arena_elems // 2
    tl.static_assert(copy_elems % REDUCE_LANES == 0)
    with tla.scope.vector():
        arg_ptr = args.to(tl.pointer_type(tl.int32))
        N = tla.load_scalar(tla.view(arg_ptr, (1,)))

        i64_ptr = ios.to(tl.pointer_type(tl.int64))
        x_ptr = tla.load_scalar(tla.view(i64_ptr, (1,))).to(tl.pointer_type(tl.bfloat16))
        stage_ptr = tla.load_scalar(tla.view(i64_ptr + 1, (1,))).to(tl.pointer_type(tl.bfloat16))
        sync_ptr = tla.load_scalar(tla.view(i64_ptr + 2, (1,))).to(tl.pointer_type(tl.int32))
        out_ptr = tla.load_scalar(tla.view(i64_ptr + 3, (1,))).to(tl.pointer_type(tl.bfloat16))

        rank = libshmem_device.my_pe()
        base = N // tilecnt
        extra = N % tilecnt
        n_start = tileid * base + tl.minimum(tileid, extra)
        tile_len = base + tl.where(tileid < extra, 1, 0)

        # Per-window generation, persisted so stale counters from earlier
        # rounds never satisfy the next round's wait. Epochs follow the
        # WORLD_SIZE rank-ready slots, matching the vendor sync layout.
        epoch_ptr = sync_ptr + (WORLD_SIZE + tileid) * SYNC_FLAG_STRIDE
        generation = tla.load_scalar(tla.view(epoch_ptr, (1,))) + 1

        # One UB arena serves both phases, matching AscendC: the copy phase
        # uses its two halves as ping-pong buffers, then the reduce phase
        # reuses the same storage as per-rank slots.
        slots = tla.alloc((WORLD_SIZE, BLOCK_N), tl.bfloat16)
        flat = tla.reshape(slots, (arena_elems,))

        # One tile publishes the full local stage; the remaining tiles fan the
        # rank-ready flag out to their own peer, matching AscendC instead of
        # serializing every remote signal on tile 0.
        slot = sync_ptr + rank * SYNC_FLAG_STRIDE
        if tileid == 0:
            tla.sync.set_flag(tla.sync.PIPE.MTE3, tla.sync.PIPE.MTE2, 0)
            tla.sync.set_flag(tla.sync.PIPE.MTE3, tla.sync.PIPE.MTE2, 1)
            for off in tl.range(0, N, copy_elems):
                count = tl.minimum(copy_elems, N - off)
                ping = (off // copy_elems) % 2
                buf = tla.subview(flat, (ping * copy_elems,), (count,))
                tla.sync.wait_flag(tla.sync.PIPE.MTE3, tla.sync.PIPE.MTE2, ping)
                tla.load_gm_to_ub(
                    tla.view(x_ptr + off, (count,)), buf)
                tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE3, ping)
                tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE3, ping)
                tla.store_ub_to_gm(
                    buf, tla.view(stage_ptr + off, (count,)))
                tla.sync.set_flag(tla.sync.PIPE.MTE3, tla.sync.PIPE.MTE2, ping)
            tla.sync.wait_flag(tla.sync.PIPE.MTE3, tla.sync.PIPE.MTE2, 0)
            tla.sync.wait_flag(tla.sync.PIPE.MTE3, tla.sync.PIPE.MTE2, 1)
            libshmem_device.fence()
            tla.sync.barrier(tla.sync.PIPE.ALL)
            libshmem_device.signal_op(
                slot, generation, libshmem_device.ACLSHMEM_SIGNAL_SET, rank)
        else:
            libshmem_device.signal_wait_until(
                slot, libshmem_device.ACLSHMEM_CMP_EQ, generation)
        if tileid != rank:
            libshmem_device.signal_op(
                slot, generation, libshmem_device.ACLSHMEM_SIGNAL_SET, tileid)

        # AscendC one-shot mainloop: rank 0 is the sum buffer. Other ranks
        # are issued as soon as their ready flag is observed, then reduced in
        # rank order so BF16 accumulation stays deterministic.
        chunks = tl.cdiv(tile_len, BLOCK_N)
        for chunk in tl.range(0, chunks):
            block_off = chunk * BLOCK_N
            block_count = tl.minimum(BLOCK_N, tile_len - block_off)
            block_start = n_start + block_off

            issued = 0
            if chunk != 0:
                # The generation is fixed across chunks: after chunk 0 all
                # rank-ready flags have been observed. Issue every rank load
                # directly instead of polling signal_test again.
                for source_rank in tl.range(0, WORLD_SIZE):
                    if source_rank == rank:
                        tla.load_gm_to_ub(
                            tla.view(stage_ptr + block_start, (block_count,)),
                            tla.subview(flat, (source_rank * BLOCK_N,), (block_count,)))
                    else:
                        source = libshmem_device.remote_ptr(stage_ptr, source_rank)
                        tla.load_gm_to_ub(
                            tla.view(source + block_start, (block_count,)),
                            tla.subview(flat, (source_rank * BLOCK_N,), (block_count,)))
                    tla.sync.set_flag(
                        tla.sync.PIPE.MTE2, tla.sync.PIPE.V, source_rank)
                issued = (1 << WORLD_SIZE) - 1

            for reduce_rank in tl.range(0, WORLD_SIZE):
                reduce_bit = 1 << reduce_rank
                # Poll all unissued ranks. Any ready peer starts its DMA
                # immediately; only the add order is fixed to rank order.
                while (issued & reduce_bit) == 0:
                    for source_rank in tl.range(0, WORLD_SIZE):
                        source_bit = 1 << source_rank
                        if (issued & source_bit) == 0:
                            source_flag = sync_ptr + source_rank * SYNC_FLAG_STRIDE
                            if libshmem_device.signal_test(
                                    source_flag,
                                    libshmem_device.ACLSHMEM_CMP_EQ,
                                    generation) != 0:
                                if source_rank == rank:
                                    tla.load_gm_to_ub(
                                        tla.view(stage_ptr + block_start,
                                                 (block_count,)),
                                        tla.subview(flat, (source_rank * BLOCK_N,),
                                                    (block_count,)))
                                else:
                                    source = libshmem_device.remote_ptr(
                                        stage_ptr, source_rank)
                                    tla.load_gm_to_ub(
                                        tla.view(source + block_start,
                                                 (block_count,)),
                                        tla.subview(flat, (source_rank * BLOCK_N,),
                                                    (block_count,)))
                                tla.sync.set_flag(
                                    tla.sync.PIPE.MTE2, tla.sync.PIPE.V,
                                    source_rank)
                                issued = issued | source_bit

                tla.sync.wait_flag(
                    tla.sync.PIPE.MTE2, tla.sync.PIPE.V, reduce_rank)
                if reduce_rank != 0:
                    with tla.scope.simd():
                        for lane in range(0, block_count, REDUCE_LANES):
                            acc = tla.simd.vlds(slots[0, lane])
                            acc = tla.simd.vadd(
                                acc, tla.simd.vlds(slots[reduce_rank, lane]))
                            tla.simd.vsts(slots[0, lane], acc)

            tla.sync.set_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 0)
            tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 0)
            tla.store_ub_to_gm(
                tla.subview(flat, (0,), (block_count,)),
                tla.view(out_ptr + block_start, (block_count,)))
            tla.sync.barrier(tla.sync.PIPE.MTE3)
            tla.sync.barrier(tla.sync.PIPE.ALL)

        # Ensure all remote stage loads retire before signalling READ_DONE.
        libshmem_device.fence()

        # Acknowledge completion of remote stage reads before peers may reuse
        # the shared stage buffer in a subsequent collective.
        ack_base = WORLD_SIZE + tilecnt
        ack_slot = sync_ptr + (ack_base + tileid * WORLD_SIZE + rank) * SYNC_FLAG_STRIDE
        for pe in tl.range(0, WORLD_SIZE):
            if pe != rank:
                libshmem_device.signal_op(
                    ack_slot, generation, libshmem_device.ACLSHMEM_SIGNAL_SET, pe)
        for r in tl.range(0, WORLD_SIZE):
            if r != rank:
                libshmem_device.signal_wait_until(
                    sync_ptr + (ack_base + tileid * WORLD_SIZE + r) * SYNC_FLAG_STRIDE,
                    libshmem_device.ACLSHMEM_CMP_GE, generation)

        # Persist this round's generation for the next invocation.
        tla.store_scalar(tla.view(epoch_ptr, (1,)), generation)
