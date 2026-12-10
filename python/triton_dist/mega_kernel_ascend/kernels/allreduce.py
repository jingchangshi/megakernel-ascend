# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Fused one-shot AllReduce for the Blade megakernel.
#
# One op, one tile per window (tilecnt = ceil(N / TILE_N), capped at the
# resident block budget so every tile is co-resident):
#   tile j pushes its own window j to every peer, then waits only for
#   window j from every peer, then reduces window j. Copy of one window
#   overlaps the Add of every other window -- no op-level fence.
#
# sync layout (int32 words, SYNC_FLAG_STRIDE per slot, window-major):
#   [(j * W + r) * STRIDE]                 per (window, source-rank) SET flag
#   [(tilecnt * W + j) * STRIDE]           per-window generation epoch
#   [(tilecnt * (W + 1) + j * W + r) * S]  per (window, peer) READ_DONE ACK flag
# Zero the area once before the first launch; rounds are serialized by the
# caller's host barrier, as in the vendor harness.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
from triton_dist.language.extra import libshmem_device

# int32 words per flag/epoch slot (mirrors the vendor kFlagStride).
SYNC_FLAG_STRIDE = tl.constexpr(16)
@triton.jit
def allreduce_compute(ios, args, tileid, tilecnt,
                      BLOCK_N: tl.constexpr, WORLD_SIZE: tl.constexpr):
    """Push window j, wait for window j, reduce window j.

    ios = [x, stage_shmem, sync_shmem, output]; args = int32 [N, TILE_N].
    tile j copies its own TILE_N slice of x to every card's stage row
    ``rank``, waits for the same slice from every peer, then reduces over
    the local stage rows. Copy and Add overlap across windows because each
    tile only depends on its own window.
    """
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        N = tl.load(arg_ptr + 0)
        TILE_N = tl.load(arg_ptr + 1)

        i64_ptr = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        x_ptr = tl.load(i64_ptr).to(tl.pointer_type(tl.bfloat16))
        stage_ptr = tl.load(i64_ptr + 1).to(tl.pointer_type(tl.bfloat16))
        sync_ptr = tl.load(i64_ptr + 2).to(tl.pointer_type(tl.int32))
        out_ptr = tl.load(i64_ptr + 3).to(tl.pointer_type(tl.bfloat16))

        rank = libshmem_device.my_pe()
        n_start = tileid * TILE_N
        tile_len = tl.maximum(tl.minimum(TILE_N, N - n_start), 0)

        # Per-window generation, persisted so stale counters from earlier
        # rounds never satisfy the next round's wait.
        epoch_ptr = sync_ptr + (tilecnt * WORLD_SIZE + tileid) * SYNC_FLAG_STRIDE
        generation = tl.load(epoch_ptr) + 1

        # Pull model: stage my window j into my own symmetric buffer (first N
        # elements), then signal peers that it is readable. No data is pushed.
        lanes = tl.arange(0, BLOCK_N)
        for col in tl.range(0, tile_len, BLOCK_N):
            offs = n_start + col + lanes
            mask = offs < N
            value = tl.load(x_ptr + offs, mask=mask, other=0)
            tl.store(stage_ptr + offs, value, mask=mask)
        # Make the local stage visible before the ready signal.
        libshmem_device.fence()
        slot = sync_ptr + (tileid * WORLD_SIZE + rank) * SYNC_FLAG_STRIDE
        for pe in range(WORLD_SIZE):
            if pe != rank:
                libshmem_device.signal_op(
                    slot, generation, libshmem_device.ACLSHMEM_SIGNAL_SET, pe)

        # Wait for every peer's window j to be staged.
        for r in range(WORLD_SIZE):
            if r != rank:
                libshmem_device.signal_wait_until(
                    sync_ptr + (tileid * WORLD_SIZE + r) * SYNC_FLAG_STRIDE,
                    libshmem_device.ACLSHMEM_CMP_GE, generation)

        # Reduce: self from x, peers via a direct remote->UB load.
        for col in tl.range(0, tile_len, BLOCK_N):
            offs = n_start + col + lanes
            mask = offs < N
            acc = tl.zeros([BLOCK_N], dtype=tl.float32)
            for r in range(WORLD_SIZE):
                if r == rank:
                    window = tl.load(x_ptr + offs, mask=mask, other=0)
                else:
                    remote = libshmem_device.remote_ptr(stage_ptr, r)
                    window = tl.load(remote + offs, mask=mask, other=0)
                acc = (acc + window.to(tl.float32)).to(tl.bfloat16).to(
                    tl.float32)
            tl.store(out_ptr + offs, acc.to(tl.bfloat16), mask=mask)

        # Ensure all remote stage loads retire before signalling READ_DONE.
        libshmem_device.fence()

        # Acknowledge completion of remote stage reads before peers may reuse
        # the shared stage buffer in a subsequent collective.
        ack_base = tilecnt * (WORLD_SIZE + 1)
        ack_slot = sync_ptr + (ack_base + tileid * WORLD_SIZE + rank) * SYNC_FLAG_STRIDE
        for pe in range(WORLD_SIZE):
            if pe != rank:
                libshmem_device.signal_op(
                    ack_slot, generation, libshmem_device.ACLSHMEM_SIGNAL_SET, pe)
        for r in range(WORLD_SIZE):
            if r != rank:
                libshmem_device.signal_wait_until(
                    sync_ptr + (ack_base + tileid * WORLD_SIZE + r) * SYNC_FLAG_STRIDE,
                    libshmem_device.ACLSHMEM_CMP_GE, generation)

        # Persist this round's generation for the next invocation.
        tl.store(epoch_ptr, generation)
