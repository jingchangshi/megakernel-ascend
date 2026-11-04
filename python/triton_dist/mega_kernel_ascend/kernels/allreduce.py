# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# AllReduce uses a non-waiting publish task followed by tiled reductions.
# Graph dependencies keep every local reduction behind the publisher, so
# waiting reductions cannot occupy all cores before later windows are sent.
#
# Tiling contract "allreduce.1d": N and TILE_N arrive in the per-op args
# slot at runtime; BLOCK_N is the compiled column chunk (keep in sync
# with tiling/ops/allreduce.py).

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
from triton_dist.language.extra import libshmem_device

# int32 words per flag/epoch slot (mirrors the vendor sync layout).
SYNC_FLAG_STRIDE = tl.constexpr(16)


@triton.jit
def allreduce_publish_compute(ios, args, tileid, tilecnt,
                              WORLD_SIZE: tl.constexpr):
    """Publish every input window without waiting for another task.

    One tile owns ios=[x, stage_shmem, sync_shmem]. Each landed window
    adds one to the destination's counter for this rank.
    """
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        N = tl.load(arg_ptr + 0)
        TILE_N = tl.load(arg_ptr + 1)
        i64_ptr = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        x_ptr = tl.load(i64_ptr).to(tl.pointer_type(tl.bfloat16))
        stage_ptr = tl.load(i64_ptr + 1).to(tl.pointer_type(tl.bfloat16))
        sync_ptr = tl.load(i64_ptr + 2).to(tl.pointer_type(tl.int32))
        rank = libshmem_device.my_pe()
        for n_start in tl.range(0, N, TILE_N):
            n_bytes = tl.minimum(TILE_N, N - n_start) * 2
            for pe in range(WORLD_SIZE):
                libshmem_device.putmem_signal(
                    stage_ptr + rank * N + n_start, x_ptr + n_start, n_bytes,
                    sync_ptr + rank * SYNC_FLAG_STRIDE, 1,
                    libshmem_device.ACLSHMEM_SIGNAL_ADD, pe)


@triton.jit
def allreduce_compute(ios, args, tileid, tilecnt,
                      BLOCK_N: tl.constexpr, WORLD_SIZE: tl.constexpr):
    """Wait for the published input, then reduce this tile's window.

    ios=[stage_shmem, sync_shmem, output]. The first WORLD_SIZE sync slots
    count landed windows, followed by one persisted epoch per reduction
    tile. Rounds must be serialized by a host barrier between launches.
    Accumulation retains the vendor's BF16 per-add rounding.
    """
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        N = tl.load(arg_ptr + 0)
        TILE_N = tl.load(arg_ptr + 1)
        i64_ptr = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        stage_ptr = tl.load(i64_ptr).to(tl.pointer_type(tl.bfloat16))
        sync_ptr = tl.load(i64_ptr + 1).to(tl.pointer_type(tl.int32))
        out_ptr = tl.load(i64_ptr + 2).to(tl.pointer_type(tl.bfloat16))
        n_start = tileid * TILE_N

        # Per-tile generation epoch: +1 per invocation, so the counting
        # targets advance every round and stale counts never satisfy a
        # wait.
        epoch_ptr = sync_ptr + (WORLD_SIZE + tileid) * SYNC_FLAG_STRIDE
        generation = tl.load(epoch_ptr) + 1

        # Wait phase: every rank's counter must reach this round's
        # target -- all tilecnt windows of this round landed on THIS
        # card.
        target = generation * tilecnt
        for r in range(WORLD_SIZE):
            libshmem_device.signal_wait_until(
                sync_ptr + r * SYNC_FLAG_STRIDE, libshmem_device.ACLSHMEM_CMP_GE, target)

        # Reduce over the local stage windows only -- no remote reads.
        lanes = tl.arange(0, BLOCK_N)
        for col in tl.range(0, TILE_N, BLOCK_N):
            offs = n_start + col + lanes
            mask = offs < N
            acc = tl.zeros([BLOCK_N], dtype=tl.float32)
            for r in range(WORLD_SIZE):
                src = stage_ptr + r * N + n_start + col
                window = tl.load(src + lanes, mask=mask, other=0.0)
                acc = (acc + window.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            tl.store(out_ptr + offs, acc.to(tl.bfloat16), mask=mask)

        # Persist this round's generation for the next invocation. The
        # caller serializes rounds with a host barrier between launches
        # (as the vendor harness does), which also protects the stage
        # windows against cross-round overwrite.
        tl.store(epoch_ptr, generation)
