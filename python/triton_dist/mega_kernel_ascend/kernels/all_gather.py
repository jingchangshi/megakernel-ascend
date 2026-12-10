# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# AllGather compute for Blade megakernel (local stage + remote pull +
# counting flags).
#
# Same choreography as allreduce: each tile copies its row window of
# local[M, N] into its own slot of the symmetric stage (slot = my rank),
# fences, then ADD-signals every peer. It then waits for each peer's
# counter to reach generation * tilecnt and reads that peer's rows out of
# the peer's stage with a remote->UB load. The self shard comes directly
# from local.
#
# Pull instead of push is the whole point: pushing meant world_size - 1
# shards were DMA'd into this card's HBM every tile and then read straight
# back, so a shard cost a fabric crossing plus an HBM write plus an HBM
# read. Staging locally costs one local write and the peers' reads land in
# UB, so HBM traffic per rank drops from ~(world_size + 1) * M * N to
# ~2 * M * N. Copies land in output[M, N * WORLD_SIZE] at
# output[:, r * N:(r + 1) * N]. No barrier_all -- cube / other AIV tiles
# in a fused training megakernel never arrive at a world barrier.
# Multi-rank tilecnt must fit the resident AIV budget: a waiting tile
# holds its core, so leftover tiles never signal.
# Reuse requires all ranks to finish reading stage before the next launch
# stages into it; callers must coordinate completion across ranks.
#
# ios[0]: local -- regular [M, N] (copied into stage, so no symmetric
#         placement required);
# ios[1]: stage_shmem -- symmetric [WORLD_SIZE * M * N]: rank r's rows
#         land at [r * M * N + ...];
# ios[2]: sync_shmem -- symmetric int32 flags:
#           [0 .. WORLD_SIZE * STRIDE)  per-rank window counters;
#           [WORLD_SIZE * STRIDE ...)   per-tile generation epochs;
# ios[3]: output -- regular [M, N * WORLD_SIZE].
# args = int32 [M, N, TILE_ROWS]. world_size=1 is a local copy.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
from triton_dist.language.extra import libshmem_device

# int32 words per flag/epoch slot (mirrors allreduce / vendor sync layout).
SYNC_FLAG_STRIDE = tl.constexpr(16)


@triton.jit
def all_gather_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    DATA_DTYPE: tl.constexpr,
    ELEM_BYTES: tl.constexpr,
):
    """ios = [local, stage, sync, output], args = int32 [M, N, TILE_ROWS]."""
    with al.scope(core_mode="vector"):
        i64_ptr = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        local_ptr = tl.load(i64_ptr).to(tl.pointer_type(DATA_DTYPE))
        stage_ptr = tl.load(i64_ptr + 1).to(tl.pointer_type(DATA_DTYPE))
        sync_ptr = tl.load(i64_ptr + 2).to(tl.pointer_type(tl.int32))
        out_ptr = tl.load(i64_ptr + 3).to(tl.pointer_type(DATA_DTYPE))

        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        TILE_ROWS = tl.load(arg_ptr + 2)
        gathered_n = N * WORLD_SIZE
        row_start = tileid * TILE_ROWS
        shard = M * N

        if WORLD_SIZE == 1:
            for row in tl.range(0, TILE_ROWS, BLOCK_M):
                rows = row_start + row + tl.arange(0, BLOCK_M)
                row_mask = (
                    (tileid < tilecnt) & (rows < M) & (rows < row_start + TILE_ROWS)
                )
                for col in tl.range(0, N, BLOCK_N):
                    cols = col + tl.arange(0, BLOCK_N)
                    mask = row_mask[:, None] & (cols[None, :] < N)
                    offsets = rows[:, None] * N + cols[None, :]
                    values = tl.load(local_ptr + offsets, mask=mask, other=0)
                    tl.store(out_ptr + offsets, values, mask=mask)
        else:
            rank = libshmem_device.my_pe()
            epoch_ptr = sync_ptr + (WORLD_SIZE + tileid) * SYNC_FLAG_STRIDE
            generation = tl.load(epoch_ptr) + 1

            # Publish this tile's rows into our OWN symmetric slot, then let
            # peers pull them. Nothing is pushed: with the push model every
            # peer's DMA dirtied a peer's stage (world_size - 1 shards land in
            # each card's HBM) and this rank read that stage straight back, so
            # each shard crossed the fabric once but also cost an HBM write and
            # an HBM read. Staging locally costs one local write; the peers'
            # reads go fabric -> UB and never touch HBM.
            my_slot = stage_ptr + rank * shard
            for row in tl.range(0, TILE_ROWS, BLOCK_M):
                rows = row_start + row + tl.arange(0, BLOCK_M)
                row_mask = (
                    (tileid < tilecnt) & (rows < M) & (rows < row_start + TILE_ROWS)
                )
                stage_rows = rows[:, None] * N
                for col in tl.range(0, N, BLOCK_N):
                    cols = col + tl.arange(0, BLOCK_N)
                    mask = row_mask[:, None] & (cols[None, :] < N)
                    off = stage_rows + cols[None, :]
                    values = tl.load(local_ptr + off, mask=mask, other=0)
                    tl.store(my_slot + off, values, mask=mask)

            # Make the local slot visible before the ready signal.
            libshmem_device.fence()
            for pe in range(WORLD_SIZE):
                if pe != rank:
                    libshmem_device.signal_op(
                        sync_ptr + rank * SYNC_FLAG_STRIDE,
                        1,
                        libshmem_device.ACLSHMEM_SIGNAL_ADD,
                        pe,
                    )

            target = generation * tilecnt
            # Every peer's shard for these rows is copied by the same block
            # below, so a block cannot start on peer 0 before peer WORLD-1 has
            # landed anyway. Waiting up front keeps the peer loop inside the
            # block loop, which computes the row/column masks and offsets once
            # instead of once per peer.
            for pe in range(WORLD_SIZE):
                if pe != rank:
                    libshmem_device.signal_wait_until(
                        sync_ptr + pe * SYNC_FLAG_STRIDE,
                        libshmem_device.ACLSHMEM_CMP_GE,
                        target,
                    )

            for row in tl.range(0, TILE_ROWS, BLOCK_M):
                rows = row_start + row + tl.arange(0, BLOCK_M)
                row_mask = (
                    (tileid < tilecnt) & (rows < M) & (rows < row_start + TILE_ROWS)
                )
                src_rows = rows[:, None] * N
                dst_rows = rows[:, None] * gathered_n
                for col in tl.range(0, N, BLOCK_N):
                    cols = col + tl.arange(0, BLOCK_N)
                    mask = row_mask[:, None] & (cols[None, :] < N)
                    src_off = src_rows + cols[None, :]
                    dst_off = dst_rows + cols[None, :]
                    # The offsets above are the same for every peer, so only
                    # the source base varies. The self shard reads local; every
                    # other peer is read straight out of its own stage slot.
                    for pe in range(WORLD_SIZE):
                        if pe == rank:
                            values = tl.load(local_ptr + src_off, mask=mask, other=0)
                        else:
                            remote = libshmem_device.remote_ptr(
                                stage_ptr + pe * shard, pe
                            )
                            values = tl.load(remote + src_off, mask=mask, other=0)
                        tl.store(out_ptr + dst_off + pe * N, values, mask=mask)

            tl.store(epoch_ptr, generation)
