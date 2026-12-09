# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# AllGather compute for Blade megakernel (parallel push + counting flags).
#
# Same choreography as allreduce: each tile putmem_signals its row window
# of local[M, N] into every remote card's symmetric stage (slot = my rank).
# Before copying each remote shard, it waits for that rank's ADD counter
# to reach generation * tilecnt. The self shard comes directly from local.
# Copies land in output[M, N * WORLD_SIZE] at
# output[:, r * N:(r + 1) * N]. No barrier_all -- cube / other AIV tiles
# in a fused training megakernel never arrive at a world barrier.
# Multi-rank tilecnt must fit the resident AIV budget: a waiting tile
# holds its core, so leftover tiles never push.
# Reuse requires all ranks to finish reading stage before the next launch
# publishes into it; callers must coordinate completion across ranks.
#
# ios[0]: local -- regular [M, N] (putmem sources need no symmetric
#         placement);
# ios[1]: stage_shmem -- symmetric [WORLD_SIZE * M * N]: rank r's rows
#         land at [r * M * N + ...];
# ios[2]: sync_shmem -- symmetric int32 flags:
#           [0 .. WORLD_SIZE * STRIDE)               per-rank ready counters
#           [WORLD_SIZE * STRIDE .. +tilecnt*STRIDE) per-tile generation epochs
#           [(WORLD_SIZE + tilecnt) * STRIDE ..)     per-rank READ_DONE ACK counters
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

            # The local shard is copied directly from local_ptr below.
            # Publish to remote cards only; the self counter stays unused.
            # Each +1 lands only after the window itself.
            n_bytes = (
                tl.maximum(tl.minimum(TILE_ROWS, M - row_start), 0) * N * ELEM_BYTES
            )
            src = local_ptr + row_start * N
            dest = stage_ptr + rank * shard + row_start * N
            for pe in range(WORLD_SIZE):
                if pe != rank:
                    libshmem_device.putmem_signal(
                        dest,
                        src,
                        n_bytes,
                        sync_ptr + rank * SYNC_FLAG_STRIDE,
                        1,
                        libshmem_device.ACLSHMEM_SIGNAL_ADD,
                        pe,
                    )

            target = generation * tilecnt
            # Wait only for the shard about to be read. Other senders may
            # continue publishing while this tile copies a ready shard.
            for pe in range(WORLD_SIZE):
                if pe != rank:
                    libshmem_device.signal_wait_until(
                        sync_ptr + pe * SYNC_FLAG_STRIDE,
                        libshmem_device.ACLSHMEM_CMP_GE,
                        target,
                    )
                source_ptr = stage_ptr + pe * shard
                if pe == rank:
                    source_ptr = local_ptr
                for row in tl.range(0, TILE_ROWS, BLOCK_M):
                    rows = row_start + row + tl.arange(0, BLOCK_M)
                    row_mask = (
                        (tileid < tilecnt) & (rows < M) & (rows < row_start + TILE_ROWS)
                    )
                    for col in tl.range(0, N, BLOCK_N):
                        cols = col + tl.arange(0, BLOCK_N)
                        mask = row_mask[:, None] & (cols[None, :] < N)
                        src_off = rows[:, None] * N + cols[None, :]
                        out_cols = pe * N + cols
                        dst_off = rows[:, None] * gathered_n + out_cols[None, :]
                        values = tl.load(source_ptr + src_off, mask=mask, other=0)
                        tl.store(out_ptr + dst_off, values, mask=mask)

            # Acknowledge remote shard reads so peers do not overwrite a
            # recycled shared stage while this rank is still copying from it.
            ack_base = WORLD_SIZE + tilecnt
            ack_slot = sync_ptr + (ack_base + rank) * SYNC_FLAG_STRIDE
            for pe in range(WORLD_SIZE):
                if pe != rank:
                    libshmem_device.signal_op(
                        ack_slot,
                        1,
                        libshmem_device.ACLSHMEM_SIGNAL_ADD,
                        pe,
                    )
            for pe in range(WORLD_SIZE):
                if pe != rank:
                    libshmem_device.signal_wait_until(
                        sync_ptr + (ack_base + pe) * SYNC_FLAG_STRIDE,
                        libshmem_device.ACLSHMEM_CMP_GE,
                        target,
                    )

            tl.store(epoch_ptr, generation)
