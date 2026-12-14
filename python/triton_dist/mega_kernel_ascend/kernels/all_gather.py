# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# AllGather compute for Blade megakernel (peer-major tiles + remote pull).
#
# PEER-MAJOR TILING: tilecnt = world_size * REPS. Tile t serves peer
# ``t // REPS`` and copies row chunk ``t % REPS`` of that peer's shard, so the
# copy work of one peer is spread over REPS blocks. Peer-major geometry (tile
# r owns output[:, r*N:(r+1)*N], one contiguous remote read per tile, no
# cross-tile dependency) is unchanged; only the number of blocks per peer
# grows. REPS is derived from tilecnt, so the kernel ABI is unchanged.
#
# SYNC: exactly world_size stagers (the chunk-0 tile of each peer group) split
# the local shard by row-block stride, then signal every peer once. Each tile
# waits only for its own peer's ready flag. Peer p's counter therefore gains
# WORLD_SIZE per generation, so the readable threshold is
# generation * WORLD_SIZE -- constant in REPS. Flags at [pe * STRIDE] for
# peer-ready, [WORLD_SIZE * STRIDE + t] for tile t's generation epoch.
#
# Pull model: stage the full local[M, N] once into our own symmetric slot,
# fence, signal all peers. Each tile waits for its assigned peer, reads that
# peer's entire staged buffer in one contiguous sweep, writes to output.
# Peers' reads land in UB; HBM traffic ~2 * M * N per rank.
#
# ios[0]: local -- regular [M, N];
# ios[1]: stage_shmem -- symmetric [WORLD_SIZE * M * N]: rank r at [r*M*N+...];
# ios[2]: sync_shmem -- symmetric int32 flags:
#           [0 .. WORLD_SIZE * STRIDE)       per-peer ready counters;
#           [WORLD_SIZE * STRIDE ...)         per-tile generation epochs;
# ios[3]: output -- regular [M, N * WORLD_SIZE].
# args = int32 [M, N]. world_size=1 is a local copy, tilecnt=1.
# tilecnt <= intended_block_dim is enforced by the tiling plugin.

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
    """ios = [local, stage, sync, output], args = int32 [M, N].

    tilecnt == WORLD_SIZE * REPS: tile ``t`` serves peer ``t // REPS`` and
    copies row chunk ``t % REPS`` of that peer's [M, N] shard.
    """
    with al.scope(core_mode="vector"):
        i64_ptr = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        local_ptr = tl.load(i64_ptr).to(tl.pointer_type(DATA_DTYPE))
        stage_ptr = tl.load(i64_ptr + 1).to(tl.pointer_type(DATA_DTYPE))
        sync_ptr = tl.load(i64_ptr + 2).to(tl.pointer_type(tl.int32))
        out_ptr = tl.load(i64_ptr + 3).to(tl.pointer_type(DATA_DTYPE))

        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        gathered_n = N * WORLD_SIZE
        shard = M * N

        # Replication: REPS blocks share every peer's shard, one row chunk
        # each. tilecnt == WORLD_SIZE * REPS, so this needs no extra argument.
        reps = tilecnt // WORLD_SIZE
        target_pe = tileid // reps
        chunk_id = tileid % reps
        row_blocks = (M + BLOCK_M - 1) // BLOCK_M
        chunk = (row_blocks + reps - 1) // reps
        first_block = chunk_id * chunk
        block_count = tl.maximum(0, tl.minimum(chunk, row_blocks - first_block))

        if WORLD_SIZE == 1:
            # Single rank: simple local copy over this block's row chunk.
            for step in tl.range(0, block_count):
                rows = (first_block + step) * BLOCK_M + tl.arange(0, BLOCK_M)
                row_mask = rows < M
                for col in tl.range(0, N, BLOCK_N):
                    cols = col + tl.arange(0, BLOCK_N)
                    mask = row_mask[:, None] & (cols[None, :] < N)
                    offsets = rows[:, None] * N + cols[None, :]
                    values = tl.load(local_ptr + offsets, mask=mask, other=0)
                    tl.store(out_ptr + offsets, values, mask=mask)
        else:
            # Peer-major: tile group target_pe reads from peer target_pe and
            # writes output[:, target_pe*N:(target_pe+1)*N].
            rank = libshmem_device.my_pe()
            epoch_ptr = sync_ptr + (WORLD_SIZE + tileid) * SYNC_FLAG_STRIDE
            generation = tl.load(epoch_ptr) + 1

            # Stage the local input into our own symmetric slot. Exactly one
            # tile per peer group does it (chunk_id == 0), striding row blocks
            # by WORLD_SIZE, so world_size stagers cover the shard in parallel
            # and the per-call signal count stays world_size.
            if chunk_id == 0:
                my_slot = stage_ptr + rank * shard
                for rb in tl.range(target_pe, row_blocks, WORLD_SIZE):
                    rows = rb * BLOCK_M + tl.arange(0, BLOCK_M)
                    row_mask = rows < M
                    stage_rows = rows[:, None] * N
                    for col in tl.range(0, N, BLOCK_N):
                        cols = col + tl.arange(0, BLOCK_N)
                        mask = row_mask[:, None] & (cols[None, :] < N)
                        off = stage_rows + cols[None, :]
                        values = tl.load(local_ptr + off, mask=mask, other=0)
                        tl.store(my_slot + off, values, mask=mask)

                # Make the local slot visible before signaling.
                libshmem_device.fence()
                for dest in range(WORLD_SIZE):
                    if dest != rank:
                        libshmem_device.signal_op(
                            sync_ptr + rank * SYNC_FLAG_STRIDE,
                            1,
                            libshmem_device.ACLSHMEM_SIGNAL_ADD,
                            dest,
                        )

            # Each tile waits for its assigned peer only.
            if target_pe == rank:
                # Self shard: read directly from local.
                for step in tl.range(0, block_count):
                    rows = (first_block + step) * BLOCK_M + tl.arange(0, BLOCK_M)
                    row_mask = rows < M
                    src_rows = rows[:, None] * N
                    dst_rows = rows[:, None] * gathered_n
                    for col in tl.range(0, N, BLOCK_N):
                        cols = col + tl.arange(0, BLOCK_N)
                        mask = row_mask[:, None] & (cols[None, :] < N)
                        src_off = src_rows + cols[None, :]
                        dst_off = dst_rows + cols[None, :]
                        values = tl.load(local_ptr + src_off, mask=mask, other=0)
                        tl.store(out_ptr + dst_off + target_pe * N, values, mask=mask)
            else:
                # Remote shard: wait for peer, then read its stage. Every peer
                # has WORLD_SIZE stagers (chunk_id == 0 of each group), so the
                # counter of rank p gains WORLD_SIZE per generation and the
                # readable threshold is generation * WORLD_SIZE.
                libshmem_device.signal_wait_until(
                    sync_ptr + target_pe * SYNC_FLAG_STRIDE,
                    libshmem_device.ACLSHMEM_CMP_GE,
                    generation * WORLD_SIZE,
                )
                remote_slot = libshmem_device.remote_ptr(
                    stage_ptr + target_pe * shard, target_pe
                )
                for step in tl.range(0, block_count):
                    rows = (first_block + step) * BLOCK_M + tl.arange(0, BLOCK_M)
                    row_mask = rows < M
                    src_rows = rows[:, None] * N
                    dst_rows = rows[:, None] * gathered_n
                    for col in tl.range(0, N, BLOCK_N):
                        cols = col + tl.arange(0, BLOCK_N)
                        mask = row_mask[:, None] & (cols[None, :] < N)
                        src_off = src_rows + cols[None, :]
                        dst_off = dst_rows + cols[None, :]
                        values = tl.load(remote_slot + src_off, mask=mask, other=0)
                        tl.store(out_ptr + dst_off + target_pe * N, values, mask=mask)

            tl.store(epoch_ptr, generation)
