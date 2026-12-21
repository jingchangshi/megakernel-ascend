# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# AllGather compute for Blade megakernel (peer-major tiles + remote pull +
# per-stager / per-reader SIGNAL_SET + READ_DONE_ACK).
#
# PEER-MAJOR TILING: tilecnt = world_size * REPS. Tile t serves peer
# ``t // REPS`` and copies row chunk ``t % REPS`` of that peer's shard, so the
# copy work of one peer is spread over REPS blocks. Peer-major geometry (tile
# group r owns output[:, r*N:(r+1)*N], one contiguous remote read per tile, no
# cross-tile dependency) is preserved; REPS is derived from tilecnt, so the
# kernel ABI is unchanged.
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
# Every flag below has one writer.
# - Exactly world_size stagers (chunk_id == 0 of each peer group, indexed by
#   stager_id = target_pe) split local[M, N] by row-block stride, fence, and
#   SIGNAL_SET(generation) to each peer's dedicated slot (rank * WORLD_SIZE + stager_id).
# - Each remote reader tile (target_pe != rank, chunk_id) waits for all
#   WORLD_SIZE stager slots of target_pe to reach generation, pulls its row
#   chunk from stage[target_pe], fences, and sends ONE SIGNAL_SET(generation)
#   to target_pe's dedicated READ_DONE_ACK slot (rank * reps + chunk_id).
# - After the copy phase, every stager tile (chunk_id == 0) waits for all
#   (p != rank, c in 0..reps-1) READ_DONE_ACK slots to reach generation before
#   exiting, guaranteeing stage[rank] is unreferenced before next-round or
#   shared-stage reuse. Without this handshake a fast rank can enter the next
#   round/collective and overwrite stage while a slow peer's remote loads are
#   still in flight; the fence before ACK ensures loads retire before reuse.
#
# ios[0]: local -- regular [M, N];
# ios[1]: stage_shmem -- symmetric [WORLD_SIZE * M * N]: rank r at [r*M*N+...];
# ios[2]: sync_shmem -- symmetric int32 flags (stride = 16 int32 words):
#           [0 .. WORLD_SIZE^2 * STRIDE)                          per-(src_rank, stager_id) ready SET flags
#           [WORLD_SIZE^2 * STRIDE .. +tilecnt * STRIDE)          per-tile generation epochs
#           [(WORLD_SIZE^2 + tilecnt) * STRIDE .. +tilecnt * STRIDE) per-(reader_rank, chunk_id) READ_DONE ACK SET flags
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
            ready_slots = WORLD_SIZE * WORLD_SIZE
            epoch_ptr = sync_ptr + (ready_slots + tileid) * SYNC_FLAG_STRIDE
            generation = tl.load(epoch_ptr) + 1
            ack_base = ready_slots + tilecnt

            # Stage the local input into our own symmetric slot. Exactly one
            # tile per peer group does it (chunk_id == 0), striding row blocks
            # by WORLD_SIZE, then SIGNAL_SETs its dedicated slot on every peer.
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

                # Make the local slot visible before publishing ready SET flag.
                libshmem_device.fence()
                ready_slot = (
                    sync_ptr + (rank * WORLD_SIZE + target_pe) * SYNC_FLAG_STRIDE
                )
                for dest in range(WORLD_SIZE):
                    if dest != rank:
                        libshmem_device.signal_op(
                            ready_slot,
                            generation,
                            libshmem_device.ACLSHMEM_SIGNAL_SET,
                            dest,
                        )

            # Each tile serves its assigned peer only.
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
                # Remote shard: wait for all WORLD_SIZE stagers on target_pe,
                # pull this chunk from target_pe's stage, fence, and emit
                # per-(reader_rank, chunk_id) READ_DONE_ACK via SIGNAL_SET.
                for stager_id in range(WORLD_SIZE):
                    libshmem_device.signal_wait_until(
                        sync_ptr
                        + (target_pe * WORLD_SIZE + stager_id) * SYNC_FLAG_STRIDE,
                        libshmem_device.ACLSHMEM_CMP_GE,
                        generation,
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

                # Ensure all remote shard loads retire before signalling READ_DONE.
                libshmem_device.fence()
                ack_slot = (
                    sync_ptr + (ack_base + rank * reps + chunk_id) * SYNC_FLAG_STRIDE
                )
                libshmem_device.signal_op(
                    ack_slot,
                    generation,
                    libshmem_device.ACLSHMEM_SIGNAL_SET,
                    target_pe,
                )

            # Every stager waits for all remote readers' READ_DONE ACKs before
            # exiting so neither a next round nor a downstream collective can
            # overwrite stage[rank] while any peer is still reading it.
            if chunk_id == 0:
                for pe in range(WORLD_SIZE):
                    if pe != rank:
                        for c in tl.range(0, reps):
                            libshmem_device.signal_wait_until(
                                sync_ptr
                                + (ack_base + pe * reps + c) * SYNC_FLAG_STRIDE,
                                libshmem_device.ACLSHMEM_CMP_GE,
                                generation,
                            )

            tl.store(epoch_ptr, generation)
