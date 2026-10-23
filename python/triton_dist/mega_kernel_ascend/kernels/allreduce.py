# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# AllReduce compute for Blade megakernel (parallel push + counting flags).
#
# Choreography keeps the AscendC vendor kernel's flag/epoch protocol but
# inverts the data movement to push and distributes it across the whole
# tile grid: every tile pushes its own window of the input to every
# card's symmetric stage with putmem_signal (the fused primitive delivers
# its +1 only after the window landed, so no quiet()/fence dance and no
# separate signal_op are needed), then waits for the per-rank ADD
# counters to reach this round's target, then reduces over the local
# stage windows only -- no remote reads in the reduce loop.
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
def allreduce_compute(ios, args, tileid, tilecnt,
                      BLOCK_N: tl.constexpr, WORLD_SIZE: tl.constexpr):
    """Sum the flattened input across all ranks, one runtime TILE_N
    segment per tile; every tile pushes its own window and reduces its
    own window (fully parallel, no designated pusher).

    ios[0]: input x -- any regular local tensor (putmem sources need no
            symmetric placement);
    ios[1]: stage_shmem -- symmetric bf16 [WORLD_SIZE * N]: rank r's
            windows land at [r * N + w, ...) on every card. The W * N
            sizing is the price of a remote-free reduce: every card must
            end up holding every rank's contribution;
    ios[2]: sync_shmem -- symmetric int32 counting flags:
              [0 .. WORLD_SIZE * STRIDE)  per-rank window counters: ADD 1
                per landed window, never reset -- after round k a counter
                holds k * tilecnt, so waiting for generation * tilecnt
                means "every window of this round landed";
              [WORLD_SIZE * STRIDE ...)   per-tile generation epochs.
    ios[3]: output, a regular local tensor.
    Accumulate natively in bf16 (per-add rounding, fixed rank order --
    the same schedule as the AscendC vendor kernel).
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

        # Per-tile generation epoch: +1 per invocation, so the counting
        # targets advance every round and stale counts never satisfy a
        # wait.
        epoch_ptr = sync_ptr + (WORLD_SIZE + tileid) * SYNC_FLAG_STRIDE
        generation = tl.load(epoch_ptr) + 1

        # Push phase: this tile's window to every card (own copy
        # included). Each +1 lands on the destination only after the
        # window itself. Tiles push before they wait, so concurrent
        # launches cannot deadlock.
        n_bytes = tl.maximum(tl.minimum(TILE_N, N - n_start), 0) * 2
        for pe in range(WORLD_SIZE):
            libshmem_device.putmem_signal(
                stage_ptr + rank * N + n_start, x_ptr + n_start, n_bytes,
                sync_ptr + rank * SYNC_FLAG_STRIDE, 1,
                libshmem_device.ACLSHMEM_SIGNAL_ADD, pe)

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
            acc = tl.zeros([BLOCK_N], dtype=tl.bfloat16)
            for r in range(WORLD_SIZE):
                src = stage_ptr + r * N + n_start + col
                acc += tl.load(src + lanes, mask=mask, other=0.0)
            tl.store(out_ptr + offs, acc, mask=mask)

        # Persist this round's generation for the next invocation. The
        # caller serializes rounds with a host barrier between launches
        # (as the vendor harness does), which also protects the stage
        # windows against cross-round overwrite.
        tl.store(epoch_ptr, generation)
