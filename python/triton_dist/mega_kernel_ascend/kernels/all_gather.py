# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Multi-rank all_gather: local[M, N] -> output[M * WORLD_SIZE, N].
# Each rank publishes its local window into peer_mem[rank * M : (rank + 1) * M]
# with UDMA putmem, then copies the assembled peer buffer into output.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
from triton_dist.language.extra import libshmem_device


@triton.jit
def all_gather_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    DATA_DTYPE: tl.constexpr,
    ELEM_BYTES: tl.constexpr,
):
    """ios = [local, peer_mem, output], args = int32 [M, N, TILE_ROWS]."""
    with al.scope(core_mode="vector"):
        local_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(DATA_DTYPE)
        )
        peer_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(DATA_DTYPE)
        )
        out_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(DATA_DTYPE)
        )

        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        TILE_ROWS = tl.load(arg_ptr + 2)

        row_start = tileid * TILE_ROWS
        n_rows = tl.maximum(tl.minimum(TILE_ROWS, M - row_start), 0)

        for row in tl.range(0, TILE_ROWS, BLOCK_M):
            rows = row_start + row + tl.arange(0, BLOCK_M)
            row_mask = (tileid < tilecnt) & (rows < M) & (rows < row_start + TILE_ROWS)
            for col in tl.range(0, N, BLOCK_N):
                cols = col + tl.arange(0, BLOCK_N)
                mask = row_mask[:, None] & (cols[None, :] < N)
                local_off = rows[:, None] * N + cols[None, :]
                peer_rows = RANK * M + rows
                peer_off = peer_rows[:, None] * N + cols[None, :]
                values = tl.load(local_ptr + local_off, mask=mask, other=0)
                tl.store(peer_ptr + peer_off, values, mask=mask)
                if WORLD_SIZE == 1:
                    tl.store(out_ptr + local_off, values, mask=mask)

        if WORLD_SIZE > 1:
            # Only unit 0 issues putmem (same window twice). Every unit
            # hits barrier_all before reading peer_mem.
            if al.sub_vec_id() == 0 and n_rows > 0:
                max_put_bytes = 8192 * 12544 * ELEM_BYTES
                row_bytes = N * ELEM_BYTES
                rows_per_put = max_put_bytes // row_bytes
                if rows_per_put < 1:
                    rows_per_put = 1
                num_puts = tl.cdiv(n_rows, rows_per_put)
                for pe in range(WORLD_SIZE):
                    if pe != RANK:
                        for put_id in tl.range(0, num_puts):
                            put_row = put_id * rows_per_put
                            cur = tl.minimum(rows_per_put, n_rows - put_row)
                            nbytes = cur * N * ELEM_BYTES
                            src = local_ptr + (row_start + put_row) * N
                            dst = peer_ptr + (RANK * M + row_start + put_row) * N
                            libshmem_device.putmem(dst, src, nbytes, pe)
            libshmem_device.barrier_all()

            for pe in range(WORLD_SIZE):
                for row in tl.range(0, TILE_ROWS, BLOCK_M):
                    rows = row_start + row + tl.arange(0, BLOCK_M)
                    row_mask = (
                        (tileid < tilecnt) & (rows < M) & (rows < row_start + TILE_ROWS)
                    )
                    for col in tl.range(0, N, BLOCK_N):
                        cols = col + tl.arange(0, BLOCK_N)
                        mask = row_mask[:, None] & (cols[None, :] < N)
                        gathered_rows = pe * M + rows
                        offsets = gathered_rows[:, None] * N + cols[None, :]
                        values = tl.load(peer_ptr + offsets, mask=mask, other=0)
                        tl.store(out_ptr + offsets, values, mask=mask)
            # All ranks finish reading peer_mem before this tile returns.
            libshmem_device.barrier_all()
