# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Multi-rank all_gather along the last dim: local[M, N] -> output[M, N * WORLD_SIZE].
# ``local`` is symmetric (aclshmem). After a publish barrier each rank pulls
# remote[:, :] via dl.symm_at into output[:, r * N:(r + 1) * N], then a
# completion barrier so later writes cannot overlap a slower rank's copy.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device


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
):
    """ios = [local, output], args = int32 [M, N, TILE_ROWS]."""
    with al.scope(core_mode="vector"):
        local_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(DATA_DTYPE)
        )
        out_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(DATA_DTYPE)
        )

        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        TILE_ROWS = tl.load(arg_ptr + 2)
        gathered_n = N * WORLD_SIZE

        row_start = tileid * TILE_ROWS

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
            libshmem_device.barrier_all()
            for pe in range(WORLD_SIZE):
                remote = dl.symm_at(local_ptr, pe)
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
                        values = tl.load(remote + src_off, mask=mask, other=0)
                        tl.store(out_ptr + dst_off, values, mask=mask)
            libshmem_device.barrier_all()
