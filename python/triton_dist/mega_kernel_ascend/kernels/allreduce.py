# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# AllReduce compute for Blade megakernel.
#
# Algorithm: every rank's input lives in symmetric memory; each tile pulls the
# same element range from ALL ranks (its own included -- aclshmem_ptr with
# pe == my_pe returns the local address) and sums locally.
#
# Tiling contract "allreduce.1d": N and TILE_N arrive in the per-op args slot
# at runtime; BLOCK_N is the compiled column chunk (keep in sync with
# tiling/ops/allreduce.py).

import triton
import triton.language as tl
import triton_dist.language as dl
import triton.language.extra.cann.extension as al


@triton.jit
def allreduce_compute(ios, args, tileid, tilecnt,
                      BLOCK_N: tl.constexpr, WORLD_SIZE: tl.constexpr):
    """Sum one runtime TILE_N segment across all ranks (pull variant).

    ios[0]: input, must be a symmetric-memory tensor (aclshmem_create_tensor);
    ios[1]: output, a regular local tensor. Same shape on every rank.
    Accumulate in fp32, store back as the input dtype (mirrors the GPU
    one-shot's acc_dtype=tl.float32).
    """
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        N = tl.load(arg_ptr + 0)
        TILE_N = tl.load(arg_ptr + 1)
        base = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        out_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))

        n_start = tileid * TILE_N
        lanes = tl.arange(0, BLOCK_N)
        for col in tl.range(0, TILE_N, BLOCK_N):
            offs = n_start + col + lanes
            mask = offs < N
            acc = tl.zeros([BLOCK_N], dtype=tl.float32)
            for r in range(WORLD_SIZE):
                remote = dl.symm_at(base + n_start + col, r)
                acc += tl.load(remote + lanes, mask=mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + offs, acc.to(tl.bfloat16), mask=mask)
