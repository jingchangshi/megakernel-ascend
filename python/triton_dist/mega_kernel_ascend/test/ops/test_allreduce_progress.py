# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_allreduce_progress
# CONDITION: ASCEND

"""AllReduce tiles must stay resident and finish across repeated rounds.

The fused one-shot op pipelines copy and Add per window; every tile must be
co-resident, otherwise a waiting tile can starve its peer's publisher. This
test keeps tilecnt <= the launch width (the public API's budget) and checks
that every round completes with the exact expected sum.
"""
import os
import signal
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist
import shmem as ash

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.test.ops.test_allreduce import _init_aclshmem
from triton_dist.test.ascend.api.conftest import run_dist_test


BLOCK_SIZE = 8192
LAUNCH_BLOCKS = 24
TILE_COUNT = LAUNCH_BLOCKS
TIMEOUT_SECONDS = 600
N = (TILE_COUNT - 1) * BLOCK_SIZE + 128
WORLD_SIZE = int(os.environ.get("ALLREDUCE_WORLD_SIZE", "2"))


def _worker(rank, world_size):
    _init_aclshmem(rank, world_size)
    x = torch.empty(N, dtype=torch.bfloat16, device=f"npu:{rank}")
    output = torch.empty_like(x)
    stage = ash.aclshmem_create_tensor(
        [world_size * N], dtype=torch.bfloat16, device_id=rank)
    sync = ash.aclshmem_create_tensor(
        [(world_size + TILE_COUNT * (world_size + 1)) * 16], dtype=torch.int32, device_id=rank)
    sync.zero_()
    torch.npu.synchronize()
    builder = ModelBuilder(rank=rank, world_size=world_size,
                           intended_block_dim=LAUNCH_BLOCKS)
    try:
        builder.make_allreduce(x, output, stage, sync, block_size=BLOCK_SIZE)
        # Build rank 0 first; each rank uses a private export directory.
        if rank != 0:
            dist.barrier()
        compile_exported(builder)
        if rank == 0:
            dist.barrier()

        for iteration in range(2):
            x.fill_(rank + 1 + iteration)
            output.fill_(float("nan"))
            torch.npu.synchronize()
            dist.barrier()
            print(f"[rank {rank}] [RUN] allreduce progress: "
                  f"{TILE_COUNT} tiles, {LAUNCH_BLOCKS} blocks, round {iteration}",
                  flush=True)
            builder.run(device_id=rank)
            torch.npu.synchronize()
            # Rank constants sum exactly in BF16; check every output element,
            # including the tail, without using another collective as oracle.
            expected = world_size * (world_size + 1) // 2 + iteration * world_size
            torch.testing.assert_close(
                output.cpu(), torch.full((N,), expected, dtype=torch.bfloat16),
                atol=0, rtol=0)
            # No rank may overwrite the shared stage while another reads it.
            dist.barrier()
            print(f"[rank {rank}] [PASS] allreduce progress round {iteration}", flush=True)
    finally:
        builder.finalize()
        ash.aclshmem_free_tensor(stage)
        ash.aclshmem_free_tensor(sync)
        ash.aclshmem_finalize()


@pytest.mark.dist
def test_allreduce_progress():
    # Bound the whole distributed run and kill all ranks if it deadlocks.
    command = [sys.executable, __file__, "--worker"]
    process = subprocess.Popen(command, start_new_session=True)
    try:
        returncode = process.wait(timeout=TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        raise AssertionError(f"AllReduce progress timed out after {TIMEOUT_SECONDS}s") from None
    finally:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        run_dist_test(_worker, world_size=WORLD_SIZE)
    else:
        test_allreduce_progress()
