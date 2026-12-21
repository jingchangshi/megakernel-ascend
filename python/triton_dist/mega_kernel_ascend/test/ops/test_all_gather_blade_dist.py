# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Multi-NPU blade all_gather:
#   local[M, N] (regular GM) --make_all_gather--> out[M, N * WORLD_SIZE]
#
# Same single-writer SIGNAL_SET flags + per-tile READ_DONE_ACK + epochs as
# allreduce, using peer-major replicated tiles.
# stage/sync must be symmetric (aclshmem). world_size=1 stays in
# test_all_gather_blade.py (local copy, workspaces unused).
#
# Prerequisites: shmem package, >= WORLD_SIZE NPUs
#
# Run:
#   python -m triton_dist.mega_kernel_ascend.test.ops.test_all_gather_blade_dist
#   ALLGATHER_WORLD_SIZE=8 \
#     python -m triton_dist.mega_kernel_ascend.test.ops.test_all_gather_blade_dist

import os
import struct

import pytest
import torch
import torch.distributed as dist

import shmem as ash

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.all_gather import (
    all_gather_replication,
)
from triton_dist.test.ascend.api.conftest import run_dist_test

g_ash_size = 1024 * 1024 * 1024
M, N = 128, 256
WORLD_SIZE = int(os.environ.get("ALLGATHER_WORLD_SIZE", "2"))
NUM_ITERS = int(os.environ.get("ALLGATHER_ITERS", "3"))
SYNC_STRIDE = 16
# tilecnt = world_size * reps; the row count caps reps well below this.
MAX_REPS = 8


def _get_ash_ip_port():
    ash_port = os.environ.get("ASH_MASTER_PORT", "8669")
    ash_addr = os.environ.get("ASH_MASTER_ADDR", "127.0.0.1")
    return f"tcp://{ash_addr}:{ash_port}"


def _init_aclshmem(rank, world_size):
    if ash.set_conf_store_tls(False, "") != 0:
        raise ValueError("[ERROR] set_conf_store_tls failed")
    attributes = ash.InitAttr()
    attributes.my_rank = rank
    attributes.n_ranks = world_size
    attributes.local_mem_size = g_ash_size
    attributes.ip_port = _get_ash_ip_port()
    attributes.option_attr.data_op_engine_type = ash.OpEngineType.MTE
    if ash.aclshmem_init(attributes) != 0:
        raise ValueError("[ERROR] aclshmem_init failed")


def _worker(rank, world_size):
    os.environ["TRITON_MEGAKERNEL"] = "1"
    _init_aclshmem(rank, world_size)

    torch.manual_seed(rank * 1000 + 42)
    # local is regular GM: putmem_signal sources need no symmetric placement.
    local = torch.randn(M, N, dtype=torch.bfloat16, device=f"npu:{rank}")
    out = torch.empty(M, N * world_size, dtype=torch.bfloat16, device=f"npu:{rank}")
    # Symmetric workspaces: every card holds every rank's shard (stage)
    # plus ADD counters and per-tile epochs (sync).
    stage = ash.aclshmem_create_tensor(
        [world_size * M * N], dtype=torch.bfloat16, device_id=rank
    )
    sync = ash.aclshmem_create_tensor(
        [(world_size * world_size + 2 * world_size * MAX_REPS) * SYNC_STRIDE],
        dtype=torch.int32,
        device_id=rank,
    )
    sync.zero_()
    torch.npu.synchronize()  # counters must read 0 before the first launch

    builder = ModelBuilder(rank=rank, world_size=world_size)
    builder.make_all_gather(local, out, stage, sync)
    # Build rank 0 first; each rank uses a private export directory.
    if rank != 0:
        dist.barrier()
    src, op_src = compile_exported(builder)
    if rank == 0:
        dist.barrier()

    assert "if dispatch_type == 0:" in src
    assert (
        "all_gather_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M=32, BLOCK_N=256, WORLD_SIZE={world_size}, "
        "DATA_DTYPE=tl.bfloat16, ELEM_BYTES=2)" in op_src
    )
    resolved = builder.tiling_table()[0]
    expected_reps = all_gather_replication(
        M, 32, world_size, builder._intended_block_dim
    )
    assert resolved.inner_block == {"BLOCK_M": 32, "BLOCK_N": 256}
    assert resolved.tile_geometry == {}
    # Peer-major replication: one tile group per peer, reps tiles per group.
    assert resolved.tilecnt == world_size * expected_reps
    assert struct.unpack("<2i", resolved.packed_args) == (M, N)

    inputs = [
        torch.randn(M, N, dtype=torch.bfloat16, device=f"npu:{rank}")
        for _ in range(NUM_ITERS)
    ]
    mega_outs = []
    for it in range(NUM_ITERS):
        local.copy_(inputs[it])
        torch.npu.synchronize()  # this rank's local is in HBM; in-kernel
        # flags cover cross-rank readiness
        builder.run(device_id=rank)
        torch.npu.synchronize()
        dist.barrier()  # do not start it+1 pushes while a slower rank
        # still reads the stage windows
        mega_outs.append(out.clone())

    # Reference: HCCL all_gather, concat along dim 1 (token-major).
    # Byte copy on the gather path: exact equality.
    for it in range(NUM_ITERS):
        refs = [torch.empty_like(inputs[it]) for _ in range(world_size)]
        dist.all_gather(refs, inputs[it])
        ref = torch.cat(refs, dim=1)
        torch.testing.assert_close(
            mega_outs[it].float().cpu(),
            ref.float().cpu(),
            atol=0,
            rtol=0,
            msg=f"rank {rank} iter {it}: all_gather mismatch",
        )

    print(
        f"[rank {rank}] [PASS] megakernel all_gather "
        f"([{M},{N}] -> [{M},{N * world_size}] bf16 x {world_size} ranks, "
        f"tilecnt={resolved.tilecnt}, {NUM_ITERS} iters)"
    )

    ash.aclshmem_free_tensor(stage)
    ash.aclshmem_free_tensor(sync)
    _ = ash.aclshmem_finalize()


def main():
    run_dist_test(_worker, world_size=WORLD_SIZE)
    print(f"[PASS] all_gather (column concat, {WORLD_SIZE} ranks)")


@pytest.mark.dist
def test_all_gather_blade_dist():
    main()


if __name__ == "__main__":
    main()
