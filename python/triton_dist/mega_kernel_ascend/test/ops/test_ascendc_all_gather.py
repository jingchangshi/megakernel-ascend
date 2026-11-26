# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel AscendC-route all_gather, mirroring the vendor harness
# (examples/operators/all_gather/all_gather.cpp):
#
#   x (regular GM) --make_ascendc_all_gather--> y (regular GM)
#
# y = concat of every rank's x along dim 1, token-major. shmem_buf is the
# symmetric staging workspace (>= 100 MiB: data at the base, sync flags at
# the 99 MiB offset, vendor AG_MB_SIZE layout). One tile per rank, tile i
# gathers rank i. Multi-rank needs torchrun plus aclshmem (shmem package).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_all_gather

if __name__ == "__main__":
    if __package__:
        from ._memory_test_runner import run_with_timeout
    else:
        from _memory_test_runner import run_with_timeout
    run_with_timeout(__file__, 1800)

import os
import struct
import sys

import pytest
import torch
import torch.distributed as dist

import shmem as ash

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.test.ascend.api.conftest import run_dist_test
from triton_dist.mega_kernel_ascend.test.ops._planned_collective_replay import check_planned_replay
from triton_dist.mega_kernel_ascend.test.ops._memory_test_runner import run_command

g_ash_size = 1024 * 1024 * 1024
M, N = 4, 2048
WORLD_SIZE = int(os.environ.get("ALLGATHER_WORLD_SIZE", "2"))
SHMEM_BUF_BYTES = 100 * 1024 * 1024   # vendor AG block: data + 99 MiB flags


def _get_ash_ip_port():
    ash_port = os.environ.get("ASH_MASTER_PORT", "8667")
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
    _init_aclshmem(rank, world_size)

    torch.manual_seed(rank * 1000 + 42)
    x = torch.randn(M, N, dtype=torch.bfloat16, device=f"npu:{rank}")
    y = torch.empty(M, N * world_size, dtype=torch.bfloat16,
                    device=f"npu:{rank}")
    # Symmetric staging block: one rank's data at the base, sync flags at
    # the 99 MiB offset. Byte-level staging -- dtype irrelevant.
    shmem_buf = ash.aclshmem_create_tensor(
        [SHMEM_BUF_BYTES], dtype=torch.uint8, device_id=rank)
    # Zero the vendor flag area once (defensive; the kernel's generation
    # counters tolerate residue, but start from a known state).
    shmem_buf[99 * 1024 * 1024:].zero_()

    builder = ModelBuilder(rank=rank, world_size=world_size)
    builder.make_ascendc_all_gather(x, y, shmem_buf)
    src = builder.compile()

    # Codegen sanity before touching the device.
    assert "if dispatch_type == 0:" in src
    assert "ascendc_all_gather_compute(ios, args, tileid, tilecnt)" in src
    resolved = builder.tiling_table()[0]
    assert resolved.tilecnt == world_size
    assert struct.unpack("<4i", resolved.packed_args) == (
        M * N * 2, rank, world_size, M)

    torch.npu.synchronize()   # this rank's x writes are in HBM
    dist.barrier()            # ... now every rank's are; safe to launch
    builder.run(device_id=rank)
    torch.npu.synchronize()
    dist.barrier()

    # Reference: HCCL all_gather, concat along dim 1 (token-major).
    refs = [torch.empty_like(x) for _ in range(world_size)]
    dist.all_gather(refs, x)
    ref = torch.cat(refs, dim=1)
    # Byte-level copy on the gather path: exact equality.
    torch.testing.assert_close(
        y.float().cpu(), ref.float().cpu(), atol=0, rtol=0,
        msg=f"rank {rank}: ascendc all_gather mismatch")

    print(f"[rank {rank}] [PASS] ascendc all_gather "
          f"([{M},{N}] bf16 x {world_size} ranks -> [{M},{N * world_size}])")

    builder.finalize()
    ash.aclshmem_free_tensor(shmem_buf)
    check_planned_replay(torch, dist, ash, ModelBuilder, rank, world_size, "gather")
    _ = ash.aclshmem_finalize()


def main():
    run_dist_test(_worker, world_size=WORLD_SIZE)
    print("[PASS] ascendc all_gather (token-major concat)")


@pytest.mark.dist
def test_ascendc_all_gather():
    assert run_command([sys.executable, __file__, "--memory-test-worker"], 1800) == 0


if __name__ == "__main__":
    main()
