# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel AscendC-route all_reduce (A5 oneshot), mirroring the
# vendor harness (examples/operators/all_reduce/all_reduce.cpp):
#
#   x (regular GM) --make_ascendc_all_reduce--> y (regular GM)
#
# stage_shmem is the symmetric staging buffer (one full x copy);
# sync_shmem is the symmetric flag/epoch area (>= 256 int32). bf16 only
# (the vendor kernel instantiates allreduce_one<bfloat16_t>). One tile
# per chunk, tile i reduces its row-split slice.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_all_reduce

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
HIDDEN = 5120
WORLD_SIZE = int(os.environ.get("ALLREDUCE_WORLD_SIZE", "2"))
SYNC_WORDS = 256   # vendor layout: 2 * kMaxRank(8) * kFlagStride(16) i32


def _get_ash_ip_port():
    ash_port = os.environ.get("ASH_MASTER_PORT", "8668")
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
    x = torch.randn(1, HIDDEN, dtype=torch.bfloat16, device=f"npu:{rank}")
    y = torch.empty(1, HIDDEN, dtype=torch.bfloat16, device=f"npu:{rank}")
    stage_shmem = ash.aclshmem_create_tensor(
        [1, HIDDEN], dtype=torch.bfloat16, device_id=rank)
    sync_shmem = ash.aclshmem_create_tensor(
        [SYNC_WORDS], dtype=torch.int32, device_id=rank)
    # Known epoch state (the generation scheme tolerates residue, but a
    # fresh allocation is not guaranteed zeroed).
    sync_shmem.zero_()

    builder = ModelBuilder(rank=rank, world_size=world_size)
    builder.make_ascendc_all_reduce(x, y, stage_shmem, sync_shmem)
    src = builder.compile()

    # Codegen sanity before touching the device.
    assert "if dispatch_type == 0:" in src
    assert "ascendc_all_reduce_compute(ios, args, tileid, tilecnt)" in src
    resolved = builder.tiling_table()[0]
    assert resolved.tilecnt == world_size
    # len counts ELEMENTS (bf16), rowSize = HIDDEN.
    assert struct.unpack("<4i", resolved.packed_args) == (
        HIDDEN, HIDDEN, rank, world_size)

    torch.npu.synchronize()   # this rank's x writes are in HBM
    dist.barrier()            # ... now every rank's are; safe to launch
    builder.run(device_id=rank)
    torch.npu.synchronize()
    dist.barrier()

    # Reference: HCCL all_reduce (bf16 sum, loose tolerances).
    ref = x.clone()
    dist.all_reduce(ref)
    torch.testing.assert_close(
        y.float().cpu(), ref.float().cpu(), atol=1e-2, rtol=1e-2,
        msg=f"rank {rank}: ascendc all_reduce mismatch")

    print(f"[rank {rank}] [PASS] ascendc all_reduce "
          f"([1,{HIDDEN}] bf16 x {world_size} ranks)")

    builder.finalize()
    ash.aclshmem_free_tensor(stage_shmem)
    ash.aclshmem_free_tensor(sync_shmem)
    check_planned_replay(torch, dist, ash, ModelBuilder, rank, world_size, "reduce")
    _ = ash.aclshmem_finalize()


def main():
    run_dist_test(_worker, world_size=WORLD_SIZE)
    print("[PASS] ascendc all_reduce (A5 oneshot)")


@pytest.mark.dist
def test_ascendc_all_reduce():
    assert run_command([sys.executable, __file__, "--memory-test-worker"], 1800) == 0


if __name__ == "__main__":
    main()
