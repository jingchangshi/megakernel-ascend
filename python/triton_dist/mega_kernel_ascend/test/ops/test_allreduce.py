# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel AllReduce + GEMM chain, mirroring
# mega_triton_kernel/test/ops/test_allreduce.py:
#
#   x (regular GM) --make_allreduce--> out --make_linear--> gemm_out
#
# The allreduce publishes x through symmetric stage/sync workspaces
# (single-writer SIGNAL_SET flags with per-tile READ_DONE_ACK, vendor-style
# epoch protocol), so x itself needs no symmetric placement. Its output feeds
# a GEMM inside
# ONE megakernel launch; ordering comes from the tilegraph edges
# (allreduce -> linear) driving the AICPU readiness scheduler, so the
# structural check asserts publish -> reduce -> linear tile edges.
#
#
# Prerequisites: shmem package
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_allreduce
# CONDITION: ASCEND

import os
import pytest
import torch
import torch.distributed as dist

import shmem as ash

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.allreduce import ALLREDUCE_UB_BYTES
from triton_dist.test.ascend.api.conftest import run_dist_test

g_ash_size = 1024 * 1024 * 1024
# The fused op keeps every tile co-resident; over-budget tile counts are
# rejected (see test_allreduce_tiling_host).
hidden_size = 5120
intermediate_size = 256
BLOCK_SIZE = 1024
WORLD_SIZE = int(os.environ.get("ALLREDUCE_WORLD_SIZE", "2"))
NUM_ITERS = int(os.environ.get("ALLREDUCE_ITERS", "3"))


def _get_ash_ip_port():
    ash_port = os.environ.get("ASH_MASTER_PORT", "8666")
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
    attributes.option_attr.data_op_engine_type = ash.OpEngineType.UDMA
    if ash.aclshmem_init(attributes) != 0:
        raise ValueError("[ERROR] aclshmem_init failed")


def _worker(rank, world_size):
    _init_aclshmem(rank, world_size)

    # [1, hidden] x [intermediate, hidden].
    torch.manual_seed(rank * 1000 + 42)
    # x is a REGULAR tensor: the kernel pushes it with putmem_signal,
    # whose source needs no symmetric placement.
    x = torch.rand(1, hidden_size, dtype=torch.bfloat16, device=f"npu:{rank}")
    out = torch.zeros(1, hidden_size, dtype=torch.bfloat16, device=f"npu:{rank}")
    # Symmetric workspaces: each card holds its own local stage, and the
    # rank-ready flags + per-tile epochs live in sync. One-time zeroing
    # mirrors the vendor harness's flag-area memset.
    stage = ash.aclshmem_create_tensor(
        [1, hidden_size], dtype=torch.bfloat16, device_id=rank)
    tilecnt = world_size
    sync = ash.aclshmem_create_tensor(
        [(world_size + tilecnt * (world_size + 1)) * 16], dtype=torch.int32, device_id=rank)
    sync.zero_()
    torch.npu.synchronize()   # counters must read 0 before the first launch
    gemm_weight = torch.rand(intermediate_size, hidden_size, dtype=torch.bfloat16,
                             device=f"npu:{rank}")
    gemm_out = torch.empty(1, intermediate_size, dtype=torch.bfloat16, device=f"npu:{rank}")

    builder = ModelBuilder(rank=rank, world_size=world_size)
    reduce_id = builder.make_allreduce(x, out, stage, sync, block_size=BLOCK_SIZE)
    linear_id = builder.make_linear(out, gemm_weight, gemm_out)
    # Keep the first rank's build separate to limit simultaneous compiler work.
    # Each rank builds its own exports and links their private artifact paths.
    if rank != 0:
        dist.barrier()
    src, op_src = compile_exported(builder)
    if rank == 0:
        dist.barrier()
    # Codegen sanity before touching the device. dispatch_type is the dense
    # per-body ID, not the graph op_id. A branch is emitted once; the `if`
    # substring also matches an `elif` line.
    reduce_type = builder._op_table[reduce_id].dispatch_type
    assert f"if dispatch_type == {reduce_type}:" in src
    block_n = (ALLREDUCE_UB_BYTES // world_size // 32) * 32 // 2
    assert (
        f"allreduce_compute(ios, args, tileid, tilecnt, BLOCK_N={block_n}, "
        f"WORLD_SIZE={world_size})" in op_src
    )
    assert (
        "BLOCK_SIZE_M=" in op_src
        and "BLOCK_SIZE_N=" in op_src
        and "BLOCK_SIZE_K=" in op_src
    )

    # Structural check BEFORE launching: the allreduce -> linear tile edges
    # must exist -- they are what the AICPU readiness scheduler orders on.
    tg = builder._tilegraph()
    ar_tiles = {n.id for n in tg.nodes if n.op_id == reduce_id}
    lin_tiles = {n.id for n in tg.nodes if n.op_id == linear_id}
    assert len(ar_tiles) == tilecnt
    assert any(e.src in ar_tiles and e.dst in lin_tiles for e in tg.edges), (
        f"expected allreduce->linear tile edges, got "
        f"{[(e.src, e.dst) for e in tg.edges]}")

    inputs = [torch.rand(1, hidden_size, dtype=torch.bfloat16, device=f"npu:{rank}")
              for _ in range(NUM_ITERS)]
    mega_outs = []
    for it in range(NUM_ITERS):
        x.copy_(inputs[it])
        torch.npu.synchronize()   # this rank's x writes are in HBM; the
                                  # in-kernel flag protocol covers the
                                  # cross-rank readiness, so no launch
                                  # barrier is needed
        builder.run(device_id=rank)
        torch.npu.synchronize()
        dist.barrier()            # serialize rounds: no rank starts it+1
                                  # pushes while a slower rank still reads
                                  # the stage windows
        mega_outs.append((out.clone(), gemm_out.clone()))

    # Reference: HCCL all_reduce + F.linear, per iteration.
    for it in range(NUM_ITERS):
        ref = inputs[it].clone()
        dist.all_reduce(ref)
        reduced, projected = mega_outs[it]
        # Check the reduction itself so GEMM tolerance cannot hide a bad tail.
        torch.testing.assert_close(
            reduced.float().cpu(), ref.float().cpu(),
            atol=3e-2, rtol=3e-2,
            msg=f"rank {rank} iter {it}: allreduce mismatch")
        ref_out = torch.nn.functional.linear(ref, gemm_weight)
        torch.testing.assert_close(
            projected.float().cpu(), ref_out.float().cpu(),
            atol=3e-2, rtol=3e-2,
            msg=f"rank {rank} iter {it}: allreduce+linear mismatch")

    print(f"[rank {rank}] [PASS] megakernel allreduce+linear "
          f"([1,{hidden_size}] -> [1,{intermediate_size}] bf16 x {world_size} ranks, "
          f"{NUM_ITERS} iters)")

    ash.aclshmem_free_tensor(stage)
    ash.aclshmem_free_tensor(sync)
    _ = ash.aclshmem_finalize()


def main():
    run_dist_test(_worker, world_size=WORLD_SIZE)
    print("[PASS] allreduce (allreduce+linear chain)")


@pytest.mark.dist
def test_allreduce():
    main()


if __name__ == "__main__":
    main()
