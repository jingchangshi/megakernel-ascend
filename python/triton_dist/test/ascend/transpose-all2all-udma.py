# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

r"""Verify and benchmark the UDMA transpose all-to-all tutorial kernel.

Use --mode=verify to compare outputs with the golden reference, --mode=perf
to time both implementations, or --mode=both (default) to do both.
Use --qp-num to select 1, 2 (default), 4 or 8 UDMA QPs per peer.
A2A_BENCH_S and A2A_BENCH_H override the default sweep of 360 shapes. For example:

    ASCEND_RT_VISIBLE_DEVICES=0,1 \
    torchrun --standalone --nproc_per_node=2 \
      python/triton_dist/test/ascend/transpose-all2all-udma.py --mode=verify --case=random
"""

import os

import shmem as ash
import torch
import torch.distributed as dist

from prof import check_all_ranks_close, load_tutorial, prof, prof_report, run_options, select_cases
from utils import init_aclshmem

tut = load_tutorial("transpose-all2all-udma")


def main(qp_num=2):
    pe = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    bench_s, bench_h = tut.bench_shapes()
    cases = select_cases([(s, h) for s in bench_s for h in bench_h])
    pool_bytes = tut.ash_pool_bytes(world_size, bench_s, bench_h)

    tut.set_udma_qp_num(qp_num)
    init_aclshmem(pe, world_size, pool_bytes, ash.OpEngineType.UDMA)
    try:
        for case_idx, (S, H) in enumerate(cases):
            dist.barrier()

            dtype = torch.bfloat16
            n_head = H * world_size
            D = tut.COMM_BLOCK_D

            C_local = torch.empty((world_size * S, H, D), dtype=dtype).npu()
            staging_elements, signal_elements = tut.workspace_sizes(S, H, world_size)
            staging = ash.aclshmem_create_tensor(
                [staging_elements], dtype=dtype, device_id=local_rank
            )
            ready = ash.aclshmem_create_tensor(
                [signal_elements], dtype=torch.int64, device_id=local_rank
            )
            torch.npu.synchronize()
            dist.barrier()
            try:
                packed = torch.empty((world_size, S, H, D), dtype=dtype).npu()
                recv = torch.empty_like(C_local)

                # Create input tensor with seeded data
                torch.manual_seed(42 + case_idx * world_size + pe)
                A_local = torch.randn([S, n_head, D], dtype=dtype).npu()

                @prof(label="transpose_all2all_udma")
                def run_golden():
                    return tut.torch_transpose_a2a(
                        A_local, world_size, packed=packed, recv=recv
                    )

                # prof completes/synchronizes all ranks before the next reset;
                # its prepare hook and barrier keep resets outside event timing.
                @prof(label="transpose_all2all_udma", prepare=lambda: ready.zero_())
                def run_kernel():
                    return tut.hccl_transpose_a2a_kernel_launcher(
                        A_local, C_local, staging, pe, world_size, ready, qp_count=qp_num,
                    )

                C_golden = run_golden()
                launch_ai_cores = run_kernel()
                prof_report(
                    run_golden,
                    run_kernel,
                    context=f"S={S} H={H} cores={launch_ai_cores} qp_num={qp_num}",
                )
                check_all_ranks_close(
                    C_local, C_golden, rtol=5e-3, atol=5e-3, context=f"S={S}, H={H}"
                )

                del C_golden, recv, packed, A_local, C_local

            finally:
                ash.aclshmem_free_tensor(staging)
                ash.aclshmem_free_tensor(ready)
                dist.barrier()
    finally:
        ash.aclshmem_finalize()
        dist.destroy_process_group()


if __name__ == "__main__":
    run_options()
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="hccl")
    main(tut.parse_qp_num())
