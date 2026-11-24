# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Perf script for reverse-a2a-norm-matmul.py (fused reverse A2A + RMSNorm + GEMM).

Correctness path lives in tutorials/ascend/reverse-a2a-norm-matmul.py; this
script re-uses its kernel and golden functions and only adds event timing:

    ASCEND_RT_VISIBLE_DEVICES=0,1 \
    torchrun --standalone --nproc_per_node=2 \
      python/triton_dist/test/ascend/reverse-a2a-norm-matmul.py
Other environment variables:
    FUSED_EPS: epsilon for RMSNorm, default 1e-6
    FUSED_ASH_SIZE_MB: shared memory size for each rank, default 1024 MB
"""

import os

import torch
import torch_npu
import triton
import shmem as ash
import torch.distributed as dist

from prof import (
    load_tutorial,
    prof,
    prof_report,
    run_options,
    select_cases,    
    verify_enabled,
    perf_enabled,
)
from utils import init_aclshmem

tut = load_tutorial("reverse-a2a-norm-matmul")


def main():
    dtype = torch.bfloat16
    local_rank = int(os.environ.get("LOCAL_RANK"))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    rank_size = dist.get_world_size()
    device = torch.device(f"npu:{local_rank}")

    eps = float(os.environ.get("FUSED_EPS", "1e-6"))

    ash_size_mb = int(os.environ.get("FUSED_ASH_SIZE_MB", str(tut.DEFAULT_ASH_SIZE_MB)))

    cases = [
        (_S, _H, _D)
        for _S in tut.S_ranges
        for _H in tut.H_list
        for _D in tut.D_list
    ]

    dist.barrier()
    init_aclshmem(rank, rank_size, ash_size_mb * 1024 * 1024, ash.OpEngineType.UDMA)

    try:
        cases = select_cases(cases)
        for case_id, (S, H, D) in enumerate(cases):
            N = D
            if rank == 0:
                print(
                    f"CASE {case_id + 1} / {len(cases)} : S={S} H={H} D={D} N={N} dtype={dtype}",
                    flush=True,
                )
            peer_mem_size = rank_size * S * H * D
            peer_mem = ash.aclshmem_create_tensor(
                [peer_mem_size], dtype=dtype, device_id=local_rank
            )
            comm_block_s, comm_block_d = tut._select_matmul_blocks(S, D, N)
            # Calculates block number in s direction, including tailing blocks
            num_blocks_s = (S + comm_block_s - 1) // comm_block_s
            # When wait/notify access the shmem used as signal, 64 bytes should be aligned,
            # for this case use one int32 as a signal, so the SIG_STRIDE should be 16.
            # 'rank_size * num_blocks_s' means signals numbers for other ranks' peer_mem read/write,
            # indexed by (sender rank, S-direction block); self data is read directly
            # from a_ptr so it no longer needs any signal slots
            signal_size = rank_size * num_blocks_s * tut.SIG_STRIDE
            signal_mem = ash.aclshmem_create_tensor(
                [signal_size], dtype=torch.int32, device_id=local_rank
            )
            torch.npu.synchronize()
            dist.barrier()

            torch.manual_seed(42 + rank)
            A_local = torch.randn(
                [S * rank_size, H, D], dtype=dtype, device=device
            )
            norm_result = torch.zeros(
                [S, H * rank_size, D], dtype=dtype, device=device
            )
            matmul_result = torch.zeros(
                [S, H * rank_size, N], dtype=dtype, device=device
            )

            norm_weight = torch.randn([D], dtype=dtype, device=device)
            linear_weight = torch.randn([N, D], dtype=dtype, device=device)

            @prof(label="reverse_a2a_norm_matmul_golden")
            def run_golden():
                return tut.golden(A_local, rank_size, norm_weight, linear_weight, eps)

            @prof(
                label="reverse_a2a_norm_matmul_triton",
                prepare=lambda: signal_mem.fill_(0),
            )
            def run_kernel():
                return tut.hccl_reverse_a2a_norm_matmul(
                    A_local,
                    norm_result,
                    matmul_result,
                    norm_weight,
                    linear_weight,
                    peer_mem,
                    signal_mem,
                    rank,
                    rank_size,
                    S,
                    H,
                    D,
                    N,
                    comm_block_s,
                    comm_block_d,
                    eps,
                    tut.SIG_STRIDE,
                )

            matmul_golden, golden_recv = run_golden()
            run_kernel()
            if perf_enabled():
                prof_report(run_golden, run_kernel, context=f"S={S} H={H} D={D} N={N}")

            try:
                if verify_enabled():
                    tut._check_accuracy(
                        matmul_golden,
                        matmul_result,
                        golden_recv,
                        norm_weight,
                        linear_weight,
                        rank,
                        rank_size,
                        S,
                        H,
                        D,
                        N,
                        eps,
                    )
            finally:
                ash.aclshmem_free_tensor(peer_mem)
                ash.aclshmem_free_tensor(signal_mem)
                dist.barrier()
    finally:
        ash.aclshmem_finalize()
        dist.destroy_process_group()


if __name__ == "__main__":
    run_options()
    main()
