# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Perf script for allgather-gemm.py (MTE allgather + GEMM).

Correctness path lives in tutorials/ascend/allgather-gemm.py; this
script re-uses its kernel and golden functions and only adds event timing:

    ASCEND_RT_VISIBLE_DEVICES=0,1 \
    torchrun --standalone --nproc_per_node=2 \
      python/triton_dist/test/ascend/allgather-gemm.py
"""

import os

import torch
import torch_npu
import shmem as ash
import torch.distributed as dist

from prof import run_options, check_all_ranks_close, load_tutorial, prof, prof_report

tut = load_tutorial("allgather-gemm")

g_ash_size = 1024 * 1024 * 1024


def _get_ash_ip_port():
    ash_port = os.environ.get("ASH_MASTER_PORT", "8666")
    ash_addr = os.environ.get("ASH_MASTER_ADDR", "127.0.0.1")
    return f"tcp://{ash_addr}:{ash_port}"


G_IP_PORT = _get_ash_ip_port()


def main():
    dtype, M, N, K = torch.float16, 4096, 4096, 4096
    BLOCK_SIZE_M = 128
    BLOCK_SIZE_N = 256
    BLOCK_SIZE_K = 256
    COMM_BLOCK_SIZE_M = 20
    COMM_BLOCK_SIZE_K = 256
    buffer_num = 2
    pvalue = 4
    pe = dist.get_rank()
    world_size = dist.get_world_size()

    ret = ash.set_conf_store_tls(False, "")
    if ret != 0:
        raise ValueError("[ERROR] set_conf_store_tls failed")
    attributes = ash.InitAttr()
    attributes.my_rank = pe
    attributes.n_ranks = world_size
    attributes.local_mem_size = g_ash_size
    attributes.ip_port = G_IP_PORT
    attributes.option_attr.data_op_engine_type = ash.OpEngineType.MTE
    ret = ash.aclshmem_init(attributes)
    if ret != 0:
        raise ValueError("[ERROR] aclshmem_init failed")

    peer_mem_size = (
        BLOCK_SIZE_M * pvalue * world_size * buffer_num * max(K, BLOCK_SIZE_K)
    )
    peer_mem = ash.aclshmem_create_tensor(
        [peer_mem_size],
        dtype=dtype,
        device_id=pe,
    )

    torch.manual_seed(42 + pe)
    A_local = torch.randn([M, K], dtype=dtype).npu()
    torch.manual_seed(1234)
    B = torch.randn([K, N], dtype=dtype).npu()
    C = torch.zeros([M * world_size, N], dtype=dtype).npu()

    @prof(label="allgather_gemm")
    def run_kernel():
        tut.allgather_gemm(
            A_local,
            B,
            C,
            peer_mem,
            pe,
            world_size,
            buffer_num,
            pvalue,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            COMM_BLOCK_SIZE_M,
            COMM_BLOCK_SIZE_K,
        )

    @prof(label="torch_allgather_gemm")
    def run_golden():
        return tut.torch_allgather_gemm(A_local, B, world_size)

    C_golden = run_golden()
    run_kernel()
    prof_report(run_golden, run_kernel)
    check_all_ranks_close(C, C_golden, rtol=1e-3, atol=1e-3, context="C")

    ash.aclshmem_free_tensor(peer_mem)
    _ = ash.aclshmem_finalize()


if __name__ == "__main__":
    run_options()
    local_pe = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_pe)
    dist.init_process_group(backend="hccl", rank=local_pe)

    print(f"[INFO] Rank {local_pe} of {dist.get_world_size()} initialized")
    dist.barrier()
    main()
    if local_pe == 0:
        print(f"[INFO] Perf run passed successfully for {dist.get_world_size()} ranks!")
