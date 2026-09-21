# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import csv
import os

import torch
import torch.distributed as dist
from prof import check_all_ranks_close, load_tutorial, prof, prof_report
from triton.backends.ascend.driver import NPUUtils

import shmem as ash

tut = load_tutorial("01-ascend-allgather-gemm-udma")

g_ash_size = 8 * 1024 * 1024 * 1024
g_malloc_size = 8 * 1024 * 1024


def _get_ash_ip_port():
    ash_port = os.environ.get("ASH_MASTER_PORT", "8666")
    ash_addr = os.environ.get("ASH_MASTER_ADDR", "127.0.0.1")
    return f"tcp://{ash_addr}:{ash_port}"


G_IP_PORT = _get_ash_ip_port()

# ANSI color codes
GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"
BOLD = "\033[1m"
CYAN = "\033[96m"


def read_test_cases(csv_path):
    """Read M, K, N test cases from CSV file."""
    test_cases = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            M = int(row["M"].strip())
            K = int(row["K"].strip())
            N = int(row["N"].strip())
            test_cases.append((M, K, N))
    return test_cases


def adjust_configuration(M, K, N, v_core):
    BLOCK_SIZE_M = min(128, M)
    BLOCK_SIZE_N = min(256, N)
    BLOCK_SIZE_K = min(256, K)
    COMM_BLOCK_SIZE_M = 20
    COMM_BLOCK_SIZE_K = BLOCK_SIZE_K
    pvalue = 4
    if K <= 128:
        pvalue = 64
    return (
        BLOCK_SIZE_M,
        BLOCK_SIZE_K,
        BLOCK_SIZE_N,
        COMM_BLOCK_SIZE_M,
        COMM_BLOCK_SIZE_K,
        pvalue,
    )


def shmem_init(pe, world_size):
    """Initialize SHMEM once."""
    ret = ash.set_conf_store_tls(False, "")
    if ret != 0:
        raise ValueError("[ERROR] set_conf_store_tls failed")
    attributes = ash.InitAttr()
    attributes.my_rank = pe
    attributes.n_ranks = world_size
    attributes.local_mem_size = g_ash_size
    attributes.ip_port = G_IP_PORT
    attributes.option_attr.data_op_engine_type = ash.OpEngineType.UDMA
    ret = ash.aclshmem_init(attributes)
    if ret != 0:
        raise ValueError("[ERROR] aclshmem_init failed")


def run_test_case(
    M,
    N,
    K,
    pe,
    world_size,
    dtype,
    buffer_num,
    pvalue,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    BLOCK_SIZE_K,
    COMM_BLOCK_SIZE_M,
    COMM_BLOCK_SIZE_K,
):
    buffer_num = 2
    # Calculate peer_mem size based on world_size
    peer_mem_size = (
        BLOCK_SIZE_M * pvalue * world_size * buffer_num * max(K, BLOCK_SIZE_K)
    )
    peer_mem = ash.aclshmem_create_tensor(
        [peer_mem_size],
        dtype=dtype,
        device_id=pe,
    )
    # Each rank creates its own local A and B tensors
    torch.manual_seed(42 + pe)
    A_local = torch.randn([M, K], dtype=dtype).npu()
    torch.manual_seed(1234)
    B = torch.randn([K, N], dtype=dtype).npu()
    C = torch.zeros([M * world_size, N], dtype=dtype).npu()

    # Compute golden reference using torch.distributed.all_gather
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


if __name__ == "__main__":
    local_pe = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_pe)
    dist.init_process_group(backend="hccl", rank=local_pe)
    dtype = torch.float16
    world_size = dist.get_world_size()
    buffer_num = 2
    # Read test cases from CSV
    current_path = os.path.dirname(os.path.abspath(__file__))
    test_cases = []
    test_cases = read_test_cases(f"{current_path}/2p.csv")
    if local_pe == 0:
        print(f"[INFO] Rank {local_pe} of {world_size} initialized")
        print(f"[INFO] Total test cases: {len(test_cases)}")
        print(
            "CONFIG "
            f"engine=allgather-gemm-event ranks={world_size} "
            f"aicore_num={NPUUtils().get_aicore_num()} "
            f"vector_cores={NPUUtils().get_aivector_core_num()} ",
            flush=True,
        )
        print(
            f"{CYAN}event timing: torch.npu.Event per iteration, "
            f"speedup = golden / kernel{RESET}",
            flush=True,
        )
    dist.barrier()

    shmem_init(local_pe, world_size)
    ncore = NPUUtils().get_aicore_num()
    speedups = []
    for idx, (M, K, N) in enumerate(test_cases):
        (
            BLOCK_SIZE_M,
            BLOCK_SIZE_K,
            BLOCK_SIZE_N,
            COMM_BLOCK_SIZE_M,
            COMM_BLOCK_SIZE_K,
            pvalue,
        ) = adjust_configuration(M, K, N, ncore)
        run_test_case(
            M,
            N,
            K,
            local_pe,
            world_size,
            dtype,
            buffer_num,
            pvalue,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            COMM_BLOCK_SIZE_M,
            COMM_BLOCK_SIZE_K,
        )
    _ = ash.aclshmem_finalize()
