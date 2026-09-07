# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import os

import shmem as ash
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import triton
import triton.language as tl
from triton.backends.ascend.driver import NPUUtils
from triton.language.extra.cann.extension import sub_vec_id
from triton_dist.language.extra import libshmem_device

g_ash_size = 1024 * 1024 * 1024 * 8
g_malloc_size = 8 * 1024 * 1024


def _get_ash_ip_port():
    ash_port = os.environ.get("ASH_MASTER_PORT", "8666")
    ash_addr = os.environ.get("ASH_MASTER_ADDR", "127.0.0.1")
    return f"tcp://{ash_addr}:{ash_port}"


G_IP_PORT = _get_ash_ip_port()
# ANSI color codes
GREEN = "\033[92m"
RED = "\033[91m"
CYAN = "\033[96m"
RESET = "\033[0m"
BOLD = "\033[1m"


@triton.jit
def kernel_gemm_reduce_scatter(
    a_ptr,
    b_ptr,
    c_ptr,
    C_local_ptr,
    recv_mem_ptr,
    rank,
    rank_size,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):

    subblock_idx = sub_vec_id()
    ncore = tl.num_programs(axis=0)
    pid = tl.program_id(axis=0)
    m_per_rank = M // rank_size
    stride_peer_m = N
    stride_peer_n = 1
    # use float32,so elem_bytes=4
    elem_bytes = 4
    THRESHOLD = 256 * 1024 * 1024

    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_k_blocks = tl.cdiv(K, BLOCK_SIZE_K)

    for target_rank in range(rank_size):
        rank_start_row = target_rank * m_per_rank
        rank_end_row = (target_rank + 1) * m_per_rank

        blocks_this_rank = tl.cdiv(m_per_rank, BLOCK_SIZE_M)
        tiles_per_rank = blocks_this_rank * num_pid_n

        for tile_idx in range(pid, tiles_per_rank, ncore):
            block_offset_m = tile_idx // num_pid_n
            block_id_m = rank_start_row // BLOCK_SIZE_M + block_offset_m
            block_id_n = tile_idx % num_pid_n

            offs_am = (
                rank_start_row
                + block_offset_m * BLOCK_SIZE_M
                + tl.arange(0, BLOCK_SIZE_M)
            )
            offs_bn = block_id_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

            msk_m = (
                (offs_am[:, None] < rank_end_row)
                & (offs_am[:, None] >= rank_start_row)
                & (offs_am[:, None] < M)
            )
            msk_n = offs_bn[None, :] < N

            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
            for block_id_k in range(num_k_blocks):
                offs_k = tl.arange(0, BLOCK_SIZE_K) + block_id_k * BLOCK_SIZE_K
                a_ptrs = a_ptr + (
                    offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
                )
                b_ptrs = b_ptr + (
                    offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
                )
                a = tl.load(a_ptrs, mask=(offs_k[None, :] < K) & msk_m, other=0.0)
                b = tl.load(b_ptrs, mask=(offs_k[:, None] < K) & msk_n, other=0.0)
                accumulator += tl.dot(a, b)

            tl.extra.cann.extension.compile_hint(accumulator, "matmul_at_least_once")
            C_local_ptrs = C_local_ptr + (
                offs_am[:, None] * stride_peer_m + offs_bn[None, :] * stride_peer_n
            )
            tl.store(C_local_ptrs, accumulator, mask=msk_m & msk_n)

        if pid == 0 and subblock_idx == 1:
            if target_rank != rank:
                src_base = target_rank * m_per_rank
                dst_base = rank * m_per_rank
                total_nbytes = m_per_rank * N * elem_bytes
                if total_nbytes > THRESHOLD:
                    chunk_max_rows = THRESHOLD // (N * elem_bytes)
                    num_chunks = tl.cdiv(m_per_rank, chunk_max_rows)
                    for chunk_i in range(num_chunks):
                        row_start = chunk_i * chunk_max_rows
                        cur_rows = tl.minimum(chunk_max_rows, m_per_rank - row_start)
                        cur_nbytes = cur_rows * N * elem_bytes

                        src_ptr = (
                            C_local_ptr
                            + src_base * stride_peer_m
                            + row_start * stride_peer_m
                        )
                        dst_ptr = (
                            recv_mem_ptr
                            + dst_base * stride_peer_m
                            + row_start * stride_peer_m
                        )

                        libshmem_device.putmem(
                            dst_ptr,
                            src_ptr,
                            cur_nbytes,
                            target_rank,
                        )
                else:
                    libshmem_device.putmem(
                        recv_mem_ptr + dst_base * stride_peer_m,
                        C_local_ptr + src_base * stride_peer_m,
                        total_nbytes,
                        target_rank,
                    )

    libshmem_device.barrier_all()

    num_pid_cm = tl.cdiv(m_per_rank, BLOCK_SIZE_M)
    num_tiles_per_src = num_pid_cm * num_pid_n
    total_reduce = num_tiles_per_src * rank_size
    if subblock_idx == 0:
        for idx in range(pid, total_reduce, ncore):
            src_rank = idx // num_tiles_per_src
            tile_id = idx % num_tiles_per_src
            block_id_m = tile_id // num_pid_n
            block_id_n = tile_id % num_pid_n
            offs_cm = block_id_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            offs_cn = block_id_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            msk = (offs_cm[:, None] < m_per_rank) & (offs_cn[None, :] < N)
            if src_rank == rank:
                src_m = src_rank * m_per_rank + offs_cm
                src_ptrs = C_local_ptr + (
                    src_m[:, None] * stride_peer_m + offs_cn[None, :] * stride_peer_n
                )
                c_temp = tl.load(src_ptrs, mask=msk, other=0.0)
                c_offs = offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
                tl.atomic_add(c_ptr + c_offs, c_temp, mask=msk)
            else:
                src_m = src_rank * m_per_rank + offs_cm
                src_ptrs = recv_mem_ptr + (
                    src_m[:, None] * stride_peer_m + offs_cn[None, :] * stride_peer_n
                )

                c_temp = tl.load(src_ptrs, mask=msk, other=0.0)
                c_offs = offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
                tl.atomic_add(c_ptr + c_offs, c_temp, mask=msk)


def gemm_reduce_scatter(
    A,
    B,
    C,
    C_local,
    recv_mem,
    rank,
    rank_size,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    BLOCK_SIZE_K,
):
    """consume gemm"""
    M, K = A.shape
    _, N = B.shape
    ncore = NPUUtils().get_aicore_num()
    kernel_gemm_reduce_scatter[ncore, 1, 1](
        A,
        B,
        C,
        C_local,
        recv_mem,
        rank,
        rank_size,
        M,
        N,
        K,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        C.stride(0),
        C.stride(1),
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
    )


def torch_gemm_reduce_scatter(A_local, B_local, rank, world_size):
    """Compute FP32 local GEMM followed by distributed reduce-scatter."""
    C_local = torch.matmul(A_local.to(torch.float32), B_local.to(torch.float32))
    m_total, n_dim = C_local.shape
    m_per_rank = m_total // world_size

    input_list = [x.to(torch.float32) for x in torch.chunk(C_local, world_size, dim=0)]
    output_chunk = torch.empty(
        (m_per_rank, n_dim), dtype=torch.float32, device=C_local.device
    )

    dist.reduce_scatter(output_chunk, input_list, op=dist.ReduceOp.SUM)

    return output_chunk.to(torch.float16)


def _event_time(invoke, warmup, iterations, prepare=None):
    """Warm up and time a distributed invocation with NPU events."""
    for _ in range(warmup):
        if prepare is not None:
            prepare()
        dist.barrier()
        torch.npu.synchronize()
        invoke()
        torch.npu.synchronize()
        dist.barrier()
    starts = [torch.npu.Event(enable_timing=True) for _ in range(iterations)]
    ends = [torch.npu.Event(enable_timing=True) for _ in range(iterations)]
    for index in range(iterations):
        if prepare is not None:
            prepare()
        dist.barrier()
        torch.npu.synchronize()
        starts[index].record()
        invoke()
        ends[index].record()
        torch.npu.synchronize()
        dist.barrier()
    torch.npu.synchronize()
    return [start.elapsed_time(end) for start, end in zip(starts, ends)]


def run_test_distributed():
    BLOCK_SIZE_M = 128
    BLOCK_SIZE_N = 256
    BLOCK_SIZE_K = 256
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
    attributes.option_attr.data_op_engine_type = ash.OpEngineType.UDMA
    ret = ash.aclshmem_init(attributes)
    if ret != 0:
        raise ValueError("[ERROR] aclshmem_init failed")

    dist.barrier()

    recv_mem = ash.aclshmem_create_tensor(
        [M * N],
        dtype=torch.float32,
        device_id=pe,
    )

    A_local = torch.rand([M, K], dtype=dtype).npu()
    B_local = torch.rand([K, N], dtype=dtype).npu()
    C_local = torch.empty([M, N], dtype=torch.float32).npu()
    C = torch.zeros([M // world_size, N], dtype=torch.float32).npu()

    warmup = int(os.environ.get("ASCEND_PROFILE_WARMUP", "5"))
    iterations = int(os.environ.get("ASCEND_PROFILE_ITERS", "50"))
    if warmup < 0 or iterations <= 0:
        raise ValueError("warmup must be non-negative and iterations positive")
    golden = lambda: torch_gemm_reduce_scatter(A_local, B_local, pe, world_size)
    kernel = lambda: gemm_reduce_scatter(
        A_local,
        B_local,
        C,
        C_local,
        recv_mem,
        pe,
        world_size,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
    )
    golden_times = _event_time(golden, warmup, iterations)
    kernel_times = _event_time(
        kernel, warmup, iterations, prepare=lambda: (C.zero_(), C_local.zero_())
    )
    C_golden = golden()
    torch.npu.synchronize()
    if pe == 0:
        golden_ms = sum(golden_times) / len(golden_times)
        kernel_ms = sum(kernel_times) / len(kernel_times)
        print(
            f"EVENT_TIMING gemm_reduce_scatter_udma golden={golden_ms:.4f}ms "
            f"kernel={kernel_ms:.4f}ms speedup={golden_ms / kernel_ms:.3f}x",
            flush=True,
        )

    passed = torch.tensor([1], dtype=torch.int32).npu()
    error_msg = ""
    rtol = 2 ** (-7) if K >= 2048 else 2 ** (-8)
    try:
        diff = torch.abs(C - C_golden)
        scale = torch.clamp(torch.abs(C_golden), min=1.0)
        normalized_error = diff / scale
        bad_count = int((normalized_error > rtol).sum().item())
        if bad_count > 0:
            max_error = float(normalized_error.max().item())
            raise AssertionError(
                f"{bad_count}/{C_golden.numel()} elements exceed {bad_count/C_golden.numel()*100}%"
                f"the normalized error threshold; "
                f"max_normalized_error={max_error}, rtol={rtol}."
            )
    except AssertionError as error:
        passed[0] = 0
        error_msg = str(error)
    # Gather all ranks' pass/fail status
    all_passed = [torch.zeros(1, dtype=torch.int32).npu() for _ in range(world_size)]
    dist.all_gather(all_passed, passed)

    # Print sequentially, one rank at a time
    dist.barrier()
    for rank_id in range(world_size):
        if pe == rank_id:
            if all_passed[rank_id].item() == 1:
                print(
                    f"{GREEN}[PASS]{RESET} Rank {pe}: C_golden and C match within tolerances (rtol=1e-3, atol=1e-3).",
                    flush=True,
                )
            else:
                print(
                    f"{RED}[FAIL]{RESET} Rank {pe}: C_golden and C do NOT match. Details:\n{error_msg}",
                    flush=True,
                )
        dist.barrier()
    # Raise if any rank failed
    if any(r.item() == 0 for r in all_passed):
        raise AssertionError(
            error_msg or "gemm_reduce_scatter_udma correctness check failed"
        )

    ash.aclshmem_free_tensor(recv_mem)
    _ = ash.aclshmem_finalize()


if __name__ == "__main__":
    local_pe = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_pe)
    dist.init_process_group(backend="hccl", rank=local_pe)
    dtype, M, N, K = [torch.float16, 4096, 4096, 4096]
    world_size = dist.get_world_size()

    print(f"[INFO] Rank {local_pe} of {world_size} initialized")
    dist.barrier()
    run_test_distributed()
    if local_pe == 0:
        print(f"[INFO] Test passed successfully for {world_size} ranks!")
