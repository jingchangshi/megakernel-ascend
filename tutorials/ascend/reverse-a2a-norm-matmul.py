# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""UDMA reverse all-to-all + RMSNorm + MatMul tutorial.

Run with, for example:

    torchrun --nproc-per-node=2 \
      tutorials/ascend/reverse-a2a-norm-matmul.py

Other environment variables:
    FUSED_S: sequence length used in testcase, default 1024
    FUSED_H: hidden groups used in testcase, default 128
    FUSED_D: feature dimension used in testcase, default 8
    FUSED_EPS: epsilon for RMSNorm, default 1e-6
    FUSED_ASH_SIZE_MB: shared memory size for each rank, default 1024 MB

The operation implemented by this file is:

    recv = reverse_all_to_all(tensor)
    norm = rms_norm(recv, norm_weight, eps)
    output = norm @ linear_weight.T

RMSNorm requires norm_weight.shape == [D]
linear_weight.shape == [N, D]
"""
import argparse
import math
import csv
import os
from datetime import datetime

import shmem as ash
import torch
import torch_npu  # noqa: F401  # Register the torch.npu backend.
import torch.distributed as dist
import triton
import triton.language as tl
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device
from triton.runtime import driver
from triton.language.extra.cann.extension import sub_vec_id
from utils import init_aclshmem

DEFAULT_ASH_SIZE_MB = 1024
def _get_ash_ip_port():
    ash_port = os.environ.get("ASH_MASTER_PORT", "8666")
    ash_addr = os.environ.get("ASH_MASTER_ADDR", "127.0.0.1")
    return f"tcp://{ash_addr}:{ash_port}"

G_IP_PORT = _get_ash_ip_port()

SIG_STRIDE = 16  # int32 elements per 64-byte signal slot.

GREEN = "\033[92m"
RED = "\033[91m"
CYAN = "\033[96m"
RESET = "\033[0m"
BOLD = "\033[1m"

# Accuracy verification has two levels: first compare the Triton output with
# the Torch golden using rtol=atol=5e-3; if the direct comparison fails, fall
# back to MARE/MERE/RMSE error-ratio checks against the CPU FP64 reference.
ACCURACY_RTOL = 5e-3
ACCURACY_ATOL = 5e-3
MARE_RATIO_LIMIT = 2.0
MERE_RATIO_LIMIT = 1.2
RMSE_RATIO_LIMIT = 1.2
RELATIVE_ERROR_EPSILON = 1e-7

# Default sweeps match reverse-alltoall-wait-notify.py.
S_ranges = (
    list(range(2040, 2049))
    + list(range(4088, 4097))
    + list(range(8184, 8196))
)
H_list = [128]
D_list = [8, 12, 24, 28, 32, 40, 48, 56]


@triton.jit
def kernel_reverse_a2a_norm_matmul(
    a_ptr,
    norm_result_ptr,
    norm_weight_ptr,
    matmul_result_ptr,
    linear_weight_ptr,
    peer_mem_ptr,
    signal_mem_ptr,
    rank,
    rank_size,
    S,
    H,
    D,
    N,
    stride_a_s,
    stride_a_h,
    stride_a_d,
    stride_norm_result_s,
    stride_norm_result_h,
    stride_norm_result_d,
    COMM_BLOCK_S : tl.constexpr,
    COMM_BLOCK_D : tl.constexpr,
    EPS : tl.constexpr,
    SIGNAL_STRIDE : tl.constexpr,
):

    pid = tl.program_id(axis=0)
    nprograms = tl.num_programs(axis=0)
    role = pid % 2  # 0 = producer program, 1 = consumer program
    # Half the programs send, half consume; a producer program whose index is
    # beyond the rank count joins the consumer pool together with consumers.
    each_role_nums = nprograms // 2
    producer_idx = pid // 2
    elem_bytes = 2
    num_blocks_s = tl.cdiv(S, COMM_BLOCK_S)
    num_blocks_d = tl.cdiv(D, COMM_BLOCK_D)
    # tasks_per_block_s means the number of norm tasks per S dimension block
    tasks_per_block_s = H * num_blocks_d

    # Even id vec still be used as producer, producer means write data to peer_mem and signal_mem
    # for other ranks, use putmem; self rank can't use putmem api to write self peer_mem
    # (hardware restriction), self data is read directly from a_ptr by consumers instead
    for global_id_s in range(0, num_blocks_s):
        cur_block_s_size = tl.minimum(COMM_BLOCK_S, S - global_id_s * COMM_BLOCK_S)

        # producer programs (even pid) with index between (0, rank_size - 1) write other ranks' all2all
        # pieces into target_rank's peer_mem.
        if role == 0 and producer_idx < rank_size:
            if sub_vec_id() == 0:
                for target_rank in range(producer_idx, rank_size, each_role_nums):
                    if target_rank != rank:
                        # Write target_rank's required data to target_rank's peer_mem
                        # all2all principle: rank's target_rank-th piece to target_rank's rank-th piece position
                        # So for src(a_ptr), use 'target_rank' to calculate src offset
                        # for dst(target_rank's peer_mem), use 'rank' to calculate dst offset
                        libshmem_device.putmem(
                            peer_mem_ptr
                            + rank * S * H * D
                            + global_id_s * COMM_BLOCK_S * H * D,
                            a_ptr
                            + target_rank * S * H * D
                            + global_id_s * COMM_BLOCK_S * H * D,
                            cur_block_s_size * H * D * elem_bytes,
                            target_rank
                        )
                        # When target_rank's rank region + global_id_s is written,
                        # write(or notify) the relative slot to 1
                        dl.notify(
                            signal_mem_ptr
                            + (rank * num_blocks_s + global_id_s) * SIGNAL_STRIDE,
                            target_rank.to(tl.int32),
                            1
                        )
        # Consumer pool: consumer programs (odd pid) plus idle producer programs
        # (even pid whose index is outside 0 ~ rank_size-1).
        # TODO: Each sub vector could do finer granularity control on norm calculation,
        # for further performance improvement
        if role == 1 or producer_idx >= rank_size:
            # Odd pid programs keep pid//2 as their pool index; idle sender
            # programs are appended after them
            consumer_pool_size = 2 * each_role_nums - rank_size
            if role == 1:
                consumer_pool_idx = pid // 2
            else:
                consumer_pool_idx = each_role_nums + (producer_idx - rank_size)
            # For output, shape is (S, H * rank_size, D), so for each block_s, consumer tasks number
            # is H * num_blocks_d * rank_size
            total_consumer_tasks_per_block_s = tasks_per_block_s * rank_size
            # As load executes on different pipe compared with vector/cube calculate
            # So we could load data in ahead when calculation is executing, something like prefetch.
            if consumer_pool_idx < total_consumer_tasks_per_block_s:
                first_task_id = consumer_pool_idx
                first_rank_id = first_task_id % rank_size
                first_sub_task_id = first_task_id // rank_size
                first_h_id = first_sub_task_id % H
                first_block_id_d = first_sub_task_id // H
                offs_s_block = global_id_s * COMM_BLOCK_S + tl.arange(0, COMM_BLOCK_S)
                offs_d_block = first_block_id_d * COMM_BLOCK_D + tl.arange(0, COMM_BLOCK_D)
                first_mask = (offs_s_block < S)[:, None] & (offs_d_block < D)[None, :]
                if first_rank_id == rank:
                    first_a_offs = (
                        (rank * S + offs_s_block)[:, None] * stride_a_s
                        + first_h_id * stride_a_h
                        + offs_d_block[None, :] * stride_a_d
                    )
                    next_data = tl.load(a_ptr + first_a_offs, mask = first_mask, other = 0.0)
                else:
                    first_sig_ptr = (
                        signal_mem_ptr + (first_rank_id * num_blocks_s + global_id_s) * SIGNAL_STRIDE
                    )
                    first_token = dl.wait(first_sig_ptr, 1, "gpu", "acquire", waitValue = 1)
                    first_load_ptr = dl.consume_token(peer_mem_ptr, first_token)
                    first_peer_offs = (
                        first_rank_id * S * H * D
                        + global_id_s * (COMM_BLOCK_S * H * D)
                        + tl.arange(0, COMM_BLOCK_S)[:, None] * H * D
                        + first_h_id * D
                        + offs_d_block[None, :]
                    )
                    next_data = tl.load(first_load_ptr + first_peer_offs, mask = first_mask, other = 0.0)
            else:
                # No owned tasks: placeholder keeps the loop-carried
                # variable defined on every path (the loop never runs).
                next_data = tl.zeros((COMM_BLOCK_S, COMM_BLOCK_D), dtype = tl.bfloat16)
            for consumer_task_id in range(consumer_pool_idx, total_consumer_tasks_per_block_s, consumer_pool_size):
                rank_id = consumer_task_id % rank_size
                sub_task_id = consumer_task_id // rank_size
                h_id = sub_task_id % H
                block_id_d = sub_task_id // H

                offs_s_block = global_id_s * COMM_BLOCK_S + tl.arange(0, COMM_BLOCK_S)
                offs_d_block = block_id_d * COMM_BLOCK_D + tl.arange(0, COMM_BLOCK_D)
                mask = (offs_s_block < S)[:, None] & (offs_d_block < D)[None, :]

                # next_data has been prefetched before the for-loop, so we could use it directly
                cur_data = next_data

                # Load next task's data before vector/cube computing, so the GM->UB copy overlaps
                # the computing time.
                next_task_id = consumer_task_id + consumer_pool_size
                if next_task_id < total_consumer_tasks_per_block_s:
                    next_rank_id = next_task_id % rank_size
                    next_sub_task_id = next_task_id // rank_size
                    next_h_id = next_sub_task_id % H
                    next_block_id_d = next_sub_task_id // H
                    if next_rank_id == rank:
                        nxt_a_offs = (
                            (rank * S + offs_s_block)[:, None] * stride_a_s
                            + next_h_id * stride_a_h
                            + offs_d_block[None, :] * stride_a_d
                        )
                        next_data = tl.load(a_ptr + nxt_a_offs, mask = mask, other = 0.0)
                    else:
                        next_sig_ptr = (
                            signal_mem_ptr + (next_rank_id * num_blocks_s + global_id_s) * SIGNAL_STRIDE
                        )
                        next_token = dl.wait(next_sig_ptr, 1, "gpu", "acquire", waitValue = 1)
                        next_load_ptr = dl.consume_token(peer_mem_ptr, next_token)
                        next_peer_offs = (
                            next_rank_id * S * H * D
                            + global_id_s * (COMM_BLOCK_S * H * D)
                            + tl.arange(0, COMM_BLOCK_S)[:, None] * H * D
                            + next_h_id * D
                            + offs_d_block[None, :]
                        )
                        next_data = tl.load(next_load_ptr + next_peer_offs, mask = mask, other = 0.0)

                # Calculate norm and dot result directly on the prefetched tile;
                variance = tl.sum(cur_data * cur_data, axis = 1, keep_dims = True) / D
                inv_rms = 1 / tl.sqrt(variance + EPS)
                norm_weight_data = tl.load(norm_weight_ptr + offs_d_block, mask = offs_d_block < D, other = 0.0)
                cur_data = (cur_data * norm_weight_data * inv_rms).to(tl.bfloat16)

                linear_weight_mask = (offs_d_block[:, None] < D) & (offs_d_block[None, :] < N)
                linear_weight_offs =  offs_d_block[:, None] + offs_d_block[None, :] * D
                linear_weight_data = tl.load(linear_weight_ptr + linear_weight_offs, mask = linear_weight_mask, other = 0.0)
                matmul_data = tl.dot(cur_data, linear_weight_data)

                c_h_idx = rank_id * H + h_id
                c_offs = (
                    offs_s_block[:, None] * stride_norm_result_s
                    + c_h_idx * stride_norm_result_h
                    + offs_d_block[None, :] * stride_norm_result_d
                )
                tl.store(matmul_result_ptr +c_offs, matmul_data, mask = mask)

def hccl_reverse_a2a_norm_matmul(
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
    sig_stride,
):

    aicore_nums_per_card = driver.active.utils.get_aicore_num()
    if aicore_nums_per_card // 2 < rank_size:
        raise RuntimeError("not enough mixed cores for the peer senders")
    kernel_reverse_a2a_norm_matmul[aicore_nums_per_card, 1, 1](
        A_local,
        norm_result,
        norm_weight,
        matmul_result,
        linear_weight,
        peer_mem,
        signal_mem,
        rank,
        rank_size,
        S,
        H,
        D,
        N,
        A_local.stride(0),
        A_local.stride(1),
        A_local.stride(2),
        norm_result.stride(0),
        norm_result.stride(1),
        norm_result.stride(2),
        COMM_BLOCK_S = comm_block_s,
        COMM_BLOCK_D = comm_block_d,
        EPS = eps,
        SIGNAL_STRIDE = sig_stride,
    )

def golden(A_local, rank_size, norm_weight, linear_weight, eps):
    send = torch.cat(torch.chunk(A_local, rank_size, dim=0), dim=1).contiguous()
    send = send.transpose(1, 0).contiguous()

    golden_recv = torch.empty_like(send)
    dist.all_to_all_single(golden_recv, send)

    golden_recv = golden_recv.transpose(0, 1).contiguous()
    norm_golden = torch_npu.npu_rms_norm(golden_recv, norm_weight, eps)[0]
    matmul_golden = norm_golden @ linear_weight.T
    return matmul_golden, golden_recv

def high_precision_golden(golden_recv, norm_weight, linear_weight, eps):
    golden_recv = golden_recv.cpu().to(torch.float64)
    norm_weight = norm_weight.cpu().to(torch.float64)
    linear_weight = linear_weight.cpu().to(torch.float64)

    norm_cpu = golden_recv * torch.rsqrt(golden_recv.square().mean(dim = -1, keepdim = True) + eps)
    norm_cpu *= norm_weight
    matmul_cpu = norm_cpu @ linear_weight.T
    return matmul_cpu

def _error_metrics(result, truth):
    # MARE: max absolute relative error; MERE: mean relative error; RMSE: root mean square error.
    result = result.detach().cpu().to(torch.float64)
    if not bool(torch.isfinite(result).all().item()):
        raise AssertionError("result contains NaN or Inf")
    if not bool(torch.isfinite(truth).all().item()):
        raise AssertionError("high-precision truth contains NaN or Inf")
    difference = result - truth
    relative_error = difference.abs() / (
        truth.abs() + RELATIVE_ERROR_EPSILON
    )
    return {
        "mare": relative_error.max().item(),
        "mere": relative_error.mean().item(),
        "rmse": difference.square().mean().sqrt().item(),
    }

def _metric_ratio(custom_value, reference_value):
    # Return the ratio of Triton error metrics to Torch Golden error metrics.
    if reference_value == 0.0:
        return 1.0 if custom_value == 0.0 else float("inf")
    return custom_value / reference_value

def _check_accuracy(golden_result, kernel_result, golden_recv, norm_weight, linear_weight, rank, rank_size, S, H, D, N, eps):
    passed = torch.tensor([1], dtype=torch.int32, device=kernel_result.device)
    try:
        torch.testing.assert_close(golden_result, kernel_result, rtol=ACCURACY_RTOL, atol=ACCURACY_ATOL)
    except AssertionError as error:
        # If precision error is beyond ACCURACY_RTOL and ACCURACY_ATOL,
        # fallback to 3rd party comparision, using CPU result as reference.
        # Calculate the MARE, MERE, RMSE between torch_npu/triton-kernel with CPU reference,
        # and check if the ratio of those three metrics are within or beyond the limits.
        golden_result_cpu = high_precision_golden(golden_recv, norm_weight, linear_weight, eps)
        custom_metrics = _error_metrics(kernel_result, golden_result_cpu)
        reference_metrics = _error_metrics(golden_result, golden_result_cpu)
        ratios = {
            name: _metric_ratio(custom_metrics[name], reference_metrics[name])
            for name in ("mare", "mere", "rmse")
        }
        limits = {
            "mare": MARE_RATIO_LIMIT,
            "mere": MERE_RATIO_LIMIT,
            "rmse": RMSE_RATIO_LIMIT,
        }
        if all(
            ratios[name] <= limits[name]
            or math.isclose(
                ratios[name], limits[name], rel_tol=1e-12, abs_tol=1e-12
            )
            for name in ratios
        ):
            print(f"rank {rank} accuracy passed by 3rd party comparision {ratios}")
        else:
            passed[0] = 0
            print(f"rank {rank} accuracy failed by 3rd party comparision {ratios}")
    all_passed = [torch.zeros_like(passed) for _ in range(rank_size)]
    dist.all_gather(all_passed, passed)
    dist.barrier()
    for rank_id in range(rank_size):
        if rank == rank_id:
            if passed.item() == 1:
                print(
                    f"  {GREEN}[PASS]{RESET} Rank {rank}: S={S}, H={H}, D={D}, N={N} "
                    "matches golden.",
                    flush=True,
                )
            else:
                print(
                    f"  {RED}[FAIL]{RESET} Rank {rank}: S={S}, H={H}, D={D}, N={N} failed. ",
                    flush=True,
                )
        dist.barrier()
    if any(value.item() == 0 for value in all_passed):
        raise AssertionError(
            f"Reverse A2A kernel output does not match Torch Golden " f"at S={S}, H={H}, D={D}, N={N}"
        )

# Best Tiling size through 4 rank tests
_TUNED_MATMUL_BLOCKS = {
    2048: {
        8: (512, 16),
        12: (512, 16),
        24: (512, 32),
        28: (512, 32),
        32: (512, 32),
        40: (256, 64),
        48: (256, 64),
        56: (256, 64),
    },
    4096: {
        8: (512, 16),
        12: (512, 16),
        24: (512, 32),
        28: (512, 32),
        32: (512, 32),
        40: (256, 64),
        48: (256, 64),
        56: (256, 64),
    },
    8192: {
        8: (1024, 16),
        12: (1024, 16),
        24: (512, 32),
        28: (512, 32),
        32: (512, 32),
        40: (256, 64),
        48: (256, 64),
        56: (256, 64),
    },
}

def _select_matmul_blocks(S, D, N):
    sequence_bucket = 2048 if S <= 2048 else 4096 if S <= 4096 else 8192
    if D == N and D in _TUNED_MATMUL_BLOCKS[sequence_bucket]:
        return _TUNED_MATMUL_BLOCKS[sequence_bucket][D]

    tile_width = max(
        max(16, triton.next_power_of_2(D)),
        min(256, max(16, triton.next_power_of_2(N))),
    )
    if tile_width <= 32:
        block_s = 1024
    elif tile_width <= 64:
        block_s = 512
    else:
        block_s = 256
    block_d = max(16, triton.next_power_of_2(D))
    return block_s, block_d

def run_tutorial():
    dtype = torch.bfloat16
    local_rank = int(os.environ.get("LOCAL_RANK"))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    rank_size = dist.get_world_size()
    device = torch.device(f"npu:{local_rank}")

    eps = float(os.environ.get("FUSED_EPS", "1e-6"))
    ash_size_mb = int(os.environ.get("FUSED_ASH_SIZE_MB", str(DEFAULT_ASH_SIZE_MB)))
    S = int(os.environ.get("FUSED_S", "1024"))
    H = int(os.environ.get("FUSED_H", "128"))
    D = int(os.environ.get("FUSED_D", "8"))
    N = D

    dist.barrier()
    init_aclshmem(rank, rank_size, ash_size_mb * 1024 * 1024, ash.OpEngineType.UDMA)

    try:
        if min(S, H, D) <= 0:
            raise ValueError("S/H/D must be positive")
        
        if rank == 0:
            print(f"CASE : S={S} H={H} D={D} N={N} dtype={dtype}", flush=True)
        peer_mem_size = rank_size * S * H * D
        peer_mem = ash.aclshmem_create_tensor(
            [peer_mem_size], dtype=dtype, device_id=local_rank
        )
        comm_block_s, comm_block_d = _select_matmul_blocks(S, D, N)
        # Calculates block number in s direction, including tailing blocks
        num_blocks_s = (S + comm_block_s - 1) // comm_block_s
        # When wait/notify access the shmem used as signal, 64 bytes should be aligned,
        # for this case use one int32 as a signal, so the SIG_STRIDE should be 16.
        # 'rank_size * num_blocks_s' means signals numbers for other ranks' peer_mem read/write,
        # indexed by (sender rank, S-direction block); self data is read directly
        # from a_ptr so it no longer needs any signal slots
        signal_size = rank_size * num_blocks_s * SIG_STRIDE
        signal_mem = ash.aclshmem_create_tensor(
            [signal_size], dtype=torch.int32, device_id=local_rank
        )
        signal_mem.fill_(0)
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

        matmul_golden, golden_recv = golden(A_local, rank_size, norm_weight, linear_weight, eps)

        hccl_reverse_a2a_norm_matmul(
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
            SIG_STRIDE,
        )
        dist.barrier()
        _check_accuracy(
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
            eps
        )
        ash.aclshmem_free_tensor(peer_mem)
        ash.aclshmem_free_tensor(signal_mem)
        dist.barrier()
    finally:
        ash.aclshmem_finalize()
        dist.destroy_process_group()

if __name__ == "__main__":
    run_tutorial()
