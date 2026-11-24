# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""UDMA reverse all-to-all + two RMSNorms + MatMul tutorial.

Run with, for example:

    torchrun --nproc-per-node=2 \
      tutorials/ascend/reverse-a2a-norm-matmul-2.py

Event timing for this example lives in python/triton_dist/test/ascend/reverse-a2a-norm-matmul-2.py
(warmup/iterations controlled there by ASCEND_PROFILE_WARMUP/ITERS).

Other environment variables:
    FUSED_S: sequence length used in testcase, default 1024
    FUSED_H: hidden groups used in testcase, default 128
    FUSED_D: feature dimension used in testcase, default 8
    FUSED_EPS: epsilon for RMSNorm, default 1e-6
    FUSED_ASH_SIZE_MB: shared memory size for each rank, default 1024 MB

The operation implemented by this file is:

    recv_1 = reverse_all_to_all(tensor_1)
    recv_2 = reverse_all_to_all(tensor_2)
    norm_1 = rms_norm(recv_1, norm_weight, eps)
    norm_2 = rms_norm(recv_2, norm_weight, eps)
    output = cat([norm_1, norm_2], dim=-1) @ linear_weight.T

RMSNorm norm_weight.shape == [D]
linear_weight.shape == [N, 2 * D]
tensor_1 and tensor_2 are different inputs.
"""

import math
import os

import shmem as ash
import torch
import torch_npu
import torch.distributed as dist
import triton
import triton.language as tl
import triton_dist.language as dl
from triton.runtime import driver
from triton.language.extra.cann.extension import sub_vec_id
from triton_dist.language.extra import libshmem_device
from utils import init_aclshmem

DEFAULT_ASH_SIZE_MB = 1024


def _get_ash_ip_port():
    if "ASH_MASTER_ADDR" in os.environ or "ASH_MASTER_PORT" in os.environ:
        ash_addr = os.environ.get("ASH_MASTER_ADDR", "127.0.0.1")
        ash_port = os.environ.get("ASH_MASTER_PORT", "9571")
        return f"tcp://{ash_addr}:{ash_port}"
    return os.environ.get("G_IP_PORT", "tcp://127.0.0.1:9571")


G_IP_PORT = _get_ash_ip_port()
SIG_STRIDE = 16  # int32 elements per 64-byte signal slot.

# Accuracy verification is divided into two levels: First,
# compare the Triton output and Torch Golden with rtol=atol=5e-3;
# If the direct comparison fails, then use the CPU FP64 result as the
# true value to perform MARE, MERE, and RMSE error ratio verification.
ACCURACY_RTOL = 5e-3
ACCURACY_ATOL = 5e-3
MARE_RATIO_LIMIT = 2.0
MERE_RATIO_LIMIT = 1.2
RMSE_RATIO_LIMIT = 1.2
RELATIVE_ERROR_EPSILON = 1e-7

SEQUENCE_LENGTHS = tuple(
    list(range(2040, 2049))
    + list(range(4088, 4097))
    + list(range(8184, 8196))
)
HIDDEN_GROUPS = 128
FEATURE_DIMS = (12, 24, 28, 32, 40, 48, 56)


@triton.jit
def kernel_reverse_a2a_norm_matmul_2(
    a1_ptr,
    a2_ptr,
    norm_weight_ptr,
    linear_weight_ptr,
    output_ptr,
    peer_mem_ptr,
    signal_mem_ptr,
    rank,
    rank_size,
    S,
    H,
    D,
    N,
    stride_as,
    stride_ah,
    stride_ad,
    stride_os,
    stride_oh,
    stride_on,
    stride_wn,
    COMM_BLOCK_S: tl.constexpr,
    COMM_BLOCK_D: tl.constexpr,
    CONSUMER_BLOCK_S: tl.constexpr,
    EPS: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
    PEER2_BASE: tl.constexpr,
):
    """Fused reverse all-to-all (two inputs) + two RMSNorms + MatMul."""
    pid = tl.program_id(axis=0)
    nprograms = tl.num_programs(axis=0)
    role = pid % 2  # 0 = producer program, 1 = consumer program
    each_role_nums = nprograms // 2
    producer_idx = pid // 2
    elem_bytes = 2  # This tutorial intentionally supports bfloat16 only.

    HD = H * D
    num_blocks_s = tl.cdiv(S, COMM_BLOCK_S)
    num_blocks_d = tl.cdiv(D, COMM_BLOCK_D)
    sub_tiles_per_block = COMM_BLOCK_S // CONSUMER_BLOCK_S
    # One consumer task = one (rank, h, d-block, s-subtile) tile pair.
    tasks_per_block_s = H * num_blocks_d * sub_tiles_per_block

    # Each input's peer_mem region carries rank_size - 1 contiguous
    # [S, H, D] tensors, one per remote sender. The sender-to-region mapping
    # must stay identical on the producer and consumer sides.

    # Use Odd id core and id outside 0 ~ rank_size -1 cores as consumer
    is_consumer_program = role == 1 or producer_idx >= rank_size
    consumer_pool_size = 2 * each_role_nums - rank_size
    if role == 1:
        consumer_pool_idx = pid // 2
    else:
        consumer_pool_idx = each_role_nums + (producer_idx - rank_size)
    total_consumer_tasks_per_block_s = tasks_per_block_s * rank_size
    offs_d = tl.arange(0, COMM_BLOCK_D)
    d_mask = offs_d < D
    gamma = tl.load(norm_weight_ptr + offs_d, mask=d_mask, other=0.0)
    weight_mask = d_mask[:, None] & (offs_d[None, :] < N)
    weight1_offs = offs_d[:, None] + offs_d[None, :] * stride_wn
    weight1 = tl.load(linear_weight_ptr + weight1_offs, mask=weight_mask, other=0.0)
    weight2_offs = D + offs_d[:, None] + offs_d[None, :] * stride_wn
    weight2 = tl.load(linear_weight_ptr + weight2_offs, mask=weight_mask, other=0.0)

    for global_id_s in range(0, num_blocks_s):
        cur_block_s = tl.minimum(COMM_BLOCK_S, S - global_id_s * COMM_BLOCK_S)

        # Only use 0 ~ rank_size-1 id producer to do remote putmem, for input1 and input2
        # TODO: Here waste one core, as this part only handle target_rank != rank senario
        if role == 0 and producer_idx < rank_size:
            if sub_vec_id() == 0:
                for target_rank in range(producer_idx, rank_size, each_role_nums):
                    if target_rank != rank:
                        src1_offset = target_rank * S * HD + global_id_s * COMM_BLOCK_S * stride_as
                        dst_region = rank if rank < target_rank else rank - 1
                        dst1_offset = dst_region * S * HD + global_id_s * COMM_BLOCK_S * HD
                        nbytes = cur_block_s * HD * elem_bytes
                        libshmem_device.putmem(
                            peer_mem_ptr + dst1_offset,
                            a1_ptr + src1_offset,
                            nbytes,
                            target_rank,
                        )
                        # Keep the offset SSA values for the two source
                        # pointers independent.  Ascend's pointer-source
                        # analysis does not support one offset value shared
                        # by unrelated base ptrs.
                        src2_offset = target_rank * S * HD + global_id_s * COMM_BLOCK_S * stride_as
                        dst2_offset = PEER2_BASE + dst_region * S * HD + global_id_s * COMM_BLOCK_S * HD
                        libshmem_device.putmem(
                            peer_mem_ptr + dst2_offset,
                            a2_ptr + src2_offset,
                            nbytes,
                            target_rank,
                        )
                        libshmem_device.fence()
                        dl.notify(
                            signal_mem_ptr + (global_id_s * rank_size + rank) * SIGNAL_STRIDE,
                            target_rank.to(tl.int32),
                        )

        if is_consumer_program:
            # Prefetch, as load and vector/cube calculation executes on different PIPE,
            # so the data participated in next iter calculation could be loaded in ahead.
            # This part is the first time prefetch
            if consumer_pool_idx < total_consumer_tasks_per_block_s:
                first_task_id = consumer_pool_idx
                first_rank_id = first_task_id % rank_size
                first_sub_task_id = first_task_id // rank_size
                first_h_id = first_sub_task_id % H
                first_s_sub = first_sub_task_id // H
                first_offs_s = (
                    global_id_s * COMM_BLOCK_S
                    + first_s_sub * CONSUMER_BLOCK_S
                    + tl.arange(0, CONSUMER_BLOCK_S)
                )
                first_mask = (first_offs_s < S)[:, None] & d_mask[None, :]
                if first_rank_id == rank:
                    first_a1_offs = (
                        (rank * S + first_offs_s)[:, None] * stride_as
                        + first_h_id * stride_ah
                        + offs_d[None, :] * stride_ad
                    )
                    next1 = tl.load(a1_ptr + first_a1_offs, mask=first_mask, other=0.0)
                    first_a2_offs = (
                        (rank * S + first_offs_s)[:, None] * stride_as
                        + first_h_id * stride_ah
                        + offs_d[None, :] * stride_ad
                    )
                    next2 = tl.load(a2_ptr + first_a2_offs, mask=first_mask, other=0.0)
                else:
                    first_sig_ptr = (
                        signal_mem_ptr + (global_id_s * rank_size + first_rank_id) * SIGNAL_STRIDE
                    )
                    first_token = dl.wait(first_sig_ptr, 1, "sys", "acquire")
                    first_load_ptr = dl.consume_token(peer_mem_ptr, first_token)
                    first_sender_region = first_rank_id if first_rank_id < rank else first_rank_id - 1
                    first_remote_base = (
                        first_sender_region * S * HD
                        + global_id_s * COMM_BLOCK_S * HD
                        + first_s_sub * CONSUMER_BLOCK_S * HD
                    )
                    first_peer_offs = (
                        first_remote_base
                        + tl.arange(0, CONSUMER_BLOCK_S)[:, None] * HD
                        + first_h_id * D
                        + offs_d[None, :]
                    )
                    next1 = tl.load(first_load_ptr + first_peer_offs, mask=first_mask, other=0.0)
                    next2 = tl.load(first_load_ptr + PEER2_BASE + first_peer_offs, mask=first_mask, other=0.0)
            else:
                # No owned tasks: placeholders keep the loop-carried
                # variables defined on every path (the loop never runs).
                next1 = tl.zeros((CONSUMER_BLOCK_S, COMM_BLOCK_D), dtype=tl.bfloat16)
                next2 = tl.zeros((CONSUMER_BLOCK_S, COMM_BLOCK_D), dtype=tl.bfloat16)

            # The task loop keeps the canonical range() shape: the dots stay
            # INSIDE the loop body, where the auto-injected block syncs make
            # the cross-lane operand assembly safe (a dot that leaves the
            # loop loses those syncs and races its operand loads).
            for consumer_task_id in range(consumer_pool_idx, total_consumer_tasks_per_block_s, consumer_pool_size):
                rank_id = consumer_task_id % rank_size
                sub_task_id = consumer_task_id // rank_size
                h_id = sub_task_id % H
                s_sub = sub_task_id // H

                offs_s = (
                    global_id_s * COMM_BLOCK_S
                    + s_sub * CONSUMER_BLOCK_S
                    + tl.arange(0, CONSUMER_BLOCK_S)
                )
                mask = (offs_s < S)[:, None] & d_mask[None, :]

                # Assign next1/2 to cur1/2 to calculate current tile
                cur1 = next1
                cur2 = next2
                # Load next_task_id data to next1/2, in order for overlap
                next_task_id = consumer_task_id + consumer_pool_size
                if next_task_id < total_consumer_tasks_per_block_s:
                    next_rank_id = next_task_id % rank_size
                    next_sub_task_id = next_task_id // rank_size
                    next_h_id = next_sub_task_id % H
                    next_s_sub = next_sub_task_id // H
                    next_offs_s = (
                        global_id_s * COMM_BLOCK_S
                        + next_s_sub * CONSUMER_BLOCK_S
                        + tl.arange(0, CONSUMER_BLOCK_S)
                    )
                    next_mask = (next_offs_s < S)[:, None] & d_mask[None, :]
                    if next_rank_id == rank:
                        nxt_a1_offs = (
                            (rank * S + next_offs_s)[:, None] * stride_as
                            + next_h_id * stride_ah
                            + offs_d[None, :] * stride_ad
                        )
                        next1 = tl.load(a1_ptr + nxt_a1_offs, mask=next_mask, other=0.0)
                        nxt_a2_offs = (
                            (rank * S + next_offs_s)[:, None] * stride_as
                            + next_h_id * stride_ah
                            + offs_d[None, :] * stride_ad
                        )
                        next2 = tl.load(a2_ptr + nxt_a2_offs, mask=next_mask, other=0.0)
                    else:
                        nxt_sig_ptr = (
                            signal_mem_ptr + (global_id_s * rank_size + next_rank_id) * SIGNAL_STRIDE
                        )
                        nxt_token = dl.wait(nxt_sig_ptr, 1, "sys", "acquire")
                        nxt_load_ptr = dl.consume_token(peer_mem_ptr, nxt_token)
                        nxt_sender_region = next_rank_id if next_rank_id < rank else next_rank_id - 1
                        nxt_remote_base = (
                            nxt_sender_region * S * HD
                            + global_id_s * COMM_BLOCK_S * HD
                            + next_s_sub * CONSUMER_BLOCK_S * HD
                        )
                        nxt_peer_offs = (
                            nxt_remote_base
                            + tl.arange(0, CONSUMER_BLOCK_S)[:, None] * HD
                            + next_h_id * D
                            + offs_d[None, :]
                        )
                        next1 = tl.load(nxt_load_ptr + nxt_peer_offs, mask=next_mask, other=0.0)
                        next2 = tl.load(nxt_load_ptr + PEER2_BASE + nxt_peer_offs, mask=next_mask, other=0.0)

                # RMSNorm calculation
                # TODO: Here could explore how to split two norm calculations into two
                # vector inside one aicore, using sub_vec_id()
                variance1 = tl.sum(cur1 * cur1, axis=1, keep_dims=True) / D
                inv_rms1 = 1.0 / tl.sqrt(variance1 + EPS)
                variance2 = tl.sum(cur2 * cur2, axis=1, keep_dims=True) / D
                inv_rms2 = 1.0 / tl.sqrt(variance2 + EPS)
                input1 = (cur1 * gamma * inv_rms1).to(tl.bfloat16)
                input2 = (cur2 * gamma * inv_rms2).to(tl.bfloat16)

                accumulator = tl.dot(input1, weight1)
                accumulator = tl.dot(input2, weight2, accumulator)

                c_h_idx = rank_id * H + h_id
                c_offs = (
                    offs_s[:, None] * stride_os
                    + c_h_idx * stride_oh
                    + offs_d[None, :] * stride_on
                )
                tl.store(output_ptr + c_offs, accumulator, mask=mask)


_TUNED_MATMUL_BLOCKS = {
    2048: {
        12: (2048, 1024, 16),
        16: (2048, 1024, 16),
        24: (1024, 512, 32),
        28: (1024, 512, 32),
        32: (1024, 512, 32),
        40: (512, 256, 64),
        48: (512, 256, 64),
        56: (512, 256, 64),
    },
    4096: {
        12: (2048, 1024, 16),
        16: (2048, 1024, 16),
        24: (1024, 512, 32),
        28: (1024, 512, 32),
        32: (1024, 512, 32),
        40: (512, 256, 64),
        48: (512, 256, 64),
        56: (512, 256, 64),
    },
    8192: {
        12: (2048, 1024, 16),
        16: (2048, 1024, 16),
        24: (1024, 512, 32),
        28: (1024, 512, 32),
        32: (1024, 512, 32),
        40: (512, 256, 64),
        48: (512, 256, 64),
        56: (512, 256, 64),
    },
}

def _select_matmul_blocks(S, D, N):
    sequence_bucket = 2048 if S <= 2048 else 4096 if S <= 4096 else 8192
    if D == N and D in _TUNED_MATMUL_BLOCKS[sequence_bucket]:
        return _TUNED_MATMUL_BLOCKS[sequence_bucket][D]

    tile_width = max(
        max(16, triton.next_power_of_2(D)),
        min(128, max(16, triton.next_power_of_2(N))),
    )
    if tile_width <= 32:
        block_s = 512
    elif tile_width <= 64:
        block_s = 256
    else:
        block_s = 128
    block_d = max(16, triton.next_power_of_2(D))
    return block_s, block_s // 2, block_d


def hccl_reverse_a2a_norm_matmul_2(
    tensor_1,
    tensor_2,
    norm_weight,
    linear_weight,
    output,
    peer_mem,
    signal_mem,
    rank,
    rank_size,
    eps=1e-6,
    comm_block_s=None,
    comm_block_d=None,
    consumer_block_s=None,
    block_m=None,
    block_n=None,
):
    """Launch the fused UDMA reverse A2A + two RMSNorms + MatMul kernel."""
    # A MIX (CUBE_AND_VECTOR) kernel must run one program per cube-bearing
    # core; a larger grid oversubscribes the cube units and cross-wires the
    # co-resident programs' MMA streams.
    S_total, H, D = tensor_1.shape
    S = S_total // rank_size
    N = linear_weight.shape[0]
    aicore_num = driver.active.utils.get_aicore_num()
    if aicore_num // 2 < rank_size:
        raise RuntimeError("not enough mixed cores for the peer senders")

    kernel_reverse_a2a_norm_matmul_2[aicore_num, 1, 1](
        tensor_1,
        tensor_2,
        norm_weight,
        linear_weight,
        output,
        peer_mem,
        signal_mem,
        rank,
        rank_size,
        S,
        H,
        D,
        N,
        tensor_1.stride(0),
        tensor_1.stride(1),
        tensor_1.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        linear_weight.stride(0),
        COMM_BLOCK_S=comm_block_s,
        COMM_BLOCK_D=comm_block_d,
        CONSUMER_BLOCK_S=consumer_block_s,
        EPS=eps,
        SIGNAL_STRIDE=SIG_STRIDE,
        PEER2_BASE=max(rank_size - 1, 1) * S * H * D,
    )


def _high_precision_golden(
    recv_1, recv_2, norm_weight, linear_weight, eps
):
    # CPU FP64 recalculates RMSNorm and MatMul as high-precision truth values
    # for secondary verification. This path is only executed if the direct comparison
    # in 5e-3 fails and is not included in performance test time.
    recv_1 = recv_1.cpu().to(torch.float64)
    recv_2 = recv_2.cpu().to(torch.float64)
    norm_weight = norm_weight.cpu().to(torch.float64)
    linear_weight = linear_weight.cpu().to(torch.float64)

    norm_1 = recv_1 * torch.rsqrt(
        recv_1.square().mean(dim=-1, keepdim=True) + eps
    )
    norm_2 = recv_2 * torch.rsqrt(
        recv_2.square().mean(dim=-1, keepdim=True) + eps
    )
    norm_1 *= norm_weight
    norm_2 *= norm_weight
    return torch.cat([norm_1, norm_2], dim=-1) @ linear_weight.T


def _error_metrics(result, truth):
    # MARE: Maximum relative error;
    # MERE: Mean relative error;
    # RMSE: Root mean square error.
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
    # Returns to the Triton error metric / Torch Golden error metric.
    if reference_value == 0.0:
        return 1.0 if custom_value == 0.0 else float("inf")
    return custom_value / reference_value


def _assert_accuracy(
    golden,
    output,
    recv_1,
    recv_2,
    norm_weight,
    linear_weight,
    eps,
):
    # Level 1: Triton output is directly compared with Torch Golden with a tolerance of 5e-3.
    try:
        torch.testing.assert_close(
            golden.float().cpu(),
            output.float().cpu(),
            rtol=ACCURACY_RTOL,
            atol=ACCURACY_ATOL,
        )
        return "assert_close", {}
    except AssertionError as direct_error:
        # Level 2: Calculate the errors of Triton and Torch Golden relative to the CPU FP64 true value.
        # A pass requires the error ratios of MARE, MERE, and RMSE to
        # all be no more than 2.0, 1.2, and 1.2, respectively.
        truth = _high_precision_golden(
            recv_1, recv_2, norm_weight, linear_weight, eps
        )
        custom_metrics = _error_metrics(output, truth)
        reference_metrics = _error_metrics(golden, truth)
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
            return "error_ratio_fallback", ratios
        ratio_summary = ", ".join(
            f"{name}={ratios[name]:.6g} (limit={limits[name]:.6g})"
            for name in ratios
        )
        raise AssertionError(
            f"{direct_error}\nError-ratio fallback failed: {ratio_summary}"
        ) from direct_error


def _run_single_case(
    rank,
    rank_size,
    device,
    S,
    H,
    D,
    eps,
    ash_size_mb,
    dtype,
):    
    """Run one S/H/D case with N equal to D. Returns True on accuracy pass."""
    local_rank = int(os.environ["LOCAL_RANK"])
    N = D
    if min(S, H, D) <= 0:
        raise ValueError("S/H/D must be positive")
    if ash_size_mb <= 0 or ash_size_mb % 2 != 0:
        raise ValueError("FUSED_ASH_SIZE_MB must be a positive multiple of 2 MB")

    peer_mem = None
    signal_mem = None
    try:
        comm_block_s, consumer_block_s, comm_block_d = _select_matmul_blocks(S, D, N)
        S_total = S * rank_size
        peer_mem_elems = 2 * max(rank_size - 1, 1) * S * H * D
        peer_mem = ash.aclshmem_create_tensor([peer_mem_elems], dtype=dtype, device_id=local_rank)
        num_blocks_s = triton.cdiv(S, comm_block_s)
        signal_elements = num_blocks_s * rank_size * SIG_STRIDE
        signal_mem = ash.aclshmem_create_tensor([signal_elements], dtype=torch.int32, device_id=local_rank)

        torch.manual_seed(2026)
        norm_weight = torch.randn([D], dtype=dtype, device=device)
        linear_weight = torch.randn([N, 2 * D], dtype=dtype, device=device)
        torch.manual_seed(42 + rank)
        tensor_1 = torch.randn([S_total, H, D], dtype=dtype, device=device)
        tensor_2 = torch.randn([S_total, H, D], dtype=dtype, device=device)
        output = torch.empty([S, H * rank_size, N], dtype=dtype, device=device)

        def golden_launch(return_received=False):
            send_1 = torch.cat(torch.chunk(tensor_1, rank_size, dim=0), dim=1).contiguous()
            send_1 = send_1.transpose(1, 0).contiguous()
            send_2 = torch.cat(torch.chunk(tensor_2, rank_size, dim=0), dim=1).contiguous()
            send_2 = send_2.transpose(1, 0).contiguous()

            golden_recv_1 = torch.empty_like(send_1)
            golden_recv_2 = torch.empty_like(send_2)
            dist.all_to_all_single(golden_recv_1, send_1)
            dist.all_to_all_single(golden_recv_2, send_2)

            golden_recv_1 = golden_recv_1.transpose(0, 1).contiguous()
            golden_recv_2 = golden_recv_2.transpose(0, 1).contiguous()
            norm_1 = torch_npu.npu_rms_norm(golden_recv_1, norm_weight, eps)[0]
            norm_2 = torch_npu.npu_rms_norm(golden_recv_2, norm_weight, eps)[0]
            result = torch.cat([norm_1, norm_2], dim=-1) @ linear_weight.T
            if return_received:
                return result, golden_recv_1, golden_recv_2
            return result

        def kernel_launch():
            hccl_reverse_a2a_norm_matmul_2(
                tensor_1,
                tensor_2,
                norm_weight,
                linear_weight,
                output,
                peer_mem,
                signal_mem,
                rank,
                rank_size,
                eps=eps,
                comm_block_s=comm_block_s,
                comm_block_d=comm_block_d,
                consumer_block_s=consumer_block_s,
            )

        golden, golden_recv_1, golden_recv_2 = golden_launch(
            return_received=True
        )
        torch.npu.synchronize()
        signal_mem.fill_(0)
        torch.npu.synchronize()
        dist.barrier()
        kernel_launch()
        torch.npu.synchronize()

        passed = torch.tensor([1], dtype=torch.int32, device=device)
        error_message = ""
        accuracy_method = ""
        accuracy_details = {}
        try:
            accuracy_method, accuracy_details = _assert_accuracy(
                golden,
                output,
                golden_recv_1,
                golden_recv_2,
                norm_weight,
                linear_weight,
                eps,
            )
        except AssertionError as error:
            passed[0] = 0
            error_message = str(error)
        all_passed = [torch.zeros_like(passed) for _ in range(rank_size)]
        dist.all_gather(all_passed, passed)
        if rank == 0:
            print(
                "CONFIG "
                f"engine=UDMA ranks={rank_size} S={S} H={H} D={D} N={N} "
                f"ash_heap={ash_size_mb}MB "
                f"norm_weight=[{D}] linear_weight=[{N}, {2 * D}]",
                flush=True,
            )
        for rank_id in range(rank_size):
            if rank == rank_id:
                if passed.item():
                    details = " ".join(
                        f"{name}_ratio={value:.6g}"
                        for name, value in accuracy_details.items()
                    )
                    suffix = f" {details}" if details else ""
                    print(
                        f"[PASS] Rank {rank}: method={accuracy_method}{suffix}",
                        flush=True,
                    )
                else:
                    print(f"[FAIL] Rank {rank}:\n{error_message}", flush=True)
            dist.barrier()
        if any(value.item() == 0 for value in all_passed):
            return False
        return True
    finally:
        if peer_mem is not None:
            ash.aclshmem_free_tensor(peer_mem)
        if signal_mem is not None:
            ash.aclshmem_free_tensor(signal_mem)


def run_tutorial():
    dtype = torch.bfloat16
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    rank_size = dist.get_world_size()
    device = torch.device(f"npu:{local_rank}")

    eps = float(os.environ.get("FUSED_EPS", "1e-6"))
    ash_size_mb = int(os.environ.get("FUSED_ASH_SIZE_MB", str(DEFAULT_ASH_SIZE_MB)))
    S = int(os.environ.get("FUSED_S", "128"))
    H = int(os.environ.get("FUSED_H", "4"))
    D = int(os.environ.get("FUSED_D", "128"))
    N = D

    dist.barrier()
    init_aclshmem(rank, rank_size, ash_size_mb * 1024 * 1024, ash.OpEngineType.UDMA)

    try:
        if rank == 0:
            print(
                f"CASE : S={S} H={H} D={D} N={N} dtype={dtype}",
                flush=True,
            )
        case_passed = _run_single_case(
            rank,
            rank_size,
            device,
            S,
            H,
            D,
            eps,
            ash_size_mb,
            dtype,
        )
        if not case_passed:
            if rank == 0:
                print(
                    f"CASE : S={S} H={H} D={D} N={N} dtype={dtype} failed",
                    flush=True,
                )
    finally:
        ash.aclshmem_finalize()
        dist.destroy_process_group()

if __name__ == "__main__":
    run_tutorial()
