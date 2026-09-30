# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import os

import torch
import torch.distributed as dist
import triton
import triton.language as tl
import triton_dist.language as dl
from triton.backends.ascend.driver import NPUUtils
from triton.language.extra.cann.extension import sub_vec_id
from triton_dist.language.extra import libshmem_device
from triton_dist.language.extra.ascend.algorithm import (
    gemm_swizzle2d_Nz,
)

import shmem as ash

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

# ────────────────────────────────────────────────────────────
# MX-FP8 Constants (OCP Microscaling Specification)
# ────────────────────────────────────────────────────────────
MX_BLOCK_SIZE = 32  # Elements per scaling block
FP8_E4M3_MAX = 448.0  # Max representable value in FP8 E4M3
FP8_E4M3_MIN_NORM = 2**-6  # Min normal value in FP8 E4M3
SHARED_EXP_BIAS = 127  # Bias for shared exponent storage (uint8)
FP8_E5M2_MAX = 57344.0


@triton.jit
def kernel_mx_fp8_allgather_gemm(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    a_scale_ptr,
    b_scale_ptr,
    c_ptr,
    peer_mem_ptr,
    scale_mem_ptr,
    # Distributed parameters
    rank,
    rank_size,
    buffer_num,
    # Matrix dimensions
    M,
    N,
    K,
    # The stride variables represent how much to increase the ptr by when moving by 1
    # element in a particular dimension. E.g. `stride_am` is how much to increase `a_ptr`
    # by to get the element one row down (A has M rows).
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    # Meta-parameters
    pvalue: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    COMM_BLOCK_SIZE_M: tl.constexpr,
    COMM_BLOCK_SIZE_K: tl.constexpr,
    format: tl.constexpr,
):
    """Kernel for computing the matmul C = A x B.
    A has shape (M, K), B has shape (K, N) and C has shape (M, N)
    """
    subblock_idx = sub_vec_id()
    ncore = tl.num_programs(axis=0)
    pid = tl.program_id(axis=0)
    num_loops_m = tl.cdiv(M, BLOCK_SIZE_M * pvalue)
    num_loops_n = tl.cdiv(N, BLOCK_SIZE_N)
    buffer_row_size = BLOCK_SIZE_M * pvalue * rank_size
    group_size: tl.constexpr = 32
    for global_id_m in range(num_loops_m):
        buffer_id = global_id_m % buffer_num
        actual_block_size_m = BLOCK_SIZE_M * pvalue
        # process tail block
        if global_id_m == num_loops_m - 1:
            actual_block_size_m = M - global_id_m * BLOCK_SIZE_M * pvalue
        num_k_blocks = tl.cdiv(K, BLOCK_SIZE_K)
        comm_num_m_blocks = tl.cdiv(actual_block_size_m, COMM_BLOCK_SIZE_M)
        comm_num_k_blocks = tl.cdiv(K, COMM_BLOCK_SIZE_K)
        scale_k_size = tl.cdiv(K, group_size)
        if subblock_idx == 1 and pid < rank_size:
            max_put_bytes = 256 * 1024 * 1024
            rows_per_put = max_put_bytes // K
            rows_per_put = max(rows_per_put, 1)
            scale_rows_per_put = max_put_bytes // scale_k_size
            scale_rows_per_put = max(scale_rows_per_put, 1)
            for target_rank in range(pid, rank_size, ncore):
                if target_rank != rank:
                    dst_base = (
                        buffer_id * buffer_row_size + rank * BLOCK_SIZE_M * pvalue
                    ) * K
                    src_base = global_id_m * BLOCK_SIZE_M * pvalue * K
                    for m_off in range(0, actual_block_size_m, rows_per_put):
                        chunk_rows = tl.minimum(
                            rows_per_put, actual_block_size_m - m_off
                        )
                        libshmem_device.putmem(
                            peer_mem_ptr + dst_base + m_off * K,
                            a_ptr + src_base + m_off * K,
                            chunk_rows * K,
                            target_rank,
                        )
                    scale_dst_base = (
                        buffer_id * buffer_row_size + rank * BLOCK_SIZE_M * pvalue
                    ) * scale_k_size
                    scale_src_base = global_id_m * BLOCK_SIZE_M * pvalue * scale_k_size
                    for m_off in range(0, actual_block_size_m, scale_rows_per_put):
                        chunk_rows = tl.minimum(
                            scale_rows_per_put, actual_block_size_m - m_off
                        )
                        libshmem_device.putmem(
                            scale_mem_ptr + scale_dst_base + m_off * scale_k_size,
                            a_scale_ptr + scale_src_base + m_off * scale_k_size,
                            chunk_rows * scale_k_size,
                            target_rank,
                        )
        # todo putmem is sync api, don't need fence
        # If libshmem_device.fence() is removed, it causes precision issues when M=8192, K=1, and N=16
        libshmem_device.fence()
        if subblock_idx == 0 or (subblock_idx == 1 and pid >= rank_size):
            total_core = ncore + max(ncore - rank_size, 0)
            local_pid = pid
            if subblock_idx == 1:
                local_pid = ncore + pid - rank_size
            COMM_SCALE_BLOCK_K: tl.constexpr = COMM_BLOCK_SIZE_K // group_size
            for k in range(
                local_pid, comm_num_m_blocks * comm_num_k_blocks, total_core
            ):
                block_id_m = k // comm_num_k_blocks
                block_id_k = k % comm_num_k_blocks
                comm_row_shape = tl.minimum(
                    actual_block_size_m - block_id_m * COMM_BLOCK_SIZE_M,
                    COMM_BLOCK_SIZE_M,
                )
                remote_ptr = dl.symm_at(peer_mem_ptr, rank)
                comm_offs_m = (
                    tl.arange(0, COMM_BLOCK_SIZE_M)
                    + block_id_m * COMM_BLOCK_SIZE_M
                    + global_id_m * BLOCK_SIZE_M * pvalue
                )
                comm_offs_k = (
                    tl.arange(0, COMM_BLOCK_SIZE_K) + block_id_k * COMM_BLOCK_SIZE_K
                )
                comm_offs_scale_k = (
                    tl.arange(0, COMM_SCALE_BLOCK_K) + block_id_k * COMM_SCALE_BLOCK_K
                )
                a_ptrs = a_ptr + (
                    comm_offs_m[:, None] * stride_am + comm_offs_k[None, :] * stride_ak
                )
                peermem_comm_offs_m = (
                    buffer_id * buffer_row_size
                    + rank * BLOCK_SIZE_M * pvalue
                    + block_id_m * COMM_BLOCK_SIZE_M
                    + tl.arange(0, COMM_BLOCK_SIZE_M)
                )
                remote_ptrs = remote_ptr + (
                    peermem_comm_offs_m[:, None] * stride_am
                    + comm_offs_k[None, :] * stride_ak
                )
                comm_msk_m = comm_offs_m[:, None] < M
                peermem_comm_msk_m = (
                    peermem_comm_offs_m[:, None]
                    < buffer_id * buffer_row_size
                    + BLOCK_SIZE_M * rank * pvalue
                    + block_id_m * COMM_BLOCK_SIZE_M
                    + comm_row_shape
                )
                a = tl.load(
                    a_ptrs, mask=(comm_offs_k[None, :] < K) & comm_msk_m, other=0.0
                )
                tl.store(
                    remote_ptrs, a, mask=(comm_offs_k[None, :] < K) & peermem_comm_msk_m
                )
                a_scale_ptrs = a_scale_ptr + (
                    comm_offs_m[:, None] * scale_k_size
                    + comm_offs_scale_k[None, :] * stride_ak
                )
                a_scale = tl.load(
                    a_scale_ptrs,
                    mask=(comm_offs_scale_k[None, :] < scale_k_size) & comm_msk_m,
                    other=0.0,
                )
                scale_remote_ptrs = scale_mem_ptr + (
                    peermem_comm_offs_m[:, None] * scale_k_size
                    + comm_offs_scale_k[None, :] * stride_ak
                )
                tl.store(
                    scale_remote_ptrs,
                    a_scale,
                    mask=(comm_offs_scale_k[None, :] < scale_k_size)
                    & peermem_comm_msk_m,
                )
        libshmem_device.barrier_all()
        num_tiles_m = tl.cdiv(actual_block_size_m, BLOCK_SIZE_M)
        SCALE_BLOCK_K: tl.constexpr = BLOCK_SIZE_K // group_size
        for block_id in range(pid, num_tiles_m * num_loops_n * rank_size, ncore):
            block_id_m, block_id_n = gemm_swizzle2d_Nz(
                block_id,
                rank_size * BLOCK_SIZE_M * num_tiles_m,
                N,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
            )
            rank_idx = block_id_m // num_tiles_m
            block_id_m = rank_idx * pvalue + (block_id_m % num_tiles_m)
            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
            matmul_offs_am = (
                buffer_id * buffer_row_size
                + block_id_m * BLOCK_SIZE_M
                + tl.arange(0, BLOCK_SIZE_M)
            )
            matmul_msk_am = matmul_offs_am[:, None] < (
                buffer_id * buffer_row_size
                + BLOCK_SIZE_M * rank_idx * pvalue
                + actual_block_size_m
            )
            offs_bn = block_id_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            msk_n = offs_bn[None, :] < N
            for block_id_k in range(num_k_blocks):
                offs_k = tl.arange(0, BLOCK_SIZE_K) + block_id_k * BLOCK_SIZE_K
                offs_scale_k = tl.arange(0, SCALE_BLOCK_K) + block_id_k * SCALE_BLOCK_K
                # Load A data as uint8: (BLOCK_SIZE_M, BLOCK_SIZE_K)
                a_ptrs = peer_mem_ptr + (
                    matmul_offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
                )
                a = tl.load(a_ptrs, mask=(offs_k[None, :] < K) & matmul_msk_am, other=0)
                # Load A scale as uint8: (BLOCK_SIZE_M, SCALE_BLOCK_K)
                a_scale_ptrs = scale_mem_ptr + (
                    matmul_offs_am[:, None] * scale_k_size
                    + offs_scale_k[None, :] * stride_ak
                )
                a_scale = tl.load(
                    a_scale_ptrs,
                    mask=(offs_scale_k[None, :] < scale_k_size) & matmul_msk_am,
                    other=0.0,
                )
                # Load B data as uint8: (BLOCK_SIZE_K, BLOCK_SIZE_N)
                b_ptrs = b_ptr + (
                    offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
                )
                b = tl.load(b_ptrs, mask=(offs_k[:, None] < K) & msk_n, other=0)
                # Load B scale as uint8: (BLOCK_SIZE_N, SCALE_BLOCK_K)
                # B scale is stored as (K//32, N) — load transposed to (N, K//32)
                b_scale_ptrs = b_scale_ptr + (
                    offs_bn[:, None] * scale_k_size + offs_scale_k[None, :]
                )
                b_scale = tl.load(
                    b_scale_ptrs,
                    mask=(offs_bn[:, None] < N)
                    & (offs_scale_k[None, :] < scale_k_size),
                    other=0,
                )
                accumulator = tl.dot_scaled(
                    a, a_scale, format, b, b_scale, format, accumulator
                )
            tl.extra.cann.extension.compile_hint(accumulator, "matmul_at_least_once")
            c = accumulator
            # -----------------------------------------------------------
            # Write back the block of the output matrix C with masks.
            offs_cm = (
                block_id_m // pvalue * M
                + global_id_m * BLOCK_SIZE_M * pvalue
                + (block_id_m % pvalue) * BLOCK_SIZE_M
                + tl.arange(0, BLOCK_SIZE_M)
            )
            offs_cn = block_id_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
            c_mask = (offs_cm[:, None] < M * (block_id_m // pvalue + 1)) & (
                offs_cn[None, :] < N
            )
            tl.store(c_ptrs, c, mask=c_mask)


def mx_fp8_allgather_gemm(
    a_fp32,
    b_fp32,
    a_scale,
    b_scale,
    C,
    peer_mem,
    scale_mem,
    rank,
    rank_size,
    buffer_num,
    pvalue,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    BLOCK_SIZE_K,
    COMM_BLOCK_SIZE_M,
    COMM_BLOCK_SIZE_K,
    data_format,
):
    """consume gemm"""
    M, K = a_fp32.shape
    _, N = b_fp32.shape
    ncore = NPUUtils().get_aicore_num()
    kernel_mx_fp8_allgather_gemm[ncore, 1, 1](
        a_fp32.view(torch.uint8),
        b_fp32.view(torch.uint8),
        a_scale.view(torch.uint8),
        b_scale.view(torch.uint8),
        C,
        peer_mem,
        scale_mem,
        rank,
        rank_size,
        buffer_num,
        M,
        N,
        K,
        a_fp32.stride(0),
        a_fp32.stride(1),
        b_fp32.stride(0),
        b_fp32.stride(1),
        C.stride(0),
        C.stride(1),
        pvalue,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        COMM_BLOCK_SIZE_M,
        COMM_BLOCK_SIZE_K,
        data_format,
    )


# ────────────────────────────────────────────────────────────
# MX-FP8 Quantize / Dequantize
# ────────────────────────────────────────────────────────────


def _pad_to_block(x: torch.Tensor, block_size: int = MX_BLOCK_SIZE):
    """Pad last dimension to a multiple of block_size. Returns (padded_tensor, original_last_dim)."""
    last_dim = x.shape[-1]
    pad = (block_size - last_dim % block_size) % block_size
    if pad > 0:
        x = torch.nn.functional.pad(x, (0, pad))
    return x, last_dim


def quantize_mx_fp8(
    x: torch.Tensor,
    axis: int,
    data_format: str = "e4m3",
    block_size: int = MX_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize float32 tensor to MX-FP8 (E4M3).

    Args:
        x:      float32 tensor
        axis:   Quantization axis (0: row-wise, 1: column-wise)
    Returns:
        scale:  uint8 tensor. axis=0: [D // block_size, *rest]; axis=1: [..., D // block_size]
        q_val:  float8_e4m3fn tensor (same shape as input, possibly padded)
    """
    fp8_max = FP8_E4M3_MAX
    if data_format == "e5m2":
        fp8_max = FP8_E5M2_MAX
    if axis == 0:
        D = x.shape[0]
        rest = x.shape[1:]
        # Pad along dim 0
        num_blocks = (D + block_size - 1) // block_size
        D_padded = num_blocks * block_size
        if D_padded != D:
            x_padded = torch.nn.functional.pad(
                x, (0, 0) * (len(rest)) + (0, 0), value=0.0
            )
            # pad operates on last dims, so we need a different approach
            pad_shape = (D_padded, *rest)
            x_padded = torch.zeros(pad_shape, dtype=x.dtype, device=x.device)
            x_padded[:D] = x
        else:
            x_padded = x

        # Reshape into blocks: [num_blocks, block_size, *rest]
        x_blocks = x_padded.reshape(num_blocks, block_size, *rest)

        # Per-block max absolute value along dim 1 (block_size)
        amax = x_blocks.abs().amax(dim=1, keepdim=True)  # [num_blocks, 1, *rest]

        # Shared exponent
        eps = torch.finfo(torch.float32).tiny
        log2_ratio = torch.log2(amax.clamp(min=eps) / fp8_max)
        shared_exp = torch.ceil(log2_ratio).to(torch.int32) + SHARED_EXP_BIAS
        shared_exp = shared_exp.clamp(0, 255).to(torch.uint8)

        # Reconstruct scale
        scale_val = 2.0 ** (
            shared_exp.float() - SHARED_EXP_BIAS
        )  # [num_blocks, 1, *rest]

        # Quantize
        q = (x_blocks / scale_val).clamp(-fp8_max, fp8_max)
        if data_format == "e5m2":
            q_val = q.to(torch.float8_e5m2)
        else:
            q_val = q.to(torch.float8_e4m3fn)

        # Squeeze block dim: [num_blocks, *rest]
        scale = shared_exp.squeeze(1)

        # Reshape q_val back to [D_padded, *rest], then trim padding
        q_val = q_val.reshape(D_padded, *rest)
        if D_padded != D:
            q_val = q_val[:D]

        return scale, q_val

    else:
        # axis == 1 (original column-wise)
        x_padded, orig_last = _pad_to_block(x, block_size)

        # Reshape into blocks: [..., num_blocks, block_size]
        num_blocks = x_padded.shape[-1] // block_size
        x_blocks = x_padded.reshape(*x_padded.shape[:-1], num_blocks, block_size)

        # Per-block max absolute value
        amax = x_blocks.abs().amax(dim=-1, keepdim=True)  # [..., num_blocks, 1]

        # Shared exponent
        eps = torch.finfo(torch.float32).tiny
        log2_ratio = torch.log2(amax.clamp(min=eps) / fp8_max)
        shared_exp = torch.ceil(log2_ratio).to(torch.int32) + SHARED_EXP_BIAS
        shared_exp = shared_exp.clamp(0, 255).to(torch.uint8)

        # Reconstruct scale from shared_exp
        scale_val = 2.0 ** (
            shared_exp.float() - SHARED_EXP_BIAS
        )  # [..., num_blocks, 1]

        # Quantize: divide by scale, round, clamp to FP8 range, cast to fp8
        q = (x_blocks / scale_val).clamp(-fp8_max, fp8_max)
        if data_format == "e5m2":
            q_val = q.to(torch.float8_e5m2)
        else:
            q_val = q.to(torch.float8_e4m3fn)

        # Squeeze block dim from scale
        scale = shared_exp.squeeze(-1)  # [..., num_blocks]

        # Reshape q_val back to [..., D_padded], then trim padding
        q_val = q_val.reshape(x_padded.shape)
        if orig_last != x_padded.shape[-1]:
            q_val = q_val[..., :orig_last]

        return scale, q_val


def dequantize_mx_fp8(
    scale: torch.Tensor,
    q_val: torch.Tensor,
    axis: int,
    block_size: int = MX_BLOCK_SIZE,
) -> torch.Tensor:
    """Dequantize MX-FP8 (E4M3) back to float32.

    Args:
        scale:  uint8 [num_blocks, ...] (axis=0) or [..., num_blocks] (axis=1)
        q_val:  float8_e4m3fn [D, ...] (axis=0) or [..., D] (axis=1)
        axis:   Quantization axis (0: row-wise, 1: column-wise)
    Returns:
        x:      float32 with same shape as q_val
    """
    x = q_val.to(torch.float32)

    if axis == 0:
        D = x.shape[0]
        rest = x.shape[1:]
        # scale block count is authoritative (quantizer pads D, then trims q_val)
        num_blocks = scale.shape[0]
        D_padded = num_blocks * block_size
        if D_padded != D:
            pad = torch.zeros(D_padded - D, *rest, dtype=x.dtype, device=x.device)
            x = torch.cat([x, pad], dim=0)
        # [D_padded, *rest] -> [num_blocks, block_size, *rest]
        x = x.reshape(num_blocks, block_size, *rest)
        # scale: [num_blocks, *rest] -> [num_blocks, 1, *rest]
        scale_expanded = scale.float().unsqueeze(1)
        effective_scale = 2.0 ** (scale_expanded - SHARED_EXP_BIAS)
        x = x * effective_scale
        # [num_blocks, block_size, *rest] -> [D_padded, *rest]
        x = x.reshape(D_padded, *rest)
        if D_padded != D:
            x = x[:D]
    else:
        # axis == 1 (original column-wise)
        D = x.shape[-1]
        # scale block count is authoritative (quantizer pads K, then trims q_val)
        num_blocks = scale.shape[-1]
        D_padded = num_blocks * block_size
        if D_padded != D:
            pad = torch.zeros(
                *x.shape[:-1], D_padded - D, dtype=x.dtype, device=x.device
            )
            x = torch.cat([x, pad], dim=-1)
        # [..., D_padded] -> [..., num_blocks, block_size]
        x = x.reshape(*x.shape[:-1], num_blocks, block_size)
        scale_expanded = scale.float().unsqueeze(-1)
        effective_scale = 2.0 ** (scale_expanded - SHARED_EXP_BIAS)
        x = x * effective_scale
        # [..., num_blocks, block_size] -> [..., D_padded]
        x = x.reshape(*x.shape[:-2], D_padded)
        if D_padded != D:
            x = x[..., :D]

    return x


def gen_quantize_data(row, col, axis, data_format, seed_offset):
    torch.manual_seed(42 + seed_offset)
    matrix = torch.randn(row, col, dtype=torch.float32).npu()
    matrix_scale, quantize_max = quantize_mx_fp8(matrix, axis, data_format)
    return quantize_max.contiguous().npu(), matrix_scale.contiguous().npu()


def _e8m0_tensor_to_raw_uint8(scale_matrix):
    scale_matrix = scale_matrix.contiguous().cpu()
    raw = torch.tensor(scale_matrix.flatten().untyped_storage(), dtype=torch.uint8)
    return raw.reshape(scale_matrix.shape).contiguous().npu()


def dequantize_data(quantized_matrix, scale_matrix, axis):
    scale_matrix = _e8m0_tensor_to_raw_uint8(scale_matrix)
    dequantized_matrix = dequantize_mx_fp8(scale_matrix, quantized_matrix, axis)
    return dequantized_matrix


def torch_mx_fp8_allgather_matmul(A_local, B, A_scale, B_scale, world_size):
    """
    torch mx_fp8_allgather gemm using torch.distributed.all_gather
    - A_local: local A tensor on this rank
    - B: B tensor (same across all ranks)
    - world_size: number of ranks
    Returns: C_golden computed from all-gathered A tensors
    """
    # Create a list to hold gathered A tensors from all ranks
    A_list = [torch.empty_like(A_local) for _ in range(world_size)]
    A_scale_list = [torch.empty_like(A_scale) for _ in range(world_size)]
    # Gather all A tensors from all ranks
    dist.all_gather(A_list, A_local)
    dist.all_gather(A_scale_list, A_scale)
    b_fp32 = dequantize_data(B, B_scale, 1).T.contiguous()
    matrix_a_list = []
    for i in range(world_size):
        a_fp32 = dequantize_data(A_list[i], A_scale_list[i], 1)
        matrix_a_list.append(a_fp32)
    # Concatenate all A tensors along the first dimension
    A_golden = torch.cat(matrix_a_list, dim=0)

    # Compute golden reference: C = A_golden @ B
    C_golden = torch.matmul(A_golden, b_fp32)
    return C_golden.to(torch.float32)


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
    data_format,
):
    buffer_num = 2
    block_size = 32
    BLOCK_SIZE_M = 128
    BLOCK_SIZE_N = 128
    BLOCK_SIZE_K = 64
    COMM_BLOCK_SIZE_M = 64
    COMM_BLOCK_SIZE_K = BLOCK_SIZE_K
    pvalue = 4
    if pe == 0:
        print(
            "CONFIG "
            f"BLOCK_SIZE_M={BLOCK_SIZE_M} BLOCK_SIZE_N={BLOCK_SIZE_N} BLOCK_SIZE_K={BLOCK_SIZE_K} "
            f"COMM_BLOCK_SIZE_M={COMM_BLOCK_SIZE_M} COMM_BLOCK_SIZE_K={COMM_BLOCK_SIZE_K} "
            f"pvalue={pvalue} "
            f"cases= M={M}, K={K}, N={N}",
            flush=True,
        )
    # Calculate peer_mem size based on world_size
    peer_mem_size = (
        BLOCK_SIZE_M * pvalue * world_size * buffer_num * max(K, BLOCK_SIZE_K)
    )
    k_size = (max(K, BLOCK_SIZE_K) + block_size - 1) // block_size
    scale_mem_size = BLOCK_SIZE_M * pvalue * world_size * buffer_num * k_size
    peer_mem = ash.aclshmem_create_tensor(
        [peer_mem_size],
        dtype=torch.uint8,
        device_id=pe,
    )
    scale_mem = ash.aclshmem_create_tensor(
        [scale_mem_size],
        dtype=torch.uint8,
        device_id=pe,
    )
    # Each rank creates its own local A and B tensors
    a_local, a_scale = gen_quantize_data(M, K, 1, data_format, pe)
    b_local, b_scale = gen_quantize_data(N, K, 1, data_format, 0)
    C = torch.zeros([M * world_size, N], dtype=torch.float32).npu()
    C_golden = torch_mx_fp8_allgather_matmul(
        a_local, b_local, a_scale, b_scale, world_size
    )
    kernel_b = b_local.T.contiguous().npu()
    mx_fp8_allgather_gemm(
        a_local,
        kernel_b,
        a_scale,
        b_scale,
        C,
        peer_mem,
        scale_mem,
        pe,
        world_size,
        buffer_num,
        pvalue,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        COMM_BLOCK_SIZE_M,
        COMM_BLOCK_SIZE_K,
        data_format,
    )
    torch.npu.synchronize()

    passed = torch.tensor([1], dtype=torch.int32).npu()
    error_msg = ""
    try:
        torch.testing.assert_close(C_golden, C, rtol=1e-3, atol=1e-3)
    except AssertionError as e:
        passed[0] = 0
        error_msg = str(e)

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
            error_msg or "mx_fp8_allgather_gemm correctness check failed"
        )
    ash.aclshmem_free_tensor(peer_mem)
    ash.aclshmem_free_tensor(scale_mem)
    dist.barrier()

if __name__ == "__main__":
    local_pe = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_pe)
    dist.init_process_group(backend="hccl", rank=local_pe)
    data_format = os.environ.get("MX_FP8_DATA_FORMAT", "e4m3")
    world_size = dist.get_world_size()
    buffer_num = 2
    # Read test cases from CSV
    shmem_init(local_pe, world_size)
    ncore = NPUUtils().get_aicore_num()
    M, N, K = [4096, 4096, 4096]
    run_test_case(M, N, K, local_pe, world_size, data_format)

    _ = ash.aclshmem_finalize()
    if local_pe == 0:
        print(f"[INFO] Test passed successfully for {world_size} ranks!")
