# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import csv
import os

import torch
import torch.distributed as dist
from prof import check_all_ranks_close, load_tutorial, prof, prof_report
from triton.backends.ascend.driver import NPUUtils

import shmem as ash

tut = load_tutorial("mx-fp8-allgather-gemm-urma")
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


def _summarize_times(events_ms):
    """Return (mean, min) over a list of per-iteration elapsed-ms values."""
    if not events_ms:
        return 0.0, 0.0
    return sum(events_ms) / len(events_ms), min(events_ms)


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
    BLOCK_SIZE_N = min(128, N)
    BLOCK_SIZE_K = 128
    COMM_BLOCK_SIZE_M = 64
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
    buffer_num,
    pvalue,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    BLOCK_SIZE_K,
    COMM_BLOCK_SIZE_M,
    COMM_BLOCK_SIZE_K,
    data_format,
):
    buffer_num = 2
    block_size = 32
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
    kernel_b = b_local.T.contiguous().npu()

    @prof(label="mx_fp8_allgather_gemm")
    def run_kernel():
        tut.mx_fp8_allgather_gemm(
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

    @prof(label="torch_mx_fp8_allgather_gemm")
    def run_golden():
        return tut.torch_mx_fp8_allgather_matmul(
            a_local, b_local, a_scale, b_scale, world_size
        )

    C_golden = run_golden()
    run_kernel()
    prof_report(run_golden, run_kernel)
    check_all_ranks_close(C, C_golden, rtol=1e-3, atol=1e-3, context="C")
    ash.aclshmem_free_tensor(peer_mem)
    ash.aclshmem_free_tensor(scale_mem)
    return run_golden.prof.mean / run_kernel.prof.mean


if __name__ == "__main__":
    local_pe = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_pe)
    dist.init_process_group(backend="hccl", rank=local_pe)
    world_size = dist.get_world_size()
    warmup = int(os.environ.get("REV_PROFILE_WARMUP", "5"))
    buffer_num = 2
    data_format = os.environ.get("MX_FP8_DATA_FORMAT", "e4m3")
    # Read test cases from CSV
    current_path = os.path.dirname(os.path.abspath(__file__))
    test_cases = []
    test_cases = read_test_cases(f"{current_path}/allgather-gemm-case.csv")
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
        speedup = run_test_case(
            M,
            N,
            K,
            local_pe,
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
        speedups.append(speedup)

    _ = ash.aclshmem_finalize()
    mean_speedup, _ = _summarize_times(speedups)
    # Summary
    if local_pe == 0:
        print(
            f"{CYAN}SUMMARY: mean speedup over {len(speedups)} cases "
            f"= {mean_speedup:.3f}x{RESET}",
            flush=True,
        )
