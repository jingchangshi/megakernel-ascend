#!/usr/bin/env python3
"""
QKV-Fuse All2All Kernel - v8
Ascend 910B / Triton Distributed / bfloat16

Unique S-block slots remove circular-buffer backpressure and reset notifications.
Parent: v7 adaptive S-wave.
"""

import os
import torch
import torch_npu
import shmem as ash
import torch.distributed as dist
import triton
import triton.language as tl
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device
from triton.backends.ascend.driver import NPUUtils

# ---------------------------------------------------------------------------
# Global constants
# ---------------------------------------------------------------------------
g_ash_size = 1024 * 1024 * 1024  # 1 GB symmetric heap
G_IP_PORT = os.environ.get("G_IP_PORT", "tcp://127.0.0.1:8666")


# ===========================================================================
# Golden (immutable — provided by prompt)
# ===========================================================================
def qkv_fuse_a2a_golden(q, k, v, dsp_size, group=None):
    """Fused QKV All2All. q,k,v: (S, n_head, head_dim) — each rank holds partial seq, full heads.
    Returns (q, k, v), each (S * dsp_size, n_head // dsp_size, head_dim)."""
    q_transposed = torch.cat(torch.chunk(q, dsp_size, dim=1), dim=0)
    k_transposed = torch.cat(torch.chunk(k, dsp_size, dim=1), dim=0)
    v_transposed = torch.cat(torch.chunk(v, dsp_size, dim=1), dim=0)
    q_h, k_h, v_h = q_transposed.shape[1], k_transposed.shape[1], v_transposed.shape[1]
    qkv = torch.cat([q_transposed, k_transposed, v_transposed], dim=1).contiguous()
    recv = torch.empty_like(qkv)
    dist.all_to_all_single(recv, qkv, group=group)
    q, k, v = recv.split([q_h, k_h, v_h], dim=1)
    return q, k, v


# ===========================================================================
# Kernel v3: 3-way Branch Layout (best for n_hpc <= 2)
# ===========================================================================
@triton.jit
def kernel_qkv_fuse_a2a_v3(
    Q_ptr, K_ptr, V_ptr,
    Q_out_ptr, K_out_ptr, V_out_ptr,
    peer_mem_ptr, signal_mem_ptr,
    rank, rank_size, buffer_num,
    S_out, S_total, n_head, head_dim, num_chunks, n_head_per_chunk, H_fused,
    stride_a_s, stride_a_h, stride_a_d,
    stride_co_s, stride_co_h, stride_co_d,
    COMM_BLOCK_S: tl.constexpr,
    COMM_BLOCK_D: tl.constexpr,
    S_WAVE: tl.constexpr,
):
    """v3: 3-way Q/K/V branch — efficient when task count is low (n_hpc <= 2)."""
    pid = tl.program_id(axis=0)
    ncore = tl.num_programs(axis=0)
    role = pid % 2
    logical_core_id = pid // 2
    n_role_cores = ncore // 2

    block_size = S_out // rank_size
    num_blocks_s = tl.cdiv(block_size, COMM_BLOCK_S)

    stride_ps = H_fused * rank_size * head_dim
    stride_ph = head_dim
    stride_pd = 1

    for wave_start in range(0, num_blocks_s, S_WAVE):
        # Flatten S lanes into the task space so low-rank cases fill all role cores.
        if role == 0:
            total_prod_tasks = H_fused * rank_size  # num_blocks_d == 1 always
            total_wave_tasks = total_prod_tasks * S_WAVE
            for flat_idx in range(logical_core_id, total_wave_tasks, n_role_cores):
                lane = flat_idx % S_WAVE
                task_idx = flat_idx // S_WAVE
                global_id_s = wave_start + lane
                target_rank = task_idx % rank_size
                h_fused = task_idx // rank_size

                if global_id_s < num_blocks_s:
                    buffer_id = global_id_s % buffer_num
                    peer_buf_offs = buffer_id * (COMM_BLOCK_S * stride_ps)
                    local_row = global_id_s * COMM_BLOCK_S + tl.arange(0, COMM_BLOCK_S)
                    tile_row = tl.arange(0, COMM_BLOCK_S)
                    send_mask = local_row < block_size
                    offs_d = tl.arange(0, COMM_BLOCK_D)
                    d_mask = offs_d < head_dim

                    # With divisible heads, the chunk-cat destination rank is the input head chunk.
                    input_head_base = target_rank * n_head_per_chunk
                    base_off = (local_row[:, None] * stride_a_s
                                + offs_d[None, :] * stride_a_d)

                    if h_fused < n_head_per_chunk:
                        input_head = input_head_base + h_fused
                        a_data = tl.load(
                            Q_ptr + base_off + input_head * stride_a_h,
                            mask=send_mask[:, None] & d_mask[None, :], other=0.0)
                    elif h_fused < 2 * n_head_per_chunk:
                        local_h = h_fused - n_head_per_chunk
                        input_head = input_head_base + local_h
                        a_data = tl.load(
                            K_ptr + base_off + input_head * stride_a_h,
                            mask=send_mask[:, None] & d_mask[None, :], other=0.0)
                    else:
                        local_h = h_fused - 2 * n_head_per_chunk
                        input_head = input_head_base + local_h
                        a_data = tl.load(
                            V_ptr + base_off + input_head * stride_a_h,
                            mask=send_mask[:, None] & d_mask[None, :], other=0.0)

                    peer_offs = (peer_buf_offs
                                 + tile_row[:, None] * stride_ps
                                 + (rank * H_fused + h_fused) * stride_ph
                                 + offs_d[None, :] * stride_pd)
                    signal_offs = (buffer_id * (rank_size * H_fused * 8)
                                   + rank * (H_fused * 8) + h_fused * 8)
                    remote_peer_ptr = dl.symm_at(peer_mem_ptr, target_rank)
                    tl.store(remote_peer_ptr + peer_offs, a_data,
                             mask=send_mask[:, None] & d_mask[None, :])

            libshmem_device.fence()

            for flat_idx in range(logical_core_id, total_wave_tasks, n_role_cores):
                lane = flat_idx % S_WAVE
                task_idx = flat_idx // S_WAVE
                global_id_s = wave_start + lane
                target_rank = task_idx % rank_size
                h_fused_n = task_idx // rank_size
                if global_id_s < num_blocks_s:
                    buffer_id = global_id_s % buffer_num
                    signal_offs = (buffer_id * (rank_size * H_fused * 8)
                                   + rank * (H_fused * 8) + h_fused_n * 8)
                    dl.notify(signal_mem_ptr + signal_offs, target_rank, 1)

        if role == 1:
            total_cons_tasks = H_fused * rank_size  # num_blocks_d == 1 always
            total_wave_tasks = total_cons_tasks * S_WAVE
            for flat_idx in range(logical_core_id, total_wave_tasks, n_role_cores):
                lane = flat_idx % S_WAVE
                task_idx = flat_idx // S_WAVE
                global_id_s = wave_start + lane
                src_r = task_idx % rank_size
                h_fused = task_idx // rank_size

                if global_id_s < num_blocks_s:
                    buffer_id = global_id_s % buffer_num
                    peer_buf_offs = buffer_id * (COMM_BLOCK_S * stride_ps)
                    local_row = global_id_s * COMM_BLOCK_S + tl.arange(0, COMM_BLOCK_S)
                    tile_row = tl.arange(0, COMM_BLOCK_S)
                    out_mask = local_row < block_size
                    offs_d = tl.arange(0, COMM_BLOCK_D)
                    d_mask = offs_d < head_dim
                    out_row = src_r * block_size + local_row

                    peer_offs = (peer_buf_offs
                                 + tile_row[:, None] * stride_ps
                                 + (src_r * H_fused + h_fused) * stride_ph
                                 + offs_d[None, :] * stride_pd)
                    signal_offs = (buffer_id * (rank_size * H_fused * 8)
                                   + src_r * (H_fused * 8) + h_fused * 8)
                    token = dl.wait(signal_mem_ptr + signal_offs, 1, "gpu", "acquire", waitValue=1)
                    local_peer_ptr = dl.consume_token(peer_mem_ptr, token)
                    peer_data = tl.load(
                        local_peer_ptr + peer_offs,
                        mask=out_mask[:, None] & d_mask[None, :], other=0.0)
                    out_base_off = (out_row[:, None] * stride_co_s
                                    + offs_d[None, :] * stride_co_d)

                    if h_fused < n_head_per_chunk:
                        tl.store(Q_out_ptr + out_base_off + h_fused * stride_co_h,
                                 peer_data, mask=out_mask[:, None] & d_mask[None, :])
                    elif h_fused < 2 * n_head_per_chunk:
                        out_h = h_fused - n_head_per_chunk
                        tl.store(K_out_ptr + out_base_off + out_h * stride_co_h,
                                 peer_data, mask=out_mask[:, None] & d_mask[None, :])
                    else:
                        out_h = h_fused - 2 * n_head_per_chunk
                        tl.store(V_out_ptr + out_base_off + out_h * stride_co_h,
                                 peer_data, mask=out_mask[:, None] & d_mask[None, :])



# ===========================================================================
# Kernel v4: Interleaved QKV Layout (best for n_hpc >= 3)
# ===========================================================================
@triton.jit
def kernel_qkv_fuse_a2a_interleaved(
    Q_ptr, K_ptr, V_ptr,
    Q_out_ptr, K_out_ptr, V_out_ptr,
    peer_mem_ptr, signal_mem_ptr,
    rank, rank_size, buffer_num,
    S_out, S_total, n_head, head_dim, num_chunks, n_head_per_chunk, H_fused,
    stride_a_s, stride_a_h, stride_a_d,
    stride_co_s, stride_co_h, stride_co_d,
    COMM_BLOCK_S: tl.constexpr,
    COMM_BLOCK_D: tl.constexpr,
    S_WAVE: tl.constexpr,
):
    """Interleaved: Q/K/V adjacent in D dim — eliminates 3-way branch, 3x fewer tasks."""
    pid = tl.program_id(axis=0)
    ncore = tl.num_programs(axis=0)
    role = pid % 2
    logical_core_id = pid // 2
    n_role_cores = ncore // 2

    D_fused = 3 * head_dim

    block_size = S_out // rank_size
    num_blocks_s = tl.cdiv(block_size, COMM_BLOCK_S)

    stride_ps = H_fused * rank_size * D_fused
    stride_ph = D_fused
    stride_pd = 1

    for wave_start in range(0, num_blocks_s, S_WAVE):
        if role == 0:
            total_prod_tasks = H_fused * rank_size  # num_blocks_d == 1 always
            total_wave_tasks = total_prod_tasks * S_WAVE
            for flat_idx in range(logical_core_id, total_wave_tasks, n_role_cores):
                lane = flat_idx % S_WAVE
                task_idx = flat_idx // S_WAVE
                global_id_s = wave_start + lane
                target_rank = task_idx % rank_size
                head_idx = task_idx // rank_size

                if global_id_s < num_blocks_s:
                    buffer_id = global_id_s % buffer_num
                    peer_buf_offs = buffer_id * (COMM_BLOCK_S * stride_ps)
                    local_row = global_id_s * COMM_BLOCK_S + tl.arange(0, COMM_BLOCK_S)
                    tile_row = tl.arange(0, COMM_BLOCK_S)
                    send_mask = local_row < block_size
                    offs_d = tl.arange(0, COMM_BLOCK_D)
                    d_mask = offs_d < head_dim
                    input_head = target_rank * n_head_per_chunk + head_idx
                    load_off = (local_row[:, None] * stride_a_s
                                + input_head * stride_a_h
                                + offs_d[None, :] * stride_a_d)
                    io_mask = send_mask[:, None] & d_mask[None, :]
                    peer_base = (peer_buf_offs
                                 + tile_row[:, None] * stride_ps
                                 + (rank * H_fused + head_idx) * stride_ph
                                 + offs_d[None, :] * stride_pd)
                    signal_offs = (buffer_id * (rank_size * H_fused * 8)
                                   + rank * (H_fused * 8) + head_idx * 8)
                    remote_peer_ptr = dl.symm_at(peer_mem_ptr, target_rank)
                    # Keep only one Q/K/V tile live at a time to reduce UB pressure.
                    q_data = tl.load(Q_ptr + load_off, mask=io_mask, other=0.0)
                    tl.store(remote_peer_ptr + peer_base, q_data, mask=io_mask)
                    k_data = tl.load(K_ptr + load_off, mask=io_mask, other=0.0)
                    tl.store(remote_peer_ptr + peer_base + head_dim, k_data, mask=io_mask)
                    v_data = tl.load(V_ptr + load_off, mask=io_mask, other=0.0)
                    tl.store(remote_peer_ptr + peer_base + 2 * head_dim, v_data, mask=io_mask)

            libshmem_device.fence()

            for flat_idx in range(logical_core_id, total_wave_tasks, n_role_cores):
                lane = flat_idx % S_WAVE
                task_idx = flat_idx // S_WAVE
                global_id_s = wave_start + lane
                target_rank = task_idx % rank_size
                head_idx_n = task_idx // rank_size
                if global_id_s < num_blocks_s:
                    buffer_id = global_id_s % buffer_num
                    signal_offs = (buffer_id * (rank_size * H_fused * 8)
                                   + rank * (H_fused * 8) + head_idx_n * 8)
                    dl.notify(signal_mem_ptr + signal_offs, target_rank, 1)

        if role == 1:
            total_cons_tasks = H_fused * rank_size  # num_blocks_d == 1 always
            total_wave_tasks = total_cons_tasks * S_WAVE
            for flat_idx in range(logical_core_id, total_wave_tasks, n_role_cores):
                lane = flat_idx % S_WAVE
                task_idx = flat_idx // S_WAVE
                global_id_s = wave_start + lane
                src_r = task_idx % rank_size
                head_idx = task_idx // rank_size

                if global_id_s < num_blocks_s:
                    buffer_id = global_id_s % buffer_num
                    peer_buf_offs = buffer_id * (COMM_BLOCK_S * stride_ps)
                    local_row = global_id_s * COMM_BLOCK_S + tl.arange(0, COMM_BLOCK_S)
                    tile_row = tl.arange(0, COMM_BLOCK_S)
                    out_mask = local_row < block_size
                    offs_d = tl.arange(0, COMM_BLOCK_D)
                    d_mask = offs_d < head_dim
                    out_row = src_r * block_size + local_row
                    peer_base = (peer_buf_offs
                                 + tile_row[:, None] * stride_ps
                                 + (src_r * H_fused + head_idx) * stride_ph
                                 + offs_d[None, :] * stride_pd)
                    signal_offs = (buffer_id * (rank_size * H_fused * 8)
                                   + src_r * (H_fused * 8) + head_idx * 8)
                    token = dl.wait(signal_mem_ptr + signal_offs, 1, "gpu", "acquire", waitValue=1)
                    local_peer_ptr = dl.consume_token(peer_mem_ptr, token)
                    io_mask = out_mask[:, None] & d_mask[None, :]
                    out_base_off = (out_row[:, None] * stride_co_s
                                    + head_idx * stride_co_h
                                    + offs_d[None, :] * stride_co_d)

                    q_data = tl.load(local_peer_ptr + peer_base, mask=io_mask, other=0.0)
                    tl.store(Q_out_ptr + out_base_off, q_data, mask=io_mask)
                    k_data = tl.load(local_peer_ptr + peer_base + head_dim, mask=io_mask, other=0.0)
                    tl.store(K_out_ptr + out_base_off, k_data, mask=io_mask)
                    v_data = tl.load(local_peer_ptr + peer_base + 2 * head_dim, mask=io_mask, other=0.0)
                    tl.store(V_out_ptr + out_base_off, v_data, mask=io_mask)



# ===========================================================================
# Adaptive Launcher (Direction 4 + Phase 3 shape-group tile dispatch)
# ===========================================================================
def qkv_fuse_a2a(Q, K, V, Q_out, K_out, V_out,
                 peer_mem, signal_mem, rank, rank_size, buffer_num,
                 COMM_BLOCK_S=None, COMM_BLOCK_D=128):
    """Adaptive launcher: picks kernel variant + COMM_BLOCK_S based on shape.

    Kernel dispatch (from Phase 2 boundary benchmark on 8-rank 910B):
      n_head_per_chunk <= 2  → v3 (3-way branch, fewer redundant loads)
      n_head_per_chunk >= 3  → interleaved (3x fewer tasks, no branch overhead)

    Both paths use the compile-stable COMM_BLOCK_S=112 tile. Each S block owns a
    unique symmetric-memory slot, so no circular-buffer reset is required.
    """
    S_total, n_head, head_dim = Q.shape

    n_head_per_chunk = (n_head + rank_size - 1) // rank_size
    num_chunks = 1  # n_head always divisible by rank_size under new spec
    S_out = S_total * rank_size   # each rank's S tokens → output has S * rank_size

    vec_num = NPUUtils().get_aivector_core_num()
    if n_head_per_chunk >= 3:
        # Interleaved QKV layout — best for medium/large head counts
        H_fused = n_head_per_chunk  # logical heads, Q/K/V interleaved in D
        kernel = kernel_qkv_fuse_a2a_interleaved
        if COMM_BLOCK_S is None:
            COMM_BLOCK_S = 112
        tasks_per_s_block = n_head_per_chunk * rank_size
    else:
        # v3 3-way branch layout — best for small head counts
        H_fused = 3 * n_head_per_chunk  # Q + K + V head regions
        kernel = kernel_qkv_fuse_a2a_v3
        if COMM_BLOCK_S is None:
            COMM_BLOCK_S = 112
        tasks_per_s_block = 3 * n_head_per_chunk * rank_size

    # Power-of-two waves compile reliably; a wave of 3 causes CANN JIT blow-up.
    if tasks_per_s_block <= 6:
        S_WAVE = 4
    elif tasks_per_s_block < 24:
        S_WAVE = 2
    else:
        S_WAVE = 1

    kernel[vec_num, 1, 1](
        Q, K, V,
        Q_out, K_out, V_out,
        peer_mem, signal_mem,
        rank, rank_size, buffer_num,
        S_out, S_total, n_head, head_dim, num_chunks, n_head_per_chunk, H_fused,
        Q.stride(0), Q.stride(1), Q.stride(2),
        Q_out.stride(0), Q_out.stride(1), Q_out.stride(2),
        COMM_BLOCK_S=COMM_BLOCK_S,
        COMM_BLOCK_D=COMM_BLOCK_D,
        S_WAVE=S_WAVE,
    )


# ===========================================================================
# Tile Size Helper (Phase 3 shape-group dispatch)
# ===========================================================================
def _get_tile_config(S_total, n_head, rank_size):
    """Return (COMM_BLOCK_S, is_interleaved) for a given shape.

    Keep the stable v6 tile while adapting S-wave depth to task count.
    """
    n_head_per_chunk = (n_head + rank_size - 1) // rank_size
    is_interleaved = n_head_per_chunk >= 3
    return 112, is_interleaved


# ===========================================================================
# Test Harness
# ===========================================================================
S_RANGES = (list(range(2040, 2049)) + list(range(4088, 4097)) + list(range(8184, 8193)))
N_HEAD_LIST = [8, 16, 24, 32, 40, 48, 56]
HEAD_DIM = 128
DSP_SIZE = 8


def run_test_distributed():
    """Run the 189-case sweep, comparing golden vs adaptive candidate."""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.npu.current_device()

    # ACL symmetric memory init
    ret = ash.set_conf_store_tls(False, "")
    if ret != 0:
        raise ValueError("[ERROR] set_conf_store_tls failed")
    attributes = ash.InitAttr()
    attributes.my_rank = rank
    attributes.n_ranks = world_size
    attributes.local_mem_size = g_ash_size
    attributes.ip_port = G_IP_PORT
    attributes.option_attr.data_op_engine_type = ash.OpEngineType.MTE
    ret = ash.aclshmem_init(attributes)
    if ret != 0:
        raise ValueError("[ERROR] aclshmem_init failed")

    total_cases = len(S_RANGES) * len(N_HEAD_LIST)
    passed = 0
    failed = 0

    COMM_BLOCK_D = 128
    dtype = torch.bfloat16

    if rank == 0:
        print(f"=== QKV-Fuse All2All v8 Unique S-Block Slots ===")
        print(f"Total cases: {total_cases}")
        print(f"COMM_BLOCK_D={COMM_BLOCK_D}, unique S-block slots")
        print(f"Dispatch: n_hpc>=3→interleaved(S=112), otherwise v3(S=112)")
        print(f"dtype={dtype}, world_size={world_size}")

    try:
        for S_val in S_RANGES:
            for n_head in N_HEAD_LIST:
                # Phase 3: per-shape tile dispatch
                # S_val = per-rank sequence length; n_head always divisible by world_size
                COMM_BLOCK_S, use_interleaved = _get_tile_config(S_val, n_head, world_size)
                buffer_num = (S_val + COMM_BLOCK_S - 1) // COMM_BLOCK_S

                # Compute chunk parameters
                n_head_per_chunk = (n_head + world_size - 1) // world_size
                num_chunks = 1  # n_head always divisible by world_size under new spec
                if use_interleaved:
                    D_fused = 3 * HEAD_DIM
                    peermem_heads = n_head_per_chunk * world_size
                    peer_mem_size = COMM_BLOCK_S * peermem_heads * D_fused * buffer_num
                    signal_mem_size = buffer_num * world_size * n_head_per_chunk * 8  # num_blocks_d==1
                else:
                    H_fused_v3 = 3 * n_head_per_chunk
                    peermem_heads = H_fused_v3 * world_size
                    peer_mem_size = COMM_BLOCK_S * peermem_heads * HEAD_DIM * buffer_num
                    signal_mem_size = buffer_num * world_size * H_fused_v3 * 8  # num_blocks_d==1

                case_label = f"S={S_val}, n_head={n_head}"
                variant = f"{'interleaved' if use_interleaved else 'v3'}(BS={COMM_BLOCK_S})"
                peer_mem = None
                signal_mem = None

                try:
                    # Seed for reproducibility
                    torch.manual_seed(42 + rank)

                    # Create input tensors [S_val, n_head, HEAD_DIM] — partial seq, full heads
                    Q_local = torch.randn(S_val, n_head, HEAD_DIM, dtype=dtype, device=device)
                    K_local = torch.randn(S_val, n_head, HEAD_DIM, dtype=dtype, device=device)
                    V_local = torch.randn(S_val, n_head, HEAD_DIM, dtype=dtype, device=device)

                    # Compute golden (on all ranks via HCCL)
                    Q_golden, K_golden, V_golden = qkv_fuse_a2a_golden(
                        Q_local, K_local, V_local, world_size)

                    # Allocate output tensors (match golden shape)
                    Q_out = torch.empty_like(Q_golden)
                    K_out = torch.empty_like(K_golden)
                    V_out = torch.empty_like(V_golden)

                    # Allocate symmetric memory
                    peer_mem = ash.aclshmem_create_tensor(
                        [peer_mem_size], dtype=dtype, device_id=rank)
                    peer_mem.zero_()

                    signal_mem = ash.aclshmem_create_tensor(
                        [signal_mem_size], dtype=torch.int64, device_id=rank)
                    signal_mem.fill_(0)

                    # Barrier: ensure all ranks have zeroed signal memory
                    dist.barrier()

                    # Launch adaptive kernel
                    qkv_fuse_a2a(
                        Q_local, K_local, V_local,
                        Q_out, K_out, V_out,
                        peer_mem, signal_mem,
                        rank, world_size, buffer_num,
                        COMM_BLOCK_S, COMM_BLOCK_D,
                    )

                    # Barrier: cross-rank consistency
                    dist.barrier()

                    # Verify all three outputs independently
                    torch.testing.assert_close(Q_golden, Q_out, rtol=1e-3, atol=1e-3)
                    torch.testing.assert_close(K_golden, K_out, rtol=1e-3, atol=1e-3)
                    torch.testing.assert_close(V_golden, V_out, rtol=1e-3, atol=1e-3)

                    case_passed = True
                except Exception as e:
                    case_passed = False
                    if rank == 0:
                        print(f"[FAIL] {case_label} [{variant}]: {type(e).__name__}: {e}")
                finally:
                    if peer_mem is not None:
                        ash.aclshmem_free_tensor(peer_mem)
                    if signal_mem is not None:
                        ash.aclshmem_free_tensor(signal_mem)

                # Cross-rank gather of pass/fail
                result_tensor = torch.tensor([1 if case_passed else 0], dtype=torch.int, device=device)
                all_results = [torch.zeros(1, dtype=torch.int, device=device) for _ in range(world_size)]
                dist.all_gather(all_results, result_tensor)
                all_pass = all(r.item() == 1 for r in all_results)

                if all_pass:
                    passed += 1
                    if rank == 0:
                        print(f"[PASS] {case_label} [{variant}]")
                else:
                    failed += 1
                    failed_ranks = [i for i, r in enumerate(all_results) if r.item() == 0]
                    if rank == 0:
                        print(f"[FAIL] {case_label} [{variant}] — failed on ranks {failed_ranks}")
                    raise AssertionError(
                        f"[FAIL] {case_label} — failed on ranks {failed_ranks}"
                    )

        # Summary
        if rank == 0:
            print(f"\n=== Summary ===")
            print(f"Passed: {passed}/{total_cases}")
            print(f"Failed: {failed}/{total_cases}")

    finally:
        ash.aclshmem_finialize()

    if failed > 0:
        raise AssertionError(f"{failed}/{total_cases} cases failed")


# ===========================================================================
# Entry Point
# ===========================================================================
if __name__ == "__main__":
    import sys
    LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
    torch.npu.set_device(LOCAL_RANK)
    dist.init_process_group("hccl")

    if "--bench" in sys.argv:
        # Benchmark mode: full shape grid vs HCCL golden -> benchmark.csv
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        device = torch.npu.current_device()

        ret = ash.set_conf_store_tls(False, "")
        attributes = ash.InitAttr()
        attributes.my_rank = rank
        attributes.n_ranks = world_size
        attributes.local_mem_size = g_ash_size
        attributes.ip_port = G_IP_PORT
        attributes.option_attr.data_op_engine_type = ash.OpEngineType.MTE
        ret = ash.aclshmem_init(attributes)
        if ret != 0:
            raise ValueError("[ERROR] aclshmem_init failed")

        # Full shape grid: 27 S values x 7 n_head multipliers = 189 shapes per dsp_size
        S_RANGES = (list(range(2040, 2049)) + list(range(4088, 4097)) + list(range(8184, 8193)))
        N_HEAD_MULTIPLIERS = [1, 2, 3, 4, 5, 6, 7]
        BENCH_SHAPES = [(s, m * world_size) for s in S_RANGES for m in N_HEAD_MULTIPLIERS]
        COMM_BLOCK_D = 128
        dtype = torch.bfloat16

        import csv
        from datetime import datetime
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark_v8_unique_slots_full_grid.csv")
        csv_header = ["date", "kernel_file", "variant", "S", "n_head", "dsp_size",
                      "kernel_ms", "golden_ms", "speedup", "status"]
        if rank == 0:
            file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
            with open(csv_path, "a") as f:
                csv_writer = csv.writer(f)
                if not file_exists:
                    csv_writer.writerow(csv_header)
            print(f"Benchmarking {len(BENCH_SHAPES)} shapes (dsp_size={world_size}), "
                  f"output -> {csv_path}")

        try:
            for S_val, n_head in BENCH_SHAPES:
                COMM_BLOCK_S, use_interleaved = _get_tile_config(S_val, n_head, world_size)
                buffer_num = (S_val + COMM_BLOCK_S - 1) // COMM_BLOCK_S
                n_head_per_chunk = (n_head + world_size - 1) // world_size
                if use_interleaved:
                    pm_heads = n_head_per_chunk * world_size
                    peer_mem_size = COMM_BLOCK_S * pm_heads * 3 * HEAD_DIM * buffer_num
                    signal_mem_size = buffer_num * world_size * n_head_per_chunk * 8
                else:
                    Hf = 3 * n_head_per_chunk
                    pm_heads = Hf * world_size
                    peer_mem_size = COMM_BLOCK_S * pm_heads * HEAD_DIM * buffer_num
                    signal_mem_size = buffer_num * world_size * Hf * 8

                variant = "interleaved" if use_interleaved else "v3"
                kavg, gavg, speedup = 0, 0, 0
                shape_status = "PASS"

                try:
                    torch.manual_seed(42 + rank)
                    Q = torch.randn(S_val, n_head, HEAD_DIM, dtype=dtype, device=device)
                    K = torch.randn(S_val, n_head, HEAD_DIM, dtype=dtype, device=device)
                    V = torch.randn(S_val, n_head, HEAD_DIM, dtype=dtype, device=device)
                    Qg, Kg, Vg = qkv_fuse_a2a_golden(Q, K, V, world_size)
                    Qo, Ko, Vo = torch.empty_like(Qg), torch.empty_like(Kg), torch.empty_like(Vg)

                    pm = ash.aclshmem_create_tensor([peer_mem_size], dtype=dtype, device_id=rank)
                    pm.zero_()
                    sm = ash.aclshmem_create_tensor([signal_mem_size], dtype=torch.int64, device_id=rank)
                    sm.fill_(0)
                    dist.barrier()

                    # Warmup (kernel)
                    for _ in range(5):
                        sm.fill_(0); dist.barrier()
                        qkv_fuse_a2a(Q, K, V, Qo, Ko, Vo, pm, sm, rank, world_size, buffer_num, COMM_BLOCK_S, COMM_BLOCK_D)
                        dist.barrier()

                    # --- Time kernel ---
                    torch.npu.synchronize()
                    se, ee = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                    ktimes = []
                    for _ in range(10):
                        sm.fill_(0); dist.barrier()
                        se.record()
                        qkv_fuse_a2a(Q, K, V, Qo, Ko, Vo, pm, sm, rank, world_size, buffer_num, COMM_BLOCK_S, COMM_BLOCK_D)
                        ee.record()
                        torch.npu.synchronize()
                        ktimes.append(se.elapsed_time(ee))
                        dist.barrier()

                    # --- Time golden (HCCL all_to_all_single) ---
                    Qg2, Kg2, Vg2 = torch.empty_like(Qg), torch.empty_like(Kg), torch.empty_like(Vg)
                    for _ in range(5):
                        dist.barrier()
                        qkv_fuse_a2a_golden(Q, K, V, world_size)
                        dist.barrier()
                    torch.npu.synchronize()
                    gtimes = []
                    for _ in range(10):
                        dist.barrier()
                        se.record()
                        qkv_fuse_a2a_golden(Q, K, V, world_size)
                        ee.record()
                        torch.npu.synchronize()
                        gtimes.append(se.elapsed_time(ee))
                        dist.barrier()

                    ash.aclshmem_free_tensor(pm)
                    ash.aclshmem_free_tensor(sm)

                    kavg = sum(ktimes) / len(ktimes)
                    gavg = sum(gtimes) / len(gtimes)
                    speedup = gavg / kavg if kavg > 0 else 0

                except Exception as e:
                    shape_status = f"FAIL:{str(e).replace(chr(10), ' | ')}"
                    try:
                        ash.aclshmem_free_tensor(pm)
                        ash.aclshmem_free_tensor(sm)
                    except Exception:
                        pass
                    if rank == 0:
                        print(f"BENCH S={S_val} H={n_head} dsp={world_size} [{variant}]: FAILED — {e}")

                if rank == 0:
                    if shape_status == "PASS":
                        print(f"BENCH S={S_val} H={n_head} dsp={world_size} [{variant} BS={COMM_BLOCK_S}]: "
                              f"kernel={kavg:.2f}ms golden={gavg:.2f}ms speedup={speedup:.2f}x")
                    with open(csv_path, "a") as f:
                        writer = csv.writer(f)
                        writer.writerow([datetime.now().strftime("%Y-%m-%d"), "qkv_fuse_a2a_v8", variant,
                                        S_val, n_head, world_size, f"{kavg:.2f}", f"{gavg:.2f}",
                                        f"{speedup:.2f}", shape_status])
        finally:
            ash.aclshmem_finialize()
            if rank == 0:
                print(f"\nDone — results saved to {csv_path}")
    else:
        run_test_distributed()
