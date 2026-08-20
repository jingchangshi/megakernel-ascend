# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Ascend 950 UDMA MoE Combine candidate.

The expert-major input is first packed locally into contiguous per-peer
segments.  One physical core then owns each target peer and issues one bulk
``putmem`` directly into the target's final returned symmetric buffer.  The
existing local scatter/sum kernel is retained so the transport migration can be
validated independently from the mathematical Combine contract.
"""

import math
import os
import random
import time

import shmem as ash
import torch
import torch.distributed as dist
import torch_npu
import triton
import triton.language as tl
import triton_dist.language as dl
from triton.backends.ascend.driver import NPUUtils
from triton_dist.language.extra import libshmem_device
from triton.language.extra.cann.extension import sub_vec_id, sub_vec_num


G_ASH_SIZE = int(os.environ.get("MOE_ASH_SIZE_GB", "4")) * 1024 * 1024 * 1024
G_IP_PORT = os.environ.get("G_IP_PORT", "tcp://127.0.0.1:11251")
N_LIST = [int(x) for x in os.environ.get("MOE_N_LIST", "2048,4096,8192").split(",") if x]
TOPK_LIST = [int(x) for x in os.environ.get("MOE_TOPK_LIST", "2,4").split(",") if x]
E_LIST = [int(x) for x in os.environ.get("MOE_NLE_LIST", "1,2,4").split(",") if x]
ROUTE_MODES = [x for x in os.environ.get("MOE_ROUTE_MODES", "random,hot").split(",") if x]
HIDDEN_SIZE = int(os.environ.get("MOE_D", "128"))
WARMUP = int(os.environ.get("MOE_PROFILE_WARMUP", "5"))
ITERS = int(os.environ.get("MOE_PROFILE_ITERS", "50"))
SEED = int(os.environ.get("MOE_ROUTE_SEED", "2026"))

GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"
BOLD = "\033[1m"


@triton.jit(do_not_specialize=["rank"])
def kernel_combine_pack(
    send_ptr,
    packed_ptr,
    counts_ptr,
    rank,
    R: tl.constexpr,
    E: tl.constexpr,
    META_SIZE: tl.constexpr,
    MAX_N_TILES: tl.constexpr,
    D: tl.constexpr,
    COMM_BLOCK_N: tl.constexpr,
    COMM_BLOCK_D: tl.constexpr,
):
    """Local MTE pack from expert-major [e][p] to peer-major [p][e]."""
    pid = tl.program_id(0)
    nprograms = tl.num_programs(0)
    num_buckets = R * E
    TILES_PER_TASK: tl.constexpr = 8
    tile_groups = tl.cdiv(MAX_N_TILES, TILES_PER_TASK)
    num_tasks = num_buckets * tile_groups
    meta = tl.arange(0, META_SIZE)

    # Phase 1: local MTE pack from expert-major [e][p] to peer-major [p][e].
    for task in range(pid, num_tasks, nprograms):
        peer_group = task // E
        expert = task % E
        target_source = peer_group // tile_groups
        tile_group = peer_group % tile_groups
        count = tl.load(
            counts_ptr + target_source * R * E + rank * E + expert)
        first_tile = tile_group * TILES_PER_TASK
        if first_tile * COMM_BLOCK_N < count:
            input_linear = expert * R + target_source
            input_p = meta % R
            input_e = meta // R
            input_values = tl.load(
                counts_ptr + input_p * R * E + rank * E + input_e,
                mask=meta < input_linear,
                other=0,
            )
            input_off = tl.sum(input_values, axis=0)

            packed_linear = target_source * E + expert
            packed_p = meta // E
            packed_e = meta % E
            packed_values = tl.load(
                counts_ptr + packed_p * R * E + rank * E + packed_e,
                mask=meta < packed_linear,
                other=0,
            )
            packed_off = tl.sum(packed_values, axis=0)

            for tile_in_group in range(0, TILES_PER_TASK):
                tile = first_tile + tile_in_group
                ns = tile * COMM_BLOCK_N + tl.arange(0, COMM_BLOCK_N)
                for d0 in range(0, D, COMM_BLOCK_D):
                    ds = d0 + tl.arange(0, COMM_BLOCK_D)
                    mask = ((tile < MAX_N_TILES)
                            & (ns[:, None] < count)
                            & (ds[None, :] < D))
                    src = (input_off + ns)[:, None] * D + ds[None, :]
                    dst = (packed_off + ns)[:, None] * D + ds[None, :]
                    data = tl.load(send_ptr + src, mask=mask, other=0.0)
                    tl.store(packed_ptr + dst, data, mask=mask)



@triton.jit(do_not_specialize=["rank"])
def kernel_udma_combine_exchange(
    packed_ptr,
    recv_ptr,
    counts_ptr,
    rank,
    R: tl.constexpr,
    E: tl.constexpr,
    META_SIZE: tl.constexpr,
    D: tl.constexpr,
    UDMA_CHUNK_ROWS: tl.constexpr,
    COMM_BLOCK_N: tl.constexpr,
    COMM_BLOCK_D: tl.constexpr,
):
    """Bulk UDMA from peer-major packed GM to final symmetric receive GM."""
    actual_sub_vec_num = sub_vec_num()
    ncore = tl.num_programs(0) * actual_sub_vec_num // 2
    pid = tl.program_id(0) * actual_sub_vec_num // 2
    global_vec_id = pid * actual_sub_vec_num + sub_vec_id()
    meta = tl.arange(0, META_SIZE)

    # One bulk UDMA request per remote source rank.  The destination
    # offset is the final rank-major segment consumed by scatter_sum.
    if global_vec_id % 2 == 0:
        for target_source in range(pid, R, ncore):
            target_begin = target_source * E
            peer_values = tl.load(
                counts_ptr + target_source * R * E + rank * E + meta,
                mask=meta < E,
                other=0,
            )
            peer_count = tl.sum(peer_values, axis=0)
            packed_prefix_p = meta // E
            packed_prefix_e = meta % E
            packed_prefix_values = tl.load(
                counts_ptr + packed_prefix_p * R * E + rank * E + packed_prefix_e,
                mask=meta < target_begin,
                other=0,
            )
            packed_off = tl.sum(packed_prefix_values, axis=0)

            output_begin = rank * E
            output_prefix_values = tl.load(
                counts_ptr + target_source * R * E + meta,
                mask=meta < output_begin,
                other=0,
            )
            output_off = tl.sum(output_prefix_values, axis=0)
            if target_source != rank and peer_count > 0:
                # ACL SHMEM limits one UDMA put request to 256 MiB.  Combine
                # can exceed that limit for large returned peer segments;
                # split the contiguous packed source and final-output ranges
                # while preserving their row-for-row correspondence.
                for chunk_begin in range(0, peer_count, UDMA_CHUNK_ROWS):
                    chunk_rows = tl.minimum(
                        peer_count - chunk_begin, UDMA_CHUNK_ROWS
                    )
                    libshmem_device.putmem(
                        recv_ptr + (output_off + chunk_begin) * D,
                        packed_ptr + (packed_off + chunk_begin) * D,
                        chunk_rows * D * 2,
                        target_source,
                    )

    # UDMA cannot target local symmetric memory. Reuse the even Vector
    # sub-cores that submit the remote UDMA requests to copy the self segment
    # locally as well. On the current A5 UDMA-engine path, the odd-class copy
    # does not produce stores, while the even class completes the remote puts.
    self_values = tl.load(
        counts_ptr + rank * R * E + rank * E + meta,
        mask=meta < E,
        other=0,
    )
    self_count = tl.sum(self_values, axis=0)
    self_begin = rank * E
    self_packed_p = meta // E
    self_packed_e = meta % E
    self_packed_prefix_values = tl.load(
        counts_ptr + self_packed_p * R * E + rank * E + self_packed_e,
        mask=meta < self_begin,
        other=0,
    )
    self_packed_off = tl.sum(self_packed_prefix_values, axis=0)
    self_output_prefix_values = tl.load(
        counts_ptr + rank * R * E + meta,
        mask=meta < rank * E,
        other=0,
    )
    self_output_off = tl.sum(self_output_prefix_values, axis=0)
    if global_vec_id % 2 == 0:
        self_n_tiles = tl.cdiv(self_count, COMM_BLOCK_N)
        self_d_tiles = tl.cdiv(D, COMM_BLOCK_D)
        for task in range(pid, self_n_tiles * self_d_tiles, ncore):
            tile_n = task // self_d_tiles
            tile_d = task % self_d_tiles
            ns = tile_n * COMM_BLOCK_N + tl.arange(0, COMM_BLOCK_N)
            ds = tile_d * COMM_BLOCK_D + tl.arange(0, COMM_BLOCK_D)
            mask = (ns < self_count)[:, None] & (ds < D)[None, :]
            src = (self_packed_off + ns)[:, None] * D + ds[None, :]
            dst = (self_output_off + ns)[:, None] * D + ds[None, :]
            data = tl.load(packed_ptr + src, mask=mask, other=0.0)
            tl.store(recv_ptr + dst, data, mask=mask)

    # The exchange is vector-only; the full AIC/AIV barrier deadlocks waiting
    # for cube-core participants that do not execute this path on A5.
    libshmem_device.barrier_all_vec()


@triton.jit
def kernel_scatter_sum(
    returned_ptr,
    scatter_index_ptr,
    output_ptr,
    N,
    D,
    topk,
    start_idx,
    end_idx,
    stride_ret_n,
    stride_ret_d,
    stride_si_n,
    stride_si_k,
    stride_out_n,
    stride_out_d,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    blocks_d = tl.cdiv(D, BLOCK_D)
    D_TILES_PER_PROGRAM: tl.constexpr = 2
    block_groups_d = tl.cdiv(blocks_d, D_TILES_PER_PROGRAM)
    block_n = pid // block_groups_d
    block_group_d = pid % block_groups_d
    ns = block_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ds0 = (block_group_d * D_TILES_PER_PROGRAM) * BLOCK_D + tl.arange(0, BLOCK_D)
    ds1 = (block_group_d * D_TILES_PER_PROGRAM + 1) * BLOCK_D + tl.arange(0, BLOCK_D)
    nmask = ns < N
    dmask0 = ds0 < D
    dmask1 = ds1 < D
    acc0 = tl.zeros((BLOCK_N, BLOCK_D), tl.float32)
    acc1 = tl.zeros((BLOCK_N, BLOCK_D), tl.float32)

    # Load each token's routing index once and reuse it for two adjacent D
    # tiles. At D=1536/BLOCK_D=128 this halves repeated scatter-index and
    # address-generation work while retaining thousands of independent tasks.
    for k in range(topk):
        idx = tl.load(
            scatter_index_ptr + ns * stride_si_n + k * stride_si_k,
            mask=nmask,
            other=-1,
        )
        valid = nmask & (idx >= start_idx) & (idx < end_idx)
        safe_idx = tl.where(valid, idx, 0)
        offs0 = (safe_idx[:, None] * stride_ret_n
                 + ds0[None, :] * stride_ret_d)
        offs1 = (safe_idx[:, None] * stride_ret_n
                 + ds1[None, :] * stride_ret_d)
        data0 = tl.load(
            returned_ptr + offs0,
            mask=valid[:, None] & dmask0[None, :],
            other=0.0,
        )
        data1 = tl.load(
            returned_ptr + offs1,
            mask=valid[:, None] & dmask1[None, :],
            other=0.0,
        )
        acc0 += data0
        acc1 += data1

    out_offs0 = ns[:, None] * stride_out_n + ds0[None, :] * stride_out_d
    out_offs1 = ns[:, None] * stride_out_n + ds1[None, :] * stride_out_d
    tl.store(
        output_ptr + out_offs0,
        acc0.to(tl.bfloat16),
        mask=nmask[:, None] & dmask0[None, :],
    )
    tl.store(
        output_ptr + out_offs1,
        acc1.to(tl.bfloat16),
        mask=nmask[:, None] & dmask1[None, :],
    )


def torch_golden_combine(start_idx, end_idx, splits_cpu, a2a_splits_cpu,
                         permute_a2a_expert_output, scatter_index,
                         ep_size, ep_group, num_local_experts):
    """Exact Combine contract from dispatch_and_combine_docs/torch_golden.py."""
    expert_major_splits = a2a_splits_cpu.reshape(
        -1, num_local_experts).permute(-1, -2).flatten()
    chunks = torch.split(
        permute_a2a_expert_output, expert_major_splits.tolist())
    rank_major = []
    for source_rank in range(ep_size):
        for local_expert in range(num_local_experts):
            rank_major.append(chunks[local_expert * ep_size + source_rank])
    a2a_expert_output = torch.cat(rank_major, dim=0)
    expert_output = torch.empty(
        (int(splits_cpu.sum()), a2a_expert_output.shape[-1]),
        device=a2a_expert_output.device,
        dtype=a2a_expert_output.dtype,
    )
    dist.all_to_all_single(
        expert_output,
        a2a_expert_output,
        output_split_sizes=splits_cpu.reshape(ep_size, -1).sum(-1).tolist(),
        input_split_sizes=a2a_splits_cpu.reshape(ep_size, -1).sum(-1).tolist(),
        group=ep_group,
    )
    if start_idx == end_idx:
        return torch.zeros(
            (scatter_index.shape[0], expert_output.shape[-1]),
            device=expert_output.device,
            dtype=expert_output.dtype,
        )
    valid = (scatter_index >= start_idx) & (scatter_index < end_idx)
    safe = torch.where(valid, scatter_index, torch.zeros_like(scatter_index))
    values = expert_output[safe.flatten()].reshape(
        scatter_index.shape[0], scatter_index.shape[1], -1)
    return (values * valid.unsqueeze(-1).to(values.dtype)).sum(1)


def launch_udma_combine(send, packed, returned, output, scatter_index,
                        counts, rank, rank_size, experts, max_n_tiles,
                        start_idx, end_idx, comm_block_n, comm_block_d):
    """Pack locally, bounded bulk-put per peer, then scatter/sum."""
    aicore_num = NPUUtils().get_aicore_num()
    vector_core_num = NPUUtils().get_aivector_core_num()
    # shmem_device_udma documents a 256 MiB maximum per put request.  Use the
    # largest whole-row chunk that stays within that limit for this D.
    udma_chunk_rows = max(1, (256 * 1024 * 1024) // (send.shape[1] * 2))
    kernel_combine_pack[vector_core_num, 1, 1](
        send,
        packed,
        counts,
        rank,
        R=rank_size,
        E=experts,
        META_SIZE=triton.next_power_of_2(rank_size * experts),
        MAX_N_TILES=max_n_tiles,
        D=send.shape[1],
        COMM_BLOCK_N=comm_block_n,
        COMM_BLOCK_D=comm_block_d,
    )
    kernel_udma_combine_exchange[aicore_num, 1, 1](
        packed,
        returned,
        counts,
        rank,
        R=rank_size,
        E=experts,
        META_SIZE=triton.next_power_of_2(rank_size * experts),
        D=send.shape[1],
        UDMA_CHUNK_ROWS=udma_chunk_rows,
        COMM_BLOCK_N=comm_block_n,
        COMM_BLOCK_D=comm_block_d,
    )
    # Two adjacent D tiles keep two FP32 accumulators and their gather
    # temporaries live at once.  BLOCK_N=64 requires about 2.13 Mbit of UB on
    # the current A5 compiler, above the 1.77 Mbit limit; halve the N tile while
    # retaining the two-D-tile index reuse.
    block_n = 32
    block_d = 128
    d_tiles_per_program = 2
    grid = (triton.cdiv(scatter_index.shape[0], block_n)
            * triton.cdiv(triton.cdiv(send.shape[1], block_d),
                          d_tiles_per_program), 1, 1)
    kernel_scatter_sum[grid](
        returned,
        scatter_index,
        output,
        scatter_index.shape[0],
        send.shape[1],
        scatter_index.shape[1],
        start_idx,
        end_idx,
        returned.stride(0),
        returned.stride(1),
        scatter_index.stride(0),
        scatter_index.stride(1),
        output.stride(0),
        output.stride(1),
        BLOCK_N=block_n,
        BLOCK_D=block_d,
    )


def make_routing(n, total_experts, topk, mode, rank, seed):
    rng = random.Random(seed + rank)
    rows = []
    for token in range(n):
        if mode == "hot":
            choices = [0]
            remaining = [x for x in range(1, total_experts)]
            rng.shuffle(remaining)
            choices.extend(remaining[:topk - 1])
        else:
            choices = rng.sample(range(total_experts), topk)
        rows.append(choices)
    return torch.tensor(rows, dtype=torch.int64)


def make_metadata(n, topk, experts, rank, world_size, mode, seed):
    routing = make_routing(n, world_size * experts, topk, mode, rank, seed)
    splits_cpu = torch.bincount(
        routing.flatten(), minlength=world_size * experts).to(torch.int32)
    _, sorted_original = routing.flatten().sort(stable=True)
    inverse = torch.empty(n * topk, dtype=torch.int64)
    inverse[sorted_original] = torch.arange(n * topk, dtype=torch.int64)
    scatter_index = inverse.reshape(n, topk).npu()

    splits = splits_cpu.npu()
    gathered = [torch.empty_like(splits) for _ in range(world_size)]
    dist.all_gather(gathered, splits)
    counts = torch.stack(gathered).reshape(world_size, world_size, experts)
    recv_splits = counts[:, rank, :].contiguous().reshape(-1)
    return splits_cpu, counts, recv_splits, scatter_index


def max_rank_times(local_times):
    local = torch.tensor(local_times, dtype=torch.float32).npu()
    gathered = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, local)
    return torch.stack([x.cpu() for x in gathered]).max(0).values


def stats(values):
    return {
        "mean": float(values.mean()),
        "median": float(values.median()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def verify_all_ranks(expected, actual, rank, world_size):
    passed = torch.ones(1, dtype=torch.int32).npu()
    detail = ""
    try:
        torch.testing.assert_close(expected, actual, rtol=1e-3, atol=1e-3)
    except AssertionError as exc:
        passed.zero_()
        detail = str(exc)
    all_passed = [torch.empty_like(passed) for _ in range(world_size)]
    dist.all_gather(all_passed, passed)
    for current in range(world_size):
        if rank == current:
            label = f"{GREEN}[PASS]{RESET}" if passed.item() else f"{RED}[FAIL]{RESET}"
            print(f"  {label} rank {rank} matches golden." if passed.item()
                  else f"  {label} rank {rank}: {detail[:600]}", flush=True)
        dist.barrier()
    return all(x.item() == 1 for x in all_passed)


def init_shmem(rank, world_size):
    ret = ash.set_conf_store_tls(False, "")
    if ret != 0:
        raise RuntimeError(f"set_conf_store_tls failed: {ret}")
    attr = ash.InitAttr()
    attr.my_rank = rank
    attr.n_ranks = world_size
    attr.local_mem_size = G_ASH_SIZE
    attr.ip_port = G_IP_PORT
    attr.option_attr.data_op_engine_type = ash.OpEngineType.UDMA
    ret = ash.aclshmem_init(attr)
    if ret != 0:
        raise RuntimeError(f"aclshmem_init failed: {ret}")


def run():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    init_shmem(rank, world_size)
    comm_block_n = int(os.environ.get("MOE_COMM_BLOCK_N", "64"))
    comm_block_d = int(os.environ.get("MOE_COMM_BLOCK_D", "128"))
    speedups = []
    cases = [(mode, n, topk, experts)
             for mode in ROUTE_MODES
             for n in N_LIST
             for topk in TOPK_LIST
             for experts in E_LIST
             if topk <= world_size * experts]
    if rank == 0:
        print(f"{BOLD}[START]{RESET} benchmark-aligned UDMA Combine: "
              f"{len(cases)} cases, R={world_size}, D={HIDDEN_SIZE}, "
              f"warmup={WARMUP}, iters={ITERS}, "
              f"candidate=pack_bulk_put_direct_output", flush=True)

    try:
        for case_id, (mode, n, topk, experts) in enumerate(cases):
            dist.barrier()
            splits_cpu, counts, recv_splits, scatter_index = make_metadata(
                n, topk, experts, rank, world_size, mode,
                SEED)
            recv_splits_cpu = recv_splits.cpu()
            start_idx = 0
            end_idx = int(splits_cpu.sum())
            max_bucket = int(counts.max().item())
            max_n_tiles = max(1, triton.cdiv(max_bucket, comm_block_n))
            send_rows = int(recv_splits.sum().item())
            max_returned = max(1, int(counts.sum(dim=(1, 2)).max().item()))

            # Use one deterministic stream across adjacent N values so the
            # boundary sweep changes shape, not shape and data together.
            torch.manual_seed(SEED + rank)
            send = torch.randn(
                (send_rows, HIDDEN_SIZE), dtype=torch.bfloat16).npu()
            output = torch.empty(
                (n, HIDDEN_SIZE), dtype=torch.bfloat16).npu()
            peer_mem = ash.aclshmem_create_tensor(
                [max_returned * HIDDEN_SIZE],
                dtype=torch.bfloat16,
                device_id=rank,
            )
            # UDMA writes land directly in the final rank-major returned buffer.
            returned = peer_mem[:end_idx * HIDDEN_SIZE].view(
                end_idx, HIDDEN_SIZE)
            packed = torch.empty_like(send)
            peer_mem.fill_(float("nan"))
            returned.fill_(float("nan"))
            packed.fill_(float("nan"))
            output.fill_(float("nan"))
            torch.npu.synchronize()
            dist.barrier()
            counts_flat = counts.contiguous().reshape(-1)

            if rank == 0:
                print(f"\nCase {case_id + 1}/{len(cases)}: mode={mode}, "
                      f"N={n}, K={topk}, E={experts}, D={HIDDEN_SIZE}, "
                      f"max_bucket={max_bucket}, max_tiles={max_n_tiles}",
                      flush=True)

            golden = None
            for _ in range(WARMUP):
                dist.barrier()
                torch.npu.synchronize()
                golden = torch_golden_combine(
                    start_idx, end_idx, splits_cpu, recv_splits_cpu,
                    send, scatter_index, world_size, None, experts)
                torch.npu.synchronize()
            golden_start_events = [
                torch.npu.Event(enable_timing=True)
                for _ in range(ITERS)
            ]
            golden_end_events = [
                torch.npu.Event(enable_timing=True)
                for _ in range(ITERS)
            ]
            golden_host_local = []
            for iter_idx in range(ITERS):
                dist.barrier()
                torch.npu.synchronize()
                golden_start_events[iter_idx].record()
                before = time.perf_counter()
                golden = torch_golden_combine(
                    start_idx, end_idx, splits_cpu, recv_splits_cpu,
                    send, scatter_index, world_size, None, experts)
                golden_end_events[iter_idx].record()
                torch.npu.synchronize()
                golden_host_local.append((time.perf_counter() - before) * 1000)
            golden_event_local = [
                start.elapsed_time(end)
                for start, end in zip(golden_start_events, golden_end_events)
            ]

            for _ in range(WARMUP):
                dist.barrier()
                torch.npu.synchronize()
                launch_udma_combine(
                    send, packed, returned, output, scatter_index, counts_flat,
                    rank, world_size, experts, max_n_tiles, start_idx, end_idx,
                    comm_block_n, comm_block_d)
                torch.npu.synchronize()
            candidate_start_events = [
                torch.npu.Event(enable_timing=True)
                for _ in range(ITERS)
            ]
            candidate_end_events = [
                torch.npu.Event(enable_timing=True)
                for _ in range(ITERS)
            ]
            candidate_host_local = []
            for iter_idx in range(ITERS):
                dist.barrier()
                torch.npu.synchronize()
                candidate_start_events[iter_idx].record()
                before = time.perf_counter()
                launch_udma_combine(
                    send, packed, returned, output, scatter_index, counts_flat,
                    rank, world_size, experts, max_n_tiles, start_idx, end_idx,
                    comm_block_n, comm_block_d)
                candidate_end_events[iter_idx].record()
                torch.npu.synchronize()
                candidate_host_local.append((time.perf_counter() - before) * 1000)

            candidate_event_local = [
                start.elapsed_time(end)
                for start, end in zip(candidate_start_events, candidate_end_events)
            ]
            golden_stats = stats(max_rank_times(golden_event_local))
            candidate_stats = stats(max_rank_times(candidate_event_local))
            golden_host_stats = stats(max_rank_times(golden_host_local))
            candidate_host_stats = stats(max_rank_times(candidate_host_local))
            speedup = golden_host_stats["mean"] / candidate_host_stats["mean"]
            event_speedup = golden_stats["mean"] / candidate_stats["mean"]
            if rank == 0:
                speedups.append(speedup)
                print(f"  [PERF recipe] metric=host_wall_clock, max-rank mean: "
                      f"golden={golden_host_stats['mean']:.4f} ms, "
                      f"udma={candidate_host_stats['mean']:.4f} ms, "
                      f"speedup={speedup:.3f}x; "
                      f"median: golden={golden_host_stats['median']:.4f} ms, "
                      f"triton={candidate_host_stats['median']:.4f} ms; "
                      f"range: golden=[{golden_host_stats['min']:.4f}, "
                      f"{golden_host_stats['max']:.4f}] ms, "
                      f"triton=[{candidate_host_stats['min']:.4f}, "
                      f"{candidate_host_stats['max']:.4f}] ms", flush=True)
                print(f"  [PERF device recipe] metric=npu_event, max-rank mean: "
                      f"golden={golden_stats['mean']:.4f} ms, "
                      f"udma={candidate_stats['mean']:.4f} ms, "
                      f"speedup={event_speedup:.3f}x; "
                      f"median: golden={golden_stats['median']:.4f} ms, "
                      f"triton={candidate_stats['median']:.4f} ms; "
                      f"range: golden=[{golden_stats['min']:.4f}, "
                      f"{golden_stats['max']:.4f}] ms, "
                      f"triton=[{candidate_stats['min']:.4f}, "
                      f"{candidate_stats['max']:.4f}] ms", flush=True)

            dist.barrier()
            if not verify_all_ranks(golden, output, rank, world_size):
                raise AssertionError(
                    f"Combine failed: mode={mode}, N={n}, K={topk}, E={experts}")
            torch.npu.synchronize()
            dist.barrier()
            ash.aclshmem_free_tensor(peer_mem)
            dist.barrier()
    finally:
        ash.aclshmem_finialize()

    if rank == 0:
        if speedups:
            geomean = math.exp(sum(math.log(x) for x in speedups) / len(speedups))
            print(f"[PERF SUMMARY] geomean={geomean:.3f}x", flush=True)
        print(f"{GREEN}[SUCCESS]{RESET} all {len(cases)} Combine cases passed.", flush=True)


if __name__ == "__main__":
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl", rank=local_rank)
    print(f"[INFO] rank {local_rank}/{dist.get_world_size()} initialized", flush=True)
    dist.barrier()
    run()
