# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Benchmark-aligned MTE MoE Combine correctness/performance baseline.

This implementation replaces the former tutorial's uniform E=1/S*H*R
communication formula with dynamic C[p,q,e] bucket offsets.
For correctness-first validation the reverse All2All and scatter/sum stages are
two ordered Triton kernels; a later optimization can fuse them after this
baseline is stable.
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


@triton.jit(do_not_specialize=["rank", "signal_val"])
def kernel_mte_combine_exchange(
    send_ptr,
    recv_ptr,
    peer_mem_ptr,
    signal_mem_ptr,
    counts_ptr,
    rank,
    signal_val,
    R: tl.constexpr,
    E: tl.constexpr,
    META_SIZE: tl.constexpr,
    MAX_N_TILES: tl.constexpr,
    D: tl.constexpr,
    COMM_BLOCK_N: tl.constexpr,
    COMM_BLOCK_D: tl.constexpr,
):
    """Reverse dynamic buckets: [expert][source] -> [destination][expert].

    counts_ptr stores C[p,q,e] in [source p][destination q][expert e]
    order.  This rank is q: its input is expert-major [e][p].  A producer
    writes each bucket directly to source p's original rank-major [q][e]
    position. peer_mem and recv_ptr alias the final returned buffer, so remote
    consumers wait without copying the complete tile again. A local q==p
    bucket bypasses remote transport and signals.
    """
    ncore = tl.num_programs(0)
    pid = tl.program_id(0)
    role = pid % 2
    logical_core = pid // 2
    num_buckets = R * E
    TILES_PER_TASK: tl.constexpr = 8
    tile_groups = tl.cdiv(MAX_N_TILES, TILES_PER_TASK)
    num_tasks = num_buckets * tile_groups

    if role == 0:
        role_cores = (ncore + 1) // 2
        for task in range(logical_core, num_tasks, role_cores):
            # Interleave peers inside each (expert, tile-group). Balanced
            # buckets keep one task; a hot bucket is split across cores in
            # bounded groups instead of being serialized by one core.
            expert_group = task // R
            target_source = task % R
            expert = expert_group // tile_groups
            tile_group = expert_group % tile_groups
            count_idx = target_source * R * E + rank * E + expert
            count = tl.load(counts_ptr + count_idx)
            first_tile = tile_group * TILES_PER_TASK
            first_n = first_tile * COMM_BLOCK_N

            if first_n < count and target_source != rank:
                # Compute the two bucket offsets once and reuse them for all
                # tiles. This keeps the public launcher/kernel interface and
                # signal protocol unchanged while removing repeated scans.
                meta = tl.arange(0, META_SIZE)

                # Current q input is [expert e][original source p].
                input_linear = expert * R + target_source
                input_p = meta % R
                input_e = meta // R
                input_counts = tl.load(
                    counts_ptr + input_p * R * E + rank * E + input_e,
                    mask=meta < input_linear,
                    other=0,
                )
                input_off = tl.sum(input_counts, axis=0)

                # Target p output restores its [destination q][expert e].
                output_linear = rank * E + expert
                output_counts = tl.load(
                    counts_ptr + target_source * R * E + meta,
                    mask=meta < output_linear,
                    other=0,
                )
                output_off = tl.sum(output_counts, axis=0)

                remote_peer = dl.symm_at(peer_mem_ptr, target_source)
                for tile_in_group in range(0, TILES_PER_TASK):
                    tile = first_tile + tile_in_group
                    n0 = tile * COMM_BLOCK_N
                    n_curr = tl.minimum(count - n0, COMM_BLOCK_N)
                    ns = tl.arange(0, COMM_BLOCK_N)
                    nmask = (tile < MAX_N_TILES) & (n0 < count) & (ns < n_curr)
                    safe_n = tl.where(nmask, ns, 0)

                    for d0 in range(0, D, COMM_BLOCK_D):
                        ds = tl.arange(0, COMM_BLOCK_D)
                        dmask = ds < tl.minimum(D - d0, COMM_BLOCK_D)
                        mask = nmask[:, None] & dmask[None, :]
                        src = ((input_off + n0 + safe_n)[:, None] * D
                               + (d0 + ds)[None, :])
                        dst = ((output_off + n0 + safe_n)[:, None] * D
                               + (d0 + ds)[None, :])
                        data = tl.load(send_ptr + src, mask=mask, other=0.0)
                        tl.store(remote_peer + dst, data, mask=mask)

                    if tile < MAX_N_TILES and n0 < count:
                        libshmem_device.fence()
                        signal_slot = ((rank * E + expert) * MAX_N_TILES + tile) * 8
                        dl.notify(
                            signal_mem_ptr + signal_slot,
                            target_source,
                            signal_val,
                            sig_op="set",
                            comm_scope="intra_node",
                        )

    if role == 1:
        role_cores = ncore // 2
        for task in range(logical_core, num_tasks, role_cores):
            expert_group = task // R
            expert_rank = task % R
            expert = expert_group // tile_groups
            tile_group = expert_group % tile_groups
            count_idx = rank * R * E + expert_rank * E + expert
            count = tl.load(counts_ptr + count_idx)
            first_tile = tile_group * TILES_PER_TASK
            first_n = first_tile * COMM_BLOCK_N

            if first_n < count:
                meta = tl.arange(0, META_SIZE)
                output_linear = expert_rank * E + expert
                output_counts = tl.load(
                    counts_ptr + rank * R * E + meta,
                    mask=meta < output_linear,
                    other=0,
                )
                output_off = tl.sum(output_counts, axis=0)

                input_off = 0
                if expert_rank == rank:
                    input_linear = expert * R + rank
                    input_p = meta % R
                    input_e = meta // R
                    input_counts = tl.load(
                        counts_ptr + input_p * R * E + rank * E + input_e,
                        mask=meta < input_linear,
                        other=0,
                    )
                    input_off = tl.sum(input_counts, axis=0)

                for tile_in_group in range(0, TILES_PER_TASK):
                    tile = first_tile + tile_in_group
                    n0 = tile * COMM_BLOCK_N
                    n_curr = tl.minimum(count - n0, COMM_BLOCK_N)
                    ns = tl.arange(0, COMM_BLOCK_N)
                    nmask = (tile < MAX_N_TILES) & (n0 < count) & (ns < n_curr)
                    safe_n = tl.where(nmask, ns, 0)

                    if expert_rank == rank:
                        for d0 in range(0, D, COMM_BLOCK_D):
                            ds = tl.arange(0, COMM_BLOCK_D)
                            dmask = ds < tl.minimum(D - d0, COMM_BLOCK_D)
                            mask = nmask[:, None] & dmask[None, :]
                            src = ((input_off + n0 + safe_n)[:, None] * D
                                   + (d0 + ds)[None, :])
                            dst = ((output_off + n0 + safe_n)[:, None] * D
                                   + (d0 + ds)[None, :])
                            data = tl.load(send_ptr + src, mask=mask, other=0.0)
                            tl.store(recv_ptr + dst, data, mask=mask)
                    else:
                        if tile < MAX_N_TILES and n0 < count:
                            signal_slot = ((expert_rank * E + expert) * MAX_N_TILES + tile) * 8
                            token = dl.wait(
                                signal_mem_ptr + signal_slot,
                                1,
                                "gpu",
                                "acquire",
                                waitValue=signal_val,
                            )
                            local_peer = dl.consume_token(
                                dl.symm_at(peer_mem_ptr, rank), token)
                            # Keep the acquire dependency live. Remote data is
                            # already in recv_ptr, so no full second copy.
                            first_off = (output_off + n0) * D
                            first_value = tl.load(local_peer + first_off)
                            tl.store(recv_ptr + first_off, first_value)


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


def launch_mte_combine(send, returned, output, scatter_index, peer_mem,
                       signal_mem, counts, rank, rank_size, experts,
                       max_n_tiles, start_idx, end_idx, comm_block_n,
                       comm_block_d, signal_val):
    vec_num = NPUUtils().get_aivector_core_num()
    kernel_mte_combine_exchange[vec_num, 1, 1](
        send,
        returned,
        peer_mem,
        signal_mem,
        counts,
        rank,
        signal_val,
        R=rank_size,
        E=experts,
        META_SIZE=triton.next_power_of_2(rank_size * experts),
        MAX_N_TILES=max_n_tiles,
        D=send.shape[1],
        COMM_BLOCK_N=comm_block_n,
        COMM_BLOCK_D=comm_block_d,
    )
    # Keep the two-D-tile scatter/index reuse while bounding the live UB set on
    # Ascend 950. BLOCK_N=64 overflowed the current A5 compiler's UB planner;
    # BLOCK_N=32 is also the validated-safe choice in the UDMA Combine path.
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


def recipe_bandwidth_metrics(n, topk, hidden, dtype, counts, world_size,
                             golden_mean_ms, candidate_mean_ms):
    """Return route-aware recipe metrics; kernel-only data comes from msprof."""
    element_size = torch.empty((), dtype=dtype).element_size()
    payload_bytes = n * topk * hidden * element_size
    total_rows = int(counts.sum().item())
    local_rows = sum(int(counts[rank, rank].sum().item())
                     for rank in range(world_size))
    remote_fraction = ((total_rows - local_rows) / total_rows
                       if total_rows else 0.0)

    def bus_bandwidth(mean_ms):
        return payload_bytes * remote_fraction / (mean_ms * 1.0e6)

    golden_bus = bus_bandwidth(golden_mean_ms)
    candidate_bus = bus_bandwidth(candidate_mean_ms)
    baseline_ratio = (candidate_bus / golden_bus
                      if golden_bus > 0 else float("inf"))
    return {
        "payload_bytes": payload_bytes,
        "remote_fraction": remote_fraction,
        "golden_e2e_bus_gbps": golden_bus,
        "candidate_e2e_bus_gbps": candidate_bus,
        "baseline_ratio": baseline_ratio,
        "passes_80pct": baseline_ratio >= 0.8,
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
    attr.option_attr.data_op_engine_type = ash.OpEngineType.MTE
    ret = ash.aclshmem_init(attr)
    if ret != 0:
        raise RuntimeError(f"aclshmem_init failed: {ret}")


def run():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    init_shmem(rank, world_size)
    comm_block_n = int(os.environ.get("MOE_COMM_BLOCK_N", "64"))
    comm_block_d = int(os.environ.get("MOE_COMM_BLOCK_D", "128"))
    signal_val = int(os.environ.get("MOE_SIGNAL_START", "1"))
    speedups = []
    cases = [(mode, n, topk, experts)
             for mode in ROUTE_MODES
             for n in N_LIST
             for topk in TOPK_LIST
             for experts in E_LIST
             if topk <= world_size * experts]
    if rank == 0:
        print(f"{BOLD}[START]{RESET} benchmark-aligned MTE Combine: "
              f"{len(cases)} cases, R={world_size}, D={HIDDEN_SIZE}, "
              f"warmup={WARMUP}, iters={ITERS}, "
              f"candidate=direct_output", flush=True)

    try:
        for case_id, (mode, n, topk, experts) in enumerate(cases):
            dist.barrier()
            splits_cpu, counts, recv_splits, scatter_index = make_metadata(
                n, topk, experts, rank, world_size, mode,
                SEED + case_id * 10007)
            recv_splits_cpu = recv_splits.cpu()
            start_idx = 0
            end_idx = int(splits_cpu.sum())
            max_bucket = int(counts.max().item())
            max_n_tiles = max(1, triton.cdiv(max_bucket, comm_block_n))
            send_rows = int(recv_splits.sum().item())
            max_returned = max(1, int(counts.sum(dim=(1, 2)).max().item()))

            torch.manual_seed(SEED + case_id * world_size + rank)
            send = torch.randn(
                (send_rows, HIDDEN_SIZE), dtype=torch.bfloat16).npu()
            output = torch.empty(
                (n, HIDDEN_SIZE), dtype=torch.bfloat16).npu()
            peer_mem = ash.aclshmem_create_tensor(
                [max_returned * HIDDEN_SIZE],
                dtype=torch.bfloat16,
                device_id=rank,
            )
            # Remote MTE stores—and later UDMA putmem requests—land at the
            # final rank-major buffer consumed by scatter_sum.
            returned = peer_mem[:end_idx * HIDDEN_SIZE].view(
                end_idx, HIDDEN_SIZE)
            signal_mem = ash.aclshmem_create_tensor(
                [world_size * experts * max_n_tiles * 8],
                dtype=torch.int64,
                device_id=rank,
            )
            signal_mem.fill_(0)
            peer_mem.fill_(float("nan"))
            returned.fill_(float("nan"))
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
                launch_mte_combine(
                    send, returned, output, scatter_index, peer_mem, signal_mem,
                    counts_flat, rank, world_size, experts, max_n_tiles,
                    start_idx, end_idx, comm_block_n, comm_block_d, signal_val)
                torch.npu.synchronize()
                signal_val += 1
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
                launch_mte_combine(
                    send, returned, output, scatter_index, peer_mem, signal_mem,
                    counts_flat, rank, world_size, experts, max_n_tiles,
                    start_idx, end_idx, comm_block_n, comm_block_d, signal_val)
                candidate_end_events[iter_idx].record()
                torch.npu.synchronize()
                candidate_host_local.append((time.perf_counter() - before) * 1000)
                signal_val += 1

            candidate_event_local = [
                start.elapsed_time(end)
                for start, end in zip(candidate_start_events, candidate_end_events)
            ]
            golden_stats = stats(max_rank_times(golden_event_local))
            candidate_stats = stats(max_rank_times(candidate_event_local))
            golden_host_stats = stats(max_rank_times(golden_host_local))
            candidate_host_stats = stats(max_rank_times(candidate_host_local))
            speedup = golden_stats["mean"] / candidate_stats["mean"]
            perf_metrics = recipe_bandwidth_metrics(
                n, topk, HIDDEN_SIZE, torch.bfloat16, counts, world_size,
                golden_stats["mean"], candidate_stats["mean"])
            if rank == 0:
                speedups.append(speedup)
                print(f"  [PERF recipe] metric=npu_event, max-rank mean: "
                      f"golden={golden_stats['mean']:.4f} ms, "
                      f"mte={candidate_stats['mean']:.4f} ms, "
                      f"speedup={speedup:.3f}x; "
                      f"median: golden={golden_stats['median']:.4f} ms, "
                      f"triton={candidate_stats['median']:.4f} ms; "
                      f"range: golden=[{golden_stats['min']:.4f}, {golden_stats['max']:.4f}] ms, "
                      f"triton=[{candidate_stats['min']:.4f}, {candidate_stats['max']:.4f}] ms",
                      flush=True)
                print(f"  [PERF host recipe] metric=host_wall_clock, max-rank mean: "
                      f"golden={golden_host_stats['mean']:.4f} ms, "
                      f"mte={candidate_host_stats['mean']:.4f} ms; "
                      f"median: golden={golden_host_stats['median']:.4f} ms, "
                      f"triton={candidate_host_stats['median']:.4f} ms; "
                      f"range: golden=[{golden_host_stats['min']:.4f}, "
                      f"{golden_host_stats['max']:.4f}] ms, "
                      f"triton=[{candidate_host_stats['min']:.4f}, "
                      f"{candidate_host_stats['max']:.4f}] ms",
                      flush=True)
                print(
                    f"  [PERF metrics] boundary=recipe_e2e, "
                    f"payload_bytes={perf_metrics['payload_bytes']}, "
                    f"remote_fraction={perf_metrics['remote_fraction']:.6f}, "
                    f"golden_e2e_bus_GBps={perf_metrics['golden_e2e_bus_gbps']:.4f}, "
                    f"candidate_e2e_bus_GBps={perf_metrics['candidate_e2e_bus_gbps']:.4f}, "
                    f"baseline_ratio={perf_metrics['baseline_ratio']:.4f}, "
                    f"target=0.8000, pass={str(perf_metrics['passes_80pct']).lower()}, "
                    f"kernel_metric=msprof_required",
                    flush=True,
                )

            dist.barrier()
            if not verify_all_ranks(golden, output, rank, world_size):
                raise AssertionError(
                    f"Combine failed: mode={mode}, N={n}, K={topk}, E={experts}")
            torch.npu.synchronize()
            dist.barrier()
            ash.aclshmem_free_tensor(peer_mem)
            ash.aclshmem_free_tensor(signal_mem)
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
