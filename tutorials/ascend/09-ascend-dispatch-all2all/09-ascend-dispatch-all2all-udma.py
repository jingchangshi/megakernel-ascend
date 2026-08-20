# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Ascend 950 UDMA MoE Dispatch candidate.

The mathematical contract and pre-permute boundary match the MTE candidate, but
the transport is deliberately different: each physical core owns at most one
destination peer and issues one bulk ``putmem`` for that peer's contiguous
rank-major segment.  The destination receives source-major staging slots and
performs the expert-major reorder locally with MTE loads/stores.

This file is independent from the MTE baseline.  Selecting UDMA here is a source
fact; whether a particular 950 software stack carries it over URMA must be
established from target-machine build/runtime/profiler evidence.
"""

import math
import os
import random
import time
import torch
import torch_npu
import shmem as ash
import torch.distributed as dist
import triton
import triton.language as tl
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device
from triton.backends.ascend.driver import NPUUtils
from triton.language.extra.cann.extension import sub_vec_id, sub_vec_num

g_ash_size = int(os.environ.get("MOE_ASH_SIZE_GB", "1")) * 1024 * 1024 * 1024
G_IP_PORT = os.environ.get("G_IP_PORT", "tcp://127.0.0.1:11231")

GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"
BOLD = "\033[1m"

# Shape sweep: N (tokens) x topk x num_local_experts; D fixed; ep_size = world_size.
_DEFAULT_N_LIST = (
    list(range(2040, 2049))
    + list(range(4088, 4097))
    + list(range(8184, 8193))
)
N_LIST = [
    int(x)
    for x in os.environ.get(
        "MOE_N_LIST", ",".join(str(x) for x in _DEFAULT_N_LIST)
    ).split(",")
    if x
]
TOPK_LIST = [int(x) for x in os.environ.get("MOE_TOPK_LIST", "2,4").split(",") if x]
NUM_LOCAL_EXPERTS_LIST = [int(x) for x in os.environ.get("MOE_NLE_LIST", "4,8").split(",") if x]
ROUTE_MODES = [x.strip() for x in os.environ.get("MOE_ROUTE_MODES", "random,hot").split(",") if x.strip()]
HIDDEN_SIZE = int(os.environ.get("MOE_D", "4096"))
ROUTE_SEED = int(os.environ.get("MOE_ROUTE_SEED", "2026"))
PROFILE_WARMUP = int(os.environ.get("MOE_PROFILE_WARMUP", "5"))
PROFILE_ITERS = int(os.environ.get("MOE_PROFILE_ITERS", "50"))
TRACE_STAGES = os.environ.get("MOE_TRACE_STAGES", "0") == "1"
VALIDATE_STAGING = os.environ.get("MOE_VALIDATE_STAGING", "0") == "1"

if PROFILE_WARMUP < 0:
    raise ValueError(f"MOE_PROFILE_WARMUP must be >= 0, got {PROFILE_WARMUP}")
if PROFILE_ITERS <= 0:
    raise ValueError(f"MOE_PROFILE_ITERS must be > 0, got {PROFILE_ITERS}")


def _trace_stage(rank, stage):
    if TRACE_STAGES:
        print(f"[STAGE] rank={rank} {stage}", flush=True)


def _report_dispatch_staging(dispatched_input, staging, a2a_splits,
                             rank, rank_size, num_local_experts,
                             peer_capacity):
    """Report whether each source-rank slot was populated after exchange."""
    hidden = dispatched_input.shape[1]
    source_nan = int(torch.isnan(dispatched_input).sum().item())
    print(
        f"[STAGING] rank={rank} local_source rows={dispatched_input.shape[0]} "
        f"elements={dispatched_input.numel()} nan_elements={source_nan}",
        flush=True,
    )

    recv_counts = (
        a2a_splits.reshape(rank_size, num_local_experts)
        .sum(dim=1)
        .cpu()
        .tolist()
    )
    slots = staging.view(rank_size, peer_capacity, hidden)
    for source_rank, count_value in enumerate(recv_counts):
        count = int(count_value)
        slot = slots[source_rank, :count]
        if count:
            nan_mask = torch.isnan(slot)
            nan_elements = int(nan_mask.sum().item())
            all_nan_rows = int(nan_mask.all(dim=1).sum().item())
        else:
            nan_elements = 0
            all_nan_rows = 0
        owner = "self" if source_rank == rank else "remote"
        print(
            f"[STAGING] rank={rank} slot_source={source_rank} owner={owner} "
            f"rows={count} elements={count * hidden} "
            f"nan_elements={nan_elements} all_nan_rows={all_nan_rows}",
            flush=True,
        )


@triton.jit(do_not_specialize=["rank"])
def kernel_udma_dispatch_exchange(
    dispatched_input_ptr,
    staging_ptr,
    splits_ptr,
    rank,
    peer_capacity,
    RANK_SIZE: tl.constexpr,
    E: tl.constexpr,
    META_SIZE: tl.constexpr,
    D: tl.constexpr,
    UDMA_CHUNK_ROWS: tl.constexpr,
    COMM_BLOCK_N: tl.constexpr,
    COMM_BLOCK_D: tl.constexpr,
):
    """Bulk UDMA exchange into source-major symmetric staging.

    staging layout on every PE is ``[source_rank, peer_capacity, D]``.  Source
    rank ``p`` writes exactly one contiguous segment to slot ``p`` on every
    remote destination.  This gives each destination/source pair a unique
    address range while keeping one UDMA request per peer.
    """
    actual_sub_vec_num = sub_vec_num()
    ncore = tl.num_programs(0) * actual_sub_vec_num // 2
    pid = tl.program_id(0) * actual_sub_vec_num // 2
    global_vec_id = pid * actual_sub_vec_num + sub_vec_id()
    meta_idx = tl.arange(0, META_SIZE)

    # Phase 1a: one physical core owns each remote destination and submits one
    # contiguous UDMA request.  The source layout is already rank-major.
    if global_vec_id % 2 == 0:
        for target_rank in range(pid, RANK_SIZE, ncore):
            target_begin = target_rank * E
            target_end = target_begin + E
            peer_count_values = tl.load(
                splits_ptr + meta_idx,
                mask=(meta_idx >= target_begin) & (meta_idx < target_end),
                other=0,
            )
            peer_count = tl.sum(peer_count_values, axis=0)
            prefix_values = tl.load(
                splits_ptr + meta_idx,
                mask=meta_idx < target_begin,
                other=0,
            )
            send_off = tl.sum(prefix_values, axis=0)
            if target_rank != rank and peer_count > 0:
                # ACL SHMEM limits one UDMA put request to 256 MiB.  A
                # peer bucket can exceed that limit for large D/N; issuing
                # one oversized request silently leaves the remote slot
                # unchanged on A5.  Keep each request below the documented
                # limit and preserve the contiguous source/destination
                # mapping across chunks.
                for chunk_begin in range(0, peer_count, UDMA_CHUNK_ROWS):
                    chunk_rows = tl.minimum(
                        peer_count - chunk_begin, UDMA_CHUNK_ROWS
                    )
                    libshmem_device.putmem(
                        staging_ptr + rank * peer_capacity * D + chunk_begin * D,
                        dispatched_input_ptr + (send_off + chunk_begin) * D,
                        chunk_rows * D * 2,
                        target_rank,
                    )

    # Phase 1b: UDMA cannot target local symmetric memory.  Reuse the even
    # vector sub-cores that submit UDMA requests to copy the self segment via
    # MTE as well.  On the current A5 UDMA-engine path, the odd-class copy
    # produced no stores while this even class completed every remote put;
    # assigning both phases here keeps the self slot on the active path.
    self_begin = rank * E
    self_values = tl.load(
        splits_ptr + meta_idx,
        mask=(meta_idx >= self_begin) & (meta_idx < self_begin + E),
        other=0,
    )
    self_count = tl.sum(self_values, axis=0)
    self_prefix_values = tl.load(
        splits_ptr + meta_idx,
        mask=meta_idx < self_begin,
        other=0,
    )
    self_send_off = tl.sum(self_prefix_values, axis=0)
    if global_vec_id % 2 == 0:
        self_tiles = tl.cdiv(self_count, COMM_BLOCK_N)
        total_self_tasks = self_tiles * tl.cdiv(D, COMM_BLOCK_D)
        for task in range(pid, total_self_tasks, ncore):
            tile_n = task // tl.cdiv(D, COMM_BLOCK_D)
            tile_d = task % tl.cdiv(D, COMM_BLOCK_D)
            ns = tile_n * COMM_BLOCK_N + tl.arange(0, COMM_BLOCK_N)
            ds = tile_d * COMM_BLOCK_D + tl.arange(0, COMM_BLOCK_D)
            mask = (ns < self_count)[:, None] & (ds < D)[None, :]
            src = (self_send_off + ns)[:, None] * D + ds[None, :]
            dst = (rank * peer_capacity + ns)[:, None] * D + ds[None, :]
            data = tl.load(dispatched_input_ptr + src, mask=mask, other=0.0)
            tl.store(staging_ptr + dst, data, mask=mask)

    # This kernel executes on vector sub-cores.  The full-core barrier waits for
    # cube-core participants that do not enter this path on A5 and deadlocks.
    # The vector-only collective still completes every remote put and local
    # self-copy before any PE starts reading its staging slots.
    libshmem_device.barrier_all_vec()

    # A separate kernel performs the local reorder.  Keeping this launch
    # boundary makes exchange and reorder independently visible in msprof.


@triton.jit
def kernel_dispatch_expert_reorder(
    out_ptr,
    staging_ptr,
    a2a_splits_ptr,
    peer_capacity,
    RANK_SIZE: tl.constexpr,
    E: tl.constexpr,
    META_SIZE: tl.constexpr,
    MAX_N_TILES: tl.constexpr,
    TILES_PER_TASK: tl.constexpr,
    D: tl.constexpr,
    COMM_BLOCK_N: tl.constexpr,
    COMM_BLOCK_D: tl.constexpr,
):
    """Local MTE reorder from [source][expert] to [expert][source]."""
    pid = tl.program_id(0)
    nprograms = tl.num_programs(0)
    num_buckets = RANK_SIZE * E
    meta_idx = tl.arange(0, META_SIZE)
    num_tile_groups = tl.cdiv(MAX_N_TILES, TILES_PER_TASK)
    num_tasks = num_buckets * num_tile_groups
    for task in range(pid, num_tasks, nprograms):
        bucket = task // num_tile_groups
        tile_group = task % num_tile_groups
        src_rank = bucket // E
        expert = bucket % E
        count = tl.load(a2a_splits_ptr + src_rank * E + expert)
        first_tile = tile_group * TILES_PER_TASK
        if first_tile * COMM_BLOCK_N < count:
            src_expert_values = tl.load(
                a2a_splits_ptr + src_rank * E + meta_idx,
                mask=meta_idx < expert,
                other=0,
            )
            staging_off = tl.sum(src_expert_values, axis=0)

            recv_src = meta_idx % RANK_SIZE
            recv_expert = meta_idx // RANK_SIZE
            output_linear = expert * RANK_SIZE + src_rank
            output_values = tl.load(
                a2a_splits_ptr + recv_src * E + recv_expert,
                mask=meta_idx < output_linear,
                other=0,
            )
            output_off = tl.sum(output_values, axis=0)

            for tile_in_group in range(0, TILES_PER_TASK):
                tile = first_tile + tile_in_group
                ns = tile * COMM_BLOCK_N + tl.arange(0, COMM_BLOCK_N)
                for d0 in range(0, D, COMM_BLOCK_D):
                    ds = d0 + tl.arange(0, COMM_BLOCK_D)
                    mask = ((tile < MAX_N_TILES)
                            & (ns[:, None] < count)
                            & (ds[None, :] < D))
                    src = (src_rank * peer_capacity + staging_off + ns)[:, None] * D + ds[None, :]
                    dst = (output_off + ns)[:, None] * D + ds[None, :]
                    data = tl.load(staging_ptr + src, mask=mask, other=0.0)
                    tl.store(out_ptr + dst, data, mask=mask)


def _max_n_tiles_from_a2a_splits_all(a2a_splits_all, comm_block_n):
    max_bucket_count = int(a2a_splits_all.max().item()) if a2a_splits_all.numel() else 0
    return max(1, (max_bucket_count + comm_block_n - 1) // comm_block_n)


def _dispatch_tiles_per_task(max_n_tiles):
    """Reuse metadata while retaining at least 64 groups for the hot bucket.

    The 64-group target is an A2 scheduling choice, not part of the operator
    contract.  Keeping the policy here makes the transport/kernel interface
    stable and lets A5 replace the policy without changing callers.
    """
    max_group = min(64, max_n_tiles // 64)
    if max_group < 2:
        return 1
    return 1 << (max_group.bit_length() - 1)


def launch_udma_dispatch(dispatched_input, splits, a2a_splits, a2a_splits_all,
                         out, staging, rank, rank_size, num_local_experts,
                         peer_capacity, max_n_tiles, comm_block_n,
                         comm_block_d, trace=False, validate_staging=False):
    """Launch bounded-bulk-put-per-peer UDMA Dispatch plus local MTE reorder."""
    D_dim = dispatched_input.shape[1]
    R = rank_size
    E = num_local_experts
    tiles_per_task = _dispatch_tiles_per_task(max_n_tiles)
    # shmem_device_udma documents a 256 MiB maximum per put request.  Use the
    # largest whole-row chunk that stays within that limit for this D.
    udma_chunk_rows = max(1, (256 * 1024 * 1024) // (D_dim * 2))

    aicore_num = NPUUtils().get_aicore_num()
    vector_core_num = NPUUtils().get_aivector_core_num()

    if trace:
        _trace_stage(rank, "udma_exchange_launch_begin")
    kernel_udma_dispatch_exchange[aicore_num, 1, 1](
        dispatched_input,
        staging,
        splits,
        rank,
        peer_capacity,
        RANK_SIZE=R,
        E=E,
        META_SIZE=triton.next_power_of_2(R * E),
        D=D_dim,
        UDMA_CHUNK_ROWS=udma_chunk_rows,
        COMM_BLOCK_N=comm_block_n,
        COMM_BLOCK_D=comm_block_d,
    )
    if trace:
        _trace_stage(rank, "udma_exchange_launch_returned")
    if validate_staging:
        _trace_stage(rank, "udma_exchange_validation_sync_begin")
        torch.npu.synchronize()
        _trace_stage(rank, "udma_exchange_validation_sync_returned")
        print(
            f"[STAGING] rank={rank} aicore_num={aicore_num} "
            f"vector_core_num={vector_core_num} peer_capacity={peer_capacity}",
            flush=True,
        )
        _report_dispatch_staging(
            dispatched_input, staging, a2a_splits, rank, R, E,
            peer_capacity,
        )
    kernel_dispatch_expert_reorder[vector_core_num, 1, 1](
        out,
        staging,
        a2a_splits,
        peer_capacity,
        RANK_SIZE=R,
        E=E,
        META_SIZE=triton.next_power_of_2(R * E),
        MAX_N_TILES=max_n_tiles,
        TILES_PER_TASK=tiles_per_task,
        D=D_dim,
        COMM_BLOCK_N=comm_block_n,
        COMM_BLOCK_D=comm_block_d,
    )
    if trace:
        _trace_stage(rank, "expert_reorder_launch_returned")


def generate_random_exp_indices(token_num, total_num_experts, topk, drop_ratio=0.0):
    """Generate random expert routing indices, mirroring NVIDIA test_ep_ll_a2a.py.

    Returns (token_num, topk) int64 tensor on CPU.
    """
    exp_indices = []
    exp_list = list(range(total_num_experts))
    for tid in range(token_num):
        top_selected = random.sample(exp_list, topk)
        for i, _ in enumerate(top_selected):
            if random.uniform(0, 1) < drop_ratio:
                top_selected[i] = total_num_experts  # dropped token sentinel
        exp_indices.append(top_selected)
    return torch.tensor(exp_indices, dtype=torch.int64)


def generate_hot_exp_indices(token_num, total_num_experts, topk, target_expert=0):
    """Route every choice to one global expert to stress a single hot bucket."""
    target_expert = int(target_expert) % total_num_experts
    return torch.full((token_num, topk), target_expert, dtype=torch.int64)


def generate_skewed_exp_indices(token_num, total_num_experts, topk, target_expert=0):
    """Route one choice per token to a hotspot and keep top-k experts unique."""
    if topk > total_num_experts:
        raise ValueError(
            f"topk={topk} cannot be unique with total_num_experts={total_num_experts}"
        )
    target_expert = int(target_expert) % total_num_experts
    other_experts = [expert for expert in range(total_num_experts) if expert != target_expert]
    routing = []
    for _ in range(token_num):
        selected = [target_expert]
        selected.extend(random.sample(other_experts, topk - 1))
        random.shuffle(selected)
        routing.append(selected)
    return torch.tensor(routing, dtype=torch.int64)


def torch_moe_a2a_dispatch(dispatched_input, splits_cpu, a2a_splits_cpu, ep_size,
                           ep_group, num_local_experts, trace=False):
    """EP-MoE forward dispatch golden with precomputed metadata.

    Args:
        dispatched_input: (send_tokens, D) input already ordered by expert routing.
        splits_cpu: (ep_size * num_local_experts,) send counts in rank-major order.
        a2a_splits_cpu: (ep_size * num_local_experts,) recv counts in rank-major order.
        ep_size: expert-parallel world size.
        ep_group: process group for expert-parallel communication.
        num_local_experts: experts per rank.

    Returns:
        permute_a2a_expert_input: (total_recv, D) tokens in expert-major order
            (outer loop: local experts, inner loop: source ranks).
    """
    hidden = dispatched_input.shape[1]
    num_recv_tokens = int(a2a_splits_cpu.sum().item())
    a2a_expert_input = torch.empty(
        (num_recv_tokens, hidden), dtype=dispatched_input.dtype, device=dispatched_input.device,
    )
    if trace:
        _trace_stage(dist.get_rank(), "golden_all_to_all_begin")
    dist.all_to_all_single(
        a2a_expert_input, dispatched_input,
        output_split_sizes=a2a_splits_cpu.reshape(ep_size, -1).sum(dim=-1).tolist(),
        input_split_sizes=splits_cpu.reshape(ep_size, -1).sum(dim=-1).tolist(),
        group=ep_group,
    )
    if trace:
        _trace_stage(dist.get_rank(), "golden_all_to_all_returned")

    # Expert-major reorder: (rank, expert) -> (expert, rank)
    inputs_list = torch.split(a2a_expert_input, a2a_splits_cpu.tolist())
    outputs_list = []
    for local_expert in range(num_local_experts):
        for src_rank in range(ep_size):
            outputs_list.append(inputs_list[src_rank * num_local_experts + local_expert])
    permute_a2a_expert_input = torch.cat(outputs_list, dim=0)
    return permute_a2a_expert_input


def make_dispatched_input(mlp_input, scatter_index, start_idx, end_idx):
    """Materialize the exact pre-communication tensor from torch_golden.py.

    scatter_index maps each flattened (token, top-k choice) row to its position
    in the rank-major permuted sequence.  The UDMA kernel below still starts at
    that intermediate boundary; keeping this operation in the candidate recipe
    makes its public semantics match the benchmark without changing the
    original tutorial.
    """
    repeated_input = mlp_input.unsqueeze(1).repeat(
        1, scatter_index.shape[1], 1).view(-1, mlp_input.shape[-1])
    dispatched_input = torch.empty_like(repeated_input)
    dispatched_input[scatter_index.flatten()] = repeated_input
    return dispatched_input[start_idx:end_idx]


def torch_golden_dispatch(start_idx, end_idx, splits_cpu, a2a_splits_cpu,
                          mlp_input, scatter_index, ep_size, ep_group,
                          num_local_experts, trace=False):
    """Exact Dispatch contract from dispatch_and_combine_docs/torch_golden.py."""
    dispatched_input = make_dispatched_input(
        mlp_input, scatter_index, start_idx, end_idx)
    return torch_moe_a2a_dispatch(
        dispatched_input, splits_cpu, a2a_splits_cpu,
        ep_size, ep_group, num_local_experts, trace=trace)


def udma_dispatch_recipe(start_idx, end_idx, mlp_input, scatter_index,
                         splits, a2a_splits, a2a_splits_all, out,
                         staging, rank, rank_size, num_local_experts,
                         peer_capacity, max_n_tiles, comm_block_n,
                         comm_block_d, trace=False, validate_staging=False):
    """Full candidate recipe: pre-permute, bulk UDMA, local reorder."""
    dispatched_input = make_dispatched_input(
        mlp_input, scatter_index, start_idx, end_idx)
    launch_udma_dispatch(
        dispatched_input, splits, a2a_splits, a2a_splits_all,
        out, staging, rank, rank_size, num_local_experts, peer_capacity,
        max_n_tiles, comm_block_n, comm_block_d, trace=trace,
        validate_staging=validate_staging)



def _init_aclshmem(rank, world_size):
    """Initialize ACL symmetric shared memory environment."""
    ret = ash.set_conf_store_tls(False, "")
    if ret != 0:
        raise ValueError("[ERROR] set_conf_store_tls failed")
    attributes = ash.InitAttr()
    attributes.my_rank = rank
    attributes.n_ranks = world_size
    attributes.local_mem_size = g_ash_size
    attributes.ip_port = G_IP_PORT
    attributes.option_attr.data_op_engine_type = ash.OpEngineType.UDMA
    ret = ash.aclshmem_init(attributes)
    if ret != 0:
        raise ValueError("[ERROR] aclshmem_init failed")


def _make_data(token_num, hidden, num_experts, topk, rank, route_mode="random", dtype=torch.bfloat16):
    """Generate a single test case.

    Mirrors NVIDIA test_ep_ll_a2a._make_data.

    Args:
        token_num: number of tokens on this rank (N).
        hidden: hidden dimension (D).
        num_experts: total global experts (= ep_size * num_local_experts).
        topk: number of experts each token is routed to.
        rank: current rank (for seed-offset reproducible data).
        route_mode: "random" for normal random routing, "hot" for one hot bucket.
        dtype: tensor data type.

    Returns:
        mlp_input: (N, D) on NPU.
        routing: (N, topk) int64 on CPU.
        topk_weights: (N, topk) float32 on CPU (softmax-normalized).
    """
    # Deterministic per-rank seed offset
    gen_in = torch.Generator(device='cpu').manual_seed(1000 + rank)
    mlp_input = torch.randn(token_num, hidden, dtype=torch.float32, generator=gen_in).to(dtype)

    if route_mode == "random":
        routing = generate_random_exp_indices(token_num, num_experts, topk)
    elif route_mode == "hot":
        routing = generate_hot_exp_indices(token_num, num_experts, topk, target_expert=0)
    elif route_mode == "skewed":
        routing = generate_skewed_exp_indices(token_num, num_experts, topk, target_expert=0)
    else:
        raise ValueError(f"Unsupported route_mode: {route_mode}")

    weight = torch.randn(token_num, topk, dtype=torch.float32)
    weight = torch.nn.functional.softmax(weight, dim=1)

    return mlp_input, routing, weight


def _verify_across_ranks(golden, candidate, pe, world_size, rtol=1e-3, atol=1e-3):
    """Check numerical accuracy and all-gather pass/fail across ranks.

    Returns True if all ranks passed.
    """
    passed = torch.tensor([1], dtype=torch.int32).npu()
    error_msg = ""
    try:
        torch.testing.assert_close(golden, candidate, rtol=rtol, atol=atol)
    except AssertionError as e:
        passed[0] = 0
        error_msg = str(e)

    all_passed = [torch.zeros(1, dtype=torch.int32).npu() for _ in range(world_size)]
    dist.all_gather(all_passed, passed)

    # Rank-sequential print to avoid interleaved output
    for rank_id in range(world_size):
        if pe == rank_id:
            if all_passed[rank_id].item() == 1:
                print(f"  {GREEN}[PASS]{RESET} Rank {pe}: matches golden.", flush=True)
            else:
                print(f"  {RED}[FAIL]{RESET} Rank {pe}: mismatch.\n"
                      f"    Details: {error_msg[:500]}", flush=True)
        dist.barrier()

    return all(r.item() == 1 for r in all_passed)


def _distributed_max_rank_times_ms(local_times_ms, world_size):
    """Return per-iteration distributed latency as max wall time across ranks."""
    local = torch.tensor(local_times_ms, dtype=torch.float32).npu()
    gathered = [torch.empty_like(local) for _ in range(world_size)]
    dist.all_gather(gathered, local)
    return torch.stack([row.cpu() for row in gathered], dim=0).max(dim=0).values


def _time_summary_ms(times_ms):
    return {
        "mean": float(times_ms.mean().item()),
        "median": float(times_ms.median().item()),
        "min": float(times_ms.min().item()),
        "max": float(times_ms.max().item()),
    }


def run_test_distributed():
    """Main test entry: shape sweep dispatch verification.

    Architecture mirrors NVIDIA test_ep_ll_a2a:
      _make_data -> torch_moe_a2a_dispatch (golden) -> moe_a2a_dispatch_inline_offsets_consumer_local_bypass (candidate) -> verify.
    """
    pe = dist.get_rank()
    world_size = dist.get_world_size()
    ep_size = world_size
    ep_group = None  # default group == world

    _init_aclshmem(pe, world_size)
    case_speedups = []

    # Build the Cartesian sweep of (route_mode, N, topk, E)
    test_cases = []
    for route_mode in ROUTE_MODES:
        for n_val in N_LIST:
            for topk in TOPK_LIST:
                for e_val in NUM_LOCAL_EXPERTS_LIST:
                    test_cases.append((route_mode, n_val, topk, e_val))
    total_cases = len(test_cases)
    if pe == 0:
        print(f"{BOLD}[START]{RESET} MoE A2A dispatch sweep ({total_cases} cases) on "
              f"world_size={world_size}, D={HIDDEN_SIZE}, dtype=bfloat16, route_modes={ROUTE_MODES}, "
              f"warmup={PROFILE_WARMUP}, iters={PROFILE_ITERS}, "
              f"transport=UDMA, candidate=bulk_peer_staging", flush=True)

    COMM_BLOCK_N = int(os.environ.get("MOE_COMM_BLOCK_N", "64"))
    COMM_BLOCK_D = int(os.environ.get("MOE_COMM_BLOCK_D", "256"))
    for case_idx, (route_mode, N, topk, E) in enumerate(test_cases):
        dist.barrier()
        num_experts = ep_size * E

        if pe == 0:
            print(f"\n{BOLD}Case {case_idx + 1}/{total_cases}:{RESET} N={N}, topk={topk}, "
                  f"E={E}, D={HIDDEN_SIZE}, ep={ep_size}, route={route_mode}, "
                  f"transport=UDMA", flush=True)

        dtype = torch.bfloat16

        # ---- 1. Generate deterministic data (identical across A/B files) ----
        # Keep the routing stream fixed across adjacent N values so an N-boundary
        # sweep changes shape rather than changing shape and routing together.
        # Each rank still has a distinct, deterministic route stream.
        case_seed = ROUTE_SEED + pe
        random.seed(case_seed)
        torch.manual_seed(case_seed)
        mlp_input, routing, _ = _make_data(
            N, HIDDEN_SIZE, num_experts, topk, pe, route_mode, dtype)
        mlp_input = mlp_input.npu()

        # ---- 2. Pre-compute host-side splits and scatter_index ----
        splits_cpu = torch.bincount(routing.flatten(), minlength=num_experts).to(torch.int32)
        splits = splits_cpu.npu()

        # scatter_index is the inverse stable-sort permutation required by the
        # benchmark: original flattened branch -> rank-major permuted position.
        _, index_choosed = routing.flatten().sort(stable=True)
        scatter_index_cpu = torch.empty(N * topk, dtype=torch.int64)
        scatter_index_cpu[index_choosed] = torch.arange(N * topk, dtype=torch.int64)
        scatter_index = scatter_index_cpu.reshape(N, topk).npu()
        start_idx = 0
        end_idx = int(splits_cpu.sum().item())

        # ---- 3. Gather all send counts and derive receive-count metadata ----
        # splits_all[src, dest, expert] contains the number of tokens that src
        # sends to one local expert on dest. Transpose it to the layout consumed
        # by the golden and Triton launcher: [dest, src, expert].
        rows = [torch.empty_like(splits) for _ in range(ep_size)]
        dist.all_gather(rows, splits, group=ep_group)
        splits_all = torch.stack(rows).reshape(ep_size, ep_size, E)
        a2a_splits_all = (
            splits_all.permute(1, 0, 2).contiguous().reshape(ep_size, num_experts)
        )
        a2a_splits = a2a_splits_all[pe].contiguous()

        max_n_tiles = _max_n_tiles_from_a2a_splits_all(a2a_splits_all, COMM_BLOCK_N)
        peer_capacity = max(
            1,
            int(a2a_splits_all.reshape(ep_size, ep_size, E).sum(-1).max().item()),
        )
        a2a_splits_cpu = a2a_splits.cpu()
        if pe == 0:
            print(
                f"  max_n_tiles={max_n_tiles}, "
                f"tiles_per_task={_dispatch_tiles_per_task(max_n_tiles)}, "
                f"peer_capacity={peer_capacity}, "
                f"block_n={COMM_BLOCK_N}, block_d={COMM_BLOCK_D}",
                flush=True,
            )

        # Sanity: send total must equal N*topk (no token dropping)
        assert int(splits_cpu.sum().item()) == N * topk, \
            f"Rank {pe}: splits sum {splits_cpu.sum()} != N*topk {N*topk}"

        # ---- 4. Golden: 5 warmups + 50 measured full-recipe iterations ----
        golden = None
        for warmup_idx in range(PROFILE_WARMUP):
            trace_first = TRACE_STAGES and warmup_idx == 0
            if trace_first:
                _trace_stage(pe, "golden_warmup_barrier_begin")
            dist.barrier()
            if trace_first:
                _trace_stage(pe, "golden_warmup_barrier_returned")
            torch.npu.synchronize()
            if trace_first:
                _trace_stage(pe, "golden_warmup_pre_sync_returned")
            golden = torch_golden_dispatch(
                start_idx, end_idx, splits_cpu, a2a_splits_cpu,
                mlp_input, scatter_index, ep_size, ep_group, E,
                trace=trace_first)
            torch.npu.synchronize()
            if trace_first:
                _trace_stage(pe, "golden_warmup_post_sync_returned")

        golden_start_events = [
            torch.npu.Event(enable_timing=True)
            for _ in range(PROFILE_ITERS)
        ]
        golden_end_events = [
            torch.npu.Event(enable_timing=True)
            for _ in range(PROFILE_ITERS)
        ]
        golden_host_local_ms = []
        for iter_idx in range(PROFILE_ITERS):
            dist.barrier()
            torch.npu.synchronize()
            golden_start_events[iter_idx].record()
            start_time = time.perf_counter()
            golden = torch_golden_dispatch(
                start_idx, end_idx, splits_cpu, a2a_splits_cpu,
                mlp_input, scatter_index, ep_size, ep_group, E)
            golden_end_events[iter_idx].record()
            torch.npu.synchronize()
            golden_host_local_ms.append((time.perf_counter() - start_time) * 1000.0)
        golden_event_local_ms = [
            start.elapsed_time(end)
            for start, end in zip(golden_start_events, golden_end_events)
        ]
        assert golden is not None

        # ---- 5. Candidate: 5 warmups + 50 measured launcher iterations ----
        total_recv = int(a2a_splits.sum().item())
        staging = ash.aclshmem_create_tensor(
            [ep_size * peer_capacity * HIDDEN_SIZE], dtype=dtype, device_id=pe,
        )
        _trace_stage(pe, "candidate_symmetric_staging_created")
        out = torch.empty(
            (total_recv, HIDDEN_SIZE), dtype=dtype, device=mlp_input.device)
        staging.fill_(float("nan"))
        out.fill_(float("nan"))
        torch.npu.synchronize()

        for warmup_idx in range(PROFILE_WARMUP):
            trace_first = TRACE_STAGES and warmup_idx == 0
            validate_first = VALIDATE_STAGING and warmup_idx == 0
            if trace_first:
                _trace_stage(pe, "candidate_warmup_barrier_begin")
            dist.barrier()
            if trace_first:
                _trace_stage(pe, "candidate_warmup_barrier_returned")
            torch.npu.synchronize()
            if trace_first:
                _trace_stage(pe, "candidate_warmup_pre_sync_returned")
            udma_dispatch_recipe(
                start_idx, end_idx, mlp_input, scatter_index,
                splits, a2a_splits, a2a_splits_all, out,
                staging, pe, ep_size, E, peer_capacity, max_n_tiles,
                COMM_BLOCK_N, COMM_BLOCK_D, trace=trace_first,
                validate_staging=validate_first)
            torch.npu.synchronize()
            if trace_first:
                _trace_stage(pe, "candidate_warmup_post_sync_returned")

        candidate_start_events = [
            torch.npu.Event(enable_timing=True)
            for _ in range(PROFILE_ITERS)
        ]
        candidate_end_events = [
            torch.npu.Event(enable_timing=True)
            for _ in range(PROFILE_ITERS)
        ]
        candidate_host_local_ms = []
        for iter_idx in range(PROFILE_ITERS):
            dist.barrier()
            torch.npu.synchronize()
            candidate_start_events[iter_idx].record()
            start_time = time.perf_counter()
            udma_dispatch_recipe(
                start_idx, end_idx, mlp_input, scatter_index,
                splits, a2a_splits, a2a_splits_all, out,
                staging, pe, ep_size, E, peer_capacity, max_n_tiles,
                COMM_BLOCK_N, COMM_BLOCK_D)
            candidate_end_events[iter_idx].record()
            torch.npu.synchronize()
            candidate_host_local_ms.append((time.perf_counter() - start_time) * 1000.0)

        candidate_event_local_ms = [
            start.elapsed_time(end)
            for start, end in zip(candidate_start_events, candidate_end_events)
        ]
        golden_dist_ms = _distributed_max_rank_times_ms(golden_event_local_ms, world_size)
        candidate_dist_ms = _distributed_max_rank_times_ms(candidate_event_local_ms, world_size)
        golden_host_dist_ms = _distributed_max_rank_times_ms(
            golden_host_local_ms, world_size)
        candidate_host_dist_ms = _distributed_max_rank_times_ms(
            candidate_host_local_ms, world_size)
        golden_stats = _time_summary_ms(golden_dist_ms)
        candidate_stats = _time_summary_ms(candidate_dist_ms)
        golden_host_stats = _time_summary_ms(golden_host_dist_ms)
        candidate_host_stats = _time_summary_ms(candidate_host_dist_ms)
        # The synchronized host boundary is authoritative for a full recipe
        # containing Torch launches, HCCL, UDMA and cross-rank barriers. NPU
        # Events remain useful diagnostics but are stream-local measurements.
        speedup = golden_host_stats["mean"] / candidate_host_stats["mean"]
        event_speedup = golden_stats["mean"] / candidate_stats["mean"]
        if pe == 0:
            case_speedups.append(speedup)
            print(
                f"  [PERF recipe] metric=host_wall_clock, max-rank mean: "
                f"golden={golden_host_stats['mean']:.4f} ms, "
                f"udma={candidate_host_stats['mean']:.4f} ms, "
                f"speedup={speedup:.3f}x; "
                f"median: golden={golden_host_stats['median']:.4f} ms, "
                f"triton={candidate_host_stats['median']:.4f} ms; "
                f"range: golden=[{golden_host_stats['min']:.4f}, "
                f"{golden_host_stats['max']:.4f}] ms, "
                f"triton=[{candidate_host_stats['min']:.4f}, "
                f"{candidate_host_stats['max']:.4f}] ms",
                flush=True,
            )
            print(
                f"  [PERF device recipe] metric=npu_event, max-rank mean: "
                f"golden={golden_stats['mean']:.4f} ms, "
                f"udma={candidate_stats['mean']:.4f} ms, "
                f"speedup={event_speedup:.3f}x; "
                f"median: golden={golden_stats['median']:.4f} ms, "
                f"triton={candidate_stats['median']:.4f} ms; "
                f"range: golden=[{golden_stats['min']:.4f}, "
                f"{golden_stats['max']:.4f}] ms, "
                f"triton=[{candidate_stats['min']:.4f}, "
                f"{candidate_stats['max']:.4f}] ms",
                flush=True,
            )

        dist.barrier()

        # ---- 6. Verify ----
        all_passed_flag = _verify_across_ranks(golden, out, pe, world_size)

        ash.aclshmem_free_tensor(staging)

        if not all_passed_flag:
            _ = ash.aclshmem_finialize()
            raise AssertionError(f"Sweep failed at case: route={route_mode}, N={N}, topk={topk}, E={E}")

    _ = ash.aclshmem_finialize()
    if pe == 0:
        if case_speedups:
            geomean_speedup = math.exp(sum(math.log(x) for x in case_speedups) / len(case_speedups))
            print(f"\n[PERF SUMMARY] cases={len(case_speedups)}, geometric_mean_speedup={geomean_speedup:.3f}x")
        print(f"\n{GREEN}[SUCCESS]{RESET} All {total_cases} MoE A2A dispatch cases verified.")


if __name__ == "__main__":
    local_pe = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_pe)
    dist.init_process_group(backend="hccl", rank=local_pe)
    world_size = dist.get_world_size()

    print(f"[INFO] Rank {local_pe} of {world_size} initialized")
    dist.barrier()
    run_test_distributed()
