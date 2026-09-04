# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Benchmark-aligned MTE MoE Dispatch correctness/performance baseline.

Fuses the EP-MoE forward dispatch cross-rank exchange (symmetric-memory all-to-all)
plus the expert-major reorder into a single pure-Vector Triton Distributed kernel on
Ascend 910B. Phase 1 fuses ONLY the symmem a2a + expert-major reorder; the pre-permute
(repeat + scatter_index gather + slice) stays in torch and feeds the kernel as
`dispatched_input`.

Reference: tutorials/ascend/04-ascend-reverse-all2all.py for Vector-Core launch,
pid%2 role split, dl.wait/dl.notify handshake, and dl.symm_at remote store patterns.
This implementation keeps BLOCK_D=256 and inline offsets, skips producer writes for
self-destination buckets, and lets the underutilized consumer copy those tokens
directly from dispatched_input to out. Remote buckets retain wait/notify.

Run: torchrun --nproc-per-node=2 --standalone tutorials/ascend/09-ascend-dispatch-all2all/09-ascend-dispatch-all2all-mte.py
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

if PROFILE_WARMUP < 0:
    raise ValueError(f"MOE_PROFILE_WARMUP must be >= 0, got {PROFILE_WARMUP}")
if PROFILE_ITERS <= 0:
    raise ValueError(f"MOE_PROFILE_ITERS must be > 0, got {PROFILE_ITERS}")


@triton.jit(do_not_specialize=["rank", "signal_val"])
def kernel_moe_a2a_dispatch_inline_offsets_consumer_local_bypass(
    dispatched_input_ptr,
    out_ptr,
    peer_mem_ptr,
    signal_mem_ptr,
    splits_ptr,
    a2a_splits_ptr,
    a2a_splits_all_ptr,
    rank,
    signal_val,
    RANK_SIZE: tl.constexpr,
    E: tl.constexpr,
    META_SIZE: tl.constexpr,
    MAX_N_TILES: tl.constexpr,
    TILES_PER_TASK: tl.constexpr,
    D: tl.constexpr,
    COMM_BLOCK_N: tl.constexpr,
    COMM_BLOCK_D: tl.constexpr,
):
    """Pure-Vector producer-consumer MoE A2A dispatch + expert-major reorder.

    peer_mem and out alias the same final symmetric expert-major buffer. Remote
    producers write final slots, and consumers only wait for readiness instead
    of copying the complete tile a second time.

    signal_mem has one int64 slot per (src_rank, local_expert, n_tile), spaced 8
    int64 elements apart (64-byte aligned). Remote producers store one N tile,
    fence, then notify(signal_val); remote consumers wait before consuming the
    symmetric data. Self-rank tiles bypass peer_mem and need no signal.
    """
    ncore = tl.num_programs(axis=0)
    pid = tl.program_id(axis=0)

    # Vector-Core launch: even pids = Producer, odd pids = Consumer.
    role = pid % 2
    logical_core_id = pid // 2

    num_buckets = RANK_SIZE * E
    # Keep one tile per task for balanced buckets so the common case retains
    # maximum cross-core parallelism.  For a large skewed bucket, one task
    # processes a bounded group of adjacent tiles: this reuses bucket metadata
    # and reduces the rectangular empty-slot scan by TILES_PER_TASK without
    # serializing the whole hot bucket onto one core.
    num_tile_groups = tl.cdiv(MAX_N_TILES, TILES_PER_TASK)
    num_tile_slots = num_buckets * num_tile_groups

    # ===== Producer (even Vector Cores): src = rank =====
    if role == 0:
        n_role_cores = (ncore + 1) // 2
        for tile_slot in range(logical_core_id, num_tile_slots, n_role_cores):
            bucket_id = tile_slot // num_tile_groups
            tile_group = tile_slot % num_tile_groups
            dest_rank = bucket_id // E
            dest_expert = bucket_id % E

            count = tl.load(splits_ptr + dest_rank * E + dest_expert)
            first_tile = tile_group * TILES_PER_TASK
            first_n0 = first_tile * COMM_BLOCK_N

            if first_n0 < count:
                # Self-destination tiles are copied directly by the local
                # consumer. Producers only execute the remote transport path.
                if dest_rank != rank:
                    # tl.arange requires a power-of-two block. META_SIZE pads
                    # realistic expert grids such as R*E=4*160=640 to 1024;
                    # the prefix masks retain the exact logical range.
                    meta_idx = tl.arange(0, META_SIZE)
                    send_linear = dest_rank * E + dest_expert
                    send_counts = tl.load(
                        splits_ptr + meta_idx,
                        mask=meta_idx < send_linear,
                        other=0,
                    )
                    send_off = tl.sum(send_counts, axis=0)

                    recv_linear = dest_expert * RANK_SIZE + rank
                    recv_src = meta_idx % RANK_SIZE
                    recv_expert = meta_idx // RANK_SIZE
                    recv_counts = tl.load(
                        a2a_splits_all_ptr
                        + dest_rank * num_buckets
                        + recv_src * E
                        + recv_expert,
                        mask=meta_idx < recv_linear,
                        other=0,
                    )
                    recv_off = tl.sum(recv_counts, axis=0)

                    remote_peer = dl.symm_at(peer_mem_ptr, dest_rank)
                    for tile_in_group in range(0, TILES_PER_TASK):
                        tile_id = first_tile + tile_in_group
                        n0 = tile_id * COMM_BLOCK_N
                        n_curr = tl.minimum(count - n0, COMM_BLOCK_N)
                        n_offs = tl.arange(0, COMM_BLOCK_N)
                        n_mask = (tile_id < MAX_N_TILES) & (n0 < count) & (n_offs < n_curr)
                        n_idx = tl.where(n_mask, n_offs, 0)

                        for d0 in range(0, D, COMM_BLOCK_D):
                            d_curr = tl.minimum(D - d0, COMM_BLOCK_D)
                            d_offs = tl.arange(0, COMM_BLOCK_D)
                            d_mask = d_offs < d_curr
                            mask = n_mask[:, None] & d_mask[None, :]

                            src_offs = (send_off + n0 + n_idx)[:, None] * D + (d0 + d_offs)[None, :]
                            data = tl.load(dispatched_input_ptr + src_offs, mask=mask, other=0.0)

                            dst_offs = (recv_off + n0 + n_idx)[:, None] * D + (d0 + d_offs)[None, :]
                            tl.store(remote_peer + dst_offs, data, mask=mask)

                        if tile_id < MAX_N_TILES and n0 < count:
                            libshmem_device.fence()
                            slot = ((rank * E + dest_expert) * MAX_N_TILES + tile_id) * 8
                            dl.notify(signal_mem_ptr + slot, dest_rank, signal_val, sig_op="set", comm_scope="intra_node")

    # ===== Consumer (odd Vector Cores): dest = rank =====
    if role == 1:
        n_role_cores = ncore // 2
        for tile_slot in range(logical_core_id, num_tile_slots, n_role_cores):
            bucket_id = tile_slot // num_tile_groups
            tile_group = tile_slot % num_tile_groups
            src_rank = bucket_id // E
            local_expert = bucket_id % E

            count = tl.load(a2a_splits_ptr + src_rank * E + local_expert)
            first_tile = tile_group * TILES_PER_TASK
            first_n0 = first_tile * COMM_BLOCK_N

            if first_n0 < count:
                meta_idx = tl.arange(0, META_SIZE)
                recv_linear = local_expert * RANK_SIZE + src_rank
                recv_src = meta_idx % RANK_SIZE
                recv_expert = meta_idx // RANK_SIZE
                recv_counts = tl.load(
                    a2a_splits_ptr + recv_src * E + recv_expert,
                    mask=meta_idx < recv_linear,
                    other=0,
                )
                recv_off = tl.sum(recv_counts, axis=0)

                send_off = 0
                if src_rank == rank:
                    # Local source: consume dispatched_input directly. This
                    # avoids producer input->peer and consumer peer->UB traffic.
                    send_linear = rank * E + local_expert
                    send_counts = tl.load(
                        splits_ptr + meta_idx,
                        mask=meta_idx < send_linear,
                        other=0,
                    )
                    send_off = tl.sum(send_counts, axis=0)

                for tile_in_group in range(0, TILES_PER_TASK):
                    tile_id = first_tile + tile_in_group
                    n0 = tile_id * COMM_BLOCK_N
                    n_curr = tl.minimum(count - n0, COMM_BLOCK_N)
                    n_offs = tl.arange(0, COMM_BLOCK_N)
                    n_mask = (tile_id < MAX_N_TILES) & (n0 < count) & (n_offs < n_curr)
                    n_idx = tl.where(n_mask, n_offs, 0)

                    if src_rank == rank:
                        for d0 in range(0, D, COMM_BLOCK_D):
                            d_curr = tl.minimum(D - d0, COMM_BLOCK_D)
                            d_offs = tl.arange(0, COMM_BLOCK_D)
                            d_mask = d_offs < d_curr
                            mask = n_mask[:, None] & d_mask[None, :]

                            src_offs = (send_off + n0 + n_idx)[:, None] * D + (d0 + d_offs)[None, :]
                            data = tl.load(dispatched_input_ptr + src_offs, mask=mask, other=0.0)
                            out_offs = (recv_off + n0 + n_idx)[:, None] * D + (d0 + d_offs)[None, :]
                            tl.store(out_ptr + out_offs, data, mask=mask)
                    else:
                        if tile_id < MAX_N_TILES and n0 < count:
                            slot = ((src_rank * E + local_expert) * MAX_N_TILES + tile_id) * 8
                            token = dl.wait(signal_mem_ptr + slot, 1, "sys", "acquire", waitValue=signal_val)
                            local_peer = dl.consume_token(dl.symm_at(peer_mem_ptr, rank), token)
                            # Keep the acquire dependency live. The remote tile is
                            # already in out_ptr, so no full peer_mem -> out copy.
                            first_off = (recv_off + n0) * D
                            first_value = tl.load(local_peer + first_off)
                            tl.store(out_ptr + first_off, first_value)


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


def moe_a2a_dispatch_inline_offsets_consumer_local_bypass(dispatched_input, splits, a2a_splits, a2a_splits_all,
                        out, peer_mem, signal_mem, rank, rank_size,
                        num_local_experts, max_n_tiles,
                        COMM_BLOCK_N, COMM_BLOCK_D,
                        signal_val=1):
    """Launcher for the tiled MoE A2A dispatch + expert-major reorder kernel.

    Passes existing split metadata directly to the kernel. Each active tile
    computes its small send-side and expert-major receive-side exclusive prefix
    in-kernel, avoiding launcher-side tensor operations and temporary offsets.
    max_n_tiles must be the same on every rank because producers use it to
    address remote signal slots.
    """
    D_dim = dispatched_input.shape[1]
    R = rank_size
    E = num_local_experts
    tiles_per_task = _dispatch_tiles_per_task(max_n_tiles)

    vec_num = NPUUtils().get_aivector_core_num()

    kernel_moe_a2a_dispatch_inline_offsets_consumer_local_bypass[vec_num, 1, 1](
        dispatched_input,
        out,
        peer_mem,
        signal_mem,
        splits,
        a2a_splits,
        a2a_splits_all,
        rank,
        signal_val,
        RANK_SIZE=R,
        E=E,
        META_SIZE=triton.next_power_of_2(R * E),
        MAX_N_TILES=max_n_tiles,
        TILES_PER_TASK=tiles_per_task,
        D=D_dim,
        COMM_BLOCK_N=COMM_BLOCK_N,
        COMM_BLOCK_D=COMM_BLOCK_D,
    )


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


def torch_moe_a2a_dispatch(dispatched_input, splits_cpu, a2a_splits_cpu, ep_size, ep_group, num_local_experts):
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
    dist.all_to_all_single(
        a2a_expert_input, dispatched_input,
        output_split_sizes=a2a_splits_cpu.reshape(ep_size, -1).sum(dim=-1).tolist(),
        input_split_sizes=splits_cpu.reshape(ep_size, -1).sum(dim=-1).tolist(),
        group=ep_group,
    )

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
    in the rank-major permuted sequence.  The MTE kernel below still starts at
    that intermediate boundary; keeping this operation in the MTE recipe makes
    its public semantics match the benchmark.
    """
    repeated_input = mlp_input.unsqueeze(1).repeat(
        1, scatter_index.shape[1], 1).view(-1, mlp_input.shape[-1])
    dispatched_input = torch.empty_like(repeated_input)
    dispatched_input[scatter_index.flatten()] = repeated_input
    return dispatched_input[start_idx:end_idx]


def torch_golden_dispatch(start_idx, end_idx, splits_cpu, a2a_splits_cpu,
                          mlp_input, scatter_index, ep_size, ep_group,
                          num_local_experts):
    """Exact Dispatch contract from dispatch_and_combine_docs/torch_golden.py."""
    dispatched_input = make_dispatched_input(
        mlp_input, scatter_index, start_idx, end_idx)
    return torch_moe_a2a_dispatch(
        dispatched_input, splits_cpu, a2a_splits_cpu,
        ep_size, ep_group, num_local_experts)


def mte_dispatch_recipe(start_idx, end_idx, mlp_input, scatter_index,
                        splits, a2a_splits, a2a_splits_all, out,
                        peer_mem, signal_mem, rank, rank_size,
                        num_local_experts, max_n_tiles,
                        comm_block_n, comm_block_d, signal_val):
    """Benchmark-aligned wrapper around the existing MTE communication kernel."""
    dispatched_input = make_dispatched_input(
        mlp_input, scatter_index, start_idx, end_idx)
    moe_a2a_dispatch_inline_offsets_consumer_local_bypass(
        dispatched_input, splits, a2a_splits, a2a_splits_all,
        out, peer_mem, signal_mem, rank, rank_size, num_local_experts,
        max_n_tiles, comm_block_n, comm_block_d,
        signal_val=signal_val)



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
    attributes.option_attr.data_op_engine_type = ash.OpEngineType.MTE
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


def _recipe_bandwidth_metrics(n, topk, hidden, dtype, counts, world_size,
                              golden_mean_ms, candidate_mean_ms):
    """Return route-aware, synchronized recipe bandwidth metrics.

    This is intentionally an end-to-end recipe metric, not a kernel-only
    metric.  ``counts`` is [source, destination, expert], so the remote
    fraction is exact for random, hot, and skewed routing alike.
    """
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
              f"candidate=direct_output", flush=True)

    COMM_BLOCK_N = int(os.environ.get("MOE_COMM_BLOCK_N", "64"))
    COMM_BLOCK_D = int(os.environ.get("MOE_COMM_BLOCK_D", "256"))
    total_candidate_runs = PROFILE_WARMUP + PROFILE_ITERS
    signal_val = 1

    for case_idx, (route_mode, N, topk, E) in enumerate(test_cases):
        dist.barrier()
        num_experts = ep_size * E

        if pe == 0:
            print(f"\n{BOLD}Case {case_idx + 1}/{total_cases}:{RESET} N={N}, topk={topk}, "
                  f"E={E}, D={HIDDEN_SIZE}, ep={ep_size}, route={route_mode}, "
                  f"signals={signal_val}..{signal_val + total_candidate_runs - 1}", flush=True)

        dtype = torch.bfloat16

        # ---- 1. Generate deterministic data (identical across A/B files) ----
        case_seed = ROUTE_SEED + case_idx * 10007 + pe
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
        a2a_splits_cpu = a2a_splits.cpu()
        if pe == 0:
            print(
                f"  max_n_tiles={max_n_tiles}, "
                f"tiles_per_task={_dispatch_tiles_per_task(max_n_tiles)}, "
                f"block_n={COMM_BLOCK_N}, block_d={COMM_BLOCK_D}",
                flush=True,
            )

        # Sanity: send total must equal N*topk (no token dropping)
        assert int(splits_cpu.sum().item()) == N * topk, \
            f"Rank {pe}: splits sum {splits_cpu.sum()} != N*topk {N*topk}"

        # ---- 4. Golden: 5 warmups + 50 measured full-recipe iterations ----
        golden = None
        for _ in range(PROFILE_WARMUP):
            dist.barrier()
            torch.npu.synchronize()
            golden = torch_golden_dispatch(
                start_idx, end_idx, splits_cpu, a2a_splits_cpu,
                mlp_input, scatter_index, ep_size, ep_group, E)
            torch.npu.synchronize()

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
        max_recv = int(a2a_splits_all.sum(dim=-1).max().item())
        peer_mem = ash.aclshmem_create_tensor(
            [max_recv * HIDDEN_SIZE], dtype=dtype, device_id=pe,
        )
        # Candidate A5-friendly layout: remote writes land in the final
        # expert-major buffer.
        out = peer_mem[:total_recv * HIDDEN_SIZE].view(total_recv, HIDDEN_SIZE)
        signal_mem = ash.aclshmem_create_tensor(
            [ep_size * E * max_n_tiles * 8], dtype=torch.int64, device_id=pe,
        )
        signal_mem.fill_(0)
        torch.npu.synchronize()

        for _ in range(PROFILE_WARMUP):
            dist.barrier()
            torch.npu.synchronize()
            mte_dispatch_recipe(
                start_idx, end_idx, mlp_input, scatter_index,
                splits, a2a_splits, a2a_splits_all, out,
                peer_mem, signal_mem, pe, ep_size, E, max_n_tiles,
                COMM_BLOCK_N, COMM_BLOCK_D, signal_val)
            torch.npu.synchronize()
            signal_val += 1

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
            mte_dispatch_recipe(
                start_idx, end_idx, mlp_input, scatter_index,
                splits, a2a_splits, a2a_splits_all, out,
                peer_mem, signal_mem, pe, ep_size, E, max_n_tiles,
                COMM_BLOCK_N, COMM_BLOCK_D, signal_val)
            candidate_end_events[iter_idx].record()
            torch.npu.synchronize()
            candidate_host_local_ms.append((time.perf_counter() - start_time) * 1000.0)
            signal_val += 1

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
        speedup = golden_stats["mean"] / candidate_stats["mean"]
        perf_metrics = _recipe_bandwidth_metrics(
            N, topk, HIDDEN_SIZE, dtype, splits_all, world_size,
            golden_stats["mean"], candidate_stats["mean"])
        if pe == 0:
            case_speedups.append(speedup)
            print(
                f"  [PERF recipe] metric=npu_event, max-rank mean: "
                f"golden={golden_stats['mean']:.4f} ms, "
                f"mte={candidate_stats['mean']:.4f} ms, speedup={speedup:.3f}x; "
                f"median: golden={golden_stats['median']:.4f} ms, "
                f"triton={candidate_stats['median']:.4f} ms; "
                f"range: golden=[{golden_stats['min']:.4f}, {golden_stats['max']:.4f}] ms, "
                f"triton=[{candidate_stats['min']:.4f}, {candidate_stats['max']:.4f}] ms",
                flush=True,
            )
            print(
                f"  [PERF host recipe] metric=host_wall_clock, max-rank mean: "
                f"golden={golden_host_stats['mean']:.4f} ms, "
                f"mte={candidate_host_stats['mean']:.4f} ms; "
                f"median: golden={golden_host_stats['median']:.4f} ms, "
                f"triton={candidate_host_stats['median']:.4f} ms; "
                f"range: golden=[{golden_host_stats['min']:.4f}, "
                f"{golden_host_stats['max']:.4f}] ms, "
                f"triton=[{candidate_host_stats['min']:.4f}, "
                f"{candidate_host_stats['max']:.4f}] ms",
                flush=True,
            )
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

        # ---- 6. Verify ----
        all_passed_flag = _verify_across_ranks(golden, out, pe, world_size)

        ash.aclshmem_free_tensor(peer_mem)
        ash.aclshmem_free_tensor(signal_mem)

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
